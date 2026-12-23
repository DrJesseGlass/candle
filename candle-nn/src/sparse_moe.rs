//! Mixture of experts layer with static shapes.
//!
//! Routing picks `top_k` experts per token, then every token is placed in one of
//! `capacity` slots of each chosen expert. The slot buffer has shape
//! `(num_experts, capacity, d_model)` whatever the routing decides, so the experts run as
//! one batched matmul, no step needs the token counts on the host, and the recorded graph
//! has the same shape every step. A lazy backend can therefore plan it once and replay the
//! plan; the per expert loop in the inference models instead reads the routing back to the
//! host and dispatches a different set of kernels every call.
//!
//! Assignments beyond an expert's capacity are dropped for that step, as in Switch
//! Transformer and GShard. The capacity is a knob: at `top_k * tokens / num_experts` a
//! perfectly balanced batch fits; a factor of 1.25 to 2 above that is usual in training.
//!
//! Scoring covers the softmax router of Qwen3-MoE and the sigmoid router of DeepSeek-V3,
//! including the optional per expert correction bias that DeepSeek-V3 adds for selection
//! only. Shared experts and group limited routing are left to the model.

use crate::{linear_no_bias, Activation, Linear, VarBuilder};
use candle::{DType, Module, Result, Tensor, D};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scoring {
    Softmax,
    Sigmoid,
}

#[derive(Debug, Clone)]
pub struct SparseMoeConfig {
    pub num_experts: usize,
    pub top_k: usize,
    /// Token slots per expert and step.
    pub capacity: usize,
    pub scoring: Scoring,
    /// Renormalise the selected weights to sum to one.
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f64,
    pub activation: Activation,
    /// Keep a per expert bias that is added to the scores for the selection only.
    pub correction_bias: bool,
}

impl SparseMoeConfig {
    /// Slots per expert that admit every assignment of a balanced batch, times `factor`.
    pub fn capacity_for(tokens: usize, num_experts: usize, top_k: usize, factor: f64) -> usize {
        let balanced = (tokens * top_k) as f64 / num_experts as f64;
        (balanced * factor).ceil().max(1.0) as usize
    }
}

/// Routed experts with their weights stacked along a leading expert dimension.
#[derive(Debug, Clone)]
pub struct SparseMoe {
    cfg: SparseMoeConfig,
    gate: Linear,
    correction_bias: Option<Tensor>,
    /// `(num_experts, moe_ff, d_model)`, the Hugging Face orientation.
    gate_proj: Tensor,
    /// `(num_experts, moe_ff, d_model)`
    up_proj: Tensor,
    /// `(num_experts, d_model, moe_ff)`
    down_proj: Tensor,
}

impl SparseMoe {
    /// Fresh or stacked weights: `gate.weight`, `experts.gate_proj`, `experts.up_proj`,
    /// `experts.down_proj` and optionally `gate.e_score_correction_bias`.
    pub fn new(
        cfg: SparseMoeConfig,
        d_model: usize,
        moe_ff: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let e = cfg.num_experts;
        let gate = linear_no_bias(d_model, e, vb.pp("gate"))?;
        let init = crate::init::DEFAULT_KAIMING_NORMAL;
        let vb_e = vb.pp("experts");
        let gate_proj = vb_e.get_with_hints((e, moe_ff, d_model), "gate_proj", init)?;
        let up_proj = vb_e.get_with_hints((e, moe_ff, d_model), "up_proj", init)?;
        let down_proj = vb_e.get_with_hints((e, d_model, moe_ff), "down_proj", init)?;
        let correction_bias = if cfg.correction_bias {
            Some(
                vb.pp("gate")
                    .get_with_hints(e, "e_score_correction_bias", crate::init::ZERO)?
                    .to_dtype(DType::F32)?,
            )
        } else {
            None
        };
        Ok(Self {
            cfg,
            gate,
            correction_bias,
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    /// Loads a checkpoint with one `experts.{i}.{gate,up,down}_proj.weight` per expert and
    /// stacks them.
    pub fn from_per_expert(
        cfg: SparseMoeConfig,
        d_model: usize,
        moe_ff: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let e = cfg.num_experts;
        let gate = linear_no_bias(d_model, e, vb.pp("gate"))?;
        let vb_e = vb.pp("experts");
        let stack = |name: &str, shape: (usize, usize)| -> Result<Tensor> {
            let ws = (0..e)
                .map(|i| vb_e.pp(i).pp(name).get(shape, "weight"))
                .collect::<Result<Vec<_>>>()?;
            Tensor::stack(&ws, 0)
        };
        let gate_proj = stack("gate_proj", (moe_ff, d_model))?;
        let up_proj = stack("up_proj", (moe_ff, d_model))?;
        let down_proj = stack("down_proj", (d_model, moe_ff))?;
        let correction_bias = if cfg.correction_bias {
            Some(
                vb.pp("gate")
                    .get(e, "e_score_correction_bias")?
                    .to_dtype(DType::F32)?,
            )
        } else {
            None
        };
        Ok(Self {
            cfg,
            gate,
            correction_bias,
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    pub fn config(&self) -> &SparseMoeConfig {
        &self.cfg
    }

    /// Expert ids `(tokens, top_k)` as `u32` and their combine weights `(tokens, top_k)` in
    /// `f32`, for a `(tokens, d_model)` input.
    pub fn route(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let logits = self.gate.forward(x)?.to_dtype(DType::F32)?;
        let scores = match self.cfg.scoring {
            Scoring::Softmax => crate::ops::softmax_last_dim(&logits)?,
            Scoring::Sigmoid => (logits.neg()?.exp()? + 1.0)?.recip()?,
        };
        let selection = match &self.correction_bias {
            Some(b) => scores.broadcast_add(b)?,
            None => scores.clone(),
        };
        let ids = selection
            .arg_sort_last_dim(false)?
            .narrow(D::Minus1, 0, self.cfg.top_k)?
            .contiguous()?;
        let mut w = scores.gather(&ids, D::Minus1)?;
        if self.cfg.norm_topk_prob {
            w = w.broadcast_div(&(w.sum_keepdim(D::Minus1)? + 1e-20)?)?;
        }
        if self.cfg.routed_scaling_factor != 1.0 {
            w = (w * self.cfg.routed_scaling_factor)?;
        }
        Ok((ids, w))
    }

    /// Runs the routed experts with the configured capacity; `xs` is `(.., d_model)` and
    /// the output has the same shape.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.forward_with_capacity(xs, self.cfg.capacity)
    }

    /// Runs the routed experts with `capacity` slots per expert. A capacity equal to the
    /// token count never drops an assignment.
    pub fn forward_with_capacity(&self, xs: &Tensor, capacity: usize) -> Result<Tensor> {
        let d = xs.dim(D::Minus1)?;
        let x = xs.reshape(((), d))?;
        let n = x.dim(0)?;
        let dev = x.device();
        let (e, k, c) = (self.cfg.num_experts, self.cfg.top_k, capacity);
        let nk = n * k;
        let slots = e * c;

        let (ids, weights) = self.route(&x)?;

        // Order the assignments by expert so that a token's rank among the tokens of its
        // expert is its position minus the expert's start. Slots are computed in f32, which
        // is exact below 2^24 assignments.
        let flat_e = ids.flatten_all()?;
        let perm = flat_e.to_dtype(DType::F32)?.arg_sort_last_dim(true)?;
        let sorted_e = flat_e.gather(&perm, 0)?;
        let counts = Tensor::zeros(e, DType::F32, dev)?.index_add(
            &flat_e,
            &Tensor::ones(nk, DType::F32, dev)?,
            0,
        )?;
        let starts = (counts.cumsum(0)? - &counts)?;
        let position = Tensor::arange(0u32, nk as u32, dev)?.to_dtype(DType::F32)?;
        let rank = (position - starts.gather(&sorted_e, 0)?)?;
        let slot = (sorted_e.to_dtype(DType::F32)? * c as f64 + &rank)?;
        // Assignments past the capacity go to a dump slot that reads and writes zeros.
        let dump = Tensor::full(slots as f32, nk, dev)?;
        let slot = rank
            .lt(c as f32)?
            .where_cond(&slot, &dump)?
            .to_dtype(DType::U32)?;
        let token = (perm.to_dtype(DType::F32)? / k as f64)?.floor()?;

        // Which token fills each slot, offset by one so that zero means empty.
        let slot_token = Tensor::zeros(slots + 1, DType::F32, dev)?
            .index_add(&slot, &(&token + 1.0)?, 0)?
            .narrow(0, 0, slots)?
            .to_dtype(DType::U32)?;
        let x_pad = Tensor::cat(&[Tensor::zeros((1, d), x.dtype(), dev)?, x.clone()], 0)?;
        let x_e = x_pad.index_select(&slot_token, 0)?.reshape((e, c, d))?;

        let gate = x_e
            .matmul(&self.gate_proj.transpose(1, 2)?)?
            .apply(&self.cfg.activation)?;
        let up = x_e.matmul(&self.up_proj.transpose(1, 2)?)?;
        let y_e = (gate * up)?
            .matmul(&self.down_proj.transpose(1, 2)?)?
            .reshape((slots, d))?;
        let y_pad = Tensor::cat(&[y_e, Tensor::zeros((1, d), x.dtype(), dev)?], 0)?;

        // Combine: every assignment adds its weighted expert output to its token.
        let gathered = y_pad.index_select(&slot, 0)?;
        let w = weights
            .flatten_all()?
            .gather(&perm, 0)?
            .to_dtype(x.dtype())?
            .unsqueeze(1)?;
        let contrib = gathered.broadcast_mul(&w)?;
        let ys = Tensor::zeros((n, d), x.dtype(), dev)?.index_add(
            &token.to_dtype(DType::U32)?,
            &contrib,
            0,
        )?;
        ys.reshape(xs.shape())
    }
}

impl Module for SparseMoe {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        SparseMoe::forward(self, xs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::{Device, IndexOp};
    use std::collections::HashMap;

    const E: usize = 4;
    const K: usize = 2;
    const D: usize = 8;
    const FF: usize = 16;
    const N: usize = 6;

    fn det(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7919 + seed * 104729) % 1000) as f32 / 500.0) - 1.0)
            .collect()
    }

    fn weights(dev: &Device) -> Result<HashMap<String, Tensor>> {
        let mut m = HashMap::new();
        m.insert(
            "gate.weight".to_string(),
            Tensor::from_vec(det(E * D, 1), (E, D), dev)?,
        );
        m.insert(
            "experts.gate_proj".to_string(),
            Tensor::from_vec(det(E * FF * D, 2), (E, FF, D), dev)?,
        );
        m.insert(
            "experts.up_proj".to_string(),
            Tensor::from_vec(det(E * FF * D, 3), (E, FF, D), dev)?,
        );
        m.insert(
            "experts.down_proj".to_string(),
            Tensor::from_vec(det(E * D * FF, 4), (E, D, FF), dev)?,
        );
        Ok(m)
    }

    fn config(capacity: usize) -> SparseMoeConfig {
        SparseMoeConfig {
            num_experts: E,
            top_k: K,
            capacity,
            scoring: Scoring::Softmax,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            activation: Activation::Silu,
            correction_bias: false,
        }
    }

    fn layer(dev: &Device, capacity: usize) -> Result<SparseMoe> {
        let vb = VarBuilder::from_tensors(weights(dev)?, DType::F32, dev);
        SparseMoe::new(config(capacity), D, FF, vb)
    }

    fn input(dev: &Device) -> Result<Tensor> {
        Tensor::from_vec(det(N * D, 9), (1, N, D), dev)
    }

    /// The per expert loop the inference models use, on the same stacked weights.
    fn reference(moe: &SparseMoe, xs: &Tensor) -> Result<Tensor> {
        let x = xs.reshape(((), D))?;
        let (ids, w) = moe.route(&x)?;
        let ids = ids.to_vec2::<u32>()?;
        let w = w.to_vec2::<f32>()?;
        let mut rows = Vec::new();
        for t in 0..N {
            let xt = x.i(t)?.unsqueeze(0)?;
            let mut acc = Tensor::zeros((1, D), DType::F32, x.device())?;
            for (j, &e) in ids[t].iter().enumerate() {
                let e = e as usize;
                let g = xt
                    .matmul(&moe.gate_proj.i(e)?.t()?)?
                    .apply(&Activation::Silu)?;
                let u = xt.matmul(&moe.up_proj.i(e)?.t()?)?;
                let y = (g * u)?.matmul(&moe.down_proj.i(e)?.t()?)?;
                acc = (acc + (y * w[t][j] as f64)?)?;
            }
            rows.push(acc);
        }
        Tensor::cat(&rows, 0)?.reshape(xs.shape())
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()
    }

    #[test]
    fn matches_the_per_expert_loop() -> Result<()> {
        let dev = Device::Cpu;
        let moe = layer(&dev, N * K)?;
        let xs = input(&dev)?;
        let out = moe.forward(&xs)?;
        let want = reference(&moe, &xs)?;
        assert_eq!(out.dims(), xs.dims());
        assert!(max_diff(&out, &want)? < 1e-5, "{out}\n{want}");
        Ok(())
    }

    #[test]
    fn balanced_capacity_is_enough_when_routing_is_even() -> Result<()> {
        let dev = Device::Cpu;
        let moe = layer(&dev, N * K)?;
        let xs = input(&dev)?;
        let (ids, _) = moe.route(&xs.reshape(((), D))?)?;
        let mut counts = [0usize; E];
        for e in ids.flatten_all()?.to_vec1::<u32>()? {
            counts[e as usize] += 1;
        }
        let max_count = *counts.iter().max().unwrap();
        let tight = layer(&dev, max_count)?;
        let out = tight.forward(&xs)?;
        assert!(max_diff(&out, &moe.forward(&xs)?)? < 1e-6);
        Ok(())
    }

    #[test]
    fn capacity_drops_assignments() -> Result<()> {
        let dev = Device::Cpu;
        let moe = layer(&dev, 1)?;
        let xs = input(&dev)?;
        let full = layer(&dev, N * K)?.forward(&xs)?;
        let out = moe.forward(&xs)?;
        // With one slot per expert at most E assignments survive out of N * K.
        let kept: usize = (0..N)
            .filter(|&t| {
                let row = out.i((0, t)).unwrap();
                row.abs()
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap()
                    > 0.0
            })
            .count();
        assert!(kept <= E, "{kept} tokens kept with {E} slots");
        assert!(kept >= 1);
        assert!(max_diff(&out, &full)? > 0.0);
        Ok(())
    }

    #[test]
    fn sigmoid_scoring_with_bias() -> Result<()> {
        let dev = Device::Cpu;
        let mut cfg = config(N * K);
        cfg.scoring = Scoring::Sigmoid;
        cfg.norm_topk_prob = false;
        cfg.routed_scaling_factor = 2.5;
        cfg.correction_bias = true;
        let mut w = weights(&dev)?;
        // A large bias on expert 3 selects it for every token without changing its weight.
        w.insert(
            "gate.e_score_correction_bias".to_string(),
            Tensor::new(&[0f32, 0., 0., 10.], &dev)?,
        );
        let vb = VarBuilder::from_tensors(w, DType::F32, &dev);
        let moe = SparseMoe::new(cfg, D, FF, vb)?;
        let (ids, weights) = moe.route(&input(&dev)?.reshape(((), D))?)?;
        for row in ids.to_vec2::<u32>()? {
            assert_eq!(row[0], 3);
        }
        for row in weights.to_vec2::<f32>()? {
            assert!(row[0] <= 2.5 && row[0] > 0.0);
        }
        let out = moe.forward(&input(&dev)?)?;
        assert_eq!(out.dims(), &[1, N, D]);
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    #[test]
    fn lazy_matches_eager() -> Result<()> {
        #[cfg(feature = "metal")]
        let eager = Device::new_metal(0)?;
        #[cfg(not(feature = "metal"))]
        let eager = Device::new_cuda(0)?;
        let lazy = Device::new_lazy(0)?;
        let run = |dev: &Device| -> Result<Vec<f32>> {
            let out = layer(dev, N * K)?.forward(&input(dev)?)?;
            out.flatten_all()?.to_vec1::<f32>()
        };
        let a = run(&eager)?;
        let b = run(&lazy)?;
        let c = run(&Device::Cpu)?;
        for ((x, y), z) in a.iter().zip(b.iter()).zip(c.iter()) {
            assert!((x - y).abs() < 1e-4, "eager {x} lazy {y}");
            assert!((x - z).abs() < 1e-4, "eager {x} cpu {z}");
        }
        Ok(())
    }
}
