//! DeepSeek-V3 architecture, which Kimi K2 shares: multi-head latent attention and a sparse
//! mixture of experts with sigmoid scoring, a selection-only correction bias and shared
//! experts, as `DeepseekV3ForCausalLM` in transformers.
//!
//! Unlike `deepseek2`, expert dispatch is the static-shape layer from candle-nn, so a forward
//! records as one graph on the lazy device, and there is a cache-free `forward_train` for
//! teacher-forced training. Inference gives every expert as many slots as there are tokens,
//! which never drops an assignment; training uses `capacity_factor` times the balanced share.
//!
//! Not implemented: group-limited routing (`n_group` and `topk_group` are read but the top-k
//! is taken over all experts, which is exact when `topk_group == n_group`), the multi-token
//! prediction head, and the absorbed attention cache; the cache holds full keys and values.

use super::deepseek2::{DeepSeekV2RopeConfig, DeepSeekV2RopeScaling, DeepSeekV2RotaryEmbedding};
use candle::{DType, Device, Module, Result, Tensor, D};
use candle_nn::sparse_moe::{Scoring, SparseMoe, SparseMoeConfig};
use candle_nn::{
    embedding, linear_b, linear_no_bias, rms_norm, Activation, Embedding, Linear, RmsNorm,
    VarBuilder,
};
use serde::Deserialize;
use std::sync::Arc;

fn default_one() -> usize {
    1
}
fn default_one_f64() -> f64 {
    1.0
}
fn default_topk_method() -> String {
    "noaux_tc".to_string()
}
fn default_scoring() -> String {
    "sigmoid".to_string()
}
fn default_act() -> Activation {
    Activation::Silu
}
fn default_capacity_factor() -> f64 {
    1.25
}

/// The fields of a DeepSeek-V3 or Kimi K2 `config.json`, plus `capacity_factor`.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub n_shared_experts: Option<usize>,
    #[serde(default)]
    pub n_routed_experts: Option<usize>,
    #[serde(default = "default_one_f64")]
    pub routed_scaling_factor: f64,
    #[serde(default = "default_topk_method")]
    pub topk_method: String,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(default = "default_one")]
    pub moe_layer_freq: usize,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default = "default_scoring")]
    pub scoring_func: String,
    #[serde(default = "default_act")]
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_scaling: Option<DeepSeekV2RopeScaling>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    pub qk_rope_head_dim: usize,
    pub kv_lora_rank: usize,
    pub v_head_dim: usize,
    pub qk_nope_head_dim: usize,
    #[serde(default = "default_one")]
    pub n_group: usize,
    #[serde(default = "default_one")]
    pub topk_group: usize,
    /// Expert slots for training as a multiple of the balanced share `tokens * top_k /
    /// experts`. Not a Hugging Face field.
    #[serde(default = "default_capacity_factor")]
    pub capacity_factor: f64,
}

impl Config {
    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    fn softmax_scale(&self) -> f64 {
        let mut scale = 1.0 / (self.q_head_dim() as f64).sqrt();
        if let Some(DeepSeekV2RopeScaling::Yarn {
            mscale_all_dim,
            factor,
            ..
        }) = self.rope_scaling
        {
            let mscale = if factor <= 1.0 {
                1.0
            } else {
                0.1 * mscale_all_dim as f64 * (factor as f64).ln() + 1.0
            };
            scale *= mscale * mscale;
        }
        scale
    }

    fn is_moe_layer(&self, idx: usize) -> bool {
        self.n_routed_experts.is_some()
            && idx >= self.first_k_dense_replace
            && idx.is_multiple_of(self.moe_layer_freq)
    }

    /// Parameters in total and per token, counting shared experts and the routed ones a
    /// token actually uses.
    pub fn param_counts(&self) -> (usize, usize) {
        let h = self.hidden_size;
        let qk = self.q_head_dim();
        let heads = self.num_attention_heads;
        let q = match self.q_lora_rank {
            Some(r) => h * r + r + r * heads * qk,
            None => h * heads * qk,
        };
        let kv = h * (self.kv_lora_rank + self.qk_rope_head_dim)
            + self.kv_lora_rank
            + self.kv_lora_rank * heads * (self.qk_nope_head_dim + self.v_head_dim);
        let o = heads * self.v_head_dim * h;
        let attn = q + kv + o + 2 * h;
        let mlp = |ff: usize| 3 * h * ff;
        let (mut total, mut active) = (0, 0);
        for idx in 0..self.num_hidden_layers {
            total += attn;
            active += attn;
            if self.is_moe_layer(idx) {
                let e = self.n_routed_experts.unwrap_or(0);
                let k = self.num_experts_per_tok.unwrap_or(0);
                let shared = self.n_shared_experts.unwrap_or(0);
                total += h * e + e * mlp(self.moe_intermediate_size);
                total += mlp(self.moe_intermediate_size * shared);
                active += h * e + k * mlp(self.moe_intermediate_size);
                active += mlp(self.moe_intermediate_size * shared);
            } else {
                total += mlp(self.intermediate_size);
                active += mlp(self.intermediate_size);
            }
        }
        let embed = self.vocab_size * h;
        let head = if self.tie_word_embeddings { 0 } else { embed };
        (total + embed + head + h, active + embed + head + h)
    }
}

#[derive(Debug, Clone)]
struct Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    act: Activation,
}

impl Mlp {
    fn new(cfg: &Config, ff: usize, vb: VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        Ok(Self {
            gate_proj: linear_no_bias(h, ff, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(h, ff, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(ff, h, vb.pp("down_proj"))?,
            act: cfg.hidden_act,
        })
    }
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let lhs = xs.apply(&self.gate_proj)?.apply(&self.act)?;
        let rhs = xs.apply(&self.up_proj)?;
        (lhs * rhs)?.apply(&self.down_proj)
    }
}

#[derive(Debug, Clone)]
enum QProj {
    Plain(Linear),
    Lora { a: Linear, norm: RmsNorm, b: Linear },
}

impl Module for QProj {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Plain(lin) => lin.forward(xs),
            Self::Lora { a, norm, b } => b.forward(&norm.forward(&a.forward(xs)?)?),
        }
    }
}

/// Multi-head latent attention: queries through an optional low-rank path, keys and values
/// from a shared latent of `kv_lora_rank`, and rotary embedding on a decoupled
/// `qk_rope_head_dim` slice that is shared across heads.
#[derive(Debug, Clone)]
struct Attention {
    q: QProj,
    kv_a_proj_with_mqa: Linear,
    kv_a_layernorm: RmsNorm,
    kv_b_proj: Linear,
    o_proj: Linear,
    rotary_emb: Arc<DeepSeekV2RotaryEmbedding>,
    num_heads: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    kv_lora_rank: usize,
    softmax_scale: f64,
    kv_cache: Option<(Tensor, Tensor)>,
}

impl Attention {
    fn new(
        cfg: &Config,
        rotary_emb: Arc<DeepSeekV2RotaryEmbedding>,
        vb: VarBuilder,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let qk = cfg.q_head_dim();
        let q = match cfg.q_lora_rank {
            Some(rank) => QProj::Lora {
                a: linear_b(h, rank, cfg.attention_bias, vb.pp("q_a_proj"))?,
                norm: rms_norm(rank, cfg.rms_norm_eps, vb.pp("q_a_layernorm"))?,
                b: linear_no_bias(rank, heads * qk, vb.pp("q_b_proj"))?,
            },
            None => QProj::Plain(linear_no_bias(h, heads * qk, vb.pp("q_proj"))?),
        };
        Ok(Self {
            q,
            kv_a_proj_with_mqa: linear_b(
                h,
                cfg.kv_lora_rank + cfg.qk_rope_head_dim,
                cfg.attention_bias,
                vb.pp("kv_a_proj_with_mqa"),
            )?,
            kv_a_layernorm: rms_norm(cfg.kv_lora_rank, cfg.rms_norm_eps, vb.pp("kv_a_layernorm"))?,
            kv_b_proj: linear_no_bias(
                cfg.kv_lora_rank,
                heads * (cfg.qk_nope_head_dim + cfg.v_head_dim),
                vb.pp("kv_b_proj"),
            )?,
            o_proj: linear_b(
                heads * cfg.v_head_dim,
                h,
                cfg.attention_bias,
                vb.pp("o_proj"),
            )?,
            rotary_emb,
            num_heads: heads,
            qk_nope_head_dim: cfg.qk_nope_head_dim,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            v_head_dim: cfg.v_head_dim,
            kv_lora_rank: cfg.kv_lora_rank,
            softmax_scale: cfg.softmax_scale(),
            kv_cache: None,
        })
    }

    /// Rotated queries and keys `(B, H, L, qk)` and values `(B, H, L, v)`.
    fn qkv(&self, xs: &Tensor, offset: usize) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, l, _) = xs.dims3()?;
        let (h, nope, rope, v_dim) = (
            self.num_heads,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
        );
        let q = self
            .q
            .forward(xs)?
            .reshape((b, l, h, nope + rope))?
            .transpose(1, 2)?;
        let q_nope = q.narrow(D::Minus1, 0, nope)?;
        let q_pe = q.narrow(D::Minus1, nope, rope)?;

        let ckv = self.kv_a_proj_with_mqa.forward(xs)?;
        let latent = ckv.narrow(D::Minus1, 0, self.kv_lora_rank)?.contiguous()?;
        let k_pe = ckv
            .narrow(D::Minus1, self.kv_lora_rank, rope)?
            .reshape((b, l, 1, rope))?
            .transpose(1, 2)?;
        let kv = self
            .kv_b_proj
            .forward(&self.kv_a_layernorm.forward(&latent)?)?
            .reshape((b, l, h, nope + v_dim))?
            .transpose(1, 2)?;
        let k_nope = kv.narrow(D::Minus1, 0, nope)?;
        let v = kv.narrow(D::Minus1, nope, v_dim)?.contiguous()?;

        let (q_pe, k_pe) = self.rotary_emb.forward(&q_pe, &k_pe, offset)?;
        let q = Tensor::cat(&[&q_nope, &q_pe], D::Minus1)?;
        let k_pe = k_pe.broadcast_as((b, h, l, rope))?.contiguous()?;
        let k = Tensor::cat(&[&k_nope, &k_pe], D::Minus1)?;
        Ok((q, k, v))
    }

    fn attend(&self, q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, _, l, _) = q.dims4()?;
        let scores =
            (q.contiguous()?.matmul(&k.transpose(2, 3)?.contiguous()?)? * self.softmax_scale)?;
        let scores = match mask {
            Some(m) => scores.broadcast_add(m)?,
            None => scores,
        };
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        probs
            .matmul(v)?
            .transpose(1, 2)?
            .reshape((b, l, self.num_heads * self.v_head_dim))?
            .apply(&self.o_proj)
    }

    fn forward(&mut self, xs: &Tensor, mask: Option<&Tensor>, offset: usize) -> Result<Tensor> {
        let (q, k, v) = self.qkv(xs, offset)?;
        let (k, v) = match &self.kv_cache {
            None => (k, v),
            Some((pk, pv)) => (Tensor::cat(&[pk, &k], 2)?, Tensor::cat(&[pv, &v], 2)?),
        };
        self.kv_cache = Some((k.clone(), v.clone()));
        self.attend(&q, &k, &v, mask)
    }

    fn forward_train(&self, xs: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (q, k, v) = self.qkv(xs, 0)?;
        self.attend(&q, &k, &v, mask)
    }

    fn clear_kv_cache(&mut self) {
        self.kv_cache = None;
    }
}

/// Routed experts plus the always-on shared experts.
#[derive(Debug, Clone)]
struct MoeBlock {
    routed: SparseMoe,
    shared: Option<Mlp>,
    num_experts: usize,
    top_k: usize,
    capacity_factor: f64,
}

impl MoeBlock {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let num_experts = cfg.n_routed_experts.unwrap_or(0);
        let top_k = cfg.num_experts_per_tok.unwrap_or(1);
        let moe_cfg = SparseMoeConfig {
            num_experts,
            top_k,
            capacity: 1,
            scoring: if cfg.scoring_func == "sigmoid" {
                Scoring::Sigmoid
            } else {
                Scoring::Softmax
            },
            norm_topk_prob: cfg.norm_topk_prob,
            routed_scaling_factor: cfg.routed_scaling_factor,
            activation: cfg.hidden_act,
            correction_bias: cfg.topk_method == "noaux_tc",
        };
        let per_expert = vb
            .pp("experts")
            .pp(0)
            .pp("gate_proj")
            .contains_tensor("weight");
        let routed = if per_expert {
            SparseMoe::from_per_expert(
                moe_cfg,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
                vb.clone(),
            )?
        } else {
            SparseMoe::new(
                moe_cfg,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
                vb.clone(),
            )?
        };
        let shared = match cfg.n_shared_experts {
            Some(n) if n > 0 => Some(Mlp::new(
                cfg,
                cfg.moe_intermediate_size * n,
                vb.pp("shared_experts"),
            )?),
            _ => None,
        };
        Ok(Self {
            routed,
            shared,
            num_experts,
            top_k,
            capacity_factor: cfg.capacity_factor,
        })
    }

    fn forward(&self, xs: &Tensor, train: bool) -> Result<Tensor> {
        let (b, l, _) = xs.dims3()?;
        let tokens = b * l;
        let capacity = if train {
            SparseMoeConfig::capacity_for(
                tokens,
                self.num_experts,
                self.top_k,
                self.capacity_factor,
            )
            .min(tokens)
        } else {
            tokens
        };
        let mut y = self.routed.forward_with_capacity(xs, capacity)?;
        if let Some(shared) = &self.shared {
            y = (y + shared.forward(xs)?)?;
        }
        Ok(y)
    }
}

#[derive(Debug, Clone)]
enum FeedForward {
    Dense(Mlp),
    Moe(Box<MoeBlock>),
}

impl FeedForward {
    fn forward(&self, xs: &Tensor, train: bool) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward(xs),
            Self::Moe(moe) => moe.forward(xs, train),
        }
    }
}

#[derive(Debug, Clone)]
struct DecoderLayer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    attn: Attention,
    ffn: FeedForward,
}

impl DecoderLayer {
    fn new(
        cfg: &Config,
        rotary_emb: Arc<DeepSeekV2RotaryEmbedding>,
        vb: VarBuilder,
        idx: usize,
    ) -> Result<Self> {
        let ffn = if cfg.is_moe_layer(idx) {
            FeedForward::Moe(Box::new(MoeBlock::new(cfg, vb.pp("mlp"))?))
        } else {
            FeedForward::Dense(Mlp::new(cfg, cfg.intermediate_size, vb.pp("mlp"))?)
        };
        Ok(Self {
            input_layernorm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            post_attention_layernorm: rms_norm(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            attn: Attention::new(cfg, rotary_emb, vb.pp("self_attn"))?,
            ffn,
        })
    }

    fn forward(&mut self, xs: &Tensor, mask: Option<&Tensor>, offset: usize) -> Result<Tensor> {
        let h = self.input_layernorm.forward(xs)?;
        let h = self.attn.forward(&h, mask, offset)?;
        let xs = (xs + h)?;
        let h = self.post_attention_layernorm.forward(&xs)?;
        let h = self.ffn.forward(&h, false)?;
        xs + h
    }

    fn forward_train(&self, xs: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let h = self.input_layernorm.forward(xs)?;
        let h = self.attn.forward_train(&h, mask)?;
        let xs = (xs + h)?;
        let h = self.post_attention_layernorm.forward(&xs)?;
        let h = self.ffn.forward(&h, true)?;
        xs + h
    }
}

/// The decoder without the output head.
#[derive(Debug, Clone)]
pub struct Model {
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    device: Device,
    dtype: DType,
}

impl Model {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let vb_m = vb.pp("model");
        let rope_cfg = DeepSeekV2RopeConfig {
            rope_scaling: cfg.rope_scaling.clone(),
            max_position_embeddings: cfg.max_position_embeddings,
            rope_theta: cfg.rope_theta,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
        };
        let rotary_emb = Arc::new(DeepSeekV2RotaryEmbedding::new(
            &rope_cfg,
            vb.dtype(),
            vb.device(),
        )?);
        let vb_l = vb_m.pp("layers");
        let layers = (0..cfg.num_hidden_layers)
            .map(|idx| DecoderLayer::new(cfg, rotary_emb.clone(), vb_l.pp(idx), idx))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            embed_tokens: embedding(cfg.vocab_size, cfg.hidden_size, vb_m.pp("embed_tokens"))?,
            layers,
            norm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb_m.pp("norm"))?,
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    pub fn embeddings(&self) -> &Tensor {
        self.embed_tokens.embeddings()
    }

    /// Hidden states `(B, L, hidden)` for new tokens at `offset`, extending the cache.
    pub fn forward(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        let (_, l) = input.dims2()?;
        let mut h = self.embed_tokens.forward(input)?;
        let mask = if l == 1 {
            None
        } else {
            Some(crate::utils::causal_mask(
                l,
                offset,
                self.dtype,
                &self.device,
            )?)
        };
        for layer in &mut self.layers {
            h = layer.forward(&h, mask.as_ref(), offset)?;
        }
        self.norm.forward(&h)
    }

    /// Hidden states for every position, without the cache.
    pub fn forward_train(&self, input: &Tensor) -> Result<Tensor> {
        let (_, l) = input.dims2()?;
        let mut h = self.embed_tokens.forward(input)?;
        let mask = crate::utils::causal_mask(l, 0, self.dtype, &self.device)?;
        for layer in &self.layers {
            h = layer.forward_train(&h, Some(&mask))?;
        }
        self.norm.forward(&h)
    }

    pub fn clear_kv_cache(&mut self) {
        for layer in &mut self.layers {
            layer.attn.clear_kv_cache();
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelForCausalLM {
    base: Model,
    lm_head: Linear,
}

impl ModelForCausalLM {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let base = Model::new(cfg, vb.clone())?;
        let lm_head = if cfg.tie_word_embeddings {
            Linear::new(base.embeddings().clone(), None)
        } else {
            linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))?
        };
        Ok(Self { base, lm_head })
    }

    /// Logits for the last position, `(B, 1, vocab)`, extending the cache.
    pub fn forward(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        let (_, l) = input.dims2()?;
        self.base
            .forward(input, offset)?
            .narrow(1, l - 1, 1)?
            .apply(&self.lm_head)
    }

    /// Logits for every position, `(B, L, vocab)`, for teacher-forced training.
    pub fn forward_train(&self, input: &Tensor) -> Result<Tensor> {
        self.base.forward_train(input)?.apply(&self.lm_head)
    }

    pub fn clear_kv_cache(&mut self) {
        self.base.clear_kv_cache();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::VarMap;

    fn tiny() -> Config {
        Config {
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 48,
            moe_intermediate_size: 16,
            num_hidden_layers: 3,
            num_attention_heads: 2,
            n_shared_experts: Some(1),
            n_routed_experts: Some(4),
            routed_scaling_factor: 2.5,
            topk_method: "noaux_tc".to_string(),
            num_experts_per_tok: Some(2),
            moe_layer_freq: 1,
            first_k_dense_replace: 1,
            norm_topk_prob: true,
            scoring_func: "sigmoid".to_string(),
            hidden_act: Activation::Silu,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: false,
            rope_theta: 10000.0,
            rope_scaling: None,
            attention_bias: false,
            q_lora_rank: Some(16),
            qk_rope_head_dim: 8,
            kv_lora_rank: 16,
            v_head_dim: 16,
            qk_nope_head_dim: 16,
            n_group: 1,
            topk_group: 1,
            // Enough slots that training drops nothing, so it can be compared with decoding.
            capacity_factor: 8.0,
        }
    }

    fn diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()
    }

    /// The training forward matches teacher-forced decoding through the cache.
    #[test]
    fn train_forward_matches_incremental() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny();
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let mut model = ModelForCausalLM::new(&cfg, vb)?;
        let tokens = Tensor::new(&[[3u32, 17, 9, 42, 5], [8, 8, 1, 60, 33]], &dev)?;
        let train = model.forward_train(&tokens)?;
        assert_eq!(train.dims(), &[2, 5, 64]);
        let first = model.forward(&tokens.narrow(1, 0, 3)?, 0)?;
        let second = model.forward(&tokens.narrow(1, 3, 2)?, 3)?;
        assert!(diff(&train.narrow(1, 2, 1)?, &first)? < 1e-4);
        assert!(diff(&train.narrow(1, 4, 1)?, &second)? < 1e-4);
        model.clear_kv_cache();
        let again = model.forward(&tokens, 0)?;
        assert!(diff(&train.narrow(1, 4, 1)?, &again)? < 1e-4);
        Ok(())
    }

    /// The whole training forward records as one graph on the lazy device and matches the
    /// eager GPU result.
    #[cfg(feature = "cuda")]
    #[test]
    fn lazy_train_forward_matches_eager() -> Result<()> {
        let eager = Device::new_cuda(0)?;
        let lazy = Device::new_lazy(0)?;
        let cfg = tiny();
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let _ = ModelForCausalLM::new(&cfg, vb)?;
        let tokens = Tensor::new(&[[3u32, 17, 9, 42, 5], [8, 8, 1, 60, 33]], &Device::Cpu)?;
        // The lazy device has no transfer to the host device, so results are read as vectors.
        let run = |dev: &Device| -> Result<Vec<f32>> {
            let mut tensors = std::collections::HashMap::new();
            for (name, var) in varmap.data().lock().unwrap().iter() {
                tensors.insert(name.clone(), var.as_tensor().to_device(dev)?);
            }
            let vb = VarBuilder::from_tensors(tensors, DType::F32, dev);
            let model = ModelForCausalLM::new(&cfg, vb)?;
            model
                .forward_train(&tokens.to_device(dev)?)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let a = run(&eager)?;
        let b = run(&lazy)?;
        let diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(diff < 1e-4, "lazy and eager differ by {diff}");
        Ok(())
    }

    #[test]
    fn config_parses_hf_fields() -> Result<()> {
        let json = r#"{
            "vocab_size": 129280, "hidden_size": 7168, "intermediate_size": 18432,
            "moe_intermediate_size": 2048, "num_hidden_layers": 61, "num_attention_heads": 128,
            "n_shared_experts": 1, "n_routed_experts": 256, "routed_scaling_factor": 2.5,
            "topk_method": "noaux_tc", "num_experts_per_tok": 8, "moe_layer_freq": 1,
            "first_k_dense_replace": 3, "norm_topk_prob": true, "scoring_func": "sigmoid",
            "hidden_act": "silu", "max_position_embeddings": 163840, "rms_norm_eps": 1e-6,
            "rope_theta": 10000, "attention_bias": false, "q_lora_rank": 1536,
            "qk_rope_head_dim": 64, "kv_lora_rank": 512, "v_head_dim": 128,
            "qk_nope_head_dim": 128, "n_group": 8, "topk_group": 4,
            "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 40, "mscale": 1.0,
                "mscale_all_dim": 1.0, "original_max_position_embeddings": 4096, "type": "yarn"}
        }"#;
        let cfg: Config = serde_json::from_str(json).map_err(candle::Error::wrap)?;
        assert_eq!(cfg.q_head_dim(), 192);
        assert_eq!(cfg.capacity_factor, 1.25);
        let (total, active) = cfg.param_counts();
        // DeepSeek-V3 is quoted at 671B total and 37B active.
        assert!((total as f64 / 1e9 - 671.0).abs() < 5.0, "{total}");
        assert!((active as f64 / 1e9 - 37.0).abs() < 2.0, "{active}");
        Ok(())
    }
}
