//! Matmul throughput over a generic grid and the shapes a transformer actually issues.

use crate::schema::{MachineProfile, MatmulEntry, ModelShape};
use crate::timing::Timer;
use anyhow::Result;
use candle::{DType, Device, Tensor};

#[derive(Debug, Clone)]
pub struct MatmulShape {
    pub label: String,
    pub b: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

fn shape(label: &str, b: usize, m: usize, n: usize, k: usize) -> MatmulShape {
    MatmulShape {
        label: label.to_string(),
        b,
        m,
        n,
        k,
    }
}

/// The shape grid: squares, a gemv, a tall-skinny case, then the projections, attention
/// products and decode variants of `model`, plus expert and latent-attention shapes when
/// the model has them.
pub fn shapes(model: &ModelShape, quick: bool) -> Vec<MatmulShape> {
    let mut v = Vec::new();
    let squares: &[usize] = if quick {
        &[512, 2048]
    } else {
        &[512, 1024, 2048, 4096, 8192]
    };
    for &s in squares {
        v.push(shape(&format!("square_{s}"), 1, s, s, s));
    }
    for &s in &[1024usize, 4096, 8192] {
        v.push(shape(&format!("gemv_{s}"), 1, 1, s, s));
    }
    v.push(shape("tall_16384x1024", 1, 16384, 1024, 1024));

    let tokens = model.seq * model.batch;
    let d = model.d_model;
    let q_dim = model.heads * model.head_dim;
    let kv_dim = model.kv_heads * model.head_dim;
    let bh = model.batch * model.heads;
    let t = model.seq;
    let hd = model.head_dim;

    v.push(shape("q_proj", 1, tokens, q_dim, d));
    if kv_dim != q_dim {
        v.push(shape("kv_proj", 1, tokens, kv_dim, d));
    }
    v.push(shape("o_proj", 1, tokens, d, q_dim));
    v.push(shape("ffn_up", 1, tokens, model.d_ff, d));
    v.push(shape("ffn_down", 1, tokens, d, model.d_ff));
    v.push(shape("lm_head", 1, tokens, model.vocab, d));
    v.push(shape("attn_qk", bh, t, t, hd));
    v.push(shape("attn_pv", bh, t, hd, t));
    v.push(shape("dec_q_proj", 1, 1, q_dim, d));
    v.push(shape("dec_ffn_up", 1, 1, model.d_ff, d));
    v.push(shape("dec_lm_head", 1, 1, model.vocab, d));
    v.push(shape("dec_attn_qk", bh, 1, t, hd));
    v.push(shape("dec_attn_pv", bh, 1, hd, t));

    if let (Some(e), Some(ff)) = (model.experts, model.moe_ff) {
        v.push(shape("router", 1, tokens, e, d));
        let caps: &[usize] = if quick { &[128] } else { &[32, 128, 512] };
        for &c in caps {
            v.push(shape(&format!("moe_up_c{c}"), e, c, ff, d));
            v.push(shape(&format!("moe_down_c{c}"), e, c, d, ff));
        }
    }
    if let Some(mla) = &model.mla {
        let qk = mla.qk_nope_head_dim + mla.qk_rope_head_dim;
        if let Some(qr) = mla.q_lora_rank {
            v.push(shape("mla_q_a", 1, tokens, qr, d));
            v.push(shape("mla_q_b", 1, tokens, model.heads * qk, qr));
        }
        v.push(shape(
            "mla_kv_a",
            1,
            tokens,
            mla.kv_lora_rank + mla.qk_rope_head_dim,
            d,
        ));
        v.push(shape(
            "mla_kv_b",
            1,
            tokens,
            model.heads * (mla.qk_nope_head_dim + mla.v_head_dim),
            mla.kv_lora_rank,
        ));
        v.push(shape("mla_attn_pv", bh, t, mla.v_head_dim, t));
    }
    v
}

fn working_set(s: &MatmulShape, dtype: DType) -> u64 {
    let elems = s.b * (s.m * s.k + s.k * s.n + s.m * s.n);
    // The inputs are drawn in f32 before the cast, so the f32 copy is live for a moment.
    let per = (dtype.size_in_bytes() + 4) as u64;
    elems as u64 * per
}

fn operand(dev: &Device, dtype: DType, b: usize, rows: usize, cols: usize) -> Result<Tensor> {
    let t = if b == 1 {
        Tensor::randn(0f32, 1f32, (rows, cols), dev)?
    } else {
        Tensor::randn(0f32, 1f32, (b, rows, cols), dev)?
    };
    Ok(t.to_dtype(dtype)?)
}

pub fn run(
    dev: &Device,
    timer: &Timer,
    dtypes: &[DType],
    shapes: &[MatmulShape],
    budget: u64,
    out: &mut MachineProfile,
) -> Result<()> {
    for &dtype in dtypes {
        for s in shapes {
            let label = format!("{} {}", dtype.as_str(), s.label);
            if working_set(s, dtype) > budget {
                out.skip("matmul", label, "budget");
                continue;
            }
            let lhs = operand(dev, dtype, s.b, s.m, s.k)?;
            let rhs = operand(dev, dtype, s.b, s.k, s.n)?;
            let sample = timer.time(dev, || Ok(lhs.matmul(&rhs)?))?;
            let flops = 2 * (s.b * s.m * s.n * s.k) as u64;
            let bytes =
                (s.b * (s.m * s.k + s.k * s.n + s.m * s.n)) as u64 * dtype.size_in_bytes() as u64;
            let tflops = flops as f64 / sample.median_us / 1e6;
            eprintln!(
                "matmul {label:<28} b={:<4} m={:<6} n={:<6} k={:<6} {:>10.1} us {:>7.2} TFLOPS",
                s.b, s.m, s.n, s.k, sample.median_us, tflops
            );
            out.matmul.push(MatmulEntry {
                dtype: dtype.as_str().to_string(),
                label: s.label.clone(),
                b: s.b,
                m: s.m,
                n: s.n,
                k: s.k,
                flops,
                bytes,
                sample,
                tflops,
            });
        }
    }
    Ok(())
}
