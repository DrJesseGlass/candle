#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use candle::{test_device, DType, Device, IndexOp, Result, Tensor, D};
use candle_nn::rotary_emb::{self, RopeConfig, RopeLayout, RopeScaling, RotaryEmbedding};

fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    (a - b)?.abs()?.flatten_all()?.max(0)?.to_vec0::<f32>()
}

// The tables the model files build today: f32 angles from f32 inverse frequencies.
fn reference_tables(dim: usize, theta: f64, max: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
    let inv_freq: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| 1f32 / theta.powf(i as f64 / dim as f64) as f32)
        .collect();
    let inv_freq = Tensor::new(inv_freq, dev)?.reshape((1, dim / 2))?;
    let t = Tensor::arange(0u32, max as u32, dev)?
        .to_dtype(DType::F32)?
        .reshape((max, 1))?;
    let freqs = t.matmul(&inv_freq)?;
    Ok((freqs.cos()?, freqs.sin()?))
}

fn rope_layouts(dev: &Device) -> Result<()> {
    let (b, h, t, d, max) = (2, 4, 6, 16, 32);
    let offset = 3;
    let q = Tensor::randn(0f32, 1., (b, h, t, d), dev)?;
    let k = Tensor::randn(0f32, 1., (b, h, t, d), dev)?;
    let (cos, sin) = reference_tables(d, 10000., max, dev)?;
    let cos_t = cos.narrow(0, offset, t)?;
    let sin_t = sin.narrow(0, offset, t)?;

    let cfg = RopeConfig::new(d, 10000., max);
    let emb = RotaryEmbedding::new(&cfg, DType::F32, dev)?;
    assert_eq!(max_diff(emb.cos(), &cos)?, 0.);
    let (q2, k2) = emb.apply(&q, &k, offset)?;
    assert_eq!(max_diff(&q2, &rotary_emb::rope(&q, &cos_t, &sin_t)?)?, 0.);
    assert_eq!(max_diff(&k2, &rotary_emb::rope(&k, &cos_t, &sin_t)?)?, 0.);

    let cfg = cfg.with_layout(RopeLayout::Interleaved);
    let emb = RotaryEmbedding::new(&cfg, DType::F32, dev)?;
    let q2 = emb.rotate(&q, offset)?;
    assert_eq!(max_diff(&q2, &rotary_emb::rope_i(&q, &cos_t, &sin_t)?)?, 0.);

    let cfg = cfg.with_layout(RopeLayout::Thd);
    let emb = RotaryEmbedding::new(&cfg, DType::F32, dev)?;
    let q_thd = q.transpose(1, 2)?.contiguous()?;
    let q2 = emb.rotate(&q_thd, offset)?;
    assert_eq!(
        max_diff(&q2, &rotary_emb::rope_thd(&q_thd, &cos_t, &sin_t)?)?,
        0.
    );

    // Partial rotation: the first `dim` elements rotate, the rest pass through.
    let cfg = RopeConfig::new(8, 10000., max);
    let emb = RotaryEmbedding::new(&cfg, DType::F32, dev)?;
    let q2 = emb.rotate(&q, offset)?;
    let (cos8, sin8) = reference_tables(8, 10000., max, dev)?;
    let rot = rotary_emb::rope(
        &q.narrow(D::Minus1, 0, 8)?.contiguous()?,
        &cos8.narrow(0, offset, t)?,
        &sin8.narrow(0, offset, t)?,
    )?;
    assert_eq!(max_diff(&q2.narrow(D::Minus1, 0, 8)?, &rot)?, 0.);
    assert_eq!(
        max_diff(&q2.narrow(D::Minus1, 8, 8)?, &q.narrow(D::Minus1, 8, 8)?)?,
        0.
    );
    Ok(())
}

fn rope_scalings(dev: &Device) -> Result<()> {
    let (dim, theta, max) = (64, 500000f64, 256);
    let base: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| 1f32 / theta.powf(i as f64 / dim as f64) as f32)
        .collect();
    let angles = |inv_freq: &[f32], start: usize, end: usize| -> Result<Tensor> {
        let inv_freq = Tensor::new(inv_freq, dev)?.reshape((1, dim / 2))?;
        Tensor::arange(start as u32, end as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape(((), 1))?
            .matmul(&inv_freq)
    };

    // Llama 3, the formula from candle-transformers llama.rs.
    let (factor, low_f, high_f, original) = (8f32, 1f32, 4f32, 8192usize);
    let low_wavelen = original as f32 / low_f;
    let high_wavelen = original as f32 / high_f;
    let llama3: Vec<f32> = base
        .iter()
        .map(|&freq| {
            let wavelen = 2. * std::f32::consts::PI / freq;
            if wavelen < high_wavelen {
                freq
            } else if wavelen > low_wavelen {
                freq / factor
            } else {
                let smooth = (original as f32 / wavelen - low_f) / (high_f - low_f);
                (1. - smooth) * freq / factor + smooth * freq
            }
        })
        .collect();
    let cfg = RopeConfig::new(dim, theta, max).with_scaling(RopeScaling::Llama3 {
        factor,
        low_freq_factor: low_f,
        high_freq_factor: high_f,
        original_max_position_embeddings: original,
    });
    let emb = RotaryEmbedding::new(&cfg, DType::F32, dev)?;
    assert_eq!(max_diff(emb.cos(), &angles(&llama3, 0, max)?.cos()?)?, 0.);

    // YaRN, the tensor formula from candle-transformers deepseek2.rs.
    let (factor, beta_fast, beta_slow, mscale, mscale_all_dim, original) =
        (40f32, 32f32, 1f32, 0.707f32, 0.707f32, 4096usize);
    let base_t = theta as f32;
    let correction = |num_rot: f32| -> f32 {
        (dim as f32 * (original as f32 / (num_rot * 2. * std::f32::consts::PI)).ln())
            / (2. * base_t.ln())
    };
    let low = correction(beta_fast).floor().max(0.);
    let high = correction(beta_slow).ceil().min(dim as f32 - 1.);
    let extra: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| 1f32 / base_t.powf(i as f32 / dim as f32))
        .collect();
    let inter: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| 1f32 / (factor * base_t.powf(i as f32 / dim as f32)))
        .collect();
    let extra = Tensor::new(extra, dev)?;
    let inter = Tensor::new(inter, dev)?;
    let ramp = ((Tensor::arange(0f32, (dim / 2) as f32, dev)? - low as f64)?
        / (high as f64 - low as f64))?
        .clamp(0., 1.)?;
    let mask = (1. - ramp)?;
    let yarn = ((inter * (1. - &mask)?)? + (extra * &mask)?)?;
    let get_mscale = |scale: f32, m: f32| {
        if scale <= 1. {
            1.
        } else {
            0.1 * m * scale.ln() + 1.
        }
    };
    let ms = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim);
    let yarn_cos = (angles(&yarn.to_vec1::<f32>()?, 0, max)?.cos()? * ms as f64)?;
    let cfg = RopeConfig::new(dim, theta, max).with_scaling(RopeScaling::Yarn {
        factor,
        beta_fast,
        beta_slow,
        mscale,
        mscale_all_dim,
        original_max_position_embeddings: original,
    });
    let emb = RotaryEmbedding::new(&cfg, DType::F32, dev)?;
    assert!(max_diff(emb.cos(), &yarn_cos)? < 1e-6);

    // LongRope, the formula from candle-transformers phi3.rs.
    let short: Vec<f32> = (0..dim / 2).map(|i| 1. + i as f32 * 0.01).collect();
    let long: Vec<f32> = (0..dim / 2).map(|i| 1.5 + i as f32 * 0.05).collect();
    let original = 128;
    let scaled = |factors: &[f32]| -> Vec<f32> {
        (0..dim)
            .step_by(2)
            .zip(factors)
            .map(|(i, s)| s / theta.powf(i as f64 / dim as f64) as f32)
            .collect()
    };
    let (short_inv, long_inv) = (scaled(&short), scaled(&long));
    let longrope = Tensor::cat(
        &[
            angles(&short_inv, 0, original)?,
            angles(&long_inv, original, max)?,
        ],
        0,
    )?;
    let cfg = RopeConfig::new(dim, theta, max).with_scaling(RopeScaling::LongRope {
        short_factor: short,
        long_factor: long,
        original_max_position_embeddings: Some(original),
    });
    let emb = RotaryEmbedding::new(&cfg, DType::F32, dev)?;
    assert_eq!(max_diff(emb.sin(), &longrope.sin()?)?, 0.);
    Ok(())
}

// huggingface/candle#3520: tables built in bf16 lose the angle at large positions.
fn rope_tables_half_precision(dev: &Device) -> Result<()> {
    let (dim, theta, max) = (128, 10000f64, 16384);
    let (cos, _) = reference_tables(dim, theta, max, dev)?;
    let cfg = RopeConfig::new(dim, theta, max);
    for dtype in [DType::BF16, DType::F16] {
        let emb = RotaryEmbedding::new(&cfg, dtype, dev)?;
        let expected = cos.to_dtype(dtype)?.to_dtype(DType::F32)?;
        assert_eq!(max_diff(&emb.cos().to_dtype(DType::F32)?, &expected)?, 0.);
    }
    // The same table built the old way, with the positions and frequencies already in bf16.
    let inv_freq: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| 1f32 / theta.powf(i as f64 / dim as f64) as f32)
        .collect();
    let inv_freq = Tensor::new(inv_freq, dev)?
        .reshape((1, dim / 2))?
        .to_dtype(DType::BF16)?;
    let t = Tensor::arange(0u32, max as u32, dev)?
        .to_dtype(DType::BF16)?
        .reshape((max, 1))?;
    let old = t.matmul(&inv_freq)?.cos()?.to_dtype(DType::F32)?;
    let row = 15962;
    let old_row = old.i(row)?;
    let new_row = cos.i(row)?;
    assert!(
        max_diff(&old_row, &new_row)? > 0.5,
        "bf16 tables should be off at position {row}"
    );
    Ok(())
}

test_device!(
    rope_layouts,
    rope_layouts_cpu,
    rope_layouts_gpu,
    rope_layouts_metal
);
test_device!(
    rope_scalings,
    rope_scalings_cpu,
    rope_scalings_gpu,
    rope_scalings_metal
);
test_device!(
    rope_tables_half_precision,
    rope_tables_half_precision_cpu,
    rope_tables_half_precision_gpu,
    rope_tables_half_precision_metal
);
