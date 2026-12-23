//! Memory bound kernels: elementwise ops, reductions and the fused norms, plus the kernel
//! launch floor.

use crate::schema::{gbps, BandwidthEntry, Launch, MachineProfile, ModelShape, ReduceEntry};
use crate::timing::Timer;
use anyhow::Result;
use candle::{DType, Device, Tensor, D};

fn randn(dev: &Device, dtype: DType, shape: impl Into<candle::Shape>) -> Result<Tensor> {
    Ok(Tensor::randn(0f32, 1f32, shape, dev)?.to_dtype(dtype)?)
}

pub fn sizes(quick: bool) -> Vec<usize> {
    if quick {
        vec![1_000_000, 10_000_000]
    } else {
        vec![100_000, 1_000_000, 10_000_000, 100_000_000]
    }
}

fn push_bw(
    out: &mut MachineProfile,
    op: &str,
    dtype: DType,
    elems: usize,
    bytes_moved: u64,
    sample: crate::schema::Sample,
) {
    let g = gbps(bytes_moved, sample.median_us);
    eprintln!(
        "elementwise {op:<10} {:<5} n={elems:<10} {:>10.1} us {:>8.1} GB/s",
        dtype.as_str(),
        sample.median_us,
        g
    );
    out.elementwise.push(BandwidthEntry {
        op: op.to_string(),
        dtype: dtype.as_str().to_string(),
        elems,
        bytes_moved,
        sample,
        gbps: g,
    });
}

pub fn run_elementwise(
    dev: &Device,
    timer: &Timer,
    dtypes: &[DType],
    quick: bool,
    budget: u64,
    out: &mut MachineProfile,
) -> Result<()> {
    for &dtype in dtypes {
        let sz = dtype.size_in_bytes() as u64;
        for n in sizes(quick) {
            // Three operands plus the f32 draw.
            if (n as u64) * (3 * sz + 4) > budget {
                out.skip("elementwise", format!("{} n={n}", dtype.as_str()), "budget");
                continue;
            }
            let a = randn(dev, dtype, n)?;
            let b = randn(dev, dtype, n)?;
            let s = timer.time(dev, || Ok((&a + &b)?))?;
            push_bw(out, "add", dtype, n, 3 * n as u64 * sz, s);
            let s = timer.time(dev, || Ok(a.exp()?))?;
            push_bw(out, "exp", dtype, n, 2 * n as u64 * sz, s);

            let m = (n as f64).sqrt() as usize;
            let x = randn(dev, dtype, (m, m))?;
            let xt = x.t()?;
            let s = timer.time(dev, || Ok(xt.contiguous()?))?;
            push_bw(out, "copy_t", dtype, m * m, 2 * (m * m) as u64 * sz, s);

            let (target, label) = match dtype {
                DType::F32 => (DType::BF16, "to_bf16"),
                _ => (DType::F32, "to_f32"),
            };
            let s = timer.time(dev, || Ok(a.to_dtype(target)?))?;
            let moved = n as u64 * (sz + target.size_in_bytes() as u64);
            push_bw(out, label, dtype, n, moved, s);
        }
    }
    Ok(())
}

fn push_reduce(
    out: &mut MachineProfile,
    op: &str,
    dtype: DType,
    rows: usize,
    cols: usize,
    bytes_moved: u64,
    sample: crate::schema::Sample,
) {
    let g = gbps(bytes_moved, sample.median_us);
    eprintln!(
        "reduce {op:<11} {:<5} rows={rows:<7} cols={cols:<5} {:>10.1} us {:>8.1} GB/s",
        dtype.as_str(),
        sample.median_us,
        g
    );
    out.reduce.push(ReduceEntry {
        op: op.to_string(),
        dtype: dtype.as_str().to_string(),
        rows,
        cols,
        elems: rows * cols,
        bytes_moved,
        sample,
        gbps: g,
    });
}

/// Row reductions, softmax, the two norms and rotary embedding at the model's head shape.
pub fn run_reduce(
    dev: &Device,
    timer: &Timer,
    dtypes: &[DType],
    model: &ModelShape,
    quick: bool,
    budget: u64,
    out: &mut MachineProfile,
) -> Result<()> {
    let totals: &[usize] = if quick {
        &[1_000_000]
    } else {
        &[1_000_000, 10_000_000]
    };
    for &dtype in dtypes {
        let sz = dtype.size_in_bytes() as u64;
        for &cols in &[1024usize, 4096] {
            for &total in totals {
                let rows = total / cols;
                let n = rows * cols;
                if (n as u64) * (2 * sz + 4) > budget {
                    out.skip(
                        "reduce",
                        format!("{} rows={rows} cols={cols}", dtype.as_str()),
                        "budget",
                    );
                    continue;
                }
                let x = randn(dev, dtype, (rows, cols))?;
                let alpha = randn(dev, dtype, cols)?;
                let beta = randn(dev, dtype, cols)?;

                let s = timer.time(dev, || Ok(x.sum_keepdim(D::Minus1)?))?;
                push_reduce(out, "sum", dtype, rows, cols, (n + rows) as u64 * sz, s);
                let s = timer.time(dev, || Ok(candle_nn::ops::softmax_last_dim(&x)?))?;
                push_reduce(out, "softmax", dtype, rows, cols, 2 * n as u64 * sz, s);
                let s = timer.time(dev, || {
                    Ok(candle_nn::ops::layer_norm(&x, &alpha, &beta, 1e-5)?)
                })?;
                push_reduce(
                    out,
                    "layer_norm",
                    dtype,
                    rows,
                    cols,
                    (2 * n + 2 * cols) as u64 * sz,
                    s,
                );
                let s = timer.time(dev, || Ok(candle_nn::ops::rms_norm(&x, &alpha, 1e-5)?))?;
                push_reduce(
                    out,
                    "rms_norm",
                    dtype,
                    rows,
                    cols,
                    (2 * n + cols) as u64 * sz,
                    s,
                );
            }
        }

        // Rotary embedding over (batch, heads, seq, head_dim) with (seq, head_dim / 2) tables.
        let (b, h, t, hd) = (model.batch, model.heads, model.seq, model.head_dim);
        let n = b * h * t * hd;
        if (n as u64) * (2 * sz + 4) > budget {
            out.skip("reduce", format!("{} rope", dtype.as_str()), "budget");
            continue;
        }
        let x = randn(dev, dtype, (b, h, t, hd))?;
        let cos = randn(dev, dtype, (t, hd / 2))?;
        let sin = randn(dev, dtype, (t, hd / 2))?;
        let s = timer.time(dev, || Ok(candle_nn::rotary_emb::rope(&x, &cos, &sin)?))?;
        push_reduce(
            out,
            "rope",
            dtype,
            b * h * t,
            hd,
            (2 * n + t * hd) as u64 * sz,
            s,
        );
    }
    Ok(())
}

/// Per-launch cost of a one element kernel, queued in batches and one at a time.
pub fn run_launch(dev: &Device, timer: &Timer, out: &mut MachineProfile) -> Result<()> {
    let a = Tensor::new(&[1f32], dev)?;
    let b = Tensor::new(&[2f32], dev)?;
    let batched = timer.time_batched(dev, 1000, || Ok((&a + &b)?))?;
    let single = timer.time(dev, || Ok((&a + &b)?))?;
    eprintln!(
        "launch floor {:.2} us per kernel (batched), {:.2} us with a sync",
        batched.median_us, single.median_us
    );
    out.launch = Some(Launch {
        launch_floor_us: batched.median_us,
        sync_floor_us: single.median_us,
    });
    Ok(())
}
