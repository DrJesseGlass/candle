//! Data movement by index: the router sort and top-k gather of a mixture of experts layer,
//! and the row select and accumulate that dispatch tokens to experts.

use crate::schema::{gbps, IndexEntry, MachineProfile, ModelShape};
use crate::timing::Timer;
use anyhow::Result;
use candle::{DType, Device, Tensor, D};

#[allow(clippy::too_many_arguments)]
fn push(
    out: &mut MachineProfile,
    op: &str,
    dtype: DType,
    rows: usize,
    cols: usize,
    k: usize,
    bytes_moved: u64,
    sample: crate::schema::Sample,
) {
    let g = gbps(bytes_moved, sample.median_us);
    eprintln!(
        "index {op:<13} {:<5} rows={rows:<7} cols={cols:<6} k={k:<5} {:>10.1} us {:>8.1} GB/s",
        dtype.as_str(),
        sample.median_us,
        g
    );
    out.index.push(IndexEntry {
        op: op.to_string(),
        dtype: dtype.as_str().to_string(),
        rows,
        cols,
        k,
        bytes_moved,
        sample,
        gbps: g,
    });
}

/// Uniform row indices in `[0, rows)`.
fn ids(dev: &Device, len: usize, rows: usize) -> Result<Tensor> {
    Ok(Tensor::rand(0f32, rows as f32, len, dev)?.to_dtype(DType::U32)?)
}

pub fn run(
    dev: &Device,
    timer: &Timer,
    dtypes: &[DType],
    model: &ModelShape,
    quick: bool,
    budget: u64,
    out: &mut MachineProfile,
) -> Result<()> {
    let tokens = (model.seq * model.batch).min(16384);
    let d = model.d_model;
    let top_k = model.top_k.unwrap_or(8);

    // Router: sort the scores of every token over the experts, then gather the top-k.
    let experts: &[usize] = if quick { &[64] } else { &[8, 64, 128, 256] };
    for &e in experts {
        let scores = Tensor::randn(0f32, 1f32, (tokens, e), dev)?;
        let s = timer.time(dev, || Ok(scores.arg_sort_last_dim(false)?))?;
        push(
            out,
            "argsort",
            DType::F32,
            tokens,
            e,
            e,
            (tokens * e * 8) as u64,
            s,
        );
        let k = top_k.min(e);
        let top = scores
            .arg_sort_last_dim(false)?
            .narrow(D::Minus1, 0, k)?
            .contiguous()?;
        let s = timer.time(dev, || Ok(scores.gather(&top, D::Minus1)?))?;
        let moved = (tokens * e * 4 + tokens * k * 8) as u64;
        push(out, "topk_gather", DType::F32, tokens, e, k, moved, s);
        let zeros = Tensor::zeros((tokens, e), DType::F32, dev)?;
        let weights = Tensor::randn(0f32, 1f32, (tokens, k), dev)?;
        let s = timer.time(dev, || Ok(zeros.scatter_add(&top, &weights, D::Minus1)?))?;
        let moved = (tokens * e * 8 + tokens * k * 8) as u64;
        push(out, "scatter_add", DType::F32, tokens, e, k, moved, s);
    }

    // Dispatch: pull token rows for an expert, run it, add the results back.
    for &dtype in dtypes {
        let sz = dtype.size_in_bytes() as u64;
        let table_rows = (tokens * 4).max(65536);
        if (table_rows * d) as u64 * (sz + 4) > budget {
            out.skip(
                "index",
                format!("{} index_select", dtype.as_str()),
                "budget",
            );
            continue;
        }
        let table = Tensor::randn(0f32, 1f32, (table_rows, d), dev)?.to_dtype(dtype)?;
        let rows = ids(dev, tokens, table_rows)?;
        let s = timer.time(dev, || Ok(table.index_select(&rows, 0)?))?;
        let moved = (2 * tokens * d) as u64 * sz + (tokens * 4) as u64;
        push(out, "index_select", dtype, table_rows, d, tokens, moved, s);

        let acc = Tensor::zeros((tokens, d), dtype, dev)?;
        let src = Tensor::randn(0f32, 1f32, (tokens, d), dev)?.to_dtype(dtype)?;
        let target = ids(dev, tokens, tokens)?;
        let s = timer.time(dev, || Ok(acc.index_add(&target, &src, 0)?))?;
        let moved = (3 * tokens * d) as u64 * sz + (tokens * 4) as u64;
        push(out, "index_add", dtype, tokens, d, tokens, moved, s);
    }
    Ok(())
}
