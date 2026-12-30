//! Runs the wax `rope`, `rms_norm` and `sdpa_vector` kernel bodies through NVIDIA's cuTile JIT and
//! compares them with candle's CUDA kernels.
//!
//! The entries in `kernels` come from the huggingface/candle `wax` branch
//! (candle-wax/wax-kernels/src/{rope,rms_norm}.rs at e9660ade), with
//! `#[wax_macro::entry()]` replaced by `#[cutile::entry]`. Three variants:
//!
//! - `exact` and `padded`: wax's entries verbatim. Both are refused by cuTile's launcher,
//!   which treats a `&mut Tensor` parameter as the block's own tile: the exact entries
//!   write the whole buffer at the absolute row, and the padded entries declare the output
//!   as `[-1, ..]`, which outputs may not do.
//! - `nv` (default): the exact bodies with one change, stores through `partition_mut` at
//!   block-relative row 0, which is cuTile's own output idiom. Loads and arithmetic are
//!   unchanged.
//!
//! This checks the kernel bodies and the shared DSL on NVIDIA hardware; it does not go
//! through wax IR, which has no CUDA lowering yet.
//!
//! Needs a toolkit with `tileiras` (CUDA 13.2 or newer):
//!
//! ```text
//! CUDA_TOOLKIT_PATH=/usr/local/cuda-13.2 cargo run --release --features cutile \
//!     --example wax_cutile_parity -- --iters 0
//! ```
//!
//! `--iters N` also times N launches of each kernel; only meaningful on an idle GPU.

#![allow(unused_unsafe)]

use anyhow::Result;
use candle::backend::BackendStorage;
use candle::cutile;
use candle::{
    CpuStorage, CudaStorage, CustomOp2, CustomOp3, DType, Device, Layout, Result as CResult, Shape,
    Tensor, D,
};
use clap::Parser;
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::tensor::{IntoPartition, Tensor as CtTensor};
use cutile::tile_kernel::TileKernel;
use half::{bf16, f16};
use std::sync::Arc;
use std::time::Instant;

#[allow(unused_unsafe)]
#[cutile::module]
mod kernels {
    use candle::cutile;
    use cutile::core::*;

    // wax-kernels/src/rope.rs, entry `rope` (HALF % 32 == 0).
    #[cutile::entry]
    pub fn rope<E: ElementType, const HALF: i32, const T: i32, const HT: i32>(
        x: &Tensor<E, { [-1, 2, HALF] }>,
        cos: &Tensor<E, { [-1, T, HALF] }>,
        sin: &Tensor<E, { [-1, T, HALF] }>,
        out: &mut Tensor<E, { [1, 2, HALF] }>,
    ) {
        let ts = const_shape![1, 1, 32];
        let cs = const_shape![1, 1, 32];
        let row = get_tile_block_id().0;
        let i_t = row % T;
        let i_b = row / HT;
        let chunks = HALF / 32i32;
        let xp = x.partition(ts);
        let cp = cos.partition(cs);
        let sp = sin.partition(cs);
        let mut op: PartitionMut<E, { [1, 1, 32] }> = unsafe { out.partition_full_mut(ts) };
        for c in 0i32..chunks {
            let a: Tile<f32, { [1, 1, 32] }> = convert_tile(xp.load([row, 0i32, c]));
            let b: Tile<f32, { [1, 1, 32] }> = convert_tile(xp.load([row, 1i32, c]));
            let cw: Tile<f32, { [1, 1, 32] }> = convert_tile(cp.load([i_b, i_t, c]));
            let sw: Tile<f32, { [1, 1, 32] }> = convert_tile(sp.load([i_b, i_t, c]));
            let oa: Tile<E, { [1, 1, 32] }> = convert_tile(a * cw - b * sw);
            let ob: Tile<E, { [1, 1, 32] }> = convert_tile(a * sw + b * cw);
            unsafe { op.store(oa, [row, 0i32, c]) };
            unsafe { op.store(ob, [row, 1i32, c]) };
        }
    }

    // wax-kernels/src/rms_norm.rs, entry `rms_norm` (N % BLOCK == 0).
    #[cutile::entry]
    pub fn rms_norm<E: ElementType, const N: i32, const BLOCK: i32>(
        x: &Tensor<E, { [-1, N] }>,
        w: &Tensor<E, { [-1] }>,
        eps_meta: &Tensor<f32, { [-1] }>,
        out: &mut Tensor<E, { [1, N] }>,
    ) {
        let tile_shape = const_shape![1, BLOCK];
        let row = get_tile_block_id().0;
        let num_chunks = N / BLOCK;

        let x_part = x.partition(tile_shape);
        let mut rms: Tile<f32, { [1, BLOCK] }> = constant(0.0f32, tile_shape);
        for j in 0i32..num_chunks {
            let tx: Tile<f32, { [1, BLOCK] }> = convert_tile(x_part.load([row, j]));
            rms = rms + tx * tx;
        }

        let msum: Tile<f32, { [1] }> = reduce_sum(rms, 1i32);
        let n: f32 = convert_scalar(N);
        let one: f32 = convert_scalar(1.0f32);
        let msum_s: f32 = tile_to_scalar(msum.reshape(const_shape![]));
        let mean_sq: f32 = msum_s / n;
        let eps: f32 =
            tile_to_scalar(load_tile(eps_meta, const_shape![1], [0i32]).reshape(const_shape![]));
        let denom: Tile<f32, { [1, BLOCK] }> =
            broadcast_scalar(mean_sq, tile_shape) + broadcast_scalar(eps, tile_shape);
        let recip: Tile<f32, { [1, BLOCK] }> = broadcast_scalar(one, tile_shape) / denom;
        let inv: Tile<f32, { [1, BLOCK] }> = sqrt(recip, rounding::NegativeInf, ftz::Disabled);

        let w_part = w.partition(const_shape![BLOCK]);
        let mut out_part: PartitionMut<E, { [1, BLOCK] }> =
            unsafe { out.partition_full_mut(tile_shape) };
        for j in 0i32..num_chunks {
            let tx: Tile<f32, { [1, BLOCK] }> = convert_tile(x_part.load([row, j]));
            let tw: Tile<f32, { [1, BLOCK] }> = convert_tile(w_part.load([j]).reshape(tile_shape));
            let y: Tile<E, { [1, BLOCK] }> = convert_tile(tx * inv * tw);
            unsafe { out_part.store(y, [row, j]) };
        }
    }
    // wax-kernels/src/rope.rs, entry `rope_padded` (any HALF; out declared as the full tensor).
    #[cutile::entry]
    pub fn rope_padded<E: ElementType, const HALF: i32, const T: i32, const HT: i32>(
        x: &Tensor<E, { [-1, 2, HALF] }>,
        cos: &Tensor<E, { [-1, T, HALF] }>,
        sin: &Tensor<E, { [-1, T, HALF] }>,
        out: &mut Tensor<E, { [-1, 2, HALF] }>,
    ) {
        let ts = const_shape![1, 1, 32];
        let cs = const_shape![1, 1, 32];
        let row = get_tile_block_id().0;
        let i_t = row % T;
        let i_b = row / HT;
        let chunks = (HALF + 31i32) / 32i32;

        let xtok: Token = get_tensor_token(x);
        let xp: Partition<E, { [1, 1, 32] }> =
            unsafe { make_partition_view(x, ts, padding::Zero, dim_map::Identity, xtok) };
        let ctok: Token = get_tensor_token(cos);
        let cp: Partition<E, { [1, 1, 32] }> =
            unsafe { make_partition_view(cos, cs, padding::Zero, dim_map::Identity, ctok) };
        let stok: Token = get_tensor_token(sin);
        let sp: Partition<E, { [1, 1, 32] }> =
            unsafe { make_partition_view(sin, cs, padding::Zero, dim_map::Identity, stok) };
        let otok: Token = get_tensor_token(out);
        let mut op: PartitionMut<E, { [1, 1, 32] }> =
            unsafe { make_partition_view_mut(out, ts, padding::Zero, otok) };

        for c in 0i32..chunks {
            let a: Tile<f32, { [1, 1, 32] }> = convert_tile(xp.load([row, 0i32, c]));
            let b: Tile<f32, { [1, 1, 32] }> = convert_tile(xp.load([row, 1i32, c]));
            let cw: Tile<f32, { [1, 1, 32] }> = convert_tile(cp.load([i_b, i_t, c]));
            let sw: Tile<f32, { [1, 1, 32] }> = convert_tile(sp.load([i_b, i_t, c]));
            let oa: Tile<E, { [1, 1, 32] }> = convert_tile(a * cw - b * sw);
            let ob: Tile<E, { [1, 1, 32] }> = convert_tile(a * sw + b * cw);
            unsafe { op.store(oa, [row, 0i32, c]) };
            unsafe { op.store(ob, [row, 1i32, c]) };
        }
    }

    // wax-kernels/src/rms_norm.rs, entry `rms_norm_padded` (any N; out declared as the full tensor).
    #[cutile::entry]
    pub fn rms_norm_padded<E: ElementType, const N: i32, const BLOCK: i32>(
        x: &Tensor<E, { [-1, N] }>,
        w: &Tensor<E, { [-1] }>,
        eps_meta: &Tensor<f32, { [-1] }>,
        out: &mut Tensor<E, { [-1, N] }>,
    ) {
        let tile_shape = const_shape![1, BLOCK];
        let row = get_tile_block_id().0;
        let num_chunks = (N + BLOCK - 1i32) / BLOCK;

        let xtok: Token = get_tensor_token(x);
        let x_part: Partition<E, { [1, BLOCK] }> =
            unsafe { make_partition_view(x, tile_shape, padding::Zero, dim_map::Identity, xtok) };
        let mut rms: Tile<f32, { [1, BLOCK] }> = constant(0.0f32, tile_shape);
        for j in 0i32..num_chunks {
            let tx: Tile<f32, { [1, BLOCK] }> = convert_tile(x_part.load([row, j]));
            rms = rms + tx * tx;
        }

        let msum: Tile<f32, { [1] }> = reduce_sum(rms, 1i32);
        let n: f32 = convert_scalar(N);
        let one: f32 = convert_scalar(1.0f32);
        let msum_s: f32 = tile_to_scalar(msum.reshape(const_shape![]));
        let mean_sq: f32 = msum_s / n;
        let eps: f32 =
            tile_to_scalar(load_tile(eps_meta, const_shape![1], [0i32]).reshape(const_shape![]));
        let denom: Tile<f32, { [1, BLOCK] }> =
            broadcast_scalar(mean_sq, tile_shape) + broadcast_scalar(eps, tile_shape);
        let recip: Tile<f32, { [1, BLOCK] }> = broadcast_scalar(one, tile_shape) / denom;
        let inv: Tile<f32, { [1, BLOCK] }> = sqrt(recip, rounding::NegativeInf, ftz::Disabled);

        let wtok: Token = get_tensor_token(w);
        let w_part: Partition<E, { [BLOCK] }> = unsafe {
            make_partition_view(
                w,
                const_shape![BLOCK],
                padding::Zero,
                dim_map::Identity,
                wtok,
            )
        };
        let otok: Token = get_tensor_token(out);
        let mut out_part: PartitionMut<E, { [1, BLOCK] }> =
            unsafe { make_partition_view_mut(out, tile_shape, padding::Zero, otok) };
        for j in 0i32..num_chunks {
            let tx: Tile<f32, { [1, BLOCK] }> = convert_tile(x_part.load([row, j]));
            let tw: Tile<f32, { [1, BLOCK] }> = convert_tile(w_part.load([j]).reshape(tile_shape));
            let y: Tile<E, { [1, BLOCK] }> = convert_tile(tx * inv * tw);
            unsafe { out_part.store(y, [row, j]) };
        }
    }

    // `rope` with the one change NVIDIA's launcher needs: `out` is this block's
    // [1, 2, HALF] tile, so stores go through `partition_mut` (block-offset) at row 0
    // instead of `partition_full_mut` at the absolute row. Everything else is verbatim.
    #[cutile::entry]
    pub fn rope_nv<E: ElementType, const HALF: i32, const T: i32, const HT: i32>(
        x: &Tensor<E, { [-1, 2, HALF] }>,
        cos: &Tensor<E, { [-1, T, HALF] }>,
        sin: &Tensor<E, { [-1, T, HALF] }>,
        out: &mut Tensor<E, { [1, 2, HALF] }>,
    ) {
        let ts = const_shape![1, 1, 32];
        let cs = const_shape![1, 1, 32];
        let row = get_tile_block_id().0;
        let i_t = row % T;
        let i_b = row / HT;
        let chunks = HALF / 32i32;
        let xp = x.partition(ts);
        let cp = cos.partition(cs);
        let sp = sin.partition(cs);
        let mut op: PartitionMut<E, { [1, 1, 32] }> = out.partition_mut(ts);
        for c in 0i32..chunks {
            let a: Tile<f32, { [1, 1, 32] }> = convert_tile(xp.load([row, 0i32, c]));
            let b: Tile<f32, { [1, 1, 32] }> = convert_tile(xp.load([row, 1i32, c]));
            let cw: Tile<f32, { [1, 1, 32] }> = convert_tile(cp.load([i_b, i_t, c]));
            let sw: Tile<f32, { [1, 1, 32] }> = convert_tile(sp.load([i_b, i_t, c]));
            let oa: Tile<E, { [1, 1, 32] }> = convert_tile(a * cw - b * sw);
            let ob: Tile<E, { [1, 1, 32] }> = convert_tile(a * sw + b * cw);
            unsafe { op.store(oa, [0i32, 0i32, c]) };
            unsafe { op.store(ob, [0i32, 1i32, c]) };
        }
    }

    // `rms_norm` with the same single change (stores at block-relative row 0).
    #[cutile::entry]
    pub fn rms_norm_nv<E: ElementType, const N: i32, const BLOCK: i32>(
        x: &Tensor<E, { [-1, N] }>,
        w: &Tensor<E, { [-1] }>,
        eps_meta: &Tensor<f32, { [-1] }>,
        out: &mut Tensor<E, { [1, N] }>,
    ) {
        let tile_shape = const_shape![1, BLOCK];
        let row = get_tile_block_id().0;
        let num_chunks = N / BLOCK;

        let x_part = x.partition(tile_shape);
        let mut rms: Tile<f32, { [1, BLOCK] }> = constant(0.0f32, tile_shape);
        for j in 0i32..num_chunks {
            let tx: Tile<f32, { [1, BLOCK] }> = convert_tile(x_part.load([row, j]));
            rms = rms + tx * tx;
        }

        let msum: Tile<f32, { [1] }> = reduce_sum(rms, 1i32);
        let n: f32 = convert_scalar(N);
        let one: f32 = convert_scalar(1.0f32);
        let msum_s: f32 = tile_to_scalar(msum.reshape(const_shape![]));
        let mean_sq: f32 = msum_s / n;
        let eps: f32 =
            tile_to_scalar(load_tile(eps_meta, const_shape![1], [0i32]).reshape(const_shape![]));
        let denom: Tile<f32, { [1, BLOCK] }> =
            broadcast_scalar(mean_sq, tile_shape) + broadcast_scalar(eps, tile_shape);
        let recip: Tile<f32, { [1, BLOCK] }> = broadcast_scalar(one, tile_shape) / denom;
        let inv: Tile<f32, { [1, BLOCK] }> = sqrt(recip, rounding::NegativeInf, ftz::Disabled);

        let w_part = w.partition(const_shape![BLOCK]);
        let mut out_part: PartitionMut<E, { [1, BLOCK] }> = out.partition_mut(tile_shape);
        for j in 0i32..num_chunks {
            let tx: Tile<f32, { [1, BLOCK] }> = convert_tile(x_part.load([row, j]));
            let tw: Tile<f32, { [1, BLOCK] }> = convert_tile(w_part.load([j]).reshape(tile_shape));
            let y: Tile<E, { [1, BLOCK] }> = convert_tile(tx * inv * tw);
            unsafe { out_part.store(y, [0i32, j]) };
        }
    }
    // ---- sdpa_vector (candle-wax/wax-kernels/src/sdpa.rs), helpers verbatim ----

    /// Row score from the per lane products.
    fn row_score<const R: i32>(
        qk: Tile<f32, { [R, 32] }>,
        sc_b: Tile<f32, { [R, 32] }>,
    ) -> Tile<f32, { [R, 32] }> {
        let dot: Tile<f32, { [R] }> = reduce_sum(qk, 1i32);
        spread_scale::<R>(dot, sc_b)
    }

    /// Spread an already reduced per row total back across its lanes and scale it.
    fn spread_scale<const R: i32>(
        dot: Tile<f32, { [R] }>,
        sc_b: Tile<f32, { [R, 32] }>,
    ) -> Tile<f32, { [R, 32] }> {
        let ts = const_shape![R, 32];
        let dot_b: Tile<f32, { [R, 32] }> = dot.reshape(const_shape![R, 1]).broadcast(ts);
        dot_b * sc_b
    }

    /// Single online softmax step
    fn softmax_step<const R: i32>(
        m_i: Tile<f32, { [R, 32] }>,
        s: Tile<f32, { [R, 32] }>,
    ) -> (
        Tile<f32, { [R, 32] }>,
        Tile<f32, { [R, 32] }>,
        Tile<f32, { [R, 32] }>,
    ) {
        let m_new: Tile<f32, { [R, 32] }> = maxf(m_i, s, nan::Disabled, ftz::Disabled);
        let alpha: Tile<f32, { [R, 32] }> = exp(m_i - m_new);
        let p: Tile<f32, { [R, 32] }> = exp(s - m_new);
        (m_new, alpha, p)
    }

    fn merge_softmax<const R: i32>(
        m_i: Tile<f32, { [R, 32] }>,
        l_i: Tile<f32, { [R, 32] }>,
    ) -> (
        Tile<f32, { [R, 32] }>,
        Tile<f32, { [32] }>,
        Tile<f32, { [32] }>,
    ) {
        let ts = const_shape![R, 32];
        let one_row = const_shape![1, 32];
        let m_row: Tile<f32, { [R] }> = reduce_max(m_i, 1i32);
        let mt: Tile<f32, { [R, 32] }> = m_row.reshape(const_shape![R, 1]).broadcast(ts);
        let l_row: Tile<f32, { [R] }> = reduce_max(l_i, 1i32);
        let lt: Tile<f32, { [R, 32] }> = l_row.reshape(const_shape![R, 1]).broadcast(ts);
        let gm_w: Tile<f32, { [32] }> = reduce_max(mt, 0i32);
        let gm: Tile<f32, { [R, 32] }> = gm_w.reshape(one_row).broadcast(ts);
        let f: Tile<f32, { [R, 32] }> = exp(mt - gm);
        let gl_w: Tile<f32, { [32] }> = reduce_sum(lt * f, 0i32);
        (f, gm_w, gl_w)
    }

    /// Fold one key block into the running max, sum, and accumulator.
    fn attend<const C: i32>(
        s: Tile<f32, { [32, 32] }>,
        vb: Tile<f32, { [32, C, 32] }>,
        m_i: Tile<f32, { [32, 32] }>,
        l_i: Tile<f32, { [32, 32] }>,
        acc: Tile<f32, { [32, C, 32] }>,
    ) -> (
        Tile<f32, { [32, 32] }>,
        Tile<f32, { [32, 32] }>,
        Tile<f32, { [32, C, 32] }>,
    ) {
        let vs = const_shape![32, C, 32];
        let rs = const_shape![32, 1, 32];
        let (m_new, alpha, p) = softmax_step::<32>(m_i, s);
        let ab: Tile<f32, { [32, C, 32] }> = alpha.reshape(rs).broadcast(vs);
        let pb: Tile<f32, { [32, C, 32] }> = p.reshape(rs).broadcast(vs);
        (m_new, l_i * alpha + p, acc * ab + vb * pb)
    }

    fn softcap<const R: i32>(x: Tile<f32, { [R, 32] }>, cap: f32) -> Tile<f32, { [R, 32] }> {
        let ts = const_shape![R, 32];
        let zero: Tile<f32, { [R, 32] }> = broadcast_scalar(0.0f32, ts);
        let one: Tile<f32, { [R, 32] }> = broadcast_scalar(1.0f32, ts);
        let mtwo: Tile<f32, { [R, 32] }> = broadcast_scalar(-2.0f32, ts);
        let cut: Tile<f32, { [R, 32] }> = broadcast_scalar(0.25f32, ts);
        let c3: Tile<f32, { [R, 32] }> = broadcast_scalar(-0.333_333_34f32, ts);
        let c5: Tile<f32, { [R, 32] }> = broadcast_scalar(0.133_333_34f32, ts);
        let c7: Tile<f32, { [R, 32] }> = broadcast_scalar(-0.053_968_254f32, ts);
        let a: Tile<f32, { [R, 32] }> = absf(x);
        let neg = cmpf(x, zero, predicate::LessThan, cmp_ordering::Ordered);
        let small = cmpf(a, cut, predicate::LessThan, cmp_ordering::Ordered);
        let x2: Tile<f32, { [R, 32] }> = x * x;
        let ser: Tile<f32, { [R, 32] }> = x * (one + x2 * (c3 + x2 * (c5 + x2 * c7)));
        let e: Tile<f32, { [R, 32] }> = exp(mtwo * a);
        let bg: Tile<f32, { [R, 32] }> = (one - e) / (one + e);
        let sg: Tile<f32, { [R, 32] }> = select(neg, zero - bg, bg);
        let t: Tile<f32, { [R, 32] }> = select(small, ser, sg);
        t * broadcast_scalar(cap, ts)
    }

    /// wax `sdpa_vector` with the output declared as this block's `[1, C, 32]` tile and
    /// stored at block-relative index 0; everything else is the wax body. `q` is the query
    /// repeated over 32 rows, `k`/`v` are `[kv_heads, n, C, 32]`, `meta` is `[n, gqa]` and
    /// `scale` is `[scale, softcap]`, both spread over 32 lanes.
    #[cutile::entry]
    pub fn sdpa_vector_nv<E: ElementType, const C: i32, const CAP: i32>(
        q: &Tensor<E, { [-1, -1, C, 32] }>,
        k: &Tensor<E, { [-1, -1, C, 32] }>,
        v: &Tensor<E, { [-1, -1, C, 32] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        scale: &Tensor<f32, { [-1, 32] }>,
        out: &mut Tensor<E, { [1, C, 32] }>,
    ) {
        let ts = const_shape![32, 32];
        let vs = const_shape![32, C, 32];
        let rs = const_shape![32, 1, 32];
        let kvt = const_shape![1, 32, C, 32];
        let ot = const_shape![1, C, 32];
        let one_row = const_shape![1, 32];
        let one = const_shape![1, 1];
        let head = get_tile_block_id().0;
        let n: i32 = tile_to_scalar(load_tile(meta, one, [0i32, 0i32]).reshape(const_shape![]));
        let gqa: i32 = tile_to_scalar(load_tile(meta, one, [1i32, 0i32]).reshape(const_shape![]));
        let kv_head = head / gqa;
        let sc: f32 = tile_to_scalar(load_tile(scale, one, [0i32, 0i32]).reshape(const_shape![]));

        let mut cap: f32 = convert_scalar(0.0f32);
        if CAP == 1i32 {
            cap = tile_to_scalar(load_tile(scale, one, [1i32, 0i32]).reshape(const_shape![]));
        }

        let qp = q.partition(kvt);
        let ktok: Token = get_tensor_token(k);
        let kp: Partition<E, { [1, 32, C, 32] }> =
            unsafe { make_partition_view(k, kvt, padding::Zero, dim_map::Identity, ktok) };
        let vtok: Token = get_tensor_token(v);
        let vp: Partition<E, { [1, 32, C, 32] }> =
            unsafe { make_partition_view(v, kvt, padding::Zero, dim_map::Identity, vtok) };

        let qw: Tile<f32, { [1, 32, C, 32] }> = convert_tile(qp.load([head, 0i32, 0i32, 0i32]));
        let qb: Tile<f32, { [32, C, 32] }> = qw.reshape(vs);
        let mut acc: Tile<f32, { [32, C, 32] }> = constant(0.0f32, vs);
        let neg_inf: Tile<f32, { [32, 32] }> = broadcast_scalar(-1.0e30f32, ts);
        let mut m_i: Tile<f32, { [32, 32] }> = neg_inf;
        let mut l_i: Tile<f32, { [32, 32] }> = constant(0.0f32, ts);
        let rows: Tile<i32, { [32] }> = iota(const_shape![32]);
        let rows_b: Tile<i32, { [32, 32] }> = rows.reshape(const_shape![32, 1]).broadcast(ts);
        let n_b: Tile<i32, { [32, 32] }> = broadcast_scalar(n, ts);
        let sc_b: Tile<f32, { [32, 32] }> = broadcast_scalar(sc, ts);
        let full = n / 32i32;

        for jb in 0i32..full {
            let kw: Tile<f32, { [1, 32, C, 32] }> =
                convert_tile(kp.load([kv_head, jb, 0i32, 0i32]));
            let kb: Tile<f32, { [32, C, 32] }> = kw.reshape(vs);
            let vw: Tile<f32, { [1, 32, C, 32] }> =
                convert_tile(vp.load([kv_head, jb, 0i32, 0i32]));
            let vb: Tile<f32, { [32, C, 32] }> = vw.reshape(vs);
            let prod: Tile<f32, { [32, C, 32] }> = qb * kb;
            let part: Tile<f32, { [32, 32] }> = reduce_sum(prod, 1i32);
            let raw: Tile<f32, { [32, 32] }> = row_score::<32>(part, sc_b);
            let mut s: Tile<f32, { [32, 32] }> = raw;
            if CAP == 1i32 {
                s = softcap::<32>(raw, cap);
            }

            let (m_new, l_new, acc_new) = attend::<C>(s, vb, m_i, l_i, acc);
            m_i = m_new;
            l_i = l_new;
            acc = acc_new;
        }

        if n - full * 32i32 > 0i32 {
            let jb = full;
            let kw: Tile<f32, { [1, 32, C, 32] }> =
                convert_tile(kp.load([kv_head, jb, 0i32, 0i32]));
            let kb: Tile<f32, { [32, C, 32] }> = kw.reshape(vs);
            let vw: Tile<f32, { [1, 32, C, 32] }> =
                convert_tile(vp.load([kv_head, jb, 0i32, 0i32]));
            let vb: Tile<f32, { [32, C, 32] }> = vw.reshape(vs);
            let prod: Tile<f32, { [32, C, 32] }> = qb * kb;
            let part: Tile<f32, { [32, 32] }> = reduce_sum(prod, 1i32);
            let raw: Tile<f32, { [32, 32] }> = row_score::<32>(part, sc_b);
            let mut scaled: Tile<f32, { [32, 32] }> = raw;
            if CAP == 1i32 {
                scaled = softcap::<32>(raw, cap);
            }
            let idx: Tile<i32, { [32, 32] }> = rows_b + broadcast_scalar(jb * 32i32, ts);
            let live = cmpi(idx, n_b, predicate::LessThan);
            let s: Tile<f32, { [32, 32] }> = select(live, scaled, neg_inf);
            let zb: Tile<f32, { [32, C, 32] }> = constant(0.0f32, vs);

            let lb = live.reshape(rs).broadcast(vs);
            let vlive: Tile<f32, { [32, C, 32] }> = select(lb, vb, zb);
            let (m_new, l_new, acc_new) = attend::<C>(s, vlive, m_i, l_i, acc);
            m_i = m_new;
            l_i = l_new;
            acc = acc_new;
        }

        let (f, _gm_w, gl_w) = merge_softmax::<32>(m_i, l_i);
        let gl: Tile<f32, { [C, 32] }> = gl_w.reshape(one_row).broadcast(const_shape![C, 32]);
        let fb: Tile<f32, { [32, C, 32] }> = f.reshape(rs).broadcast(vs);
        let a: Tile<f32, { [32, C, 32] }> = acc * fb;
        let nsum: Tile<f32, { [C, 32] }> = reduce_sum(a, 0i32);
        let o: Tile<E, { [1, C, 32] }> = convert_tile((nsum / gl).reshape(ot));
        let mut op = out.partition_mut(ot);
        unsafe { op.store(o, [0i32, 0i32, 0i32]) };
    }

    /// wax `sdpa_2pass_1` (split-KV, first pass) with its three outputs declared as this
    /// block's tiles: `partials` `[1, C, 32]`, `sums` and `maxs` `[1, 1, 32]`, stored at
    /// block-relative index 0. wax stores the per split scalar at `[head, split]` of a
    /// `[b, R]` buffer; `gl_w`/`gm_w` are already that scalar spread over 32 lanes, so the
    /// `[1, 1, 32]` tile stores the same number 32 times into a `[b * R, 32]` buffer, which is
    /// the layout `sdpa_2pass_2` reads (wax-metal binds it with a zero lane stride). The host
    /// views the buffers as `[b, splits * C, 32]` and `[b, splits, 32]` so the tile grid is
    /// (head, split). Everything before the stores is the wax body.
    #[cutile::entry]
    pub fn sdpa_2pass_1_nv<E: ElementType, const C: i32, const R: i32, const CAP: i32>(
        q: &Tensor<E, { [-1, -1, C, 32] }>,
        k: &Tensor<E, { [-1, -1, C, 32] }>,
        v: &Tensor<E, { [-1, -1, C, 32] }>,
        meta: &Tensor<i32, { [-1, 32] }>,
        scale: &Tensor<f32, { [-1, 32] }>,
        partials: &mut Tensor<f32, { [1, C, 32] }>,
        sums: &mut Tensor<f32, { [1, 1, 32] }>,
        maxs: &mut Tensor<f32, { [1, 1, 32] }>,
    ) {
        let ts = const_shape![32, 32];
        let vs = const_shape![32, C, 32];
        let rs = const_shape![32, 1, 32];
        let kvt = const_shape![1, 32, C, 32];
        let pt = const_shape![1, C, 32];
        let lane = const_shape![1, 1, 32];
        let one = const_shape![1, 1];
        let (head, split, _) = get_tile_block_id();
        let n: i32 = tile_to_scalar(load_tile(meta, one, [0i32, 0i32]).reshape(const_shape![]));
        let gqa: i32 = tile_to_scalar(load_tile(meta, one, [1i32, 0i32]).reshape(const_shape![]));
        let kv_head = head / gqa;
        let sc: f32 = tile_to_scalar(load_tile(scale, one, [0i32, 0i32]).reshape(const_shape![]));

        let mut capv: f32 = convert_scalar(0.0f32);
        if CAP == 1i32 {
            capv = tile_to_scalar(load_tile(scale, one, [1i32, 0i32]).reshape(const_shape![]));
        }
        let sc_b: Tile<f32, { [32, 32] }> = broadcast_scalar(sc, ts);
        let qp = q.partition(kvt);
        let ktok: Token = get_tensor_token(k);
        let kp: Partition<E, { [1, 32, C, 32] }> =
            unsafe { make_partition_view(k, kvt, padding::Zero, dim_map::Identity, ktok) };
        let vtok: Token = get_tensor_token(v);
        let vp: Partition<E, { [1, 32, C, 32] }> =
            unsafe { make_partition_view(v, kvt, padding::Zero, dim_map::Identity, vtok) };
        let qw: Tile<f32, { [1, 32, C, 32] }> = convert_tile(qp.load([head, 0i32, 0i32, 0i32]));
        let qb: Tile<f32, { [32, C, 32] }> = qw.reshape(vs);
        let mut acc: Tile<f32, { [32, C, 32] }> = constant(0.0f32, vs);
        let neg_inf: Tile<f32, { [32, 32] }> = broadcast_scalar(-3.4028235e38f32, ts);
        let mut m_i: Tile<f32, { [32, 32] }> = neg_inf;
        let mut l_i: Tile<f32, { [32, 32] }> = constant(0.0f32, ts);
        let rows: Tile<i32, { [32] }> = iota(const_shape![32]);
        let rows_b: Tile<i32, { [32, 32] }> = rows.reshape(const_shape![32, 1]).broadcast(ts);
        let n_b: Tile<i32, { [32, 32] }> = broadcast_scalar(n, ts);

        let nsp: i32 = tile_to_scalar(load_tile(meta, one, [2i32, 0i32]).reshape(const_shape![]));
        let full = n / 32i32;
        let iters = (full - split + nsp - 1i32) / nsp;
        for t in 0i32..iters {
            let jb = split + t * nsp;
            let kw: Tile<f32, { [1, 32, C, 32] }> =
                convert_tile(kp.load([kv_head, jb, 0i32, 0i32]));
            let kb: Tile<f32, { [32, C, 32] }> = kw.reshape(vs);
            let vw: Tile<f32, { [1, 32, C, 32] }> =
                convert_tile(vp.load([kv_head, jb, 0i32, 0i32]));
            let vb: Tile<f32, { [32, C, 32] }> = vw.reshape(vs);
            let prod: Tile<f32, { [32, C, 32] }> = qb * kb;
            let part: Tile<f32, { [32, 32] }> = reduce_sum(prod, 1i32);
            let raw: Tile<f32, { [32, 32] }> = row_score::<32>(part, sc_b);
            let mut s: Tile<f32, { [32, 32] }> = raw;
            if CAP == 1i32 {
                s = softcap::<32>(raw, capv);
            }
            let (m_new, l_new, acc_new) = attend::<C>(s, vb, m_i, l_i, acc);
            m_i = m_new;
            l_i = l_new;
            acc = acc_new;
        }
        // The ragged tail block belongs to exactly one split.
        if n - full * 32i32 > 0i32 {
            if full % nsp == split {
                let jb = full;
                let kw: Tile<f32, { [1, 32, C, 32] }> =
                    convert_tile(kp.load([kv_head, jb, 0i32, 0i32]));
                let kb: Tile<f32, { [32, C, 32] }> = kw.reshape(vs);
                let vw: Tile<f32, { [1, 32, C, 32] }> =
                    convert_tile(vp.load([kv_head, jb, 0i32, 0i32]));
                let vb: Tile<f32, { [32, C, 32] }> = vw.reshape(vs);
                let prod: Tile<f32, { [32, C, 32] }> = qb * kb;
                let part: Tile<f32, { [32, 32] }> = reduce_sum(prod, 1i32);
                let raw: Tile<f32, { [32, 32] }> = row_score::<32>(part, sc_b);
                let mut scaled: Tile<f32, { [32, 32] }> = raw;
                if CAP == 1i32 {
                    scaled = softcap::<32>(raw, capv);
                }
                let idx: Tile<i32, { [32, 32] }> = rows_b + broadcast_scalar(jb * 32i32, ts);
                let live = cmpi(idx, n_b, predicate::LessThan);
                let s: Tile<f32, { [32, 32] }> = select(live, scaled, neg_inf);
                let zb: Tile<f32, { [32, C, 32] }> = constant(0.0f32, vs);
                let lb = live.reshape(rs).broadcast(vs);
                let vlive: Tile<f32, { [32, C, 32] }> = select(lb, vb, zb);
                let (m_new, l_new, acc_new) = attend::<C>(s, vlive, m_i, l_i, acc);
                m_i = m_new;
                l_i = l_new;
                acc = acc_new;
            }
        }

        let (f, gm_w, gl_w) = merge_softmax::<32>(m_i, l_i);
        let fb: Tile<f32, { [32, C, 32] }> = f.reshape(rs).broadcast(vs);
        let a: Tile<f32, { [32, C, 32] }> = acc * fb;
        let nsum: Tile<f32, { [C, 32] }> = reduce_sum(a, 0i32);
        let pc: Tile<f32, { [1, C, 32] }> = nsum.reshape(pt);
        let mut pp = partials.partition_mut(pt);
        unsafe { pp.store(pc, [0i32, 0i32, 0i32]) };
        let gl1: Tile<f32, { [1, 1, 32] }> = gl_w.reshape(lane);
        let gm1: Tile<f32, { [1, 1, 32] }> = gm_w.reshape(lane);
        let mut sp = sums.partition_mut(lane);
        let mut xp = maxs.partition_mut(lane);
        unsafe { sp.store(gl1, [0i32, 0i32, 0i32]) };
        unsafe { xp.store(gm1, [0i32, 0i32, 0i32]) };
    }

    /// wax `sdpa_2pass_2` (merge pass) with `out` declared as this block's `[1, C, 32]` tile
    /// and stored at block-relative index 0. Everything else is the wax body.
    #[cutile::entry]
    pub fn sdpa_2pass_2_nv<E: ElementType, const C: i32, const R: i32>(
        meta: &Tensor<i32, { [-1, 32] }>,
        partials: &Tensor<f32, { [-1, C, 32] }>,
        sums: &Tensor<f32, { [-1, -1] }>,
        maxs: &Tensor<f32, { [-1, -1] }>,
        out: &mut Tensor<E, { [1, C, 32] }>,
    ) {
        let ts = const_shape![R, 32];
        let vs = const_shape![R, C, 32];
        let rs = const_shape![R, 1, 32];
        let pt = const_shape![R, C, 32];
        let ot = const_shape![1, C, 32];
        let one_row = const_shape![1, 32];
        let head = get_tile_block_id().0;
        let one = const_shape![1, 1];
        let nsp: i32 = tile_to_scalar(load_tile(meta, one, [2i32, 0i32]).reshape(const_shape![]));
        let pp = partials.partition(pt);
        let sp = sums.partition(ts);
        let xp = maxs.partition(ts);

        let mt0: Tile<f32, { [R, 32] }> = xp.load([head, 0i32]);
        let lt0: Tile<f32, { [R, 32] }> = sp.load([head, 0i32]);
        let rows: Tile<i32, { [R] }> = iota(const_shape![R]);
        let rows_b: Tile<i32, { [R, 32] }> = rows.reshape(const_shape![R, 1]).broadcast(ts);
        let live = cmpi(rows_b, broadcast_scalar(nsp, ts), predicate::LessThan);
        let ninf: Tile<f32, { [R, 32] }> = broadcast_scalar(-3.4028235e38f32, ts);
        let zed: Tile<f32, { [R, 32] }> = constant(0.0f32, ts);
        let mt: Tile<f32, { [R, 32] }> = select(live, mt0, ninf);
        let lt: Tile<f32, { [R, 32] }> = select(live, lt0, zed);
        let gm_w: Tile<f32, { [32] }> = reduce_max(mt, 0i32);
        let gm: Tile<f32, { [R, 32] }> = gm_w.reshape(one_row).broadcast(ts);
        let w: Tile<f32, { [R, 32] }> = exp(mt - gm);
        let gl_w: Tile<f32, { [32] }> = reduce_sum(lt * w, 0i32);
        let gl: Tile<f32, { [C, 32] }> = gl_w.reshape(one_row).broadcast(const_shape![C, 32]);
        let praw: Tile<f32, { [R, C, 32] }> = pp.load([head, 0i32, 0i32]);
        let zb: Tile<f32, { [R, C, 32] }> = constant(0.0f32, vs);
        let lb = live.reshape(rs).broadcast(vs);
        let pa: Tile<f32, { [R, C, 32] }> = select(lb, praw, zb);
        let wb: Tile<f32, { [R, C, 32] }> = w.reshape(rs).broadcast(vs);
        let a: Tile<f32, { [R, C, 32] }> = pa * wb;
        let o: Tile<f32, { [C, 32] }> = reduce_sum(a, 0i32);
        let y: Tile<E, { [1, C, 32] }> = convert_tile((o / gl).reshape(ot));
        let mut op = out.partition_mut(ot);
        unsafe { op.store(y, [0i32, 0i32, 0i32]) };
    }

    /// `rope_nv` with ROWS rows and a W wide half chunk per tile instead of `[1, 1, 32]`.
    /// The arithmetic per element is unchanged (load, convert to f32, rotate, round once on
    /// store), only the tile covers more of the row block. Needs T % ROWS == 0 so the ROWS
    /// rows of a block share `i_b` and take consecutive positions, and HALF % W == 0.
    #[cutile::entry]
    pub fn rope_wide<
        E: ElementType,
        const HALF: i32,
        const T: i32,
        const HT: i32,
        const ROWS: i32,
        const W: i32,
    >(
        x: &Tensor<E, { [-1, 2, HALF] }>,
        cos: &Tensor<E, { [-1, T, HALF] }>,
        sin: &Tensor<E, { [-1, T, HALF] }>,
        out: &mut Tensor<E, { [ROWS, 2, HALF] }>,
    ) {
        let ts = const_shape![ROWS, 1, W];
        let cs = const_shape![1, ROWS, W];
        let blk = get_tile_block_id().0;
        let row = blk * ROWS;
        let i_t = (row % T) / ROWS;
        let i_b = row / HT;
        let chunks = HALF / W;
        let xp = x.partition(ts);
        let cp = cos.partition(cs);
        let sp = sin.partition(cs);
        let mut op: PartitionMut<E, { [ROWS, 1, W] }> = out.partition_mut(ts);
        for c in 0i32..chunks {
            let a: Tile<f32, { [ROWS, 1, W] }> = convert_tile(xp.load([blk, 0i32, c]));
            let b: Tile<f32, { [ROWS, 1, W] }> = convert_tile(xp.load([blk, 1i32, c]));
            let cw0: Tile<f32, { [1, ROWS, W] }> = convert_tile(cp.load([i_b, i_t, c]));
            let sw0: Tile<f32, { [1, ROWS, W] }> = convert_tile(sp.load([i_b, i_t, c]));
            let cw: Tile<f32, { [ROWS, 1, W] }> = cw0.reshape(ts);
            let sw: Tile<f32, { [ROWS, 1, W] }> = sw0.reshape(ts);
            let oa: Tile<E, { [ROWS, 1, W] }> = convert_tile(a * cw - b * sw);
            let ob: Tile<E, { [ROWS, 1, W] }> = convert_tile(a * sw + b * cw);
            unsafe { op.store(oa, [0i32, 0i32, c]) };
            unsafe { op.store(ob, [0i32, 1i32, c]) };
        }
    }
}

/// Element types that both candle's CUDA storage and cuTile understand.
trait Elem:
    candle::cuda::CudaDType
    + candle::cuda::cudarc::driver::DeviceRepr
    + cutile::cuda_core::DType
    + Copy
    + Send
    + Sync
    + 'static
{
    const NAME: &'static str;
}
impl Elem for f32 {
    const NAME: &'static str = "f32";
}
impl Elem for f16 {
    const NAME: &'static str = "f16";
}
impl Elem for bf16 {
    const NAME: &'static str = "bf16";
}

/// Which entry to run.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Variant {
    /// wax's exact entries, verbatim (out declared [1, ..], written at the absolute row).
    Exact,
    /// wax's padded entries, verbatim (out declared [-1, ..]).
    Padded,
    /// wax's exact bodies with stores at the block-relative row (NVIDIA's output model).
    Nv,
    /// `rope_wide`: the nv rope body on a `[rows, 1, width]` tile (rope only).
    NvWide { rows: usize, width: usize },
}

/// One of the entries, launched the same way.
enum Launch<A, B, C, D> {
    Exact(A),
    Padded(B),
    Nv(C),
    Wide(D),
}

/// The three wax variants without a wide entry (rms_norm).
type Launch3<A, B, C> = Launch<A, B, C, C>;

impl<A: DeviceOp, B: DeviceOp, C: DeviceOp, D: DeviceOp> Launch<A, B, C, D> {
    fn sync_on(self, stream: &Arc<cutile::cuda_core::Stream>) -> std::result::Result<(), String> {
        match self {
            Launch::Exact(l) => l.sync_on(stream).map(|_| ()).map_err(|e| e.to_string()),
            Launch::Padded(l) => l.sync_on(stream).map(|_| ()).map_err(|e| e.to_string()),
            Launch::Nv(l) => l.sync_on(stream).map(|_| ()).map_err(|e| e.to_string()),
            Launch::Wide(l) => l.sync_on(stream).map(|_| ()).map_err(|e| e.to_string()),
        }
    }
    unsafe fn async_on(
        self,
        stream: &Arc<cutile::cuda_core::Stream>,
    ) -> std::result::Result<(), String> {
        match self {
            Launch::Exact(l) => l.async_on(stream).map(|_| ()).map_err(|e| e.to_string()),
            Launch::Padded(l) => l.async_on(stream).map(|_| ()).map_err(|e| e.to_string()),
            Launch::Nv(l) => l.async_on(stream).map(|_| ()).map_err(|e| e.to_string()),
            Launch::Wide(l) => l.async_on(stream).map(|_| ()).map_err(|e| e.to_string()),
        }
    }
}

/// Largest power-of-two tile width up to 1024 that divides `n` (cuTile tiles must be powers of two).
fn cutile_block(n: usize) -> usize {
    let mut b = 1024;
    while b > 1 && n % b != 0 {
        b /= 2;
    }
    b
}

fn i32s(v: &[usize]) -> Vec<i32> {
    v.iter().map(|&x| x as i32).collect()
}

/// Threadgroup width wax picks for a row of `n` (candle-metal-kernels/src/wax/rms_norm.rs).
fn wax_block(n: usize) -> usize {
    if n <= 1024 {
        return n.div_ceil(32) * 32;
    }
    (1..=32)
        .rev()
        .map(|d| d * 32)
        .find(|bs| n % bs == 0)
        .unwrap_or(1024)
}

/// Rotary embedding through the wax `rope` entry. `x` is `[b, h, t, d]`, `cos`/`sin` are `[t, d/2]`.
struct WaxRope {
    launches: usize,
    variant: Variant,
}

impl WaxRope {
    fn run<T: Elem>(
        &self,
        x: &CudaStorage,
        xl: &Layout,
        cos: &CudaStorage,
        cl: &Layout,
        sin: &CudaStorage,
        sl: &Layout,
    ) -> CResult<(CudaStorage, Shape)> {
        let (b, h, t, d) = xl.shape().dims4()?;
        let half = d / 2;
        let rows = b * h * t;
        if self.variant != Variant::Padded && half % 32 != 0 {
            candle::bail!("wax rope exact entry needs d/2 % 32 == 0, got d = {d}")
        }
        let (tile_rows, width) = match self.variant {
            Variant::NvWide { rows: r, width: w } => {
                if t % r != 0 || half % w != 0 || rows % r != 0 {
                    candle::bail!(
                        "rope_wide needs t % rows == 0 and d/2 % width == 0, got t {t} d {d} rows {r} width {w}"
                    )
                }
                (r, w)
            }
            _ => (1, 32),
        };
        let device = &x.device;
        let ctx = cutile::CutileContext::new(device)?;
        let cctx = ctx.stream().context().clone();
        let xr = ctx.read_storage::<T>(x, xl)?;
        let cr = ctx.read_storage::<T>(cos, cl)?;
        let sr = ctx.read_storage::<T>(sin, sl)?;
        let mut output = unsafe { device.alloc::<T>(rows * d)? };
        let ow = ctx.write(&mut output, 0)?;
        // cos/sin are shared across the batch: shape [1, t, half] and HT = rows so i_b is 0.
        let x_shape = i32s(&[rows, 2, half]);
        let x_stride = i32s(&[d, half, 1]);
        let cs_shape = i32s(&[1, t, half]);
        let cs_stride = i32s(&[t * half, half, 1]);
        let mut generics = vec![
            T::NAME.to_string(),
            half.to_string(),
            t.to_string(),
            rows.to_string(),
        ];
        if let Variant::NvWide { .. } = self.variant {
            generics.push(tile_rows.to_string());
            generics.push(width.to_string());
        }
        let make = || unsafe {
            let xt = Arc::new(CtTensor::<T>::borrow_raw_parts(
                xr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                x_shape.clone(),
                x_stride.clone(),
            ));
            let ct = Arc::new(CtTensor::<T>::borrow_raw_parts(
                cr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                cs_shape.clone(),
                cs_stride.clone(),
            ));
            let st = Arc::new(CtTensor::<T>::borrow_raw_parts(
                sr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                cs_shape.clone(),
                cs_stride.clone(),
            ));
            let ot = CtTensor::<T>::borrow_raw_parts(
                ow.device_pointer().cu_deviceptr(),
                cctx.clone(),
                x_shape.clone(),
                x_stride.clone(),
            );
            let out = ot.partition([tile_rows, 2, half]);
            match self.variant {
                Variant::Padded => {
                    Launch::Padded(kernels::rope_padded(xt, ct, st, out).generics(generics.clone()))
                }
                Variant::Exact => {
                    Launch::Exact(kernels::rope(xt, ct, st, out).generics(generics.clone()))
                }
                Variant::Nv => {
                    Launch::Nv(kernels::rope_nv(xt, ct, st, out).generics(generics.clone()))
                }
                Variant::NvWide { .. } => {
                    Launch::Wide(kernels::rope_wide(xt, ct, st, out).generics(generics.clone()))
                }
            }
        };
        cutile::kernel("rope launch", || make().sync_on(ctx.stream()))?;
        for _ in 1..self.launches {
            cutile::kernel("rope launch", || unsafe { make().async_on(ctx.stream()) })?;
        }
        drop((ow, xr, cr, sr));
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            xl.shape().clone(),
        ))
    }
}

impl CustomOp3 for WaxRope {
    fn name(&self) -> &'static str {
        "wax-cutile-rope"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> CResult<(CpuStorage, Shape)> {
        candle::bail!("wax-cutile-rope needs CUDA tensors")
    }

    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        xl: &Layout,
        cos: &CudaStorage,
        cl: &Layout,
        sin: &CudaStorage,
        sl: &Layout,
    ) -> CResult<(CudaStorage, Shape)> {
        match x.dtype() {
            DType::F32 => self.run::<f32>(x, xl, cos, cl, sin, sl),
            DType::F16 => self.run::<f16>(x, xl, cos, cl, sin, sl),
            DType::BF16 => self.run::<bf16>(x, xl, cos, cl, sin, sl),
            dt => candle::bail!("wax-cutile-rope: unsupported dtype {dt:?}"),
        }
    }
}

/// RMS norm through the wax `rms_norm` entry. `x` is `[rows, n]`, `w` is `[n]`.
struct WaxRmsNorm {
    eps: f32,
    launches: usize,
    variant: Variant,
}

impl WaxRmsNorm {
    fn run<T: Elem>(
        &self,
        x: &CudaStorage,
        xl: &Layout,
        w: &CudaStorage,
        wl: &Layout,
    ) -> CResult<(CudaStorage, Shape)> {
        let (rows, n) = xl.shape().dims2()?;
        // wax picks block(n), which is not a power of two in general; cuTile tiles must be.
        let block = if self.variant == Variant::Exact {
            wax_block(n)
        } else {
            cutile_block(n)
        };
        if n % block != 0 {
            candle::bail!(
                "wax rms_norm exact entry needs n % block == 0, got n = {n}, block = {block}"
            )
        }
        let device = &x.device;
        let ctx = cutile::CutileContext::new(device)?;
        let cctx = ctx.stream().context().clone();
        let xr = ctx.read_storage::<T>(x, xl)?;
        let wr = ctx.read_storage::<T>(w, wl)?;
        let mut eps_dev = unsafe { device.alloc::<f32>(1)? };
        device.memcpy_htod(&[self.eps], &mut eps_dev)?;
        let er = ctx.read(&eps_dev, 0)?;
        let mut output = unsafe { device.alloc::<T>(rows * n)? };
        let ow = ctx.write(&mut output, 0)?;
        let x_shape = i32s(&[rows, n]);
        let x_stride = i32s(&[n, 1]);
        let generics = vec![T::NAME.to_string(), n.to_string(), block.to_string()];
        let make = || unsafe {
            let xt = Arc::new(CtTensor::<T>::borrow_raw_parts(
                xr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                x_shape.clone(),
                x_stride.clone(),
            ));
            let wt = Arc::new(CtTensor::<T>::borrow_raw_parts(
                wr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                vec![n as i32],
                vec![1],
            ));
            let et = Arc::new(CtTensor::<f32>::borrow_raw_parts(
                er.device_pointer().cu_deviceptr(),
                cctx.clone(),
                vec![1],
                vec![1],
            ));
            let ot = CtTensor::<T>::borrow_raw_parts(
                ow.device_pointer().cu_deviceptr(),
                cctx.clone(),
                x_shape.clone(),
                x_stride.clone(),
            );
            let out = ot.partition([1, n]);
            match self.variant {
                Variant::Padded => Launch3::Padded(
                    kernels::rms_norm_padded(xt, wt, et, out).generics(generics.clone()),
                ),
                Variant::Exact => {
                    Launch3::Exact(kernels::rms_norm(xt, wt, et, out).generics(generics.clone()))
                }
                Variant::Nv | Variant::NvWide { .. } => {
                    Launch3::Nv(kernels::rms_norm_nv(xt, wt, et, out).generics(generics.clone()))
                }
            }
        };
        cutile::kernel("rms_norm launch", || make().sync_on(ctx.stream()))?;
        for _ in 1..self.launches {
            cutile::kernel("rms_norm launch", || unsafe {
                make().async_on(ctx.stream())
            })?;
        }
        drop((ow, xr, wr, er));
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            xl.shape().clone(),
        ))
    }
}

impl CustomOp2 for WaxRmsNorm {
    fn name(&self) -> &'static str {
        "wax-cutile-rms-norm"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> CResult<(CpuStorage, Shape)> {
        candle::bail!("wax-cutile-rms-norm needs CUDA tensors")
    }

    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        xl: &Layout,
        w: &CudaStorage,
        wl: &Layout,
    ) -> CResult<(CudaStorage, Shape)> {
        match x.dtype() {
            DType::F32 => self.run::<f32>(x, xl, w, wl),
            DType::F16 => self.run::<f16>(x, xl, w, wl),
            DType::BF16 => self.run::<bf16>(x, xl, w, wl),
            dt => candle::bail!("wax-cutile-rms-norm: unsupported dtype {dt:?}"),
        }
    }
}

/// Decode attention through the wax `sdpa_vector` body. `q` is the query repeated over 32
/// rows, `[b, 32, d]`; `k` and `v` are `[kv_heads, n, d]`. Writes `[b, d]`.
struct WaxSdpa {
    scale: f32,
    launches: usize,
}

impl WaxSdpa {
    fn run<T: Elem>(
        &self,
        q: &CudaStorage,
        ql: &Layout,
        k: &CudaStorage,
        kl: &Layout,
        v: &CudaStorage,
        vl: &Layout,
    ) -> CResult<(CudaStorage, Shape)> {
        let (b, _rows, d) = ql.shape().dims3()?;
        let (kv_heads, n, _) = kl.shape().dims3()?;
        if d % 32 != 0 || d > 512 || b % kv_heads != 0 {
            candle::bail!("wax sdpa_vector needs d % 32 == 0, d <= 512 and b % kv_heads == 0")
        }
        let chunks = d / 32;
        let gqa = b / kv_heads;
        let device = &q.device;
        let ctx = cutile::CutileContext::new(device)?;
        let cctx = ctx.stream().context().clone();
        let qr = ctx.read_storage::<T>(q, ql)?;
        let kr = ctx.read_storage::<T>(k, kl)?;
        let vr = ctx.read_storage::<T>(v, vl)?;
        let meta: Vec<i32> = [n as i32, gqa as i32]
            .iter()
            .flat_map(|&x| [x; 32])
            .collect();
        let sc: Vec<f32> = [self.scale, 1.0].iter().flat_map(|&x| [x; 32]).collect();
        let mut meta_dev = unsafe { device.alloc::<i32>(64)? };
        device.memcpy_htod(&meta, &mut meta_dev)?;
        let mut sc_dev = unsafe { device.alloc::<f32>(64)? };
        device.memcpy_htod(&sc, &mut sc_dev)?;
        let mr = ctx.read(&meta_dev, 0)?;
        let sr = ctx.read(&sc_dev, 0)?;
        let mut output = unsafe { device.alloc::<T>(b * d)? };
        let ow = ctx.write(&mut output, 0)?;
        let q_shape = i32s(&[b, 32, chunks, 32]);
        let q_stride = i32s(&[32 * d, d, 32, 1]);
        let kv_shape = i32s(&[kv_heads, n, chunks, 32]);
        let kv_stride = i32s(&[n * d, d, 32, 1]);
        let o_shape = i32s(&[b, chunks, 32]);
        let o_stride = i32s(&[d, 32, 1]);
        let generics = vec![T::NAME.to_string(), chunks.to_string(), "0".to_string()];
        let make = || unsafe {
            let qt = Arc::new(CtTensor::<T>::borrow_raw_parts(
                qr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                q_shape.clone(),
                q_stride.clone(),
            ));
            let kt = Arc::new(CtTensor::<T>::borrow_raw_parts(
                kr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                kv_shape.clone(),
                kv_stride.clone(),
            ));
            let vt = Arc::new(CtTensor::<T>::borrow_raw_parts(
                vr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                kv_shape.clone(),
                kv_stride.clone(),
            ));
            let mt = Arc::new(CtTensor::<i32>::borrow_raw_parts(
                mr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                vec![2, 32],
                vec![32, 1],
            ));
            let st = Arc::new(CtTensor::<f32>::borrow_raw_parts(
                sr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                vec![2, 32],
                vec![32, 1],
            ));
            let ot = CtTensor::<T>::borrow_raw_parts(
                ow.device_pointer().cu_deviceptr(),
                cctx.clone(),
                o_shape.clone(),
                o_stride.clone(),
            );
            let out = ot.partition([1, chunks, 32]);
            kernels::sdpa_vector_nv(qt, kt, vt, mt, st, out).generics(generics.clone())
        };
        cutile::kernel("sdpa launch", || {
            make().sync_on(ctx.stream()).map_err(|e| format!("{e:?}"))
        })?;
        for _ in 1..self.launches {
            cutile::kernel("sdpa launch", || unsafe {
                make().async_on(ctx.stream()).map_err(|e| format!("{e:?}"))
            })?;
        }
        drop((ow, qr, kr, vr, mr, sr));
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            Shape::from_dims(&[b, d]),
        ))
    }
}

impl CustomOp3 for WaxSdpa {
    fn name(&self) -> &'static str {
        "wax-cutile-sdpa"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> CResult<(CpuStorage, Shape)> {
        candle::bail!("wax-cutile-sdpa needs CUDA tensors")
    }

    fn cuda_fwd(
        &self,
        q: &CudaStorage,
        ql: &Layout,
        k: &CudaStorage,
        kl: &Layout,
        v: &CudaStorage,
        vl: &Layout,
    ) -> CResult<(CudaStorage, Shape)> {
        match q.dtype() {
            DType::F32 => self.run::<f32>(q, ql, k, kl, v, vl),
            DType::F16 => self.run::<f16>(q, ql, k, kl, v, vl),
            DType::BF16 => self.run::<bf16>(q, ql, k, kl, v, vl),
            dt => candle::bail!("wax-cutile-sdpa: unsupported dtype {dt:?}"),
        }
    }
}

/// wax-metal's split count (candle-metal-kernels/src/wax/sdpa.rs `splits`).
fn wax_splits(grid: usize, blocks: usize) -> usize {
    const SPLITS: usize = 32;
    SPLITS
        .div_ceil(grid.max(1))
        .clamp(1, SPLITS.min(blocks.max(1)))
}

/// wax-metal's merge rows (`merge_rows`).
fn wax_merge_rows(splits: usize, c: usize) -> usize {
    const SPLITS: usize = 32;
    let mut r = splits.max(c).max(1).next_power_of_two();
    while r * c <= 32 && r < SPLITS {
        r *= 2;
    }
    r.clamp(1, SPLITS)
}

/// wax-metal's KV length threshold for switching to split-KV (`two_pass_threshold`).
fn wax_two_pass_threshold(b: usize, n_head: usize) -> usize {
    match (b * n_head).max(1) {
        0..=15 => 768,
        16..=23 => 1024,
        24..=31 => 4096,
        _ => 16384,
    }
}

/// Split-KV decode attention through the wax `sdpa_2pass_1` and `sdpa_2pass_2` entries, with
/// wax-metal's split and merge-row choices. Same inputs as [`WaxSdpa`].
struct WaxSdpa2 {
    scale: f32,
    launches: usize,
}

impl WaxSdpa2 {
    fn run<T: Elem>(
        &self,
        q: &CudaStorage,
        ql: &Layout,
        k: &CudaStorage,
        kl: &Layout,
        v: &CudaStorage,
        vl: &Layout,
    ) -> CResult<(CudaStorage, Shape)> {
        let (b, _rows, d) = ql.shape().dims3()?;
        let (kv_heads, n, _) = kl.shape().dims3()?;
        if d % 32 != 0 || d > 512 || d < 64 || b % kv_heads != 0 {
            candle::bail!("wax sdpa_2pass needs d % 32 == 0, 64 <= d <= 512 and b % kv_heads == 0")
        }
        let chunks = d / 32;
        let gqa = b / kv_heads;
        let blocks = n.div_ceil(32);
        let splits = wax_splits(b, blocks);
        let r = wax_merge_rows(splits, chunks);
        let device = &q.device;
        let ctx = cutile::CutileContext::new(device)?;
        let cctx = ctx.stream().context().clone();
        let qr = ctx.read_storage::<T>(q, ql)?;
        let kr = ctx.read_storage::<T>(k, kl)?;
        let vr = ctx.read_storage::<T>(v, vl)?;
        let meta: Vec<i32> = [n as i32, gqa as i32, splits as i32]
            .iter()
            .flat_map(|&x| [x; 32])
            .collect();
        let sc: Vec<f32> = [self.scale, 1.0].iter().flat_map(|&x| [x; 32]).collect();
        let mut meta_dev = unsafe { device.alloc::<i32>(96)? };
        device.memcpy_htod(&meta, &mut meta_dev)?;
        let mut sc_dev = unsafe { device.alloc::<f32>(64)? };
        device.memcpy_htod(&sc, &mut sc_dev)?;
        let mr = ctx.read(&meta_dev, 0)?;
        let sr = ctx.read(&sc_dev, 0)?;
        // Intermediates in the [b * r, ..] layout wax-metal uses; rows >= splits stay zero and
        // the merge pass masks them.
        let mut partials = device.alloc_zeros::<f32>(b * r * d)?;
        let mut sums = device.alloc_zeros::<f32>(b * r * 32)?;
        let mut maxs = device.alloc_zeros::<f32>(b * r * 32)?;
        let pw = ctx.write(&mut partials, 0)?;
        let sw = ctx.write(&mut sums, 0)?;
        let xw = ctx.write(&mut maxs, 0)?;
        let mut output = unsafe { device.alloc::<T>(b * d)? };
        let ow = ctx.write(&mut output, 0)?;
        let q_shape = i32s(&[b, 32, chunks, 32]);
        let q_stride = i32s(&[32 * d, d, 32, 1]);
        let kv_shape = i32s(&[kv_heads, n, chunks, 32]);
        let kv_stride = i32s(&[n * d, d, 32, 1]);
        // Pass 1 outputs, viewed so that the tile grid is (head, split).
        let p1_shape = i32s(&[b, splits * chunks, 32]);
        let p1_stride = i32s(&[r * d, 32, 1]);
        let s1_shape = i32s(&[b, splits, 32]);
        let s1_stride = i32s(&[r * 32, 32, 1]);
        // Pass 2 inputs, the layouts the wax body loads.
        let p2_shape = i32s(&[b * r, chunks, 32]);
        let p2_stride = i32s(&[d, 32, 1]);
        let s2_shape = i32s(&[b * r, 32]);
        let s2_stride = i32s(&[32, 1]);
        let o_shape = i32s(&[b, chunks, 32]);
        let o_stride = i32s(&[d, 32, 1]);
        let g1 = vec![
            T::NAME.to_string(),
            chunks.to_string(),
            r.to_string(),
            "0".to_string(),
        ];
        let g2 = vec![T::NAME.to_string(), chunks.to_string(), r.to_string()];
        let meta_t = || unsafe {
            Arc::new(CtTensor::<i32>::borrow_raw_parts(
                mr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                vec![3, 32],
                vec![32, 1],
            ))
        };
        let pass1 = || unsafe {
            let qt = Arc::new(CtTensor::<T>::borrow_raw_parts(
                qr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                q_shape.clone(),
                q_stride.clone(),
            ));
            let kt = Arc::new(CtTensor::<T>::borrow_raw_parts(
                kr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                kv_shape.clone(),
                kv_stride.clone(),
            ));
            let vt = Arc::new(CtTensor::<T>::borrow_raw_parts(
                vr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                kv_shape.clone(),
                kv_stride.clone(),
            ));
            let st = Arc::new(CtTensor::<f32>::borrow_raw_parts(
                sr.device_pointer().cu_deviceptr(),
                cctx.clone(),
                vec![2, 32],
                vec![32, 1],
            ));
            let pt = CtTensor::<f32>::borrow_raw_parts(
                pw.device_pointer().cu_deviceptr(),
                cctx.clone(),
                p1_shape.clone(),
                p1_stride.clone(),
            );
            let su = CtTensor::<f32>::borrow_raw_parts(
                sw.device_pointer().cu_deviceptr(),
                cctx.clone(),
                s1_shape.clone(),
                s1_stride.clone(),
            );
            let mx = CtTensor::<f32>::borrow_raw_parts(
                xw.device_pointer().cu_deviceptr(),
                cctx.clone(),
                s1_shape.clone(),
                s1_stride.clone(),
            );
            kernels::sdpa_2pass_1_nv(
                qt,
                kt,
                vt,
                meta_t(),
                st,
                pt.partition([1, chunks, 32]),
                su.partition([1, 1, 32]),
                mx.partition([1, 1, 32]),
            )
            .generics(g1.clone())
        };
        let pass2 = || unsafe {
            let pt = Arc::new(CtTensor::<f32>::borrow_raw_parts(
                pw.device_pointer().cu_deviceptr(),
                cctx.clone(),
                p2_shape.clone(),
                p2_stride.clone(),
            ));
            let su = Arc::new(CtTensor::<f32>::borrow_raw_parts(
                sw.device_pointer().cu_deviceptr(),
                cctx.clone(),
                s2_shape.clone(),
                s2_stride.clone(),
            ));
            let mx = Arc::new(CtTensor::<f32>::borrow_raw_parts(
                xw.device_pointer().cu_deviceptr(),
                cctx.clone(),
                s2_shape.clone(),
                s2_stride.clone(),
            ));
            let ot = CtTensor::<T>::borrow_raw_parts(
                ow.device_pointer().cu_deviceptr(),
                cctx.clone(),
                o_shape.clone(),
                o_stride.clone(),
            );
            kernels::sdpa_2pass_2_nv(meta_t(), pt, su, mx, ot.partition([1, chunks, 32]))
                .generics(g2.clone())
        };
        cutile::kernel("sdpa 2pass 1 launch", || {
            pass1().sync_on(ctx.stream()).map_err(|e| format!("{e:?}"))
        })?;
        cutile::kernel("sdpa 2pass 2 launch", || {
            pass2().sync_on(ctx.stream()).map_err(|e| format!("{e:?}"))
        })?;
        for _ in 1..self.launches {
            cutile::kernel("sdpa 2pass 1 launch", || unsafe {
                pass1().async_on(ctx.stream()).map_err(|e| format!("{e:?}"))
            })?;
            cutile::kernel("sdpa 2pass 2 launch", || unsafe {
                pass2().async_on(ctx.stream()).map_err(|e| format!("{e:?}"))
            })?;
        }
        drop((ow, pw, sw, xw, qr, kr, vr, mr, sr));
        Ok((
            CudaStorage::wrap_cuda_slice(output, device.clone()),
            Shape::from_dims(&[b, d]),
        ))
    }
}

impl CustomOp3 for WaxSdpa2 {
    fn name(&self) -> &'static str {
        "wax-cutile-sdpa-2pass"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> CResult<(CpuStorage, Shape)> {
        candle::bail!("wax-cutile-sdpa-2pass needs CUDA tensors")
    }

    fn cuda_fwd(
        &self,
        q: &CudaStorage,
        ql: &Layout,
        k: &CudaStorage,
        kl: &Layout,
        v: &CudaStorage,
        vl: &Layout,
    ) -> CResult<(CudaStorage, Shape)> {
        match q.dtype() {
            DType::F32 => self.run::<f32>(q, ql, k, kl, v, vl),
            DType::F16 => self.run::<f16>(q, ql, k, kl, v, vl),
            DType::BF16 => self.run::<bf16>(q, ql, k, kl, v, vl),
            dt => candle::bail!("wax-cutile-sdpa-2pass: unsupported dtype {dt:?}"),
        }
    }
}

/// Decode attention the way candle does it on CUDA today: matmul, softmax, matmul.
fn sdpa_reference(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64, gqa: usize) -> Result<Tensor> {
    let (b, d) = q.dims2()?;
    let (kv_heads, n, _) = k.dims3()?;
    let q = q.reshape((kv_heads, gqa, 1, d))?;
    let k = k.reshape((kv_heads, 1, n, d))?;
    let v = v.reshape((kv_heads, 1, n, d))?;
    let scores = (q.broadcast_matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
    let probs = candle_nn::ops::softmax_last_dim(&scores)?;
    Ok(probs.broadcast_matmul(&v)?.reshape((b, d))?)
}

fn sdpa_case(
    device: &Device,
    dtype: DType,
    (b, kv_heads, n, d): (usize, usize, usize, usize),
    iters: usize,
    seed: u64,
) -> Result<()> {
    let gqa = b / kv_heads;
    let scale = 1.0 / (d as f64).sqrt();
    device.set_seed(seed)?;
    let q = Tensor::randn(0f32, 1.0, (b, d), device)?.to_dtype(dtype)?;
    let k = Tensor::randn(0f32, 1.0, (kv_heads, n, d), device)?.to_dtype(dtype)?;
    let v = Tensor::randn(0f32, 1.0, (kv_heads, n, d), device)?.to_dtype(dtype)?;
    let q_rep = q.unsqueeze(1)?.expand((b, 32, d))?.contiguous()?;
    print!("sdpa   {dtype:?} heads{b} kv{kv_heads} n{n} d{d}: ");
    let t0 = Instant::now();
    let wax = match q_rep.apply_op3_no_bwd(
        &k,
        &v,
        &WaxSdpa {
            scale: scale as f32,
            launches: 1,
        },
    ) {
        Ok(t) => t,
        Err(e) => {
            println!("wax entry failed: {e}");
            return Ok(());
        }
    };
    device.synchronize()?;
    let jit_ms = t0.elapsed().as_secs_f64() * 1e3;
    let reference = sdpa_reference(
        &q.to_dtype(DType::F32)?,
        &k.to_dtype(DType::F32)?,
        &v.to_dtype(DType::F32)?,
        scale,
        gqa,
    )?
    .to_dtype(dtype)?;
    let candle = sdpa_reference(&q, &k, &v, scale, gqa)?;
    let (wc_max, _, wc_n) = diff(&wax, &candle)?;
    let (wr_max, _, wr_n) = diff(&wax, &reference)?;
    let (cr_max, _, cr_n) = diff(&candle, &reference)?;
    println!(
        "wax-vs-candle max {wc_max:.3e} ({wc_n} differ)  wax-vs-f32ref max {wr_max:.3e} ({wr_n})  candle-vs-f32ref max {cr_max:.3e} ({cr_n})  first call incl. JIT {jit_ms:.0} ms"
    );
    // Split-KV: wax-metal's choice for this shape (batch 1, so b is the head count).
    let two_pass_supported = d >= 64;
    let prefers = two_pass_supported && n >= wax_two_pass_threshold(1, b);
    let splits = wax_splits(b, n.div_ceil(32));
    let merge_rows = wax_merge_rows(splits, d / 32);
    let wax2 = if two_pass_supported {
        let t0 = Instant::now();
        match q_rep.apply_op3_no_bwd(
            &k,
            &v,
            &WaxSdpa2 {
                scale: scale as f32,
                launches: 1,
            },
        ) {
            Ok(t) => {
                device.synchronize()?;
                let jit2_ms = t0.elapsed().as_secs_f64() * 1e3;
                let (w2_max, _, w2_n) = diff(&t, &reference)?;
                let (w21_max, _, w21_n) = diff(&t, &wax)?;
                println!(
                    "       two-pass ({splits} splits, merge rows {merge_rows}): vs f32ref max {w2_max:.3e} ({w2_n} differ)  vs single-pass max {w21_max:.3e} ({w21_n})  first call incl. JIT {jit2_ms:.0} ms  wax-metal picks {}",
                    if prefers { "two-pass" } else { "single-pass" }
                );
                Some(t)
            }
            Err(e) => {
                println!("       two-pass entry failed: {e}");
                None
            }
        }
    } else {
        println!("       two-pass: unsupported for d {d} (needs two chunks of 32)");
        None
    };
    if iters > 0 {
        let c_us = timed(device, iters, || {
            let mut out = sdpa_reference(&q, &k, &v, scale, gqa)?;
            for _ in 1..iters {
                out = sdpa_reference(&q, &k, &v, scale, gqa)?;
            }
            Ok(out)
        })?;
        let w_us = timed(device, 1, || {
            Ok(q_rep.apply_op3_no_bwd(
                &k,
                &v,
                &WaxSdpa {
                    scale: scale as f32,
                    launches: iters,
                },
            )?)
        })? / iters as f64;
        let w2_us = match wax2 {
            Some(_) => Some(
                timed(device, 1, || {
                    Ok(q_rep.apply_op3_no_bwd(
                        &k,
                        &v,
                        &WaxSdpa2 {
                            scale: scale as f32,
                            launches: iters,
                        },
                    )?)
                })? / iters as f64,
            ),
            None => None,
        };
        let two = match w2_us {
            Some(us) => format!("{us:.1} us/call (two launches)"),
            None => "n/a".to_string(),
        };
        println!("       timing over {iters} launches: candle (matmul+softmax+matmul) {c_us:.1} us/call, wax single-pass {w_us:.1} us/launch, wax two-pass {two}");
    }
    Ok(())
}

/// Max and mean absolute difference, and how many elements differ, over f32 copies.
fn diff(a: &Tensor, b: &Tensor) -> Result<(f64, f64, usize)> {
    let a = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let b = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let mut max = 0f64;
    let mut sum = 0f64;
    let mut n = 0usize;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = (*x as f64 - *y as f64).abs();
        if d > 0.0 {
            n += 1;
        }
        max = max.max(d);
        sum += d;
    }
    Ok((max, sum / a.len() as f64, n))
}

fn timed<F: FnMut() -> Result<Tensor>>(device: &Device, iters: usize, mut f: F) -> Result<f64> {
    let _ = f()?;
    device.synchronize()?;
    let start = Instant::now();
    let _ = f()?;
    device.synchronize()?;
    Ok(start.elapsed().as_secs_f64() * 1e6 / iters as f64)
}

#[derive(Parser)]
struct Args {
    /// Launches per timing; 0 runs parity only.
    #[arg(long, default_value_t = 0)]
    iters: usize,
    /// Restrict to one dtype: f32, f16 or bf16.
    #[arg(long)]
    dtype: Option<String>,
    /// Entry to run: "nv" (wax bodies, block-relative stores), "exact" or "padded" (wax
    /// verbatim), or "nv-wide" (rope only: the nv body swept over tile rows 1..16 and widths
    /// 32 and 64).
    #[arg(long, default_value = "nv")]
    variant: String,
    /// Restrict to one kernel: rope, rms or sdpa.
    #[arg(long)]
    only: Option<String>,
    /// Seed for the random inputs, so parity counts repeat.
    #[arg(long, default_value_t = 299792458)]
    seed: u64,
}

fn dtypes(args: &Args) -> Vec<DType> {
    match args.dtype.as_deref() {
        Some("f32") => vec![DType::F32],
        Some("f16") => vec![DType::F16],
        Some("bf16") => vec![DType::BF16],
        _ => vec![DType::F32, DType::F16, DType::BF16],
    }
}

fn rope_case(
    device: &Device,
    dtype: DType,
    dims: (usize, usize, usize, usize),
    iters: usize,
    variant: Variant,
    seed: u64,
) -> Result<()> {
    let (b, h, t, d) = dims;
    device.set_seed(seed)?;
    let x32 = Tensor::randn(0f32, 1., (b, h, t, d), device)?;
    let theta: Vec<f32> = (0..d / 2)
        .map(|i| 1f32 / 10000f32.powf(2. * i as f32 / d as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let pos = Tensor::arange(0u32, t as u32, device)?.to_dtype(DType::F32)?;
    let freqs = pos.unsqueeze(1)?.matmul(&theta.unsqueeze(0)?)?;
    let (cos32, sin32) = (freqs.cos()?, freqs.sin()?);
    let (x, cos, sin) = (
        x32.to_dtype(dtype)?,
        cos32.to_dtype(dtype)?,
        sin32.to_dtype(dtype)?,
    );
    // The reference uses the same rounded inputs in f32 and rounds once at the end.
    let reference = candle_nn::rotary_emb::rope_slow(
        &x.to_dtype(DType::F32)?,
        &cos.to_dtype(DType::F32)?,
        &sin.to_dtype(DType::F32)?,
    )?
    .to_dtype(dtype)?;
    let candle_out = candle_nn::rotary_emb::rope(&x, &cos, &sin)?;
    // Bytes one launch moves: x read and written, cos and sin read once.
    let bytes = (2 * b * h * t * d + 2 * t * (d / 2)) as f64 * dtype.size_in_bytes() as f64;
    let gbs = |us: f64| bytes / (us * 1e-6) / 1e9;
    let variants: Vec<Variant> = match variant {
        Variant::NvWide { .. } => {
            let mut v = Vec::new();
            for rows in [1usize, 2, 4, 8, 16] {
                for width in [32usize, 64] {
                    if t % rows == 0 && (d / 2) % width == 0 {
                        v.push(Variant::NvWide { rows, width });
                    }
                }
            }
            v
        }
        other => vec![other],
    };
    let (cr_max, _, cr_n) = diff(&candle_out, &reference)?;
    let c = if iters > 0 {
        let c = timed(device, iters, || {
            let mut o = None;
            for _ in 0..iters {
                o = Some(candle_nn::rotary_emb::rope(&x, &cos, &sin)?);
            }
            Ok(o.unwrap())
        })?;
        format!("; candle {c:.1} us/launch ({:.0} GB/s)", gbs(c))
    } else {
        String::new()
    };
    println!(
        "rope   {dtype:?} b{b} h{h} t{t} d{d}: candle-vs-f32ref max {cr_max:.3e} ({cr_n} differ){c}"
    );
    for variant in variants {
        let label = match variant {
            Variant::NvWide { rows, width } => format!("wide rows {rows:>2} width {width}"),
            _ => "nv".to_string(),
        };
        let jit = Instant::now();
        let wax_out = match x.apply_op3_no_bwd(
            &cos,
            &sin,
            &WaxRope {
                launches: 1,
                variant,
            },
        ) {
            Ok(o) => o,
            Err(e) => {
                println!("       {label}: wax entry failed: {e}");
                continue;
            }
        };
        device.synchronize()?;
        let jit_ms = jit.elapsed().as_secs_f64() * 1e3;
        let (wc_max, _, wc_n) = diff(&wax_out, &candle_out)?;
        let (wr_max, _, wr_n) = diff(&wax_out, &reference)?;
        let timing = if iters > 0 {
            let w = timed(device, iters, || {
                Ok(x.apply_op3_no_bwd(
                    &cos,
                    &sin,
                    &WaxRope {
                        launches: iters,
                        variant,
                    },
                )?)
            })?;
            format!("; {w:.1} us/launch ({:.0} GB/s)", gbs(w))
        } else {
            String::new()
        };
        println!(
            "       {label}: vs f32ref max {wr_max:.3e} ({wr_n} differ); vs candle max {wc_max:.3e} ({wc_n} differ); first call incl. JIT {jit_ms:.0} ms{timing}"
        );
    }
    Ok(())
}

fn rms_case(
    device: &Device,
    dtype: DType,
    rows: usize,
    n: usize,
    iters: usize,
    variant: Variant,
) -> Result<()> {
    let eps = 1e-5f32;
    let x32 = Tensor::randn(0f32, 1., (rows, n), device)?;
    let w32 = Tensor::randn(1f32, 0.1, n, device)?;
    let (x, w) = (x32.to_dtype(dtype)?, w32.to_dtype(dtype)?);
    let xf = x.to_dtype(DType::F32)?;
    let wf = w.to_dtype(DType::F32)?;
    let inv = (xf.sqr()?.mean_keepdim(D::Minus1)? + eps as f64)?
        .sqrt()?
        .recip()?;
    let reference = xf
        .broadcast_mul(&inv)?
        .broadcast_mul(&wf)?
        .to_dtype(dtype)?;
    let candle_out = candle_nn::ops::rms_norm(&x, &w, eps)?;
    let jit = Instant::now();
    let wax_out = match x.apply_op2_no_bwd(
        &w,
        &WaxRmsNorm {
            eps,
            launches: 1,
            variant,
        },
    ) {
        Ok(o) => o,
        Err(e) => {
            println!(
                "rmsnorm {dtype:?} rows{rows} n{n} block{}: wax entry failed: {e}",
                if variant == Variant::Exact {
                    wax_block(n)
                } else {
                    cutile_block(n)
                }
            );
            return Ok(());
        }
    };
    let jit_ms = jit.elapsed().as_secs_f64() * 1e3;
    let (wc_max, wc_mean, wc_n) = diff(&wax_out, &candle_out)?;
    let (wr_max, _, wr_n) = diff(&wax_out, &reference)?;
    let (cr_max, _, cr_n) = diff(&candle_out, &reference)?;
    println!(
        "rmsnorm {dtype:?} rows{rows} n{n} block{}: wax-vs-candle max {wc_max:.3e} mean {wc_mean:.3e} ({wc_n} differ); wax-vs-f32ref max {wr_max:.3e} ({wr_n} differ); candle-vs-f32ref max {cr_max:.3e} ({cr_n} differ); first call incl. JIT {jit_ms:.0} ms",
        if variant == Variant::Exact { wax_block(n) } else { cutile_block(n) }
    );
    if iters > 0 {
        let c = timed(device, iters, || {
            let mut o = None;
            for _ in 0..iters {
                o = Some(candle_nn::ops::rms_norm(&x, &w, eps)?);
            }
            Ok(o.unwrap())
        })?;
        let wt = timed(device, iters, || {
            Ok(x.apply_op2_no_bwd(
                &w,
                &WaxRmsNorm {
                    eps,
                    launches: iters,
                    variant,
                },
            )?)
        })?;
        println!("       timing over {iters} launches: candle {c:.1} us/launch, wax-cutile {wt:.1} us/launch");
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    // Persist compiled cubins so later runs skip tileiras.
    cutile::jit_cache::enable_default()?;
    let device = Device::new_cuda(0)?;
    let variant = match args.variant.as_str() {
        "exact" => Variant::Exact,
        "padded" => Variant::Padded,
        "nv-wide" => Variant::NvWide { rows: 1, width: 32 },
        _ => Variant::Nv,
    };
    println!("variant: {}, seed {}", args.variant, args.seed);
    let run = |k: &str| args.only.as_deref().is_none_or(|o| o == k);
    for dtype in dtypes(&args) {
        if run("rope") {
            for dims in [
                (2, 8, 128, 64),
                (2, 8, 128, 128),
                (1, 32, 512, 128),
                (2, 8, 128, 96),
            ] {
                rope_case(&device, dtype, dims, args.iters, variant, args.seed)?;
            }
        }
        if run("rms") {
            for (rows, n) in [
                (256, 768),
                (256, 1024),
                (256, 2048),
                (256, 4096),
                (2048, 4096),
            ] {
                let rms_variant = match variant {
                    Variant::NvWide { .. } => Variant::Nv,
                    v => v,
                };
                rms_case(&device, dtype, rows, n, args.iters, rms_variant)?;
            }
        }
        if run("sdpa") {
            for dims in [
                (16, 8, 1024, 128),
                (16, 8, 4096, 128),
                (4, 1, 2048, 256),
                (32, 32, 1000, 64),
            ] {
                sdpa_case(&device, dtype, dims, args.iters, args.seed)?;
            }
        }
    }
    Ok(())
}
