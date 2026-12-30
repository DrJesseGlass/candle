//! Runs the wax `rope` and `rms_norm` kernel bodies through NVIDIA's cuTile JIT and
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
}

/// One of the entries, launched the same way.
enum Launch<A, B, C> {
    Exact(A),
    Padded(B),
    Nv(C),
}

impl<A: DeviceOp, B: DeviceOp, C: DeviceOp> Launch<A, B, C> {
    fn sync_on(self, stream: &Arc<cutile::cuda_core::Stream>) -> std::result::Result<(), String> {
        match self {
            Launch::Exact(l) => l.sync_on(stream).map(|_| ()).map_err(|e| e.to_string()),
            Launch::Padded(l) => l.sync_on(stream).map(|_| ()).map_err(|e| e.to_string()),
            Launch::Nv(l) => l.sync_on(stream).map(|_| ()).map_err(|e| e.to_string()),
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
        let generics = vec![
            T::NAME.to_string(),
            half.to_string(),
            t.to_string(),
            rows.to_string(),
        ];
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
            let out = ot.partition([1, 2, half]);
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
                Variant::Padded => Launch::Padded(
                    kernels::rms_norm_padded(xt, wt, et, out).generics(generics.clone()),
                ),
                Variant::Exact => {
                    Launch::Exact(kernels::rms_norm(xt, wt, et, out).generics(generics.clone()))
                }
                Variant::Nv => {
                    Launch::Nv(kernels::rms_norm_nv(xt, wt, et, out).generics(generics.clone()))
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
    /// Entry to run: "nv" (wax bodies, block-relative stores), "exact" or "padded" (wax verbatim).
    #[arg(long, default_value = "nv")]
    variant: String,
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
) -> Result<()> {
    let (b, h, t, d) = dims;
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
            println!("rope   {dtype:?} b{b} h{h} t{t} d{d}: wax entry failed: {e}");
            return Ok(());
        }
    };
    let jit_ms = jit.elapsed().as_secs_f64() * 1e3;
    let (wc_max, wc_mean, wc_n) = diff(&wax_out, &candle_out)?;
    let (wr_max, _, wr_n) = diff(&wax_out, &reference)?;
    let (cr_max, _, cr_n) = diff(&candle_out, &reference)?;
    println!(
        "rope   {dtype:?} b{b} h{h} t{t} d{d}: wax-vs-candle max {wc_max:.3e} mean {wc_mean:.3e} ({wc_n} differ); wax-vs-f32ref max {wr_max:.3e} ({wr_n} differ); candle-vs-f32ref max {cr_max:.3e} ({cr_n} differ); first call incl. JIT {jit_ms:.0} ms"
    );
    if iters > 0 {
        let c = timed(device, iters, || {
            let mut o = None;
            for _ in 0..iters {
                o = Some(candle_nn::rotary_emb::rope(&x, &cos, &sin)?);
            }
            Ok(o.unwrap())
        })?;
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
        println!("       timing over {iters} launches: candle {c:.1} us/launch, wax-cutile {w:.1} us/launch");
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
        _ => Variant::Nv,
    };
    println!("variant: {}", args.variant);
    for dtype in dtypes(&args) {
        for dims in [
            (2, 8, 128, 64),
            (2, 8, 128, 128),
            (1, 32, 512, 128),
            (2, 8, 128, 96),
        ] {
            rope_case(&device, dtype, dims, args.iters, variant)?;
        }
        for (rows, n) in [
            (256, 768),
            (256, 1024),
            (256, 2048),
            (256, 4096),
            (2048, 4096),
        ] {
            rms_case(&device, dtype, rows, n, args.iters, variant)?;
        }
    }
    Ok(())
}
