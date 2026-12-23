//! Lazy graph execution on CUDA.
//!
//! Buffers are untyped byte allocations so that the memory planner can reuse them across
//! dtypes. Kernels see them through borrowed, typed `CudaStorage` views. Ops with an `into`
//! form write straight into the planned buffer of their node; the rest run the eager kernel
//! and copy the result in.
use super::{
    BinaryKernel, CudaDevice, CudaStorage, CudaStorageSlice, Map1AnyInto, Map1Into, Map2AnyInto,
    Map2InPlace, Map2Into, UnaryKernel, WrapErr,
};
use crate::backend::{BackendDevice, BackendStorage};
use crate::lazy::custom::{CustomOp, LazyCustomFn, LazyCustomOp};
use crate::lazy::ops::{LazyOp, PoolOp, RandKind};
use crate::lazy::{
    BufferId, CachedPlan, LazyAllocator, LazyBackend, LazyBuffer, LazyError::*, LazyStorage,
    MemoryPlan, Op,
};
use crate::{CpuStorage, DType, Layout, Result, Shape};
use cudarc::driver::{CudaSlice, DevicePtr};
use std::collections::{hash_map::Entry, BTreeMap, HashMap, HashSet};
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::sync::{Arc, LazyLock, Mutex};

#[derive(Clone, Debug)]
pub struct LazyCudaBuffer(Arc<CudaSlice<u8>>);

impl PartialEq for LazyCudaBuffer {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl LazyBuffer for LazyCudaBuffer {}

impl LazyCudaBuffer {
    pub fn len_bytes(&self) -> usize {
        self.0.len()
    }
}

/// A `CudaStorage` aliasing memory owned by a `LazyCudaBuffer`.
///
/// The view cannot outlive the buffer it borrows, and the typed slice is leaked on drop so
/// the memory is never freed twice. It is crate-private: replacing the inner storage would
/// drop the alias and free the buffer, so the only mutable access is `as_mut`, which hands
/// the storage to the in-place copy kernels.
pub(crate) struct BorrowedStorage<'a> {
    storage: ManuallyDrop<CudaStorage>,
    buffer: PhantomData<&'a LazyCudaBuffer>,
}

impl BorrowedStorage<'_> {
    /// Mutable access for in-place kernels (`copy_strided_src`, `copy2d`, `const_set`).
    /// Callers must not replace the storage itself.
    fn as_mut(&mut self) -> &mut CudaStorage {
        &mut self.storage
    }
}

impl std::ops::Deref for BorrowedStorage<'_> {
    type Target = CudaStorage;
    fn deref(&self) -> &CudaStorage {
        &self.storage
    }
}

impl Drop for BorrowedStorage<'_> {
    fn drop(&mut self) {
        // SAFETY: the storage is not used again after this point.
        let storage = unsafe { ManuallyDrop::take(&mut self.storage) };
        match storage.slice {
            CudaStorageSlice::U8(s)
            | CudaStorageSlice::F6E2M3(s)
            | CudaStorageSlice::F6E3M2(s)
            | CudaStorageSlice::F4(s)
            | CudaStorageSlice::F8E8M0(s) => {
                s.leak();
            }
            CudaStorageSlice::U32(s) => {
                s.leak();
            }
            CudaStorageSlice::I16(s) => {
                s.leak();
            }
            CudaStorageSlice::I32(s) => {
                s.leak();
            }
            CudaStorageSlice::I64(s) => {
                s.leak();
            }
            CudaStorageSlice::BF16(s) => {
                s.leak();
            }
            CudaStorageSlice::F16(s) => {
                s.leak();
            }
            CudaStorageSlice::F32(s) => {
                s.leak();
            }
            CudaStorageSlice::F64(s) => {
                s.leak();
            }
            CudaStorageSlice::F8E4M3(s) => {
                s.leak();
            }
        }
    }
}

/// Number of `dtype` elements that fit in `bytes`. Sub-byte dtypes are stored as `u8`.
fn elems_in(bytes: usize, dtype: DType) -> usize {
    match dtype.size_in_bytes() {
        0 => bytes,
        size => bytes / size,
    }
}

/// Number of elements a `CudaStorage` must hold for `layout` to be in bounds.
fn storage_len(layout: &Layout) -> usize {
    if layout.shape().elem_count() == 0 {
        return 0;
    }
    let span: usize = layout
        .dims()
        .iter()
        .zip(layout.stride())
        .map(|(d, s)| (d - 1) * s)
        .sum();
    layout.start_offset() + span + 1
}

/// Views `buffer` as a `CudaStorage` of `dtype` holding `len` elements, or the whole buffer
/// when `len` is `None`.
fn borrow_storage<'a>(
    device: &CudaDevice,
    buffer: &'a LazyCudaBuffer,
    dtype: DType,
    len: Option<usize>,
) -> Result<BorrowedStorage<'a>> {
    let stream = device.cuda_stream();
    let (ptr, _guard) = buffer.0.device_ptr(&stream);
    let capacity = elems_in(buffer.len_bytes(), dtype);
    let len = match len {
        None => capacity,
        Some(len) if len <= capacity => len,
        Some(len) => crate::bail!(
            "lazy cuda: view of {len} {dtype:?} elements exceeds buffer of {} bytes",
            buffer.len_bytes()
        ),
    };
    // SAFETY: `ptr` points to at least `len` elements of `dtype`, and the alias is leaked
    // rather than freed when dropped.
    let slice = unsafe {
        match dtype {
            DType::U8 => CudaStorageSlice::U8(stream.upgrade_device_ptr(ptr, len)),
            DType::U32 => CudaStorageSlice::U32(stream.upgrade_device_ptr(ptr, len)),
            DType::I16 => CudaStorageSlice::I16(stream.upgrade_device_ptr(ptr, len)),
            DType::I32 => CudaStorageSlice::I32(stream.upgrade_device_ptr(ptr, len)),
            DType::I64 => CudaStorageSlice::I64(stream.upgrade_device_ptr(ptr, len)),
            DType::BF16 => CudaStorageSlice::BF16(stream.upgrade_device_ptr(ptr, len)),
            DType::F16 => CudaStorageSlice::F16(stream.upgrade_device_ptr(ptr, len)),
            DType::F32 => CudaStorageSlice::F32(stream.upgrade_device_ptr(ptr, len)),
            DType::F64 => CudaStorageSlice::F64(stream.upgrade_device_ptr(ptr, len)),
            DType::F8E4M3 => CudaStorageSlice::F8E4M3(stream.upgrade_device_ptr(ptr, len)),
            DType::F6E2M3 => CudaStorageSlice::F6E2M3(stream.upgrade_device_ptr(ptr, len)),
            DType::F6E3M2 => CudaStorageSlice::F6E3M2(stream.upgrade_device_ptr(ptr, len)),
            DType::F4 => CudaStorageSlice::F4(stream.upgrade_device_ptr(ptr, len)),
            DType::F8E8M0 => CudaStorageSlice::F8E8M0(stream.upgrade_device_ptr(ptr, len)),
        }
    };
    Ok(BorrowedStorage {
        storage: ManuallyDrop::new(CudaStorage {
            slice,
            device: device.clone(),
        }),
        buffer: PhantomData,
    })
}

fn slice_ptr_and_bytes(slice: &CudaStorageSlice, device: &CudaDevice) -> (u64, usize) {
    let stream = device.cuda_stream();
    macro_rules! ptr {
        ($s:expr) => {{
            let (ptr, _guard) = $s.device_ptr(&stream);
            (ptr, $s.num_bytes())
        }};
    }
    match slice {
        CudaStorageSlice::U8(s)
        | CudaStorageSlice::F6E2M3(s)
        | CudaStorageSlice::F6E3M2(s)
        | CudaStorageSlice::F4(s)
        | CudaStorageSlice::F8E8M0(s) => ptr!(s),
        CudaStorageSlice::U32(s) => ptr!(s),
        CudaStorageSlice::I16(s) => ptr!(s),
        CudaStorageSlice::I32(s) => ptr!(s),
        CudaStorageSlice::I64(s) => ptr!(s),
        CudaStorageSlice::BF16(s) => ptr!(s),
        CudaStorageSlice::F16(s) => ptr!(s),
        CudaStorageSlice::F32(s) => ptr!(s),
        CudaStorageSlice::F64(s) => ptr!(s),
        CudaStorageSlice::F8E4M3(s) => ptr!(s),
    }
}

/// Copies the contents of an eagerly computed `src` into the planned `dst` buffer, for ops
/// that have no `into` form yet (conv, pool, upsample, rand and custom ops).
fn copy_into(device: &CudaDevice, src: &CudaStorage, dst: &LazyCudaBuffer) -> Result<()> {
    let (src_ptr, src_bytes) = slice_ptr_and_bytes(&src.slice, device);
    if src_bytes > dst.len_bytes() {
        crate::bail!(
            "lazy cuda: result of {src_bytes} bytes does not fit buffer of {} bytes",
            dst.len_bytes()
        )
    }
    if src_bytes == 0 {
        return Ok(());
    }
    let stream = device.cuda_stream();
    let (dst_ptr, _guard) = dst.0.device_ptr(&stream);
    // SAFETY: both ranges are valid for `src_bytes` and do not overlap, as `src` is a
    // fresh allocation.
    unsafe {
        cudarc::driver::result::memcpy_dtod_async(dst_ptr, src_ptr, src_bytes, stream.cu_stream())
    }
    .w()
}

/// Buffers of evaluated nodes, with the `BufferId` handle their nodes share. An entry stays
/// while any node copy or `Op::Resolved` still holds the handle, so a pending graph can use a
/// tensor the caller has dropped.
type ResolvedBufferMap = HashMap<BufferId, (LazyCudaBuffer, Arc<BufferId>)>;

type CudaCustomFn = dyn LazyCustomFn<LazyCudaBuffer>;

/// CUDA device used to execute lazy graphs. One per GPU, shared by all threads.
#[derive(Clone, Debug)]
pub struct LazyCudaDevice {
    device: CudaDevice,
    resolved: Arc<Mutex<ResolvedBufferMap>>,
    /// Allocation plan cache; reused across runs with identical graph structure.
    plan_cache: Arc<Mutex<Option<CachedPlan>>>,
    custom_ops: Arc<Mutex<HashMap<String, Box<CudaCustomFn>>>>,
}

impl LazyCudaDevice {
    pub fn new(device: CudaDevice) -> Self {
        Self {
            device,
            resolved: Arc::new(Mutex::new(HashMap::new())),
            plan_cache: Arc::new(Mutex::new(None)),
            custom_ops: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Adds the buffers of already evaluated nodes in `graph` to `allocator`.
    fn insert_resolved(&self, graph: &[&LazyStorage], allocator: &mut LazyCudaAllocator) {
        let resolved = self.resolved.lock().unwrap();
        for node in graph {
            if let Op::Resolved(buf_id) = node.op() {
                if let Some((buf, _)) = resolved.get(buf_id) {
                    allocator.buffer_map.insert(*node.buffer_id(), buf.clone());
                }
            }
        }
    }

    pub fn device(&self) -> &CudaDevice {
        &self.device
    }

    fn allocate_buffer(&self, size_in_bytes: usize) -> Result<LazyCudaBuffer> {
        // cuMemAlloc rejects zero sized allocations.
        // SAFETY: every buffer is written by its producer before it is read.
        let slice = unsafe { self.device.alloc::<u8>(size_in_bytes.max(1))? };
        Ok(LazyCudaBuffer(Arc::new(slice)))
    }

    /// Views the whole of `buffer` as a `CudaStorage` of `dtype`.
    fn borrow<'a>(&self, buffer: &'a LazyCudaBuffer, dtype: DType) -> Result<BorrowedStorage<'a>> {
        borrow_storage(&self.device, buffer, dtype, None)
    }

    /// Views `buffer` as a `CudaStorage` of `dtype` just large enough for `layout`.
    fn borrow_for<'a>(
        &self,
        buffer: &'a LazyCudaBuffer,
        dtype: DType,
        layout: &Layout,
    ) -> Result<BorrowedStorage<'a>> {
        borrow_storage(&self.device, buffer, dtype, Some(storage_len(layout)))
    }

    fn eval_const(
        &self,
        allocator: &LazyCudaAllocator,
        s: &Arc<dyn crate::tensor_source::TensorSource>,
        buffer_id: &BufferId,
    ) -> Result<()> {
        let dst = allocator.get(buffer_id)?;
        let src_bytes = s.data_u8();
        if src_bytes.is_empty() {
            return Ok(());
        }
        let mut dst = self.borrow(dst, DType::U8)?;
        let CudaStorageSlice::U8(dst) = &mut dst.as_mut().slice else {
            unreachable!()
        };
        let mut dst = dst.slice_mut(..src_bytes.len());
        self.device.memcpy_htod::<u8, [u8], _>(src_bytes, &mut dst)
    }

    /// Writes the eagerly computed `out` into the buffer of `current`.
    fn store(
        &self,
        allocator: &LazyCudaAllocator,
        current: &LazyStorage,
        out: &CudaStorage,
    ) -> Result<()> {
        let dst = allocator.get(current.buffer_id())?;
        copy_into(&self.device, out, dst)
    }

    fn src<'a>(
        &self,
        allocator: &'a LazyCudaAllocator,
        node: &LazyStorage,
    ) -> Result<BorrowedStorage<'a>> {
        let buffer = allocator.get(node.buffer_id())?;
        self.borrow(buffer, node.dtype())
    }

    /// Views the buffer of `current` as a `CudaStorage` of its dtype holding exactly the
    /// elements its op produces, for kernels that write their output directly.
    fn dst<'a>(
        &self,
        allocator: &'a LazyCudaAllocator,
        current: &LazyStorage,
    ) -> Result<BorrowedStorage<'a>> {
        let buffer = allocator.get(current.buffer_id())?;
        let len = current.producer_layout().shape().elem_count();
        borrow_storage(&self.device, buffer, current.dtype(), Some(len))
    }
}

static LAZY_CUDA_DEVICES: LazyLock<Mutex<HashMap<usize, LazyCudaDevice>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The `LazyCudaDevice` for `ordinal`, created on first use. Shared across threads so a
/// tensor evaluated on one thread can be used from another.
pub fn get_lazy_cuda_device(ordinal: usize) -> Result<LazyCudaDevice> {
    let mut devices = LAZY_CUDA_DEVICES.lock().unwrap();
    if let Some(device) = devices.get(&ordinal) {
        return Ok(device.clone());
    }
    let device = LazyCudaDevice::new(CudaDevice::new(ordinal)?);
    devices.insert(ordinal, device.clone());
    Ok(device)
}

/// Executes `storage` on its CUDA device and copies the full result buffer to the host.
pub fn to_cpu_storage(storage: &LazyStorage) -> Result<CpuStorage> {
    let device = get_lazy_cuda_device(storage.device().ordinal())?;
    let buffer = storage.execute(device.clone())?;
    let result = device.borrow(&buffer, storage.dtype())?;
    result.to_cpu_storage()
}

#[derive(Clone, Debug)]
pub struct LazyCudaAllocator {
    device: LazyCudaDevice,
    buffer_map: HashMap<BufferId, LazyCudaBuffer>,
    reusage: BTreeMap<BufferId, BufferId>,
}

impl LazyCudaAllocator {
    fn new(device: LazyCudaDevice) -> Self {
        Self {
            device,
            buffer_map: HashMap::new(),
            reusage: BTreeMap::new(),
        }
    }

    /// Resolve a buffer id through the reusage map to find the canonical allocated buffer.
    fn resolve<'a>(&'a self, id: &'a BufferId) -> &'a BufferId {
        self.reusage.get(id).unwrap_or(id)
    }
}

impl LazyAllocator<LazyCudaBuffer> for LazyCudaAllocator {
    fn initialize(&mut self, graph: &[&LazyStorage], pinned: &HashSet<BufferId>) -> Result<()> {
        let MemoryPlan {
            reusage,
            allocations,
        } = crate::lazy::greedy_by_size(graph, pinned)?;
        self.reusage = reusage;

        // greedy_by_size skips resolved nodes, so they have no entry in `allocations`.
        let device = self.device.clone();
        device.insert_resolved(graph, self);

        for (buffer_id, (layout, dtype)) in allocations.into_iter() {
            self.allocate(buffer_id, layout.shape(), dtype)?;
        }
        Ok(())
    }

    fn insert(&mut self, id: BufferId, buffer: LazyCudaBuffer) -> Result<()> {
        self.buffer_map.insert(id, buffer);
        Ok(())
    }

    fn allocate(&mut self, id: BufferId, shape: &Shape, dtype: DType) -> Result<&LazyCudaBuffer> {
        let buffer = self
            .device
            .allocate_buffer(shape.elem_count() * dtype.size_in_bytes())?;
        self.buffer_map.insert(id, buffer);
        self.get(&id)
    }

    fn get(&self, id: &BufferId) -> Result<&LazyCudaBuffer> {
        let canonical = self.resolve(id);
        self.buffer_map
            .get(canonical)
            .ok_or_else(|| BufferNotFound(*canonical).into())
    }

    fn get_or_allocate(
        &mut self,
        id: BufferId,
        shape: &Shape,
        dtype: DType,
    ) -> Result<&LazyCudaBuffer> {
        let size = shape.elem_count() * dtype.size_in_bytes();
        let buffer = match self.buffer_map.entry(id) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(self.device.allocate_buffer(size)?),
        };
        Ok(buffer)
    }
}

#[derive(Clone)]
struct InlineCustomOp {
    op: CustomOp,
    device: LazyCudaDevice,
}

impl std::fmt::Debug for InlineCustomOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "InlineCustomOp({:?})", self.op)
    }
}

impl LazyCustomFn<LazyCudaBuffer> for InlineCustomOp {
    fn call(
        &self,
        input: &[(&LazyCudaBuffer, &Layout, DType)],
        dst: &LazyCudaBuffer,
    ) -> Result<()> {
        // Each argument sees a view sized to its layout, not the whole shared buffer.
        let args: Vec<_> = input
            .iter()
            .map(|(b, l, d)| Ok((self.device.borrow_for(b, *d, l)?, *l)))
            .collect::<Result<_>>()?;
        let (out, _shape) = match (&self.op, args.as_slice()) {
            (CustomOp::One(op), [(a, a_l)]) => op.cuda_fwd(a, a_l)?,
            (CustomOp::Two(op), [(a, a_l), (b, b_l)]) => op.cuda_fwd(a, a_l, b, b_l)?,
            (CustomOp::Three(op), [(a, a_l), (b, b_l), (c, c_l)]) => {
                op.cuda_fwd(a, a_l, b, b_l, c, c_l)?
            }
            (op, args) => crate::bail!("{op:?} called with {} arguments", args.len()),
        };
        copy_into(self.device.device(), &out, dst)
    }
}

fn install_custom_ops(custom_ops: HashMap<String, CustomOp>, device: &LazyCudaDevice) {
    let mut handlers = device.custom_ops.lock().unwrap();
    for (name, op) in custom_ops.into_iter() {
        let device = device.clone();
        handlers.insert(name, Box::new(InlineCustomOp { op, device }));
    }
}

impl LazyBackend for LazyCudaDevice {
    type BufferType = LazyCudaBuffer;
    type AllocatorType = LazyCudaAllocator;

    fn run(&self, lazy_storage: LazyStorage) -> Result<LazyCudaBuffer> {
        let mut allocator = self.allocator();

        install_custom_ops(lazy_storage.custom_ops(), self);

        self.optimize(&lazy_storage);
        let graph = lazy_storage.execution_order();
        let last_pos = graph.len().saturating_sub(1);

        // Get graph key for cache lookup
        let key = Self::graph_key(&graph);

        let cached_plan = {
            // Get cached plan only if key matches
            let plan_guard = self.plan_cache.lock().unwrap();
            plan_guard.as_ref().filter(|p| p.key == key).cloned()
        };
        let used_cache = if let Some(plan) = cached_plan {
            // Pass 1: for each canonical position, compute the maximum byte size
            // needed across itself and all alias positions that share its buffer.
            let mut canonical_max_bytes: HashMap<usize, usize> = HashMap::new();
            for (pos, node) in graph.iter().enumerate() {
                if let Some(can_pos) = plan.canonical_posisitons[pos] {
                    let needed =
                        node.producer_layout().shape().elem_count() * node.dtype().size_in_bytes();
                    let entry = canonical_max_bytes.entry(can_pos).or_insert(0);
                    if needed > *entry {
                        *entry = needed;
                    }
                }
            }

            // Pass 2: allocate a fresh buffer for each canonical position and
            // share it with alias positions that point to the same canonical.
            let mut canonical_bufs: HashMap<usize, LazyCudaBuffer> = HashMap::new();
            for (pos, node) in graph.iter().enumerate() {
                let Some(cp) = plan.canonical_posisitons[pos] else {
                    continue; // Const / Resolved / output — handled below
                };
                if let Entry::Vacant(e) = canonical_bufs.entry(cp) {
                    e.insert(self.allocate_buffer(canonical_max_bytes[&cp])?);
                }
                let buf = canonical_bufs[&cp].clone();
                allocator.buffer_map.insert(*node.buffer_id(), buf);
            }

            // Resolved nodes (KV-cache tensors etc.) keep their buffers.
            self.insert_resolved(&graph, &mut allocator);

            // Allocate a fresh output buffer unless the output is already Resolved
            // (i.e. this graph has been executed before and its result is cached).
            let output_node = graph.last().unwrap();
            if !output_node.op().resolved() {
                let out_size = output_node.producer_layout().shape().elem_count()
                    * output_node.dtype().size_in_bytes();
                let out_buf = self.allocate_buffer(out_size)?;
                allocator
                    .buffer_map
                    .insert(*output_node.buffer_id(), out_buf);
            }
            true
        } else {
            false
        };

        let pinned = Self::get_pinned_buffers(&graph);
        if !used_cache {
            allocator.initialize(&graph, &pinned)?;
        }

        let result_node = graph.last().unwrap();
        for node in &graph {
            if let Err(e) = self.eval(node, &mut allocator) {
                eprintln!("{}", crate::lazy::graph_to_dot(node));
                Err(e)?
            }
        }

        self.device.synchronize()?;

        // Build the aliasing plan for future fast-path runs. Must happen before
        // node.resolve(), which drops the old Op and may invalidate `graph` refs.
        if !used_cache {
            let buf_id_to_pos: HashMap<BufferId, usize> = graph
                .iter()
                .enumerate()
                .map(|(pos, node)| (*node.buffer_id(), pos))
                .collect();

            let mut canonical_positions = vec![None; graph.len()];
            for (pos, node) in graph.iter().enumerate() {
                if pos == last_pos {
                    continue; // output handled per-run
                }
                if !matches!(node.op(), Op::Resolved(_)) {
                    let canonical_id = allocator.resolve(node.buffer_id());
                    if let Some(&cp) = buf_id_to_pos.get(canonical_id) {
                        canonical_positions[pos] = Some(cp);
                    }
                }
            }
            *self.plan_cache.lock().unwrap() = Some(CachedPlan {
                key,
                canonical_posisitons: canonical_positions,
            });
        }

        // Keep the buffers of externally held nodes and mark the nodes resolved. resolve()
        // drops the old Op, which owns the node's sources; the graph is in topological order,
        // so a dropped source has already been visited.
        let buffer = allocator.get(result_node.buffer_id())?.clone();
        {
            let mut resolved_map = self.resolved.lock().unwrap();
            for node in &graph {
                if !pinned.contains(node.buffer_id()) || matches!(node.op(), Op::Resolved(_)) {
                    continue;
                }
                if let Ok(buf) = allocator.get(node.buffer_id()) {
                    let handle = node.buffer_id_arc().clone();
                    resolved_map.insert(*node.buffer_id(), (buf.clone(), handle));
                    node.resolve();
                }
            }
            // Drop buffers nothing refers to anymore: the map holds the only handle.
            resolved_map.retain(|_, (_, handle)| Arc::strong_count(handle) > 1);
        }

        Ok(buffer)
    }

    fn eval(&self, current: &LazyStorage, allocator: &mut LazyCudaAllocator) -> Result<()> {
        use crate::lazy::Op::*;

        let out = match current.op() {
            Resolved(_) | Sink(_) | Output(_) => None,
            Const(s) => {
                self.eval_const(allocator, s, current.buffer_id())?;
                None
            }
            Affine(a) => {
                let src = self.src(allocator, &a.src)?;
                let mut dst = self.dst(allocator, current)?;
                super::Affine(a.mul, a.add).map(
                    &src.slice,
                    &self.device,
                    current.producer_layout(),
                    &mut dst.as_mut().slice,
                )?;
                None
            }
            Powf(op) => {
                let src = self.src(allocator, op.src())?;
                let mut dst = self.dst(allocator, current)?;
                super::Powf(op.exp()).map(
                    &src.slice,
                    &self.device,
                    op.src().layout(),
                    &mut dst.as_mut().slice,
                )?;
                None
            }
            Elu(op) => {
                let src = self.src(allocator, op.src())?;
                let mut dst = self.dst(allocator, current)?;
                super::Elu(op.alpha()).map(
                    &src.slice,
                    &self.device,
                    op.src().layout(),
                    &mut dst.as_mut().slice,
                )?;
                None
            }
            Cmp(op) => {
                let srcs = op.srcs();
                let lhs = self.src(allocator, srcs[0])?;
                let rhs = self.src(allocator, srcs[1])?;
                let mut dst = self.dst(allocator, current)?;
                super::Cmp(op.op()).map(
                    &lhs.slice,
                    op.lhs_l(),
                    &rhs.slice,
                    op.rhs_l(),
                    &self.device,
                    dst.as_mut(),
                )?;
                None
            }
            Conv1D(op) => {
                let src = self.src(allocator, op.src())?;
                let kernel = self.src(allocator, op.kernel())?;
                Some(src.conv1d(
                    op.src().layout(),
                    &kernel,
                    op.kernel().layout(),
                    op.params(),
                )?)
            }
            ConvTranspose1D(op) => {
                let src = self.src(allocator, op.src())?;
                let kernel = self.src(allocator, op.kernel())?;
                Some(src.conv_transpose1d(
                    op.src().layout(),
                    &kernel,
                    op.kernel().layout(),
                    op.params(),
                )?)
            }
            Conv2D(op) => {
                let src = self.src(allocator, op.src())?;
                let kernel = self.src(allocator, op.kernel())?;
                Some(src.conv2d(
                    op.src().layout(),
                    &kernel,
                    op.kernel().layout(),
                    op.params(),
                )?)
            }
            ConvTranspose2D(op) => {
                let src = self.src(allocator, op.src())?;
                let kernel = self.src(allocator, op.kernel())?;
                Some(src.conv_transpose2d(
                    op.src().layout(),
                    &kernel,
                    op.kernel().layout(),
                    op.params(),
                )?)
            }
            Pool2D(op) => {
                let src = self.src(allocator, op.src())?;
                let l = op.src().layout();
                Some(match op.op() {
                    PoolOp::Avg => src.avg_pool2d(l, op.kernel_size(), op.stride())?,
                    PoolOp::Max => src.max_pool2d(l, op.kernel_size(), op.stride())?,
                })
            }
            UpsampleNearest1D(op) => {
                let src = self.src(allocator, op.src())?;
                Some(src.upsample_nearest1d(op.src().layout(), op.size())?)
            }
            UpsampleNearest2D(op) => {
                let src = self.src(allocator, op.src())?;
                Some(src.upsample_nearest2d(op.src().layout(), op.h(), op.w())?)
            }
            UpsampleBilinear2D(op) => {
                let src = self.src(allocator, op.src())?;
                Some(src.upsample_bilinear2d(
                    op.src().layout(),
                    op.h(),
                    op.w(),
                    op.align_corners(),
                    op.scale_h(),
                    op.scale_w(),
                )?)
            }
            Gather(op) => {
                let src = self.src(allocator, op.src())?;
                let ids = self.src(allocator, op.ids())?;
                let mut dst = self.dst(allocator, current)?;
                super::Gather(&ids, op.ids().layout(), op.dim()).map(
                    &src.slice,
                    &self.device,
                    op.src().layout(),
                    &mut dst.as_mut().slice,
                )?;
                None
            }
            Scatter(op) => {
                let mut dst = self.src(allocator, current)?;
                if let Some(previous) = op.previous() {
                    let previous_storage = self.src(allocator, previous)?;
                    previous_storage.copy_strided_src(dst.as_mut(), 0, previous.layout())?;
                }
                let ids = self.src(allocator, op.ids())?;
                let src = self.src(allocator, op.src())?;
                let (ids_l, src_l) = (op.ids().layout(), op.src().layout());
                if op.add() {
                    dst.as_mut().scatter_add_set(
                        op.layout(),
                        &ids,
                        ids_l,
                        &src,
                        src_l,
                        op.dim(),
                    )?;
                } else {
                    dst.as_mut()
                        .scatter_set(op.layout(), &ids, ids_l, &src, src_l, op.dim())?;
                }
                None
            }
            IndexAdd(op) => {
                let src = self.src(allocator, op.src())?;
                let ids = self.src(allocator, op.ids())?;
                let add = self.src(allocator, op.add())?;
                let mut dst = self.dst(allocator, current)?;
                // The result starts as a contiguous copy of the source, then the rows are
                // added in place.
                let src_l = op.src().layout();
                src.copy_strided_src(dst.as_mut(), 0, src_l)?;
                super::IndexAdd(&ids, op.ids().layout(), op.dim()).map(
                    &mut dst.as_mut().slice,
                    &Layout::contiguous(src_l.shape()),
                    &add.slice,
                    op.add().layout(),
                    &self.device,
                )?;
                None
            }
            Rand(op) => {
                // curand only fills f32 and f64; half types are drawn in f32 and converted.
                let dtype = op.dtype();
                let draw_dtype = match dtype {
                    DType::F16 | DType::BF16 => DType::F32,
                    dtype => dtype,
                };
                let out = match op.kind() {
                    RandKind::Uniform { lo, up } => {
                        self.device.rand_uniform(op.shape(), draw_dtype, lo, up)?
                    }
                    RandKind::Normal { mean, std } => {
                        self.device.rand_normal(op.shape(), draw_dtype, mean, std)?
                    }
                };
                Some(if draw_dtype == dtype {
                    out
                } else {
                    out.to_dtype(&Layout::contiguous(op.shape()), dtype)?
                })
            }
            ToDType(_) => {
                let src = self.src(allocator, current.srcs()[0])?;
                let mut dst = self.dst(allocator, current)?;
                src.to_dtype_into(current.producer_layout(), dst.as_mut())?;
                None
            }
            Unary(op) => {
                let src = op.srcs()[0];
                let src_storage = self.src(allocator, src)?;
                let mut dst = self.dst(allocator, current)?;
                UnaryKernel(op.op()).map(
                    &src_storage.slice,
                    &self.device,
                    src.layout(),
                    &mut dst.as_mut().slice,
                )?;
                None
            }
            Binary(op) => {
                let srcs = op.srcs();
                let lhs = self.src(allocator, srcs[0])?;
                let rhs = self.src(allocator, srcs[1])?;
                let mut dst = self.dst(allocator, current)?;
                BinaryKernel(op.op()).map(
                    &lhs.slice,
                    op.lhs_l(),
                    &rhs.slice,
                    op.rhs_l(),
                    &self.device,
                    &mut dst.as_mut().slice,
                )?;
                None
            }
            Reduce(reduce) => {
                // The reduction layout holds the kept dims followed by the reduced ones, with
                // a zero start offset; the offset of the (possibly narrowed) source applies.
                let reduction_layout = reduce.reduction_layout();
                let layout = Layout::new(
                    reduction_layout.shape().clone(),
                    reduction_layout.stride().to_vec(),
                    reduce.src().layout().start_offset(),
                );
                let rank = layout.dims().len();
                let reduce_dims: Vec<usize> = (rank - reduce.dims().len()..rank).collect();
                let src = self.src(allocator, reduce.src())?;
                let mut dst = self.dst(allocator, current)?;
                super::FastReduce(&reduce_dims, *reduce.op()).map(
                    &src.slice,
                    &self.device,
                    &layout,
                    dst.as_mut(),
                )?;
                None
            }
            WhereCond(wc) => {
                let srcs = wc.srcs();
                let cond = self.src(allocator, srcs[0])?;
                let t = self.src(allocator, srcs[1])?;
                let f = self.src(allocator, srcs[2])?;
                let mut dst = self.dst(allocator, current)?;
                super::WhereCond(&cond, wc.src_l()).map(
                    &t.slice,
                    wc.t_l(),
                    &f.slice,
                    wc.f_l(),
                    &self.device,
                    &mut dst.as_mut().slice,
                )?;
                None
            }
            IndexSelect(is) => {
                let srcs = is.srcs();
                let src = self.src(allocator, srcs[0])?;
                let ids = self.src(allocator, srcs[1])?;
                let mut dst = self.dst(allocator, current)?;
                super::IndexSelect(&ids, is.ids_l(), is.dim()).map(
                    &src.slice,
                    &self.device,
                    is.src_l(),
                    &mut dst.as_mut().slice,
                )?;
                None
            }
            Matmul(op) => {
                let srcs = op.srcs();
                let lhs = self.src(allocator, srcs[0])?;
                let rhs = self.src(allocator, srcs[1])?;
                let mut dst = self.dst(allocator, current)?;
                lhs.matmul_into(&rhs, op.dims(), op.lhs_l(), op.rhs_l(), dst.as_mut())?;
                None
            }
            CopyStridedSrc(copy_strided_src) => {
                let mut dst = self.src(allocator, current)?;
                for copy in copy_strided_src.copies() {
                    if copy.src.shape().elem_count() == 0 {
                        continue;
                    }
                    let src = self.src(allocator, &copy.src)?;
                    src.copy_strided_src(dst.as_mut(), copy.dst_offset, copy.src.layout())?;
                }
                None
            }
            Copy2D(op) => {
                let mut dst = self.src(allocator, current)?;
                for copy in op.copies() {
                    if copy.d1() * copy.d2() == 0 {
                        continue;
                    }
                    let src = self.src(allocator, copy.src())?;
                    src.copy2d(
                        dst.as_mut(),
                        copy.d1(),
                        copy.d2(),
                        copy.src_s(),
                        copy.dst_s(),
                        copy.src_o(),
                        copy.dst_o(),
                    )?;
                }
                None
            }
            ConstSet(scalar) => {
                let layout = current.producer_layout();
                if layout.shape().elem_count() > 0 {
                    let mut dst = self.src(allocator, current)?;
                    dst.as_mut().const_set(*scalar, layout)?;
                }
                None
            }
            CustomOp(custom_op) => {
                let args: Vec<_> = custom_op
                    .args()
                    .iter()
                    .map(|(storage, layout)| {
                        let buffer = allocator.get(storage.buffer_id())?;
                        Ok((buffer, layout, storage.dtype()))
                    })
                    .collect::<Result<_>>()?;
                let dst = allocator.get(current.buffer_id())?;
                // The node's own eager op has its parameters; the registry only knows the
                // instance that registered last under this name.
                if let Some(op) = custom_op.op().eager_op() {
                    let inline = InlineCustomOp {
                        op,
                        device: self.clone(),
                    };
                    inline.call(&args, dst)?;
                    return Ok(());
                }
                let Some(specialized_op) = self.get_specialized_op(custom_op.op()) else {
                    crate::bail!("no cuda implementation for custom op {}", custom_op.name())
                };
                specialized_op.call(&args, dst)?;
                None
            }
            op => crate::bail!("lazy cuda: {op} is not supported"),
        };
        if let Some(out) = out {
            self.store(allocator, current, &out)?;
        }
        Ok(())
    }

    fn allocator(&self) -> LazyCudaAllocator {
        LazyCudaAllocator::new(self.clone())
    }

    fn get_specialized_op(&self, op: &dyn LazyCustomOp) -> Option<Box<CudaCustomFn>> {
        self.custom_ops.lock().unwrap().get(op.name()).cloned()
    }

    fn install_custom_op(
        &mut self,
        op: &dyn LazyCustomOp,
        func: Box<CudaCustomFn>,
    ) -> Option<&CudaCustomFn> {
        self.custom_ops
            .lock()
            .unwrap()
            .insert(op.name().to_string(), func);
        None
    }

    fn inner_precision(op: &Op) -> Option<DType> {
        match op {
            Op::Reduce(_) | Op::Matmul(_) => Some(DType::F32),
            _ => None,
        }
    }
}
