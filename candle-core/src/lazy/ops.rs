use crate::{
    lazy::{custom::LazyCustomOp, LazyStorage},
    op::{CmpOp, ReduceOp},
    DType, Layout, Shape,
};

pub trait LazyOp {
    fn srcs(&self) -> Vec<&LazyStorage>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct Affine {
    pub src: LazyStorage,
    pub mul: f64,
    pub add: f64,
}

impl Affine {
    pub fn new(src: LazyStorage, mul: f64, add: f64) -> Affine {
        Affine { src, mul, add }
    }
}

impl LazyOp for Affine {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Powf {
    src: LazyStorage,
    exp: f64,
}

impl Powf {
    pub fn new(src: LazyStorage, exp: f64) -> Powf {
        Powf { src, exp }
    }

    pub fn src(&self) -> &LazyStorage {
        &self.src
    }

    pub fn exp(&self) -> f64 {
        self.exp
    }
}

impl LazyOp for Powf {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Elu {
    src: LazyStorage,
    alpha: f64,
}

impl Elu {
    pub fn new(src: LazyStorage, alpha: f64) -> Elu {
        Elu { src, alpha }
    }

    pub fn src(&self) -> &LazyStorage {
        &self.src
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }
}

impl LazyOp for Elu {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Reduce {
    src: LazyStorage,
    reduce_op: ReduceOp,
    dims: Vec<usize>,
    reduction_layout: Layout,
    count: usize,
}

impl Reduce {
    pub fn new(
        src: LazyStorage,
        reduce_op: ReduceOp,
        dims: Vec<usize>,
        reduction_layout: Layout,
        count: usize,
    ) -> Self {
        Self {
            src,
            reduce_op,
            dims,
            reduction_layout,
            count,
        }
    }

    pub fn src(&self) -> &LazyStorage {
        &self.src
    }

    pub fn op(&self) -> &ReduceOp {
        &self.reduce_op
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn reduction_layout(&self) -> &Layout {
        &self.reduction_layout
    }

    pub fn count(&self) -> usize {
        self.count
    }
}

impl LazyOp for Reduce {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Cmp {
    lhs: LazyStorage,
    rhs: LazyStorage,
    cmp_op: CmpOp,
}

impl Cmp {
    pub fn new(lhs: LazyStorage, rhs: LazyStorage, cmp_op: CmpOp) -> Self {
        Self { lhs, rhs, cmp_op }
    }

    pub fn op(&self) -> CmpOp {
        self.cmp_op
    }

    pub fn lhs_l(&self) -> &Layout {
        self.lhs.layout()
    }

    pub fn rhs_l(&self) -> &Layout {
        self.rhs.layout()
    }
}

impl LazyOp for Cmp {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.lhs, &self.rhs]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToDType {
    src: LazyStorage,
    pub dtype: DType,
}

impl ToDType {
    pub fn new(src: LazyStorage, dtype: DType) -> Self {
        Self { src, dtype }
    }
}

impl LazyOp for ToDType {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Unary {
    src: LazyStorage,
    op: &'static str,
}

impl Unary {
    pub fn new(src: LazyStorage, op: &'static str) -> Self {
        Self { src, op }
    }

    pub fn op(&self) -> &'static str {
        self.op
    }
}

impl LazyOp for Unary {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Binary {
    lhs: LazyStorage,
    rhs: LazyStorage,
    op: &'static str,
}

impl Binary {
    pub fn new(lhs: LazyStorage, rhs: LazyStorage, op: &'static str) -> Self {
        Self { lhs, rhs, op }
    }

    pub fn op(&self) -> &'static str {
        self.op
    }

    pub fn lhs_l(&self) -> &Layout {
        self.lhs.layout()
    }

    pub fn rhs_l(&self) -> &Layout {
        self.rhs.layout()
    }
}

impl LazyOp for Binary {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.lhs, &self.rhs]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WhereCond {
    src: LazyStorage,
    t: LazyStorage,
    f: LazyStorage,
}
impl WhereCond {
    pub fn new(src: LazyStorage, t: LazyStorage, f: LazyStorage) -> Self {
        Self { src, t, f }
    }

    pub fn src_l(&self) -> &Layout {
        self.src.layout()
    }

    pub fn t_l(&self) -> &Layout {
        self.t.layout()
    }

    pub fn f_l(&self) -> &Layout {
        self.f.layout()
    }
}

impl LazyOp for WhereCond {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src, &self.t, &self.f]
    }
}

/// A convolution of any kind: the input and kernel views plus the eager parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct Conv<P> {
    src: LazyStorage,
    kernel: LazyStorage,
    params: P,
}

impl<P> Conv<P> {
    pub fn new(src: LazyStorage, kernel: LazyStorage, params: P) -> Self {
        Self {
            src,
            kernel,
            params,
        }
    }

    pub fn src(&self) -> &LazyStorage {
        &self.src
    }

    pub fn kernel(&self) -> &LazyStorage {
        &self.kernel
    }

    pub fn params(&self) -> &P {
        &self.params
    }
}

impl<P> LazyOp for Conv<P> {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src, &self.kernel]
    }
}

pub type Conv1D = Conv<crate::conv::ParamsConv1D>;
pub type ConvTranspose1D = Conv<crate::conv::ParamsConvTranspose1D>;
pub type Conv2D = Conv<crate::conv::ParamsConv2D>;
pub type ConvTranspose2D = Conv<crate::conv::ParamsConvTranspose2D>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolOp {
    Avg,
    Max,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Pool2D {
    src: LazyStorage,
    kernel_size: (usize, usize),
    stride: (usize, usize),
    op: PoolOp,
}

impl Pool2D {
    pub fn new(
        src: LazyStorage,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        op: PoolOp,
    ) -> Self {
        Self {
            src,
            kernel_size,
            stride,
            op,
        }
    }

    pub fn src(&self) -> &LazyStorage {
        &self.src
    }

    pub fn kernel_size(&self) -> (usize, usize) {
        self.kernel_size
    }

    pub fn stride(&self) -> (usize, usize) {
        self.stride
    }

    pub fn op(&self) -> PoolOp {
        self.op
    }
}

impl LazyOp for Pool2D {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct UpsampleNearest1D {
    src: LazyStorage,
    size: usize,
}

impl UpsampleNearest1D {
    pub fn new(src: LazyStorage, size: usize) -> Self {
        Self { src, size }
    }

    pub fn src(&self) -> &LazyStorage {
        &self.src
    }

    pub fn size(&self) -> usize {
        self.size
    }
}

impl LazyOp for UpsampleNearest1D {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct UpsampleNearest2D {
    src: LazyStorage,
    h: usize,
    w: usize,
}

impl UpsampleNearest2D {
    pub fn new(src: LazyStorage, h: usize, w: usize) -> Self {
        Self { src, h, w }
    }

    pub fn src(&self) -> &LazyStorage {
        &self.src
    }

    pub fn h(&self) -> usize {
        self.h
    }

    pub fn w(&self) -> usize {
        self.w
    }
}

impl LazyOp for UpsampleNearest2D {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct UpsampleBilinear2D {
    src: LazyStorage,
    h: usize,
    w: usize,
    align_corners: bool,
    scale_h: Option<f64>,
    scale_w: Option<f64>,
}

impl UpsampleBilinear2D {
    pub fn new(
        src: LazyStorage,
        h: usize,
        w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Self {
        Self {
            src,
            h,
            w,
            align_corners,
            scale_h,
            scale_w,
        }
    }

    pub fn src(&self) -> &LazyStorage {
        &self.src
    }

    pub fn h(&self) -> usize {
        self.h
    }

    pub fn w(&self) -> usize {
        self.w
    }

    pub fn align_corners(&self) -> bool {
        self.align_corners
    }

    pub fn scale_h(&self) -> Option<f64> {
        self.scale_h
    }

    pub fn scale_w(&self) -> Option<f64> {
        self.scale_w
    }
}

impl LazyOp for UpsampleBilinear2D {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gather {
    src: LazyStorage,
    ids: LazyStorage,
    dim: usize,
}

impl Gather {
    pub fn new(src: LazyStorage, ids: LazyStorage, dim: usize) -> Self {
        Self { src, ids, dim }
    }

    pub fn src(&self) -> &LazyStorage {
        &self.src
    }

    pub fn ids(&self) -> &LazyStorage {
        &self.ids
    }

    pub fn dim(&self) -> usize {
        self.dim
    }
}

impl LazyOp for Gather {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src, &self.ids]
    }
}

/// An in-place scatter into the node's buffer. `previous` holds what the buffer contained
/// before the write and is copied in first, see `LazyStorage::scatter_into`.
#[derive(Debug, Clone, PartialEq)]
pub struct Scatter {
    previous: Option<LazyStorage>,
    layout: Layout,
    ids: LazyStorage,
    src: LazyStorage,
    dim: usize,
    add: bool,
}

impl Scatter {
    pub fn new(
        previous: Option<LazyStorage>,
        layout: Layout,
        ids: LazyStorage,
        src: LazyStorage,
        dim: usize,
        add: bool,
    ) -> Self {
        Self {
            previous,
            layout,
            ids,
            src,
            dim,
            add,
        }
    }

    pub fn previous(&self) -> Option<&LazyStorage> {
        self.previous.as_ref()
    }

    /// Layout of the destination as seen by the caller.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn ids(&self) -> &LazyStorage {
        &self.ids
    }

    pub fn src(&self) -> &LazyStorage {
        &self.src
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// `true` for scatter-add, `false` for scatter-set.
    pub fn add(&self) -> bool {
        self.add
    }
}

impl LazyOp for Scatter {
    fn srcs(&self) -> Vec<&LazyStorage> {
        let mut srcs = Vec::with_capacity(3);
        if let Some(previous) = &self.previous {
            srcs.push(previous);
        }
        srcs.push(&self.ids);
        srcs.push(&self.src);
        srcs
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct IndexAdd {
    src: LazyStorage,
    ids: LazyStorage,
    add: LazyStorage,
    dim: usize,
}

impl IndexAdd {
    pub fn new(src: LazyStorage, ids: LazyStorage, add: LazyStorage, dim: usize) -> Self {
        Self { src, ids, add, dim }
    }

    pub fn src(&self) -> &LazyStorage {
        &self.src
    }

    pub fn ids(&self) -> &LazyStorage {
        &self.ids
    }

    /// The values added at the indexed positions.
    pub fn add(&self) -> &LazyStorage {
        &self.add
    }

    pub fn dim(&self) -> usize {
        self.dim
    }
}

impl LazyOp for IndexAdd {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src, &self.ids, &self.add]
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RandKind {
    Uniform { lo: f64, up: f64 },
    Normal { mean: f64, std: f64 },
}

/// Random values drawn by the backend device when the node is evaluated.
#[derive(Debug, Clone, PartialEq)]
pub struct Rand {
    shape: Shape,
    dtype: DType,
    kind: RandKind,
}

impl Rand {
    pub fn new(shape: Shape, dtype: DType, kind: RandKind) -> Self {
        Self { shape, dtype, kind }
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn kind(&self) -> RandKind {
        self.kind
    }
}

impl LazyOp for Rand {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct IndexSelect {
    src: LazyStorage,
    ids: LazyStorage,
    dim: usize,
}
impl IndexSelect {
    pub fn new(src: LazyStorage, ids: LazyStorage, dim: usize) -> Self {
        Self { src, ids, dim }
    }

    pub fn src_l(&self) -> &Layout {
        self.src.layout()
    }

    pub fn ids_l(&self) -> &Layout {
        self.ids.layout()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }
}

impl LazyOp for IndexSelect {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src, &self.ids]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Matmul {
    lhs: LazyStorage,
    rhs: LazyStorage,
    b: usize,
    m: usize,
    n: usize,
    k: usize,
}
impl Matmul {
    pub fn new(
        lhs: LazyStorage,
        rhs: LazyStorage,
        (b, m, n, k): (usize, usize, usize, usize),
    ) -> Self {
        Self {
            lhs,
            rhs,
            b,
            m,
            n,
            k,
        }
    }

    pub fn lhs_l(&self) -> &Layout {
        self.lhs.layout()
    }

    pub fn rhs_l(&self) -> &Layout {
        self.rhs.layout()
    }

    pub fn dims(&self) -> (usize, usize, usize, usize) {
        (self.b, self.m, self.n, self.k)
    }
}

impl LazyOp for Matmul {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.lhs, &self.rhs]
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SingleCopyStridedSrc {
    pub src: LazyStorage,
    pub dst_offset: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CopyStridedSrc {
    copies: Vec<SingleCopyStridedSrc>,
}

impl CopyStridedSrc {
    pub fn new(src: LazyStorage, dst_offset: usize) -> Self {
        Self {
            copies: vec![SingleCopyStridedSrc { src, dst_offset }],
        }
    }

    pub fn add(&mut self, src: LazyStorage, dst_offset: usize) {
        self.copies.push(SingleCopyStridedSrc { src, dst_offset });
    }

    pub fn copies(&self) -> &[SingleCopyStridedSrc] {
        &self.copies
    }
}

impl LazyOp for CopyStridedSrc {
    fn srcs(&self) -> Vec<&LazyStorage> {
        self.copies.iter().map(|c| &c.src).collect()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SingleCopy2D {
    src: LazyStorage,
    d1: usize,
    d2: usize,
    src_s: usize,
    dst_s: usize,
    src_o: usize,
    dst_o: usize,
}

impl SingleCopy2D {
    pub fn new(
        src: LazyStorage,
        d1: usize,
        d2: usize,
        src_s: usize,
        dst_s: usize,
        src_o: usize,
        dst_o: usize,
    ) -> Self {
        Self {
            src,
            d1,
            d2,
            src_s,
            dst_s,
            src_o,
            dst_o,
        }
    }

    pub fn d1(&self) -> usize {
        self.d1
    }

    pub fn d2(&self) -> usize {
        self.d2
    }

    pub fn src_s(&self) -> usize {
        self.src_s
    }

    pub fn dst_s(&self) -> usize {
        self.dst_s
    }

    pub fn src_o(&self) -> usize {
        self.src_o
    }

    pub fn dst_o(&self) -> usize {
        self.dst_o
    }

    pub(crate) fn src(&self) -> &LazyStorage {
        &self.src
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Copy2D {
    copies: Vec<SingleCopy2D>,
}

impl Copy2D {
    pub fn new(copies: Vec<SingleCopy2D>) -> Self {
        Self { copies }
    }
    pub fn add(&mut self, copy2d: SingleCopy2D) {
        self.copies.push(copy2d);
    }

    pub fn copies(&self) -> &[SingleCopy2D] {
        &self.copies
    }
}

impl LazyOp for Copy2D {
    fn srcs(&self) -> Vec<&LazyStorage> {
        self.copies.iter().map(|c| &c.src).collect()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Sink {
    srcs: Vec<LazyStorage>,
}

impl Sink {
    pub fn new(srcs: Vec<LazyStorage>) -> Self {
        Self { srcs }
    }

    pub fn add(&mut self, src: LazyStorage) {
        self.srcs.push(src);
    }
}

impl LazyOp for Sink {
    fn srcs(&self) -> Vec<&LazyStorage> {
        self.srcs.iter().collect()
    }
}

#[derive(Debug, Clone)]
pub struct CustomOpContainer {
    args: Vec<(LazyStorage, Layout)>,
    op: Box<dyn LazyCustomOp>,
}

impl PartialEq for CustomOpContainer {
    fn eq(&self, other: &Self) -> bool {
        self.args == other.args && self.op.name() == other.op.name()
    }
}

impl LazyOp for CustomOpContainer {
    fn srcs(&self) -> Vec<&LazyStorage> {
        self.args.iter().map(|(b, _)| b).collect()
    }
}

impl CustomOpContainer {
    pub fn new(args: Vec<(LazyStorage, Layout)>, op: Box<dyn LazyCustomOp>) -> CustomOpContainer {
        CustomOpContainer { args, op }
    }

    pub fn args(&self) -> &[(LazyStorage, Layout)] {
        &self.args
    }

    pub fn op(&self) -> &dyn LazyCustomOp {
        &*self.op
    }

    pub fn name(&self) -> &'static str {
        self.op.name()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    src: LazyStorage,
}

impl Output {
    pub fn new(src: LazyStorage) -> Self {
        Self { src }
    }
}

impl LazyOp for Output {
    fn srcs(&self) -> Vec<&LazyStorage> {
        vec![&self.src]
    }
}
