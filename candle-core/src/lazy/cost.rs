//! Cost trace of a recorded lazy graph.
//!
//! [`trace`] walks the graph behind a lazy tensor in execution order and describes every
//! node: the kind of op, its output and input shapes, the floating point operations it
//! performs and the bytes it reads and writes. It also runs the buffer planner on the graph
//! to report the planned device footprint and the live peak, which is the memory a perfect
//! planner would need.
//!
//! The trace is the model map: nothing has to be written per architecture, because the
//! graph already lists every kernel the model will run with its exact shapes. A profile of
//! a machine (achieved matmul throughput per shape, memory bandwidth, launch latency) turns
//! the trace into a predicted step time; the footprint gives predicted memory.
//!
//! Conventions:
//! - FLOPs count a multiply-add as two operations for matmul and convolution, and one
//!   operation per output element for everything else. Transcendental ops are counted as
//!   one; they are memory bound on every device, so their count never prices anything.
//! - `bytes_read` uses the distinct elements an input view addresses, so a broadcast
//!   operand (stride zero) counts once. The logical element count of the view is kept in
//!   [`TensorDesc::view_elems`] for callers that want the other convention.
//! - `bytes_written` is the producer layout of the node, which is the full buffer the
//!   kernel fills even when the graph reached the node through a narrowed view.
//! - A custom op is opaque. When the node carries a fallback graph (candle-nn attaches the
//!   generic implementation), the fallback is traced and its totals are reported as an
//!   estimate of the custom kernel's work.
//!
//! Take the trace before the tensor is read back: evaluation swaps held nodes to
//! `Op::Resolved`, after which the graph only contains the final read.

use super::{
    calculate_usage_records, greedy_by_size, pinned_buffers, BufferId, LazyStorage, NodeId, Op,
};
use crate::backend::BackendStorage;
use crate::{DType, Layout, Result, Tensor};
use std::collections::{BTreeMap, HashSet};
use std::fmt::{Display, Write as _};

/// Coarse classification of a node, used for aggregation and for picking the performance
/// table that prices it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OpKind {
    /// Inputs that already exist: constants to upload, resolved buffers, uninitialised
    /// buffers, and the bookkeeping nodes (sink, output).
    Leaf,
    Matmul,
    Conv,
    Reduce,
    Unary,
    Binary,
    Affine,
    Cmp,
    ToDType,
    WhereCond,
    /// gather, scatter, index_select, index_add
    Index,
    /// strided and 2-D copies (cat, slice_set, contiguous)
    Copy,
    Pool,
    Upsample,
    Rand,
    /// const_set
    Fill,
    Custom,
    Other,
}

impl OpKind {
    pub fn as_str(self) -> &'static str {
        match self {
            OpKind::Leaf => "leaf",
            OpKind::Matmul => "matmul",
            OpKind::Conv => "conv",
            OpKind::Reduce => "reduce",
            OpKind::Unary => "unary",
            OpKind::Binary => "binary",
            OpKind::Affine => "affine",
            OpKind::Cmp => "cmp",
            OpKind::ToDType => "to_dtype",
            OpKind::WhereCond => "where_cond",
            OpKind::Index => "index",
            OpKind::Copy => "copy",
            OpKind::Pool => "pool",
            OpKind::Upsample => "upsample",
            OpKind::Rand => "rand",
            OpKind::Fill => "fill",
            OpKind::Custom => "custom",
            OpKind::Other => "other",
        }
    }

    /// Whether nodes of this kind launch work on the device.
    pub fn is_compute(self) -> bool {
        !matches!(self, OpKind::Leaf | OpKind::Other)
    }
}

impl Display for OpKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Shape, dtype and addressing of one tensor view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDesc {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub contiguous: bool,
    /// Logical number of elements in the view.
    pub view_elems: usize,
    /// Distinct elements the view addresses; broadcast dimensions count once.
    pub real_elems: usize,
    /// `real_elems` times the dtype size.
    pub bytes: u64,
}

impl TensorDesc {
    pub fn from_layout(layout: &Layout, dtype: DType) -> Self {
        let view_elems = layout.shape().elem_count();
        let real_elems = real_elems(layout);
        Self {
            shape: layout.dims().to_vec(),
            dtype,
            contiguous: layout.is_contiguous(),
            view_elems,
            real_elems,
            bytes: real_elems as u64 * dtype.size_in_bytes() as u64,
        }
    }
}

/// Distinct elements addressed by a layout: dimensions with stride zero are broadcast and
/// count once.
fn real_elems(layout: &Layout) -> usize {
    layout
        .dims()
        .iter()
        .zip(layout.stride().iter())
        .map(|(&d, &s)| if s == 0 { 1.min(d) } else { d })
        .product()
}

fn layout_bytes(layout: &Layout, dtype: DType) -> u64 {
    layout.shape().elem_count() as u64 * dtype.size_in_bytes() as u64
}

/// Work of the generic implementation attached to a custom op node.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FallbackEstimate {
    pub nodes: usize,
    pub flops: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
}

/// One node of the graph.
#[derive(Debug, Clone)]
pub struct OpRecord {
    /// Position in execution order.
    pub position: usize,
    pub node: NodeId,
    pub buffer: BufferId,
    pub kind: OpKind,
    /// `Display` of the op, for example `Binary(badd)`.
    pub op: String,
    /// Kind specific parameters, for example `b=12 m=128 n=128 k=64`.
    pub detail: String,
    pub output: TensorDesc,
    pub inputs: Vec<TensorDesc>,
    pub flops: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    /// Host to device bytes for a constant that has not been uploaded yet.
    pub upload_bytes: u64,
    /// The work numbers come from a fallback graph, not from the kernel itself.
    pub estimate: bool,
    pub fallback: Option<FallbackEstimate>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KindTotals {
    pub count: usize,
    pub flops: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
}

/// The trace of one graph.
#[derive(Debug, Clone)]
pub struct GraphTrace {
    pub records: Vec<OpRecord>,
    pub node_count: usize,
    /// Nodes that launch work on the device.
    pub compute_nodes: usize,
    /// Bytes of resolved leaves: buffers that already live on the device (weights and
    /// earlier results) and are not part of the plan.
    pub resident_bytes: u64,
    /// Bytes of constants the run uploads from the host.
    pub upload_bytes: u64,
    /// Sum of the buffers `greedy_by_size` allocates for this graph; buffers live for the
    /// whole run, so this is the device memory the run adds on top of `resident_bytes`.
    pub footprint_bytes: u64,
    /// Largest sum of simultaneously live buffers over the execution order, which is the
    /// lower bound a planner could reach.
    pub live_peak_bytes: u64,
    pub by_kind: BTreeMap<OpKind, KindTotals>,
}

impl GraphTrace {
    pub fn total_flops(&self) -> u64 {
        self.records.iter().map(|r| r.flops).sum()
    }

    /// Bytes read plus bytes written over all nodes.
    pub fn total_bytes(&self) -> u64 {
        self.records
            .iter()
            .map(|r| r.bytes_read + r.bytes_written)
            .sum()
    }

    /// The records of this trace whose nodes are not in `earlier`.
    ///
    /// Tracing a partial forward and the full forward, then subtracting, attributes work to
    /// the part of the model recorded in between. Memory numbers are kept from `self`.
    pub fn subtract(&self, earlier: &GraphTrace) -> GraphTrace {
        let seen: HashSet<NodeId> = earlier.records.iter().map(|r| r.node).collect();
        let records: Vec<OpRecord> = self
            .records
            .iter()
            .filter(|r| !seen.contains(&r.node))
            .cloned()
            .collect();
        let mut out = GraphTrace {
            records,
            node_count: 0,
            compute_nodes: 0,
            resident_bytes: self.resident_bytes,
            upload_bytes: 0,
            footprint_bytes: self.footprint_bytes,
            live_peak_bytes: self.live_peak_bytes,
            by_kind: BTreeMap::new(),
        };
        out.aggregate();
        out
    }

    fn aggregate(&mut self) {
        self.node_count = self.records.len();
        self.compute_nodes = self.records.iter().filter(|r| r.kind.is_compute()).count();
        self.upload_bytes = self.records.iter().map(|r| r.upload_bytes).sum();
        self.by_kind.clear();
        for r in &self.records {
            let t = self.by_kind.entry(r.kind).or_default();
            t.count += 1;
            t.flops += r.flops;
            t.bytes_read += r.bytes_read;
            t.bytes_written += r.bytes_written;
        }
    }

    /// One line per record with a header row.
    pub fn to_csv(&self) -> String {
        let mut s = String::from(
            "position,node,buffer,kind,op,detail,out_shape,out_dtype,in_shapes,in_contiguous,\
             flops,bytes_read,bytes_written,upload_bytes,estimate,fb_nodes,fb_flops,fb_bytes_read,fb_bytes_written\n",
        );
        for r in &self.records {
            let in_shapes = r
                .inputs
                .iter()
                .map(|d| format!("{:?}", d.shape))
                .collect::<Vec<_>>()
                .join(";");
            let in_contig = r
                .inputs
                .iter()
                .map(|d| if d.contiguous { "1" } else { "0" })
                .collect::<Vec<_>>()
                .join(";");
            let fb = r.fallback.clone().unwrap_or_default();
            let _ = writeln!(
                s,
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                r.position,
                r.node.index(),
                r.buffer.inner(),
                r.kind,
                csv_field(&r.op),
                csv_field(&r.detail),
                csv_field(&format!("{:?}", r.output.shape)),
                r.output.dtype.as_str(),
                csv_field(&in_shapes),
                in_contig,
                r.flops,
                r.bytes_read,
                r.bytes_written,
                r.upload_bytes,
                r.estimate as u8,
                fb.nodes,
                fb.flops,
                fb.bytes_read,
                fb.bytes_written,
            );
        }
        s
    }

    /// The whole trace as a JSON document.
    pub fn to_json(&self) -> String {
        let mut s = String::new();
        let _ = write!(
            s,
            "{{\"schema\":1,\"node_count\":{},\"compute_nodes\":{},\"resident_bytes\":{},\
             \"upload_bytes\":{},\"footprint_bytes\":{},\"live_peak_bytes\":{},\"by_kind\":{{",
            self.node_count,
            self.compute_nodes,
            self.resident_bytes,
            self.upload_bytes,
            self.footprint_bytes,
            self.live_peak_bytes
        );
        for (i, (kind, t)) in self.by_kind.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "\"{}\":{{\"count\":{},\"flops\":{},\"bytes_read\":{},\"bytes_written\":{}}}",
                kind, t.count, t.flops, t.bytes_read, t.bytes_written
            );
        }
        s.push_str("},\"records\":[");
        for (i, r) in self.records.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"position\":{},\"node\":{},\"buffer\":{},\"kind\":\"{}\",\"op\":{},\"detail\":{},\
                 \"output\":{},\"inputs\":[",
                r.position,
                r.node.index(),
                r.buffer.inner(),
                r.kind,
                json_str(&r.op),
                json_str(&r.detail),
                desc_json(&r.output)
            );
            for (j, d) in r.inputs.iter().enumerate() {
                if j > 0 {
                    s.push(',');
                }
                s.push_str(&desc_json(d));
            }
            let _ = write!(
                s,
                "],\"flops\":{},\"bytes_read\":{},\"bytes_written\":{},\"upload_bytes\":{},\"estimate\":{},\"fallback\":",
                r.flops, r.bytes_read, r.bytes_written, r.upload_bytes, r.estimate
            );
            match &r.fallback {
                Some(fb) => {
                    let _ = write!(
                        s,
                        "{{\"nodes\":{},\"flops\":{},\"bytes_read\":{},\"bytes_written\":{}}}",
                        fb.nodes, fb.flops, fb.bytes_read, fb.bytes_written
                    );
                }
                None => s.push_str("null"),
            }
            s.push('}');
        }
        s.push_str("]}");
        s
    }
}

fn desc_json(d: &TensorDesc) -> String {
    format!(
        "{{\"shape\":{:?},\"dtype\":\"{}\",\"contiguous\":{},\"view_elems\":{},\"real_elems\":{},\"bytes\":{}}}",
        d.shape,
        d.dtype.as_str(),
        d.contiguous,
        d.view_elems,
        d.real_elems,
        d.bytes
    )
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

impl Display for GraphTrace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "{:>5} {:<10} {:<28} {:<24} {:<8} {:>14} {:>12} {:>12}",
            "pos", "kind", "op", "out_shape", "dtype", "flops", "read", "written"
        )?;
        for r in &self.records {
            let shape = format!("{:?}", r.output.shape);
            writeln!(
                f,
                "{:>5} {:<10} {:<28} {:<24} {:<8} {:>14} {:>12} {:>12}{}",
                r.position,
                r.kind,
                truncate(&r.op, 28),
                truncate(&shape, 24),
                r.output.dtype.as_str(),
                r.flops,
                r.bytes_read,
                r.bytes_written,
                if r.estimate { " est" } else { "" }
            )?;
        }
        writeln!(f)?;
        writeln!(
            f,
            "{:<10} {:>6} {:>16} {:>14} {:>14}",
            "kind", "count", "flops", "read", "written"
        )?;
        for (kind, t) in &self.by_kind {
            writeln!(
                f,
                "{:<10} {:>6} {:>16} {:>14} {:>14}",
                kind, t.count, t.flops, t.bytes_read, t.bytes_written
            )?;
        }
        writeln!(f)?;
        writeln!(
            f,
            "nodes {} (compute {}), total flops {}, total bytes {}",
            self.node_count,
            self.compute_nodes,
            self.total_flops(),
            self.total_bytes()
        )?;
        writeln!(
            f,
            "resident {:.2} MiB, upload {:.2} MiB, planned footprint {:.2} MiB, live peak {:.2} MiB",
            mib(self.resident_bytes),
            mib(self.upload_bytes),
            mib(self.footprint_bytes),
            mib(self.live_peak_bytes)
        )
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let cut: String = s.chars().take(n.saturating_sub(2)).collect();
        format!("{cut}..")
    }
}

/// Trace the graph behind a tensor on the lazy device.
pub fn trace(t: &Tensor) -> Result<GraphTrace> {
    let (storage, _layout) = t.storage_and_layout();
    match &*storage {
        crate::Storage::Lazy(lazy) => trace_storage(lazy),
        _ => crate::bail!(
            "lazy_trace needs a tensor on the lazy device, got {:?}",
            t.device()
        ),
    }
}

impl Tensor {
    /// Cost trace of the lazy graph that produces this tensor. See [`trace`].
    pub fn lazy_trace(&self) -> Result<GraphTrace> {
        trace(self)
    }
}

/// Trace the graph rooted at a lazy storage.
pub fn trace_storage(root: &LazyStorage) -> Result<GraphTrace> {
    let graph = root.execution_order();
    let main_ids: HashSet<NodeId> = graph.iter().map(|n| n.id()).collect();

    let mut records = Vec::with_capacity(graph.len());
    for (position, node) in graph.iter().enumerate() {
        let mut record = describe(node, position);
        if let Op::CustomOp(container) = node.op() {
            if let Some(fallback) = node.custom_op_fallbacks.get(container.name()) {
                let fb = fallback.execution_order();
                let mut est = FallbackEstimate::default();
                for (i, n) in fb.iter().enumerate() {
                    if main_ids.contains(&n.id()) {
                        continue;
                    }
                    let r = describe(n, i);
                    if r.kind.is_compute() {
                        est.nodes += 1;
                    }
                    est.flops += r.flops;
                    est.bytes_read += r.bytes_read;
                    est.bytes_written += r.bytes_written;
                }
                record.flops = est.flops;
                record.estimate = true;
                record.fallback = Some(est);
            }
        }
        records.push(record);
    }

    let pinned = pinned_buffers(&graph);
    let plan = greedy_by_size(&graph, &pinned)?;
    let footprint_bytes = plan
        .allocations
        .values()
        .map(|(layout, dtype)| layout_bytes(layout, *dtype))
        .sum();
    let resident_bytes = graph
        .iter()
        .filter(|n| n.op().resolved())
        .map(|n| layout_bytes(n.producer_layout(), n.dtype()))
        .sum();

    let mut out = GraphTrace {
        records,
        node_count: 0,
        compute_nodes: 0,
        resident_bytes,
        upload_bytes: 0,
        footprint_bytes,
        live_peak_bytes: live_peak(&graph),
        by_kind: BTreeMap::new(),
    };
    out.aggregate();
    Ok(out)
}

/// Largest sum of live buffers over the execution order. A buffer is live from the position
/// that produces it to the position that last consumes it; the root is live at the end.
fn live_peak(graph: &[&LazyStorage]) -> u64 {
    let n = graph.len();
    if n == 0 {
        return 0;
    }
    let mut delta = vec![0i128; n + 1];
    for record in calculate_usage_records(graph).values() {
        let Some(producer) = record.producer else {
            continue;
        };
        let size = layout_bytes(&record.layout, record.dtype) as i128;
        delta[producer] += size;
        delta[record.last_consumer + 1] -= size;
    }
    let root = graph[n - 1];
    if !root.op().resolved() {
        delta[n - 1] += layout_bytes(root.producer_layout(), root.dtype()) as i128;
    }
    let mut live = 0i128;
    let mut peak = 0i128;
    for d in delta.iter().take(n) {
        live += d;
        peak = peak.max(live);
    }
    peak.max(0) as u64
}

fn describe(node: &LazyStorage, position: usize) -> OpRecord {
    let op = node.op();
    let output = TensorDesc::from_layout(node.producer_layout(), node.dtype());
    let inputs: Vec<TensorDesc> = op
        .srcs()
        .iter()
        .map(|s| TensorDesc::from_layout(s.layout(), s.dtype()))
        .collect();
    let input_bytes: u64 = inputs.iter().map(|d| d.bytes).sum();
    let n = output.view_elems as u64;
    let out_bytes = n * node.dtype().size_in_bytes() as u64;

    let mut record = OpRecord {
        position,
        node: node.id(),
        buffer: *node.buffer_id(),
        kind: OpKind::Other,
        op: op.to_string(),
        detail: String::new(),
        output,
        inputs,
        flops: 0,
        bytes_read: input_bytes,
        bytes_written: out_bytes,
        upload_bytes: 0,
        estimate: false,
        fallback: None,
    };

    match op {
        Op::Uninit | Op::Resolved(_) | Op::ToCpu | Op::Aggregate | Op::Sink(_) | Op::Output(_) => {
            record.kind = OpKind::Leaf;
            record.bytes_read = 0;
            record.bytes_written = 0;
        }
        Op::Const(_) => {
            record.kind = OpKind::Leaf;
            record.bytes_read = 0;
            record.bytes_written = 0;
            record.upload_bytes = out_bytes;
        }
        Op::ConstSet(_) => record.kind = OpKind::Fill,
        Op::Rand(r) => {
            record.kind = OpKind::Rand;
            record.detail = format!("{:?}", r.kind());
        }
        Op::Affine(a) => {
            record.kind = OpKind::Affine;
            record.flops = 2 * n;
            record.detail = format!("mul={} add={}", a.mul, a.add);
        }
        Op::Powf(p) => {
            record.kind = OpKind::Unary;
            record.flops = n;
            record.detail = format!("powf exp={}", p.exp());
        }
        Op::Elu(e) => {
            record.kind = OpKind::Unary;
            record.flops = 2 * n;
            record.detail = format!("elu alpha={}", e.alpha());
        }
        Op::Unary(u) => {
            record.kind = OpKind::Unary;
            record.flops = n;
            record.detail = u.op().to_string();
        }
        Op::Binary(b) => {
            record.kind = OpKind::Binary;
            record.flops = n;
            record.detail = b.op().to_string();
        }
        Op::Cmp(c) => {
            record.kind = OpKind::Cmp;
            record.flops = n;
            record.detail = format!("{:?}", c.op());
        }
        Op::WhereCond(_) => {
            record.kind = OpKind::WhereCond;
            record.flops = n;
        }
        Op::ToDType(t) => {
            record.kind = OpKind::ToDType;
            let from = record
                .inputs
                .first()
                .map(|d| d.dtype.as_str())
                .unwrap_or("?");
            record.detail = format!("{} -> {}", from, t.dtype.as_str());
        }
        Op::Reduce(r) => {
            record.kind = OpKind::Reduce;
            record.flops = r.reduction_layout().shape().elem_count() as u64;
            record.bytes_written = r.count() as u64 * node.dtype().size_in_bytes() as u64;
            record.detail = format!("{} dims={:?}", r.op().name(), r.dims());
        }
        Op::Matmul(m) => {
            let (b, mm, nn, k) = m.dims();
            record.kind = OpKind::Matmul;
            record.flops = 2 * (b * mm * nn * k) as u64;
            record.bytes_written = (b * mm * nn) as u64 * node.dtype().size_in_bytes() as u64;
            record.detail = format!("b={b} m={mm} n={nn} k={k}");
        }
        Op::Conv1D(c) => {
            let p = c.params();
            record.kind = OpKind::Conv;
            record.flops = 2 * (p.b_size * p.c_out * p.l_out() * p.c_in * p.k_size) as u64;
            record.detail = format!(
                "conv1d k={} stride={} c_in={} c_out={}",
                p.k_size, p.stride, p.c_in, p.c_out
            );
        }
        Op::ConvTranspose1D(c) => {
            let p = c.params();
            record.kind = OpKind::Conv;
            record.flops = 2 * (p.b_size * p.c_in * p.l_in * p.c_out * p.k_size) as u64;
            record.detail = format!(
                "conv_transpose1d k={} stride={} c_in={} c_out={}",
                p.k_size, p.stride, p.c_in, p.c_out
            );
        }
        Op::Conv2D(c) => {
            let p = c.params();
            record.kind = OpKind::Conv;
            record.flops =
                2 * (p.b_size * p.c_out * p.out_h() * p.out_w() * p.c_in * p.k_h * p.k_w) as u64;
            record.detail = format!(
                "conv2d k={}x{} stride={} c_in={} c_out={}",
                p.k_h, p.k_w, p.stride, p.c_in, p.c_out
            );
        }
        Op::ConvTranspose2D(c) => {
            let p = c.params();
            record.kind = OpKind::Conv;
            record.flops = 2 * (p.b_size * p.c_in * p.i_h * p.i_w * p.c_out * p.k_h * p.k_w) as u64;
            record.detail = format!(
                "conv_transpose2d k={}x{} stride={} c_in={} c_out={}",
                p.k_h, p.k_w, p.stride, p.c_in, p.c_out
            );
        }
        Op::Pool2D(p) => {
            let (kh, kw) = p.kernel_size();
            record.kind = OpKind::Pool;
            record.flops = n * (kh * kw) as u64;
            record.detail = format!("{:?} k={}x{} stride={:?}", p.op(), kh, kw, p.stride());
        }
        Op::UpsampleNearest1D(_) | Op::UpsampleNearest2D(_) => {
            record.kind = OpKind::Upsample;
        }
        Op::UpsampleBilinear2D(_) => {
            record.kind = OpKind::Upsample;
            record.flops = 8 * n;
        }
        Op::Gather(g) => {
            record.kind = OpKind::Index;
            record.bytes_read = ids_bytes(&record.inputs, 1) + out_bytes;
            record.detail = format!("gather dim={}", g.dim());
        }
        Op::IndexSelect(i) => {
            record.kind = OpKind::Index;
            record.bytes_read = ids_bytes(&record.inputs, 1) + out_bytes;
            record.detail = format!("index_select dim={}", i.dim());
        }
        Op::IndexAdd(i) => {
            record.kind = OpKind::Index;
            record.flops = record
                .inputs
                .get(2)
                .map(|d| d.view_elems as u64)
                .unwrap_or(0);
            record.detail = format!("index_add dim={}", i.dim());
        }
        Op::Scatter(s) => {
            record.kind = OpKind::Index;
            if s.add() {
                record.flops = s.src().layout().shape().elem_count() as u64;
            }
            record.detail = format!(
                "{} dim={}",
                if s.add() { "scatter_add" } else { "scatter" },
                s.dim()
            );
        }
        Op::CopyStridedSrc(c) => {
            record.kind = OpKind::Copy;
            record.bytes_written = c
                .copies()
                .iter()
                .map(|cp| layout_bytes(cp.src.layout(), cp.src.dtype()))
                .sum();
            record.detail = format!("{} strided copies", c.copies().len());
        }
        Op::Copy2D(c) => {
            record.kind = OpKind::Copy;
            let bytes: u64 = c
                .copies()
                .iter()
                .map(|cp| (cp.d1() * cp.d2()) as u64 * cp.src().dtype().size_in_bytes() as u64)
                .sum();
            record.bytes_read = bytes;
            record.bytes_written = bytes;
            record.detail = format!("{} 2d copies", c.copies().len());
        }
        Op::CustomOp(c) => {
            record.kind = OpKind::Custom;
            record.detail = c.name().to_string();
        }
    }
    record
}

fn ids_bytes(inputs: &[TensorDesc], idx: usize) -> u64 {
    inputs.get(idx).map(|d| d.bytes).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lazy::custom::LazyCustomOp;
    use crate::{Device, Storage, Tensor, D};
    use std::sync::Arc;

    fn lazy() -> Result<Device> {
        Device::new_lazy(0)
    }

    fn find(trace: &GraphTrace, kind: OpKind) -> &OpRecord {
        trace
            .records
            .iter()
            .find(|r| r.kind == kind)
            .unwrap_or_else(|| panic!("no {kind} record in\n{trace}"))
    }

    #[test]
    fn matmul_flops_exact() -> Result<()> {
        let dev = lazy()?;
        let a = Tensor::zeros((3, 64, 128), DType::F32, &dev)?;
        let b = Tensor::zeros((3, 128, 32), DType::F32, &dev)?;
        let c = a.matmul(&b)?;
        let trace = c.lazy_trace()?;
        let r = find(&trace, OpKind::Matmul);
        assert_eq!(r.flops, 2 * 3 * 64 * 32 * 128);
        assert_eq!(r.bytes_written, 3 * 64 * 32 * 4);
        assert_eq!(r.output.shape, vec![3, 64, 32]);
        assert_eq!(r.bytes_read, (3 * 64 * 128 + 3 * 128 * 32) * 4);
        assert_eq!(trace.by_kind[&OpKind::Matmul].count, 1);
        Ok(())
    }

    #[test]
    fn broadcast_add_counts_real_elements() -> Result<()> {
        let dev = lazy()?;
        let x = Tensor::zeros((4, 1024), DType::F32, &dev)?;
        let bias = Tensor::zeros(1024, DType::F32, &dev)?;
        let y = x.broadcast_add(&bias)?;
        let trace = y.lazy_trace()?;
        let r = find(&trace, OpKind::Binary);
        assert_eq!(r.detail, "badd");
        assert_eq!(r.flops, 4096);
        assert_eq!(r.bytes_read, 4096 * 4 + 1024 * 4);
        assert_eq!(r.bytes_written, 4096 * 4);
        assert!(!r.inputs[1].contiguous);
        assert_eq!(r.inputs[1].view_elems, 4096);
        assert_eq!(r.inputs[1].real_elems, 1024);
        Ok(())
    }

    #[test]
    fn transposed_input_is_not_contiguous() -> Result<()> {
        let dev = lazy()?;
        let x = Tensor::zeros((8, 16), DType::F32, &dev)?;
        let y = x.t()?.exp()?;
        let trace = y.lazy_trace()?;
        let r = find(&trace, OpKind::Unary);
        assert_eq!(r.detail, "uexp");
        assert!(!r.inputs[0].contiguous);
        assert_eq!(r.inputs[0].shape, vec![16, 8]);
        assert_eq!(r.bytes_read, 128 * 4);
        assert_eq!(r.bytes_written, 128 * 4);
        Ok(())
    }

    #[test]
    fn reduce_counts_source_elements() -> Result<()> {
        let dev = lazy()?;
        let x = Tensor::zeros((8, 256), DType::F32, &dev)?;
        let y = x.sum_keepdim(1)?;
        let trace = y.lazy_trace()?;
        let r = find(&trace, OpKind::Reduce);
        assert_eq!(r.flops, 8 * 256);
        assert_eq!(r.bytes_read, 8 * 256 * 4);
        assert_eq!(r.bytes_written, 8 * 4);
        assert!(r.detail.starts_with("sum"));
        let a = x.argmax_keepdim(D::Minus1)?;
        let trace = a.lazy_trace()?;
        let r = find(&trace, OpKind::Reduce);
        assert_eq!(r.bytes_written, 8 * 4);
        assert_eq!(r.output.dtype, DType::U32);
        Ok(())
    }

    #[test]
    fn footprint_matches_plan_and_bounds_live_peak() -> Result<()> {
        let dev = lazy()?;
        let x = Tensor::zeros((32, 32), DType::F32, &dev)?;
        let y = ((x.exp()? * 2.0)?.sqrt()? + x.matmul(&x)?)?;
        let z = y.sum_keepdim(1)?;
        let trace = z.lazy_trace()?;

        let (storage, _) = z.storage_and_layout();
        let Storage::Lazy(root) = &*storage else {
            unreachable!()
        };
        let graph = root.execution_order();
        let plan = greedy_by_size(&graph, &pinned_buffers(&graph))?;
        let expected: u64 = plan
            .allocations
            .values()
            .map(|(l, d)| layout_bytes(l, *d))
            .sum();
        let largest = plan
            .allocations
            .values()
            .map(|(l, d)| layout_bytes(l, *d))
            .max()
            .unwrap();
        assert_eq!(trace.footprint_bytes, expected);
        assert!(trace.live_peak_bytes <= trace.footprint_bytes);
        assert!(trace.live_peak_bytes >= largest);
        // x stays live until the matmul, so at least x and one temporary overlap.
        assert!(trace.live_peak_bytes >= 2 * 32 * 32 * 4);
        Ok(())
    }

    #[test]
    fn cat_is_a_copy() -> Result<()> {
        let dev = lazy()?;
        let a = Tensor::zeros((2, 2), DType::F32, &dev)?;
        let b = Tensor::zeros((2, 2), DType::F32, &dev)?;
        let c = Tensor::cat(&[&a, &b], 0)?;
        let trace = c.lazy_trace()?;
        let r = find(&trace, OpKind::Copy);
        assert_eq!(r.flops, 0);
        assert_eq!(r.bytes_written, 8 * 4);
        assert_eq!(r.output.shape, vec![4, 2]);
        Ok(())
    }

    #[test]
    fn const_leaves_are_uploads() -> Result<()> {
        let dev = lazy()?;
        let a = Tensor::new(&[1f32, 2., 3., 4.], &dev)?;
        let b = Tensor::new(&[1f32, 2.], &dev)?;
        let c = a.reshape((2, 2))?.broadcast_mul(&b)?;
        let trace = c.lazy_trace()?;
        let leaves: Vec<&OpRecord> = trace
            .records
            .iter()
            .filter(|r| r.kind == OpKind::Leaf)
            .collect();
        assert_eq!(leaves.len(), 2);
        assert_eq!(trace.upload_bytes, 6 * 4);
        assert_eq!(trace.resident_bytes, 0);
        assert_eq!(trace.node_count, 3);
        assert_eq!(trace.compute_nodes, 1);
        Ok(())
    }

    #[derive(Debug, Clone)]
    struct TestOp;

    impl LazyCustomOp for TestOp {
        fn name(&self) -> &'static str {
            "cost-test-op"
        }

        fn expected_edges(&self) -> usize {
            1
        }
    }

    #[test]
    fn custom_op_fallback_is_an_estimate() -> Result<()> {
        let dev = lazy()?;
        let x = Tensor::new(&[1f32, 2., 3., 4.], &dev)?;
        let (storage, layout) = x.storage_and_layout();
        let Storage::Lazy(xs) = &*storage else {
            unreachable!()
        };
        let mut node = xs.custom_op(Box::new(TestOp), &[])?;
        let fallback = (x.exp()? * 2.0)?;
        let (fb, _) = TestOp.extract_lazy(fallback)?;
        node.add_custom_fallback("cost-test-op", fb);
        let shape = layout.shape().clone();
        drop(storage);
        let t = Tensor::from_storage(
            Storage::Lazy(Arc::new(node)),
            shape,
            crate::op::BackpropOp::none(),
            false,
        );
        let trace = t.lazy_trace()?;
        let r = find(&trace, OpKind::Custom);
        assert!(r.estimate);
        assert_eq!(r.detail, "cost-test-op");
        let fb = r.fallback.clone().unwrap();
        // exp and affine, each over four elements; the shared input is not counted again.
        assert_eq!(fb.nodes, 2);
        assert_eq!(fb.flops, 4 + 8);
        assert_eq!(fb.bytes_read, 2 * 16);
        assert_eq!(r.flops, fb.flops);
        assert_eq!(r.bytes_read, 16);
        assert_eq!(trace.node_count, 2);
        Ok(())
    }

    #[test]
    fn subtract_keeps_new_nodes_only() -> Result<()> {
        let dev = lazy()?;
        let x = Tensor::zeros((4, 4), DType::F32, &dev)?;
        let h = x.exp()?;
        let partial = h.lazy_trace()?;
        let out = h.matmul(&x)?.sum_all()?;
        let full = out.lazy_trace()?;
        let rest = full.subtract(&partial);
        assert_eq!(rest.node_count, full.node_count - partial.node_count);
        assert!(rest.by_kind.contains_key(&OpKind::Matmul));
        assert!(!rest.by_kind.contains_key(&OpKind::Unary));
        assert!(!rest.by_kind.contains_key(&OpKind::Leaf));
        Ok(())
    }

    #[test]
    fn csv_and_json_render() -> Result<()> {
        let dev = lazy()?;
        let x = Tensor::zeros((4, 4), DType::F32, &dev)?;
        let y = (x.exp()?.matmul(&x)? + 1.0)?;
        let trace = y.lazy_trace()?;
        let csv = trace.to_csv();
        assert_eq!(csv.lines().count(), trace.records.len() + 1);
        assert!(csv.starts_with("position,node,buffer,kind,op,"));
        let json = trace.to_json();
        assert!(json.starts_with("{\"schema\":1,"));
        assert!(json.contains("\"records\":["));
        assert!(json.contains("\"kind\":\"matmul\""));
        assert_eq!(
            json.matches('{').count(),
            json.matches('}').count(),
            "unbalanced braces in {json}"
        );
        let text = trace.to_string();
        assert!(text.contains("planned footprint"));
        assert_eq!(json_str("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
        assert_eq!(csv_field("a,b"), "\"a,b\"");
        Ok(())
    }
}
