//! Prices a lazy graph trace against a machine profile.
//!
//! Every record gets a compute time from the matmul table (nearest measured shape in log
//! space, since achieved throughput has cliffs that interpolation would blur) or a memory
//! time from the bandwidth table of its kind (piecewise linear in log bytes), plus the
//! kernel launch floor. Custom ops are priced by name when the profile measured them and
//! from their fallback graph otherwise.

use crate::schema::{BandwidthEntry, MachineProfile, MatmulEntry};
use candle::lazy::cost::{GraphTrace, OpKind, OpRecord};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, Serialize)]
pub struct Priced {
    pub position: usize,
    pub kind: String,
    pub op: String,
    pub detail: String,
    pub out_shape: Vec<usize>,
    pub flops: u64,
    pub bytes: u64,
    pub us: f64,
    pub compute_us: f64,
    pub memory_us: f64,
    /// Which profile entry priced it.
    pub source: String,
    /// The shape was outside the measured grid.
    pub extrapolated: bool,
    /// No profile entry fits; priced from the fallback graph or a generic bandwidth.
    pub unknown: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct KindCost {
    pub count: usize,
    pub us: f64,
    pub flops: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PricedTrace {
    pub records: Vec<Priced>,
    pub total_us: f64,
    pub launch_floor_us: f64,
    pub sync_floor_us: f64,
    pub by_kind: BTreeMap<String, KindCost>,
    pub extrapolated: usize,
    pub unknown: usize,
    pub warnings: Vec<String>,
}

/// Bandwidth as a function of bytes moved, interpolated in log space.
struct Bw {
    pts: Vec<(f64, f64)>,
}

impl Bw {
    fn new(mut pts: Vec<(f64, f64)>) -> Self {
        pts.retain(|(b, g)| *b > 0.0 && *g > 0.0);
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        pts.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-9);
        Bw { pts }
    }

    fn at(&self, bytes: u64) -> Option<f64> {
        let (first, last) = (self.pts.first()?, self.pts.last()?);
        let x = (bytes.max(1) as f64).ln();
        if x <= first.0 {
            return Some(first.1);
        }
        if x >= last.0 {
            return Some(last.1);
        }
        for w in self.pts.windows(2) {
            let (x0, y0) = w[0];
            let (x1, y1) = w[1];
            if x >= x0 && x <= x1 {
                let t = if x1 > x0 { (x - x0) / (x1 - x0) } else { 0.0 };
                return Some(y0 + t * (y1 - y0));
            }
        }
        Some(last.1)
    }
}

struct Tables<'a> {
    matmul: HashMap<String, Vec<&'a MatmulEntry>>,
    bw: HashMap<(String, String), Bw>,
    h2d: Option<Bw>,
    peak_copy_gbps: f64,
    launch_floor_us: f64,
    sync_floor_us: f64,
}

impl<'a> Tables<'a> {
    fn build(p: &'a MachineProfile) -> Self {
        let mut matmul: HashMap<String, Vec<&MatmulEntry>> = HashMap::new();
        for e in &p.matmul {
            matmul.entry(e.dtype.clone()).or_default().push(e);
        }
        let mut raw: HashMap<(String, String), Vec<(f64, f64)>> = HashMap::new();
        let mut add = |op: &str, dtype: &str, bytes: u64, gbps: f64| {
            let pt = ((bytes.max(1) as f64).ln(), gbps);
            raw.entry((op.to_string(), dtype.to_string()))
                .or_default()
                .push(pt);
            raw.entry((op.to_string(), "*".to_string()))
                .or_default()
                .push(pt);
        };
        for e in &p.elementwise {
            add(&e.op, &e.dtype, e.bytes_moved, e.gbps);
        }
        for e in &p.reduce {
            add(&e.op, &e.dtype, e.bytes_moved, e.gbps);
        }
        for e in &p.index {
            add(&e.op, &e.dtype, e.bytes_moved, e.gbps);
        }
        let bw = raw.into_iter().map(|(k, v)| (k, Bw::new(v))).collect();
        let h2d_pts: Vec<(f64, f64)> = p
            .transfer
            .iter()
            .filter(|t| t.direction == "h2d")
            .map(|t| ((t.bytes.max(1) as f64).ln(), t.gbps))
            .collect();
        let h2d = if h2d_pts.is_empty() {
            None
        } else {
            Some(Bw::new(h2d_pts))
        };
        let peak_copy_gbps = p
            .elementwise
            .iter()
            .filter(|e: &&BandwidthEntry| e.op == "add" || e.op == "copy_t")
            .map(|e| e.gbps)
            .fold(0.0, f64::max);
        let (launch_floor_us, sync_floor_us) = p
            .launch
            .as_ref()
            .map(|l| (l.launch_floor_us, l.sync_floor_us))
            .unwrap_or((5.0, 20.0));
        Tables {
            matmul,
            bw,
            h2d,
            peak_copy_gbps,
            launch_floor_us,
            sync_floor_us,
        }
    }

    fn bw(&self, table: &str, dtype: &str) -> Option<(&Bw, String)> {
        if let Some(b) = self.bw.get(&(table.to_string(), dtype.to_string())) {
            return Some((b, format!("{table}[{dtype}]")));
        }
        self.bw
            .get(&(table.to_string(), "*".to_string()))
            .map(|b| (b, format!("{table}[any dtype]")))
    }

    fn matmul_rows(&self, dtype: &str) -> Option<(&[&'a MatmulEntry], bool)> {
        if let Some(rows) = self.matmul.get(dtype) {
            return Some((rows, false));
        }
        self.matmul
            .values()
            .next()
            .map(|rows| (rows.as_slice(), true))
    }
}

fn ln(x: usize) -> f64 {
    (x.max(1) as f64).ln()
}

/// Parse `b=.. m=.. n=.. k=..` from a matmul record's detail.
fn matmul_dims(detail: &str) -> Option<(usize, usize, usize, usize)> {
    let mut b = None;
    let mut m = None;
    let mut n = None;
    let mut k = None;
    for part in detail.split_whitespace() {
        let (key, val) = part.split_once('=')?;
        let v: usize = val.parse().ok()?;
        match key {
            "b" => b = Some(v),
            "m" => m = Some(v),
            "n" => n = Some(v),
            "k" => k = Some(v),
            _ => {}
        }
    }
    Some((b?, m?, n?, k?))
}

fn table_for(r: &OpRecord) -> (&'static str, String) {
    let out_dtype = r.output.dtype.as_str().to_string();
    let in_dtype = r
        .inputs
        .first()
        .map(|d| d.dtype.as_str().to_string())
        .unwrap_or_else(|| out_dtype.clone());
    match r.kind {
        OpKind::Binary | OpKind::Affine | OpKind::Cmp | OpKind::WhereCond => ("add", in_dtype),
        OpKind::Unary => ("exp", in_dtype),
        OpKind::ToDType => {
            if r.output.dtype.size_in_bytes() < 4 {
                ("to_bf16", in_dtype)
            } else {
                ("to_f32", in_dtype)
            }
        }
        OpKind::Reduce => ("sum", in_dtype),
        OpKind::Index => {
            if r.detail.starts_with("index_select") || r.detail.starts_with("gather") {
                ("index_select", out_dtype)
            } else {
                ("index_add", out_dtype)
            }
        }
        OpKind::Custom => match r.detail.as_str() {
            "softmax-last-dim" => ("softmax", out_dtype),
            "layer-norm" => ("layer_norm", out_dtype),
            "rms-norm" => ("rms_norm", out_dtype),
            "arg-sort" | "argsort" | "arg_sort" => ("argsort", in_dtype),
            d if d.starts_with("rotary-emb") => ("rope", out_dtype),
            _ => ("", out_dtype),
        },
        _ => ("copy_t", out_dtype),
    }
}

pub fn price(trace: &GraphTrace, p: &MachineProfile) -> PricedTrace {
    let t = Tables::build(p);
    let mut out = PricedTrace {
        records: Vec::with_capacity(trace.records.len()),
        total_us: 0.0,
        launch_floor_us: t.launch_floor_us,
        sync_floor_us: t.sync_floor_us,
        by_kind: BTreeMap::new(),
        extrapolated: 0,
        unknown: 0,
        warnings: Vec::new(),
    };
    if t.matmul.is_empty() {
        out.warnings
            .push("profile has no matmul entries; matmuls are priced by bandwidth".into());
    }
    if t.peak_copy_gbps <= 0.0 {
        out.warnings.push(
            "profile has no elementwise entries; memory bound ops cost the launch floor only"
                .into(),
        );
    }
    let mut dtype_fallbacks = 0usize;

    for r in &trace.records {
        let bytes = r.bytes_read + r.bytes_written;
        let mut pr = Priced {
            position: r.position,
            kind: r.kind.as_str().to_string(),
            op: r.op.clone(),
            detail: r.detail.clone(),
            out_shape: r.output.shape.clone(),
            flops: r.flops,
            bytes,
            us: 0.0,
            compute_us: 0.0,
            memory_us: 0.0,
            source: String::new(),
            extrapolated: false,
            unknown: false,
        };
        match r.kind {
            OpKind::Leaf | OpKind::Other => {
                if r.upload_bytes > 0 {
                    match &t.h2d {
                        Some(h2d) => {
                            let g = h2d.at(r.upload_bytes).unwrap_or(1.0);
                            pr.memory_us = r.upload_bytes as f64 / g / 1e3;
                            pr.source = "transfer[h2d]".into();
                        }
                        None => {
                            pr.memory_us = r.upload_bytes as f64 / 10.0 / 1e3;
                            pr.source = "assumed 10 GB/s h2d".into();
                            pr.unknown = true;
                        }
                    }
                    pr.us = pr.memory_us;
                }
            }
            OpKind::Matmul | OpKind::Conv => {
                let dtype = r.output.dtype.as_str();
                match t.matmul_rows(dtype) {
                    Some((rows, fallback)) if !rows.is_empty() => {
                        if fallback {
                            dtype_fallbacks += 1;
                        }
                        let (b, m, n, k) = matmul_dims(&r.detail).unwrap_or((1, 1, 1, 1));
                        let (best, dist) = rows
                            .iter()
                            .map(|e| {
                                let d = 0.5 * (ln(b) - ln(e.b)).powi(2)
                                    + (ln(m) - ln(e.m)).powi(2)
                                    + (ln(n) - ln(e.n)).powi(2)
                                    + (ln(k) - ln(e.k)).powi(2);
                                (*e, d.sqrt())
                            })
                            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                            .unwrap();
                        let max_tflops = rows.iter().map(|e| e.tflops).fold(0.0, f64::max);
                        let ratio = r.flops as f64 / best.flops.max(1) as f64;
                        if r.kind == OpKind::Conv {
                            // No convolution table: assume half the peak matmul rate.
                            pr.compute_us = r.flops as f64 / (max_tflops * 0.5).max(1e-3) / 1e6;
                            pr.source = format!("conv at half peak matmul[{dtype}]");
                            pr.extrapolated = true;
                        } else if dist > 4f64.ln() {
                            pr.extrapolated = true;
                            if ratio > 1.0 {
                                pr.compute_us = r.flops as f64 / max_tflops.max(1e-3) / 1e6;
                                pr.source = format!("peak matmul[{dtype}] (beyond grid)");
                            } else {
                                pr.compute_us =
                                    (best.sample.median_us * ratio).max(t.launch_floor_us);
                                pr.source = format!(
                                    "matmul[{} {}] scaled (below grid)",
                                    best.dtype, best.label
                                );
                            }
                        } else {
                            pr.compute_us = r.flops as f64 / best.tflops.max(1e-3) / 1e6;
                            pr.source = format!("matmul[{} {}]", best.dtype, best.label);
                        }
                        if t.peak_copy_gbps > 0.0 {
                            pr.memory_us = bytes as f64 / t.peak_copy_gbps / 1e3;
                        }
                    }
                    _ => {
                        pr.unknown = true;
                        if t.peak_copy_gbps > 0.0 {
                            pr.memory_us = bytes as f64 / t.peak_copy_gbps / 1e3;
                        }
                        pr.source = "no matmul table".into();
                    }
                }
                pr.us = pr.compute_us.max(pr.memory_us) + t.launch_floor_us;
            }
            _ => {
                let (table, dtype) = table_for(r);
                let mut priced = false;
                if !table.is_empty() {
                    if let Some((bw, source)) = t.bw(table, &dtype) {
                        if let Some(g) = bw.at(bytes) {
                            pr.memory_us = bytes as f64 / g / 1e3;
                            pr.source = source;
                            priced = true;
                        }
                    }
                }
                if !priced {
                    pr.unknown = true;
                    let (fb_bytes, fb_nodes) = match &r.fallback {
                        Some(fb) => (fb.bytes_read + fb.bytes_written, fb.nodes),
                        None => (bytes, 0),
                    };
                    let g = t
                        .bw("add", &dtype)
                        .and_then(|(bw, _)| bw.at(fb_bytes))
                        .unwrap_or(t.peak_copy_gbps);
                    if g > 0.0 {
                        pr.memory_us = fb_bytes as f64 / g / 1e3;
                    }
                    pr.us += fb_nodes as f64 * t.launch_floor_us;
                    pr.source = if r.fallback.is_some() {
                        format!(
                            "fallback graph of {} ({fb_nodes} nodes) at add bandwidth",
                            r.detail
                        )
                    } else {
                        format!("no table for {}; generic bandwidth", r.kind)
                    };
                }
                pr.us += pr.memory_us + t.launch_floor_us;
            }
        }
        if pr.extrapolated {
            out.extrapolated += 1;
        }
        if pr.unknown {
            out.unknown += 1;
        }
        out.total_us += pr.us;
        let k = out.by_kind.entry(pr.kind.clone()).or_default();
        k.count += 1;
        k.us += pr.us;
        k.flops += pr.flops;
        k.bytes += pr.bytes;
        out.records.push(pr);
    }
    out.total_us += t.sync_floor_us;
    if dtype_fallbacks > 0 {
        out.warnings.push(format!(
            "{dtype_fallbacks} matmuls priced with another dtype's table (profile lacks theirs)"
        ));
    }
    if out.extrapolated > 0 {
        out.warnings.push(format!(
            "{} ops have shapes outside the measured grid",
            out.extrapolated
        ));
    }
    if out.unknown > 0 {
        out.warnings.push(format!(
            "{} ops have no matching profile entry and use a generic estimate",
            out.unknown
        ));
    }
    out
}
