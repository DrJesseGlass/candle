//! JSON schema of a machine profile. Shared with the `lazy_cost` example through `#[path]`.

use serde::{Deserialize, Serialize};

pub const SCHEMA_VERSION: u32 = 1;

/// Timing summary of one measurement, in microseconds.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Sample {
    pub median_us: f64,
    pub min_us: f64,
    pub mean_us: f64,
    pub stddev_us: f64,
    pub reps: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceInfo {
    /// `cuda`, `metal` or `cpu`
    pub kind: String,
    pub name: String,
    pub ordinal: usize,
    pub total_mem_bytes: Option<u64>,
    pub free_mem_bytes: Option<u64>,
    pub driver_version: Option<String>,
    pub compute_capability: Option<String>,
    pub sm_count: Option<u32>,
    /// The device shares memory with the host (Grace Blackwell, Jetson); host to device
    /// numbers are then memcpy class, not a bus.
    pub unified_memory: Option<bool>,
    pub cpu_threads: usize,
}

/// Transformer dimensions the shape grids are derived from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelShape {
    pub d_model: usize,
    pub d_ff: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub seq: usize,
    pub batch: usize,
    /// Routed experts and their intermediate size, for mixture of experts layers.
    pub experts: Option<usize>,
    pub moe_ff: Option<usize>,
    pub top_k: Option<usize>,
    /// Multi-head latent attention ranks, for DeepSeek style attention.
    pub mla: Option<MlaShape>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlaShape {
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub v_head_dim: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Settings {
    pub warmup: usize,
    pub min_reps: usize,
    pub max_reps: usize,
    pub target_secs: f64,
    pub mem_budget_bytes: u64,
    pub quick: bool,
    pub dtypes: Vec<String>,
    pub preset: Option<String>,
    pub model: ModelShape,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Launch {
    /// Per-kernel cost when many tiny kernels are queued and synchronised once.
    pub launch_floor_us: f64,
    /// One tiny kernel followed by a device synchronisation.
    pub sync_floor_us: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatmulEntry {
    pub dtype: String,
    pub label: String,
    pub b: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub flops: u64,
    pub bytes: u64,
    #[serde(flatten)]
    pub sample: Sample,
    pub tflops: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BandwidthEntry {
    pub op: String,
    pub dtype: String,
    pub elems: usize,
    pub bytes_moved: u64,
    #[serde(flatten)]
    pub sample: Sample,
    pub gbps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReduceEntry {
    pub op: String,
    pub dtype: String,
    pub rows: usize,
    pub cols: usize,
    pub elems: usize,
    pub bytes_moved: u64,
    #[serde(flatten)]
    pub sample: Sample,
    pub gbps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexEntry {
    pub op: String,
    pub dtype: String,
    pub rows: usize,
    pub cols: usize,
    /// Selected rows or top-k width, depending on the op.
    pub k: usize,
    pub bytes_moved: u64,
    #[serde(flatten)]
    pub sample: Sample,
    pub gbps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransferEntry {
    /// `h2d`, `d2h` or `d2d`
    pub direction: String,
    pub bytes: u64,
    #[serde(flatten)]
    pub sample: Sample,
    /// Host side work included in the sample (the vector clone for `h2d`).
    pub host_overhead_us: Option<f64>,
    pub gbps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollectiveEntry {
    /// `all_reduce` or `all_to_all`.
    pub op: String,
    /// Empty for the size grid; `moe_dispatch` for the preset's expert dispatch message.
    #[serde(default)]
    pub label: String,
    pub dtype: String,
    /// Bytes per rank: the buffer each rank reduces, or the buffer each rank sends.
    pub bytes: u64,
    #[serde(flatten)]
    pub sample: Sample,
    pub algbw_gbps: f64,
    pub busbw_gbps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Collective {
    pub world_size: usize,
    /// `single_process` (all GPUs of one node in this process) or `multi_process`.
    pub mode: String,
    pub entries: Vec<CollectiveEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Skipped {
    pub section: String,
    pub label: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MachineProfile {
    pub schema_version: u32,
    pub hostname: String,
    pub timestamp: String,
    pub tag: Option<String>,
    pub candle_git_hash: Option<String>,
    pub candle_version: String,
    pub device: DeviceInfo,
    pub settings: Settings,
    pub launch: Option<Launch>,
    pub matmul: Vec<MatmulEntry>,
    pub elementwise: Vec<BandwidthEntry>,
    pub reduce: Vec<ReduceEntry>,
    pub index: Vec<IndexEntry>,
    pub transfer: Vec<TransferEntry>,
    pub collective: Option<Collective>,
    pub skipped: Vec<Skipped>,
}

impl MachineProfile {
    pub fn skip(&mut self, section: &str, label: impl Into<String>, reason: &str) {
        self.skipped.push(Skipped {
            section: section.to_string(),
            label: label.into(),
            reason: reason.to_string(),
        });
    }
}

/// GB/s from bytes and microseconds.
pub fn gbps(bytes: u64, us: f64) -> f64 {
    if us <= 0.0 {
        0.0
    } else {
        bytes as f64 / us / 1e3
    }
}
