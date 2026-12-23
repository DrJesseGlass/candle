//! Measures the primitive performance of this machine and writes a JSON profile.
//!
//! The profile covers matmul throughput over a shape grid, memory bandwidth of elementwise
//! ops, reductions and norms, index ops used by mixture of experts routing, the kernel
//! launch floor, host and device transfers and, with the `nccl` feature, all-reduce
//! bandwidth. A recorded lazy graph priced against the profile predicts a model's step
//! time and memory on this machine; see the `lazy_cost` example.
//!
//! ```bash
//! cargo run --release --features cuda --example machine_profile -- --preset qwen3-0.6b
//! cargo run --release --example machine_profile -- --cpu --quick
//! # all GPUs of one node
//! cargo run --release --features nccl --example machine_profile -- --only collective
//! # several nodes, one process per rank, the id file on a shared filesystem
//! cargo run --release --features nccl --example machine_profile -- --only collective \
//!     --world-size 4 --rank 0 --id-file /shared/nccl_id.bin
//! ```

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

#[cfg(feature = "nccl")]
mod collective;
mod elementwise;
mod index;
mod matmul;
mod schema;
mod shapes;
mod timing;
mod transfer;

use anyhow::{Context, Result};
use candle::{DType, Device};
use clap::{Parser, ValueEnum};
use schema::{DeviceInfo, MachineProfile, ModelShape, Settings};
use std::path::PathBuf;
use std::time::Duration;
use timing::Timer;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Section {
    Launch,
    Matmul,
    Elementwise,
    Reduce,
    Index,
    Transfer,
    Collective,
}

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Profile the CPU instead of the GPU.
    #[arg(long)]
    cpu: bool,

    #[arg(long, default_value = "0")]
    ordinal: usize,

    /// Directory the profile is written to, as <hostname>-<device>.json.
    #[arg(long, default_value = "profiles")]
    out: PathBuf,

    /// Sections to run; all of them by default.
    #[arg(long, value_enum, value_delimiter = ',')]
    only: Vec<Section>,

    /// Smaller grids and shorter timing, for a first look.
    #[arg(long)]
    quick: bool,

    #[arg(long, default_value = "3")]
    warmup: usize,

    #[arg(long, default_value = "5")]
    min_reps: usize,

    #[arg(long, default_value = "200")]
    max_reps: usize,

    /// Wall time spent per measurement once the minimum repetitions are done.
    #[arg(long, default_value = "0.2")]
    target_secs: f64,

    /// Fraction of free device memory a single measurement may use.
    #[arg(long, default_value = "0.25")]
    mem_fraction: f64,

    /// Absolute cap on the memory a single measurement may use, in bytes.
    #[arg(long)]
    max_bytes: Option<u64>,

    /// Comma separated dtypes for the matmul and bandwidth grids (f32 only on the CPU).
    #[arg(long)]
    dtypes: Option<String>,

    /// Model whose dimensions derive the transformer shapes.
    #[arg(long, default_value = "qwen3-0.6b")]
    preset: String,

    #[arg(long)]
    d_model: Option<usize>,
    #[arg(long)]
    d_ff: Option<usize>,
    #[arg(long)]
    vocab: Option<usize>,
    #[arg(long)]
    heads: Option<usize>,
    #[arg(long)]
    kv_heads: Option<usize>,
    #[arg(long)]
    head_dim: Option<usize>,
    #[arg(long)]
    seq: Option<usize>,
    #[arg(long)]
    batch: Option<usize>,
    #[arg(long)]
    experts: Option<usize>,
    #[arg(long)]
    moe_ff: Option<usize>,
    #[arg(long)]
    top_k: Option<usize>,

    /// Ranks taking part in the collective section; defaults to the visible GPUs.
    #[arg(long)]
    world_size: Option<usize>,

    /// This process's rank when the collective section spans several processes.
    #[arg(long, default_value = "0")]
    rank: usize,

    /// File rank 0 writes the NCCL id to, on a filesystem every rank can read.
    #[arg(long, default_value = "nccl_id.bin")]
    id_file: PathBuf,

    /// Free form note stored in the profile.
    #[arg(long)]
    tag: Option<String>,
}

impl Args {
    fn wants(&self, s: Section) -> bool {
        self.only.is_empty() || self.only.contains(&s)
    }

    fn model(&self) -> Result<ModelShape> {
        let mut m = shapes::preset(&self.preset).with_context(|| {
            format!(
                "unknown preset {}; known presets: {}",
                self.preset,
                shapes::PRESETS.join(", ")
            )
        })?;
        if let Some(v) = self.d_model {
            m.d_model = v;
        }
        if let Some(v) = self.d_ff {
            m.d_ff = v;
        }
        if let Some(v) = self.vocab {
            m.vocab = v;
        }
        if let Some(v) = self.heads {
            m.heads = v;
        }
        if let Some(v) = self.kv_heads {
            m.kv_heads = v;
        }
        if let Some(v) = self.head_dim {
            m.head_dim = v;
        }
        if let Some(v) = self.seq {
            m.seq = v;
        }
        if let Some(v) = self.batch {
            m.batch = v;
        }
        if let Some(v) = self.experts {
            m.experts = Some(v);
        }
        if let Some(v) = self.moe_ff {
            m.moe_ff = Some(v);
        }
        if let Some(v) = self.top_k {
            m.top_k = Some(v);
        }
        Ok(m)
    }

    fn dtypes(&self, cpu: bool) -> Result<Vec<DType>> {
        let list = match &self.dtypes {
            Some(s) => s.clone(),
            None if cpu => "f32".to_string(),
            None => "f32,bf16,f16".to_string(),
        };
        list.split(',')
            .map(|s| {
                s.trim()
                    .parse::<DType>()
                    .map_err(|e| anyhow::anyhow!("bad dtype {s}: {e}"))
            })
            .collect()
    }
}

fn hostname() -> String {
    std::fs::read_to_string("/etc/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("HOSTNAME").ok())
        .unwrap_or_else(|| "unknown-host".to_string())
}

fn git_hash() -> Option<String> {
    let out = std::process::Command::new("git")
        .args([
            "-C",
            env!("CARGO_MANIFEST_DIR"),
            "rev-parse",
            "--short",
            "HEAD",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn nvidia_smi(query: &str) -> Option<String> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            &format!("--query-gpu={query}"),
            "--format=csv,noheader",
            "--id=0",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() || s.contains("N/A") {
        None
    } else {
        Some(s)
    }
}

fn cpu_name() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name") || l.starts_with("Model"))
                .and_then(|l| l.split(':').nth(1))
                .map(|v| v.trim().to_string())
        })
        .unwrap_or_else(|| std::env::consts::ARCH.to_string())
}

/// Device description plus the free memory the budget is derived from.
fn device_info(dev: &Device, ordinal: usize) -> Result<DeviceInfo> {
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut info = DeviceInfo {
        kind: "cpu".to_string(),
        name: cpu_name(),
        ordinal,
        total_mem_bytes: None,
        free_mem_bytes: None,
        driver_version: None,
        compute_capability: None,
        sm_count: None,
        unified_memory: None,
        cpu_threads,
    };
    if dev.is_cpu() {
        if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
            for line in s.lines() {
                let kib = |l: &str| {
                    l.split_whitespace()
                        .nth(1)
                        .and_then(|v| v.parse::<u64>().ok())
                        .map(|v| v * 1024)
                };
                if line.starts_with("MemTotal:") {
                    info.total_mem_bytes = kib(line);
                } else if line.starts_with("MemAvailable:") {
                    info.free_mem_bytes = kib(line);
                }
            }
        }
        return Ok(info);
    }
    #[cfg(feature = "cuda")]
    if let Ok(cuda) = dev.as_cuda_device() {
        use candle::cuda::cudarc::driver::sys::CUdevice_attribute as A;
        let ctx = cuda.cuda_stream().context().clone();
        info.kind = "cuda".to_string();
        info.name = ctx.name().unwrap_or_else(|_| "cuda".to_string());
        if let Ok((free, total)) = ctx.mem_get_info() {
            info.free_mem_bytes = Some(free as u64);
            info.total_mem_bytes = Some(total as u64);
        }
        info.sm_count = ctx
            .attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .ok()
            .map(|v| v as u32);
        let major = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        let minor = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        if let (Ok(ma), Ok(mi)) = (major, minor) {
            info.compute_capability = Some(format!("{ma}.{mi}"));
        }
        info.unified_memory = ctx
            .attribute(A::CU_DEVICE_ATTRIBUTE_INTEGRATED)
            .ok()
            .map(|v| v == 1);
        info.driver_version = nvidia_smi("driver_version");
    }
    #[cfg(feature = "metal")]
    if dev.is_metal() {
        info.kind = "metal".to_string();
        info.name = "metal".to_string();
    }
    Ok(info)
}

fn slug(s: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
    }
    out.trim_end_matches('-').to_string()
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dev = if args.cpu {
        Device::Cpu
    } else if candle::utils::cuda_is_available() {
        Device::new_cuda(args.ordinal)?
    } else if candle::utils::metal_is_available() {
        Device::new_metal(args.ordinal)?
    } else {
        eprintln!("no GPU in this build, profiling the CPU");
        Device::Cpu
    };
    let model = args.model()?;
    let dtypes = args.dtypes(dev.is_cpu())?;
    let device = device_info(&dev, args.ordinal)?;

    let free = device
        .free_mem_bytes
        .unwrap_or(if dev.is_cpu() { 8 << 30 } else { 4 << 30 });
    let mut budget = (free as f64 * args.mem_fraction) as u64;
    if let Some(cap) = args.max_bytes {
        budget = budget.min(cap);
    }
    let timer = Timer {
        warmup: args.warmup,
        min_reps: args.min_reps,
        max_reps: args.max_reps,
        target: Duration::from_secs_f64(if args.quick {
            args.target_secs / 2.0
        } else {
            args.target_secs
        }),
    };
    eprintln!(
        "profiling {} ({}), budget {:.1} GiB per measurement, dtypes {:?}, preset {}",
        device.name,
        device.kind,
        budget as f64 / (1u64 << 30) as f64,
        dtypes.iter().map(|d| d.as_str()).collect::<Vec<_>>(),
        args.preset
    );

    let mut profile = MachineProfile {
        schema_version: schema::SCHEMA_VERSION,
        hostname: hostname(),
        timestamp: chrono::Utc::now().to_rfc3339(),
        tag: args.tag.clone(),
        candle_git_hash: git_hash(),
        candle_version: env!("CARGO_PKG_VERSION").to_string(),
        device,
        settings: Settings {
            warmup: args.warmup,
            min_reps: args.min_reps,
            max_reps: args.max_reps,
            target_secs: timer.target.as_secs_f64(),
            mem_budget_bytes: budget,
            quick: args.quick,
            dtypes: dtypes.iter().map(|d| d.as_str().to_string()).collect(),
            preset: Some(args.preset.clone()),
            model: model.clone(),
        },
        launch: None,
        matmul: Vec::new(),
        elementwise: Vec::new(),
        reduce: Vec::new(),
        index: Vec::new(),
        transfer: Vec::new(),
        collective: None,
        skipped: Vec::new(),
    };

    let started = std::time::Instant::now();
    if args.wants(Section::Launch) {
        elementwise::run_launch(&dev, &timer, &mut profile)?;
    }
    if args.wants(Section::Matmul) {
        let grid = matmul::shapes(&model, args.quick);
        matmul::run(&dev, &timer, &dtypes, &grid, budget, &mut profile)?;
    }
    if args.wants(Section::Elementwise) {
        elementwise::run_elementwise(&dev, &timer, &dtypes, args.quick, budget, &mut profile)?;
    }
    if args.wants(Section::Reduce) {
        elementwise::run_reduce(
            &dev,
            &timer,
            &dtypes,
            &model,
            args.quick,
            budget,
            &mut profile,
        )?;
    }
    if args.wants(Section::Index) {
        index::run(
            &dev,
            &timer,
            &dtypes,
            &model,
            args.quick,
            budget,
            &mut profile,
        )?;
    }
    if args.wants(Section::Transfer) {
        transfer::run(&dev, &timer, args.quick, budget, &mut profile)?;
    }
    if args.wants(Section::Collective) {
        #[cfg(feature = "nccl")]
        {
            let cargs = collective::CollectiveArgs {
                world_size: args.world_size,
                rank: args.rank,
                id_file: &args.id_file,
                quick: args.quick,
            };
            collective::run(&cargs, &timer, &model, budget, &mut profile)?;
        }
        #[cfg(not(feature = "nccl"))]
        {
            if !args.only.is_empty() {
                eprintln!("the collective section needs --features nccl");
            }
            profile.skip(
                "collective",
                "all_reduce, all_to_all",
                "built without the nccl feature",
            );
        }
    }

    if args.rank != 0 {
        return Ok(());
    }
    std::fs::create_dir_all(&args.out)
        .with_context(|| format!("creating {}", args.out.display()))?;
    let name = format!(
        "{}-{}.json",
        slug(&profile.hostname),
        slug(&profile.device.name)
    );
    let path = args.out.join(name);
    std::fs::write(&path, serde_json::to_string_pretty(&profile)?)?;
    eprintln!(
        "wrote {} ({} matmul, {} elementwise, {} reduce, {} index, {} transfer entries, {} skipped) in {:.0} s",
        path.display(),
        profile.matmul.len(),
        profile.elementwise.len(),
        profile.reduce.len(),
        profile.index.len(),
        profile.transfer.len(),
        profile.skipped.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
