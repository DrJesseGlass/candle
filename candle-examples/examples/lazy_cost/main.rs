//! Predicts a model's forward time and memory on this machine from its lazy graph and a
//! machine profile, and checks the prediction against the eager and lazy devices.
//!
//! The model runs once on the eager CUDA device and once on the lazy device. The lazy run
//! is traced with `candle::lazy::cost::trace` before it executes, the trace is priced
//! against the profile written by the `machine_profile` example, and the predicted time
//! and footprint are printed next to the measured ones. A closed form estimate from the
//! model configuration is printed as well, for inference and for a training step.
//!
//! ```bash
//! cargo run --release --features cuda --example lazy_cost -- \
//!     --model distilbert --profile profiles/spark-a43d-nvidia-gb10.json --trace-out trace.csv
//! cargo run --release --features cuda --example lazy_cost -- \
//!     --model qwen3 --model-id Qwen/Qwen3-0.6B --repeat 8 --profile profiles/...json
//! ```

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

mod memory_formula;
mod pricing;
#[path = "../machine_profile/schema.rs"]
#[allow(dead_code)]
mod schema;

use anyhow::{Context, Error as E, Result};
use candle::lazy::cost::{trace, GraphTrace};
use candle::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use clap::{Parser, ValueEnum};
use hf_hub::{api::sync::Api, Repo, RepoType};
use memory_formula::FormulaConfig;
use schema::MachineProfile;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Which {
    Distilbert,
    Qwen3,
}

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[arg(long, value_enum, default_value_t = Which::Distilbert)]
    model: Which,

    /// Hugging Face repository; defaults to distilbert-base-uncased or Qwen/Qwen3-0.6B.
    #[arg(long)]
    model_id: Option<String>,

    #[arg(long, default_value = "main")]
    revision: String,

    #[arg(long, default_value = "The capital of France is Paris. ")]
    prompt: String,

    /// Repeat the prompt this many times to reach a longer sequence.
    #[arg(long, default_value = "1")]
    repeat: usize,

    /// Timed forward passes per device after two warm-up passes.
    #[arg(long, default_value = "5")]
    n: usize,

    #[arg(long, default_value = "0")]
    ordinal: usize,

    /// Machine profile JSON; defaults to the newest file in --profile-dir.
    #[arg(long)]
    profile: Option<PathBuf>,

    #[arg(long, default_value = "profiles")]
    profile_dir: PathBuf,

    /// Write the raw trace here, as .csv or .json by extension.
    #[arg(long)]
    trace_out: Option<PathBuf>,

    /// Write the priced result here as JSON.
    #[arg(long)]
    json_out: Option<PathBuf>,

    /// Sequence length for the configuration formula; defaults to the prompt length.
    #[arg(long)]
    formula_seq: Option<usize>,

    #[arg(long, default_value = "1")]
    formula_batch: usize,

    /// Print this many of the most expensive predicted ops.
    #[arg(long, default_value = "12")]
    top: usize,

    /// Skip the eager run.
    #[arg(long)]
    no_eager: bool,
}

struct Files {
    config: PathBuf,
    tokenizer: PathBuf,
    weights: Vec<PathBuf>,
}

fn download(model_id: &str, revision: &str) -> Result<Files> {
    let repo = Repo::with_revision(model_id.to_string(), RepoType::Model, revision.to_string());
    let api = Api::new()?.repo(repo);
    let config = api.get("config.json")?;
    let tokenizer = api.get("tokenizer.json")?;
    let weights = match api.get("model.safetensors") {
        Ok(single) => vec![single],
        Err(_) => candle_examples::hub_load_safetensors(&api, "model.safetensors.index.json")?,
    };
    Ok(Files {
        config,
        tokenizer,
        weights,
    })
}

/// A model and its inputs on one device: `forward` records one pass and returns the
/// output tensor without reading it back.
struct Workload {
    forward: Box<dyn FnMut() -> Result<Tensor>>,
    tokens: usize,
}

fn build(args: &Args, files: &Files, tokenizer: &Tokenizer, dev: &Device) -> Result<Workload> {
    let prompt = args.prompt.repeat(args.repeat.max(1));
    let encoding = tokenizer.encode(prompt, true).map_err(E::msg)?;
    let ids = encoding.get_ids().to_vec();
    let tokens = ids.len();
    let config_text = std::fs::read_to_string(&files.config)?;
    match args.model {
        Which::Distilbert => {
            use candle_transformers::models::distilbert::{Config, DistilBertModel, DTYPE};
            let config: Config = serde_json::from_str(&config_text)?;
            let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files.weights, DTYPE, dev)? };
            let model = DistilBertModel::load(vb, &config)?;
            let token_ids = Tensor::new(ids.as_slice(), dev)?.unsqueeze(0)?;
            let mask: Vec<u8> = (0..tokens)
                .flat_map(|i| (0..tokens).map(move |j| u8::from(j > i)))
                .collect();
            let mask = Tensor::from_slice(&mask, (tokens, tokens), dev)?;
            Ok(Workload {
                forward: Box::new(move || Ok(model.forward(&token_ids, &mask)?)),
                tokens,
            })
        }
        Which::Qwen3 => {
            use candle_transformers::models::qwen3::{Config, ModelForCausalLM};
            let config: Config = serde_json::from_str(&config_text)?;
            let dtype = if dev.is_cpu() {
                DType::F32
            } else {
                DType::BF16
            };
            let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files.weights, dtype, dev)? };
            let mut model = ModelForCausalLM::new(&config, vb)?;
            let token_ids = Tensor::new(ids.as_slice(), dev)?.unsqueeze(0)?;
            Ok(Workload {
                forward: Box::new(move || {
                    model.clear_kv_cache();
                    Ok(model.forward(&token_ids, 0)?)
                }),
                tokens,
            })
        }
    }
}

/// Reads the output back so a lazy graph executes.
fn force(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
}

/// Free device memory in bytes, device wide.
fn free_mem(ordinal: usize) -> Option<u64> {
    let ctx = candle::cuda::cudarc::driver::CudaContext::new(ordinal).ok()?;
    ctx.mem_get_info().ok().map(|(free, _)| free as u64)
}

/// Samples free memory from another thread while a closure runs and keeps the minimum.
struct MemWatch {
    min_free: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl MemWatch {
    fn start(ordinal: usize) -> Self {
        let min_free = Arc::new(AtomicU64::new(u64::MAX));
        let stop = Arc::new(AtomicBool::new(false));
        let (m, s) = (min_free.clone(), stop.clone());
        let handle = std::thread::spawn(move || {
            let ctx = match candle::cuda::cudarc::driver::CudaContext::new(ordinal) {
                Ok(c) => c,
                Err(_) => return,
            };
            while !s.load(Ordering::Relaxed) {
                if let Ok((free, _)) = ctx.mem_get_info() {
                    m.fetch_min(free as u64, Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
        });
        MemWatch {
            min_free,
            stop,
            handle: Some(handle),
        }
    }

    fn stop(mut self) -> Option<u64> {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let v = self.min_free.load(Ordering::Relaxed);
        (v != u64::MAX).then_some(v)
    }
}

struct Measured {
    ms: f64,
    weights_bytes: Option<u64>,
    peak_bytes: Option<u64>,
    cold_trace: Option<GraphTrace>,
    trace: Option<GraphTrace>,
    out_dims: Vec<usize>,
}

fn measure(args: &Args, files: &Files, tokenizer: &Tokenizer, dev: &Device) -> Result<Measured> {
    let lazy = matches!(dev, Device::Lazy(_));
    let free0 = free_mem(args.ordinal);
    let mut w = build(args, files, tokenizer, dev)?;
    if !lazy {
        dev.synchronize()?;
    }
    let free1 = free_mem(args.ordinal);

    // Pass one uploads the weights (lazy) or warms the kernels (eager).
    let out = (w.forward)()?;
    let cold_trace = if lazy { Some(trace(&out)?) } else { None };
    let out_dims = out.dims().to_vec();
    force(&out)?;
    // Pass two is the steady state graph.
    let out = (w.forward)()?;
    let steady = if lazy { Some(trace(&out)?) } else { None };
    force(&out)?;

    let free2 = free_mem(args.ordinal);
    let watch = MemWatch::start(args.ordinal);
    let start = Instant::now();
    for _ in 0..args.n.max(1) {
        let out = (w.forward)()?;
        force(&out)?;
    }
    let ms = start.elapsed().as_secs_f64() * 1e3 / args.n.max(1) as f64;
    let min_free = watch.stop();
    Ok(Measured {
        ms,
        weights_bytes: match (free0, free1) {
            (Some(a), Some(b)) if a >= b => Some(a - b),
            _ => None,
        },
        peak_bytes: match (free2, min_free) {
            (Some(a), Some(b)) if a >= b => Some(a - b),
            _ => None,
        },
        cold_trace,
        trace: steady,
        out_dims,
    })
}

fn newest_profile(dir: &Path) -> Result<PathBuf> {
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let modified = path.metadata()?.modified()?;
        if best.as_ref().is_none_or(|(t, _)| modified > *t) {
            best = Some((modified, path));
        }
    }
    best.map(|(_, p)| p)
        .with_context(|| format!("no profile json in {}", dir.display()))
}

fn mib(b: u64) -> f64 {
    b as f64 / (1024.0 * 1024.0)
}

fn opt_mib(b: Option<u64>) -> String {
    match b {
        Some(b) => format!("{:.1} MiB", mib(b)),
        None => "n/a".to_string(),
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let model_id = args.model_id.clone().unwrap_or_else(|| {
        match args.model {
            Which::Distilbert => "distilbert-base-uncased",
            Which::Qwen3 => "Qwen/Qwen3-0.6B",
        }
        .to_string()
    });
    let profile_path = match &args.profile {
        Some(p) => p.clone(),
        None => newest_profile(&args.profile_dir)?,
    };
    let profile: MachineProfile = serde_json::from_str(
        &std::fs::read_to_string(&profile_path)
            .with_context(|| format!("reading {}", profile_path.display()))?,
    )?;
    println!(
        "profile: {} ({} on {}, {} matmul entries)",
        profile_path.display(),
        profile.device.name,
        profile.hostname,
        profile.matmul.len()
    );

    let files = download(&model_id, &args.revision)?;
    let tokenizer = Tokenizer::from_file(&files.tokenizer).map_err(E::msg)?;
    let config_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&files.config)?)?;
    let formula = FormulaConfig::from_json(&config_json)?;

    let eager = if args.no_eager {
        None
    } else {
        let dev = Device::new_cuda(args.ordinal)?;
        Some(measure(&args, &files, &tokenizer, &dev)?)
    };
    let lazy = measure(&args, &files, &tokenizer, &Device::new_lazy(args.ordinal)?)?;
    let steady = lazy.trace.as_ref().context("no lazy trace")?;
    let cold = lazy.cold_trace.as_ref().context("no cold trace")?;
    let priced = pricing::price(steady, &profile);
    let tokens = build(&args, &files, &tokenizer, &Device::Cpu)
        .map(|w| w.tokens)
        .unwrap_or(0);

    println!();
    println!(
        "model: {model_id}, {tokens} tokens, output {:?}",
        lazy.out_dims
    );
    if let Some(e) = &eager {
        println!(
            "eager: {:.2} ms per forward, weights {}, forward peak {}",
            e.ms,
            opt_mib(e.weights_bytes),
            opt_mib(e.peak_bytes)
        );
    }
    println!(
        "lazy:  {:.2} ms per forward, weights {}, forward peak {}",
        lazy.ms,
        opt_mib(lazy.weights_bytes),
        opt_mib(lazy.peak_bytes)
    );
    println!(
        "predicted: {:.2} ms ({:.2} x lazy{}), {} nodes ({} compute), {:.2} GFLOP, {:.1} MiB moved",
        priced.total_us / 1e3,
        priced.total_us / 1e3 / lazy.ms,
        eager
            .as_ref()
            .map(|e| format!(", {:.2} x eager", priced.total_us / 1e3 / e.ms))
            .unwrap_or_default(),
        steady.node_count,
        steady.compute_nodes,
        steady.total_flops() as f64 / 1e9,
        mib(steady.total_bytes())
    );
    println!(
        "memory: planned footprint {:.1} MiB, live peak {:.1} MiB, resident {:.1} MiB, first-run uploads {:.1} MiB",
        mib(steady.footprint_bytes),
        mib(steady.live_peak_bytes),
        mib(steady.resident_bytes),
        mib(cold.upload_bytes)
    );

    println!();
    println!(
        "{:<10} {:>6} {:>10} {:>6} {:>12} {:>10}",
        "kind", "count", "pred us", "%", "GFLOP", "MiB"
    );
    for (kind, k) in &priced.by_kind {
        println!(
            "{:<10} {:>6} {:>10.1} {:>5.1}% {:>12.3} {:>10.2}",
            kind,
            k.count,
            k.us,
            100.0 * k.us / priced.total_us,
            k.flops as f64 / 1e9,
            mib(k.bytes)
        );
    }

    println!();
    println!("top {} predicted ops:", args.top);
    let mut by_cost: Vec<&pricing::Priced> = priced.records.iter().collect();
    by_cost.sort_by(|a, b| b.us.partial_cmp(&a.us).unwrap());
    for r in by_cost.iter().take(args.top) {
        println!(
            "{:>5} {:<10} {:<26} {:<22} {:>9.1} us  {}{}",
            r.position,
            r.kind,
            if r.op.len() > 26 { &r.op[..26] } else { &r.op },
            format!("{:?}", r.out_shape),
            r.us,
            r.source,
            if r.extrapolated {
                " (extrapolated)"
            } else {
                ""
            }
        );
    }
    for w in &priced.warnings {
        println!("warning: {w}");
    }

    println!();
    let formula_seq = args.formula_seq.unwrap_or(tokens.max(1));
    print!(
        "{}",
        memory_formula::table(&formula, formula_seq, args.formula_batch)
    );

    if let Some(path) = &args.trace_out {
        let text = if path.extension().and_then(|e| e.to_str()) == Some("json") {
            steady.to_json()
        } else {
            steady.to_csv()
        };
        std::fs::write(path, text)?;
        println!("wrote trace to {}", path.display());
    }
    if let Some(path) = &args.json_out {
        #[derive(serde::Serialize)]
        struct Out<'a> {
            profile: String,
            model: String,
            tokens: usize,
            eager_ms: Option<f64>,
            lazy_ms: f64,
            eager_peak_bytes: Option<u64>,
            lazy_peak_bytes: Option<u64>,
            footprint_bytes: u64,
            live_peak_bytes: u64,
            resident_bytes: u64,
            formula: &'a FormulaConfig,
            formula_seq: usize,
            inference_bf16: memory_formula::Inference,
            training_bf16: memory_formula::Training,
            priced: &'a pricing::PricedTrace,
        }
        let out = Out {
            profile: profile_path.display().to_string(),
            model: model_id.clone(),
            tokens,
            eager_ms: eager.as_ref().map(|e| e.ms),
            lazy_ms: lazy.ms,
            eager_peak_bytes: eager.as_ref().and_then(|e| e.peak_bytes),
            lazy_peak_bytes: lazy.peak_bytes,
            footprint_bytes: steady.footprint_bytes,
            live_peak_bytes: steady.live_peak_bytes,
            resident_bytes: steady.resident_bytes,
            formula: &formula,
            formula_seq,
            inference_bf16: memory_formula::inference(&formula, formula_seq, args.formula_batch, 2),
            training_bf16: memory_formula::training(&formula, formula_seq, args.formula_batch, 2),
            priced: &priced,
        };
        std::fs::write(path, serde_json::to_string_pretty(&out)?)?;
        println!("wrote priced result to {}", path.display());
    }
    Ok(())
}
