//! Eager training baseline for Qwen3 and DeepSeek-V3 shaped models.
//!
//! `tokenize` turns text, jsonl or parquet files into `.ctok` shards with a Hugging Face
//! tokenizer; `train` runs AdamW with warmup and a cosine schedule, gradient clipping,
//! bf16 compute with f32 master weights, and periodic validation, reporting step time and
//! tokens per second. The same binary runs on the lazy device with `CANDLE_LAZY=1` once
//! the optimizer can update variables there.
//!
//! ```bash
//! speedrun tokenize --tokenizer Qwen/Qwen3-0.6B --input corpus/ --out data/
//! speedrun train --arch qwen3 --config configs/qwen3-tiny.json --data data/ --steps 100
//! ```

use anyhow::{bail, Context, Result};
use candle::{DType, Device, Tensor, Var, D};
use candle_datasets::nlp::tokens::{BatchConfig, TokenDataset, TokenWriter};
use candle_nn::{Optimizer, VarBuilder, VarMap};
use candle_transformers::models::{deepseek3, qwen3};
use clap::{Parser, Subcommand, ValueEnum};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(about = "Training baseline for Qwen3 and DeepSeek-V3 architectures")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    Train(TrainArgs),
    Tokenize(TokenizeArgs),
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Arch {
    Qwen3,
    Deepseek3,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Precision {
    /// f32 weights and compute.
    F32,
    /// bf16 compute with f32 master weights and optimizer state.
    Bf16,
}

#[derive(Parser, Debug)]
struct TrainArgs {
    #[arg(long, value_enum)]
    arch: Arch,
    /// Model config in the Hugging Face config.json format.
    #[arg(long)]
    config: PathBuf,
    /// Directory of .ctok shards; names containing "val" are validation data.
    #[arg(long)]
    data: PathBuf,
    #[arg(long, default_value_t = 1024)]
    seq_len: usize,
    #[arg(long, default_value_t = 8)]
    batch_size: usize,
    #[arg(long, default_value_t = 200)]
    steps: usize,
    #[arg(long, default_value_t = 6e-4)]
    lr: f64,
    /// Final learning rate as a fraction of the peak.
    #[arg(long, default_value_t = 0.1)]
    min_lr_ratio: f64,
    #[arg(long, default_value_t = 20)]
    warmup: usize,
    #[arg(long, default_value_t = 0.1)]
    weight_decay: f64,
    #[arg(long, default_value_t = 0.95)]
    beta2: f64,
    /// Gradient norm clip; zero disables.
    #[arg(long, default_value_t = 1.0)]
    clip: f64,
    #[arg(long, value_enum, default_value_t = Precision::Bf16)]
    precision: Precision,
    #[arg(long, default_value_t = 50)]
    val_every: usize,
    #[arg(long, default_value_t = 8)]
    val_batches: usize,
    #[arg(long, default_value_t = 10)]
    log_every: usize,
    #[arg(long)]
    cpu: bool,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Data shard of this process; model updates are not synchronised.
    #[arg(long, default_value_t = 0)]
    rank: usize,
    #[arg(long, default_value_t = 1)]
    world_size: usize,
    /// Save the master weights here at the end.
    #[arg(long)]
    save: Option<PathBuf>,
}

#[derive(Parser, Debug)]
struct TokenizeArgs {
    /// Hugging Face model id whose tokenizer.json to use.
    #[arg(long, default_value = "Qwen/Qwen3-0.6B")]
    tokenizer: String,
    /// A local tokenizer.json instead.
    #[arg(long)]
    tokenizer_file: Option<PathBuf>,
    /// Files or directories of .txt (one document per file), .jsonl (one document per
    /// line, field --text-field) or .parquet (column --text-field).
    #[arg(long, required = true, num_args = 1..)]
    input: Vec<PathBuf>,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value = "text")]
    text_field: String,
    /// Tokens per training shard.
    #[arg(long, default_value_t = 100_000_000)]
    shard_tokens: u64,
    /// The first documents go to val.ctok until it holds this many tokens.
    #[arg(long, default_value_t = 1_000_000)]
    val_tokens: u64,
    /// Separator appended after every document; defaults to the tokenizer's end of text.
    #[arg(long)]
    eos: Option<u32>,
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Train(args) => train(args),
        Cmd::Tokenize(args) => tokenize(args),
    }
}

// ---------------------------------------------------------------------------------------
// Training

enum Net {
    Qwen3(qwen3::ModelForCausalLM),
    Deepseek3(deepseek3::ModelForCausalLM),
}

enum NetConfig {
    Qwen3(qwen3::Config),
    Deepseek3(deepseek3::Config),
}

impl NetConfig {
    fn load(arch: Arch, path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Ok(match arch {
            Arch::Qwen3 => Self::Qwen3(serde_json::from_str(&text)?),
            Arch::Deepseek3 => Self::Deepseek3(serde_json::from_str(&text)?),
        })
    }

    fn build(&self, vb: VarBuilder) -> Result<Net> {
        Ok(match self {
            Self::Qwen3(cfg) => Net::Qwen3(qwen3::ModelForCausalLM::new(cfg, vb)?),
            Self::Deepseek3(cfg) => Net::Deepseek3(deepseek3::ModelForCausalLM::new(cfg, vb)?),
        })
    }

    fn num_layers(&self) -> usize {
        match self {
            Self::Qwen3(c) => c.num_hidden_layers,
            Self::Deepseek3(c) => c.num_hidden_layers,
        }
    }

    fn describe(&self) -> String {
        match self {
            Self::Qwen3(c) => format!(
                "qwen3: {} layers, hidden {}, {} heads ({} kv), ff {}, vocab {}",
                c.num_hidden_layers,
                c.hidden_size,
                c.num_attention_heads,
                c.num_key_value_heads,
                c.intermediate_size,
                c.vocab_size
            ),
            Self::Deepseek3(c) => {
                let (total, active) = c.param_counts();
                format!(
                    "deepseek3: {} layers, hidden {}, {} heads, {} routed experts top {}, \
                     {} shared, {:.1}M params total, {:.1}M active",
                    c.num_hidden_layers,
                    c.hidden_size,
                    c.num_attention_heads,
                    c.n_routed_experts.unwrap_or(0),
                    c.num_experts_per_tok.unwrap_or(0),
                    c.n_shared_experts.unwrap_or(0),
                    total as f64 / 1e6,
                    active as f64 / 1e6
                )
            }
        }
    }
}

impl Net {
    fn forward_train(&self, input: &Tensor) -> candle::Result<Tensor> {
        match self {
            Self::Qwen3(m) => m.forward_train(input),
            Self::Deepseek3(m) => m.forward_train(input),
        }
    }
}

/// GPT-2 style initialisation: normal(0, 0.02) weights, ones for norms, zeros for biases,
/// and the projections that feed a residual stream scaled down by sqrt(2 * layers). The
/// VarMap default gives the embedding unit variance, which with a tied output head puts
/// the first loss near 70 instead of ln(vocab).
fn init_weights(varmap: &VarMap, num_layers: usize, device: &Device, seed: u64) -> Result<()> {
    device.set_seed(seed)?;
    let residual_scale = 1.0 / (2.0 * num_layers as f64).sqrt();
    for (name, var) in varmap.data().lock().unwrap().iter() {
        let shape = var.shape();
        let value = if name.ends_with("norm.weight") {
            Tensor::ones(shape, DType::F32, device)?
        } else if name.ends_with("bias") {
            Tensor::zeros(shape, DType::F32, device)?
        } else {
            let std = if name.contains("o_proj") || name.contains("down_proj") {
                0.02 * residual_scale
            } else {
                0.02
            };
            Tensor::randn(0f32, std as f32, shape, device)?
        };
        var.set(&value)?;
    }
    Ok(())
}

/// Learning rate at `step`: linear warmup, then cosine to `min_lr_ratio` times the peak.
fn lr_at(args: &TrainArgs, step: usize) -> f64 {
    if step < args.warmup {
        return args.lr * (step + 1) as f64 / args.warmup as f64;
    }
    let min_lr = args.lr * args.min_lr_ratio;
    let span = args.steps.saturating_sub(args.warmup).max(1) as f64;
    let progress = ((step - args.warmup) as f64 / span).min(1.0);
    min_lr + 0.5 * (args.lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
}

/// Casts of the master weights for the compute dtype. The casts keep their link to the
/// variables, so gradients flow back to the f32 masters.
fn compute_weights(
    vars: &HashMap<String, Var>,
    dtype: DType,
) -> candle::Result<HashMap<String, Tensor>> {
    vars.iter()
        .map(|(name, var)| {
            let t = var.as_tensor();
            let t = if t.dtype().is_float() && t.dtype() != dtype {
                t.to_dtype(dtype)?
            } else {
                t.clone()
            };
            Ok((name.clone(), t))
        })
        .collect()
}

fn mean_loss(logits: &Tensor, targets: &Tensor) -> candle::Result<Tensor> {
    let vocab = logits.dim(D::Minus1)?;
    let logits = logits.to_dtype(DType::F32)?.reshape(((), vocab))?;
    candle_nn::loss::cross_entropy(&logits, &targets.flatten_all()?)
}

/// Global gradient norm, and the gradients scaled so the norm is at most `clip`.
fn clip_grads(
    grads: &mut candle::backprop::GradStore,
    vars: &[Var],
    clip: f64,
) -> candle::Result<f64> {
    let mut sq = 0f64;
    for var in vars {
        if let Some(g) = grads.get(var.as_tensor()) {
            sq += g
                .to_dtype(DType::F32)?
                .sqr()?
                .sum_all()?
                .to_scalar::<f32>()? as f64;
        }
    }
    let norm = sq.sqrt();
    if clip > 0.0 && norm > clip {
        let scale = clip / (norm + 1e-6);
        for var in vars {
            if let Some(g) = grads.get(var.as_tensor()) {
                let g = (g * scale)?;
                grads.insert(var.as_tensor(), g);
            }
        }
    }
    Ok(norm)
}

fn train(args: TrainArgs) -> Result<()> {
    let device = candle_examples::device(args.cpu)?;
    let compute_dtype = match args.precision {
        Precision::F32 => DType::F32,
        Precision::Bf16 => DType::BF16,
    };
    let cfg = NetConfig::load(args.arch, &args.config)?;
    println!("{}", cfg.describe());

    let dataset = TokenDataset::from_dir(&args.data)?;
    println!(
        "data: {} train tokens in {} shards, {} validation tokens in {} shards",
        dataset.train_tokens(),
        dataset.train_shards(),
        dataset.valid_tokens(),
        dataset.valid_shards()
    );
    let mut batch_cfg = BatchConfig::new(args.batch_size, args.seq_len, device.clone());
    batch_cfg.rank = args.rank;
    batch_cfg.world_size = args.world_size;
    batch_cfg.seed = args.seed;
    let mut train_batches = dataset.batches(false, batch_cfg.clone())?;

    // Master weights in f32; the model is built from casts every step when computing in
    // bf16, and once from the variables themselves in f32.
    let varmap = VarMap::new();
    let master = cfg.build(VarBuilder::from_varmap(&varmap, DType::F32, &device))?;
    init_weights(&varmap, cfg.num_layers(), &device, args.seed)?;
    let vars = varmap.all_vars();
    let n_params: usize = vars.iter().map(|v| v.elem_count()).sum();
    println!(
        "{:.1}M parameters, {} compute, {} master",
        n_params as f64 / 1e6,
        compute_dtype.as_str(),
        DType::F32.as_str()
    );
    let params = candle_nn::ParamsAdamW {
        lr: lr_at(&args, 0),
        beta1: 0.9,
        beta2: args.beta2,
        eps: 1e-8,
        weight_decay: args.weight_decay,
    };
    let mut opt = candle_nn::AdamW::new(vars.clone(), params)?;

    let tokens_per_step = args.batch_size * args.seq_len;
    let mut window_loss = 0f64;
    let mut window_norm = 0f64;
    let mut window_steps = 0usize;
    let mut window_start = Instant::now();
    let run_start = Instant::now();

    for step in 0..args.steps {
        let (input, target) = train_batches.next().context("training data ran out")??;
        let lr = lr_at(&args, step);
        opt.set_learning_rate(lr);

        let model = match args.precision {
            Precision::F32 => None,
            Precision::Bf16 => {
                let weights = compute_weights(&varmap.data().lock().unwrap(), compute_dtype)?;
                Some(cfg.build(VarBuilder::from_tensors(weights, compute_dtype, &device))?)
            }
        };
        let net = model.as_ref().unwrap_or(&master);
        let logits = net.forward_train(&input)?;
        let loss = mean_loss(&logits, &target)?;
        let mut grads = loss.backward()?;
        let norm = clip_grads(&mut grads, &vars, args.clip)?;
        opt.step(&grads)?;
        let loss_value = loss.to_scalar::<f32>()? as f64;

        window_loss += loss_value;
        window_norm += norm;
        window_steps += 1;
        if (step + 1) % args.log_every == 0 || step + 1 == args.steps {
            device.synchronize()?;
            let elapsed = window_start.elapsed().as_secs_f64();
            let ms = 1e3 * elapsed / window_steps as f64;
            let tps = tokens_per_step as f64 * window_steps as f64 / elapsed;
            println!(
                "step {:>6}  loss {:.4}  grad {:.3}  lr {:.2e}  {:.1} ms/step  {:.0} tok/s",
                step + 1,
                window_loss / window_steps as f64,
                window_norm / window_steps as f64,
                lr,
                ms,
                tps
            );
            window_loss = 0.0;
            window_norm = 0.0;
            window_steps = 0;
            window_start = Instant::now();
        }
        if args.val_every > 0
            && dataset.valid_tokens() > 0
            && ((step + 1) % args.val_every == 0 || step + 1 == args.steps)
        {
            let val = validate(
                &cfg,
                &varmap,
                &master,
                compute_dtype,
                &device,
                &dataset,
                &batch_cfg,
                args.val_batches,
            )?;
            println!("step {:>6}  val loss {val:.4}", step + 1);
            // Validation time is not training throughput.
            window_start = Instant::now();
        }
    }
    let total = run_start.elapsed().as_secs_f64();
    println!(
        "{} steps in {:.1} s, {:.0} tok/s overall",
        args.steps,
        total,
        (args.steps * tokens_per_step) as f64 / total
    );
    if let Some(path) = &args.save {
        varmap.save(path)?;
        println!("saved master weights to {}", path.display());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate(
    cfg: &NetConfig,
    varmap: &VarMap,
    master: &Net,
    compute_dtype: DType,
    device: &Device,
    dataset: &TokenDataset,
    batch_cfg: &BatchConfig,
    max_batches: usize,
) -> Result<f64> {
    let mut cfg_v = batch_cfg.clone();
    cfg_v.seed = 0;
    let batches = dataset.batches(true, cfg_v)?;
    let model = if compute_dtype == DType::F32 {
        None
    } else {
        let weights = compute_weights(&varmap.data().lock().unwrap(), compute_dtype)?;
        Some(cfg.build(VarBuilder::from_tensors(weights, compute_dtype, device))?)
    };
    let net = model.as_ref().unwrap_or(master);
    let mut sum = 0f64;
    let mut n = 0usize;
    for batch in batches.take(max_batches) {
        let (input, target) = batch?;
        let logits = net.forward_train(&input)?.detach();
        sum += mean_loss(&logits, &target)?.to_scalar::<f32>()? as f64;
        n += 1;
    }
    if n == 0 {
        bail!("no validation batches")
    }
    Ok(sum / n as f64)
}

// ---------------------------------------------------------------------------------------
// Tokenizing

fn expand_inputs(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for p in inputs {
        if p.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(p)?
                .flatten()
                .map(|e| e.path())
                .filter(|e| e.is_file())
                .collect();
            entries.sort();
            files.extend(entries);
        } else if p.is_file() {
            files.push(p.clone());
        } else {
            bail!("{} does not exist", p.display())
        }
    }
    let known = ["txt", "jsonl", "parquet"];
    files.retain(|f| {
        f.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| known.contains(&e))
    });
    if files.is_empty() {
        bail!("no .txt, .jsonl or .parquet inputs")
    }
    Ok(files)
}

/// Calls `f` with every document of `path`.
fn for_each_document(
    path: &Path,
    text_field: &str,
    f: &mut dyn FnMut(&str) -> Result<()>,
) -> Result<()> {
    match path.extension().and_then(|e| e.to_str()) {
        Some("txt") => f(&std::fs::read_to_string(path)?),
        Some("jsonl") => {
            use std::io::BufRead;
            let reader = std::io::BufReader::new(std::fs::File::open(path)?);
            for line in reader.lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let value: serde_json::Value = serde_json::from_str(&line)?;
                match value.get(text_field).and_then(|v| v.as_str()) {
                    Some(text) => f(text)?,
                    None => bail!(
                        "{}: a line has no string field {text_field}",
                        path.display()
                    ),
                }
            }
            Ok(())
        }
        Some("parquet") => {
            use candle_datasets::hub::FileReader;
            use candle_datasets::parquet::record::Field;
            let reader = candle_datasets::parquet::file::reader::SerializedFileReader::new(
                std::fs::File::open(path)?,
            )?;
            for row in reader.get_row_iter(None)? {
                let row = row?;
                let text = row
                    .get_column_iter()
                    .find(|(name, _)| name.as_str() == text_field)
                    .and_then(|(_, field)| match field {
                        Field::Str(s) => Some(s.as_str()),
                        _ => None,
                    });
                match text {
                    Some(text) => f(text)?,
                    None => bail!(
                        "{}: a row has no string column {text_field}",
                        path.display()
                    ),
                }
            }
            Ok(())
        }
        _ => bail!("{}: unsupported input", path.display()),
    }
}

struct ShardSink {
    out: PathBuf,
    width: usize,
    shard_tokens: u64,
    val_tokens: u64,
    val: Option<TokenWriter>,
    train: Option<TokenWriter>,
    train_index: usize,
    total: u64,
}

impl ShardSink {
    fn push(&mut self, tokens: &[u32]) -> Result<()> {
        self.total += tokens.len() as u64;
        if let Some(val) = &mut self.val {
            val.write(tokens)?;
            if val.count() >= self.val_tokens {
                let n = self.val.take().unwrap().finish()?;
                println!("val.ctok: {n} tokens");
            }
            return Ok(());
        }
        if self.train.is_none() {
            let path = self.out.join(format!("train-{:03}.ctok", self.train_index));
            self.train = Some(TokenWriter::create(path, self.width)?);
        }
        let train = self.train.as_mut().unwrap();
        train.write(tokens)?;
        if train.count() >= self.shard_tokens {
            let n = self.train.take().unwrap().finish()?;
            println!("train-{:03}.ctok: {n} tokens", self.train_index);
            self.train_index += 1;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<u64> {
        if let Some(val) = self.val.take() {
            let n = val.finish()?;
            println!("val.ctok: {n} tokens (short)");
        }
        if let Some(train) = self.train.take() {
            let n = train.finish()?;
            println!("train-{:03}.ctok: {n} tokens", self.train_index);
        }
        Ok(self.total)
    }
}

fn tokenize(args: TokenizeArgs) -> Result<()> {
    let tokenizer_path = match &args.tokenizer_file {
        Some(p) => p.clone(),
        None => hf_hub::api::sync::Api::new()?
            .model(args.tokenizer.clone())
            .get("tokenizer.json")?,
    };
    let tokenizer =
        tokenizers::Tokenizer::from_file(&tokenizer_path).map_err(anyhow::Error::msg)?;
    let eos = match args.eos {
        Some(id) => id,
        None => ["<|endoftext|>", "</s>", "<eos>", "<|end_of_text|>"]
            .iter()
            .find_map(|t| tokenizer.token_to_id(t))
            .context("no end of text token found; pass --eos")?,
    };
    let vocab = tokenizer.get_vocab_size(true);
    let width = if vocab > u16::MAX as usize { 4 } else { 2 };
    println!(
        "tokenizer {}: vocab {vocab}, eos {eos}, {width} bytes per token",
        tokenizer_path.display()
    );

    std::fs::create_dir_all(&args.out)?;
    let files = expand_inputs(&args.input)?;
    let mut sink = ShardSink {
        out: args.out.clone(),
        width,
        shard_tokens: args.shard_tokens,
        val_tokens: args.val_tokens,
        val: if args.val_tokens > 0 {
            Some(TokenWriter::create(args.out.join("val.ctok"), width)?)
        } else {
            None
        },
        train: None,
        train_index: 0,
        total: 0,
    };
    let start = Instant::now();
    let mut docs = 0u64;
    for file in &files {
        for_each_document(file, &args.text_field, &mut |text| {
            let enc = tokenizer.encode(text, false).map_err(anyhow::Error::msg)?;
            let mut ids = enc.get_ids().to_vec();
            ids.push(eos);
            docs += 1;
            sink.push(&ids)
        })?;
        println!(
            "{}: {docs} documents, {} tokens so far",
            file.display(),
            sink.total
        );
    }
    let total = sink.finish()?;
    let secs = start.elapsed().as_secs_f64();
    println!(
        "{total} tokens from {docs} documents in {secs:.1} s ({:.2} M tok/s)",
        total as f64 / secs / 1e6
    );
    Ok(())
}
