//! Runs a DistilBERT forward pass on the eager device and on the lazy device and compares
//! the full outputs, so a lazy backend can be checked against eager on any machine.
//!
//! ```bash
//! cargo run --example lazy_parity --features cuda --release
//! cargo run --example lazy_parity --features cuda --release -- --masked-lm --n 10
//! ```
#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use anyhow::{Context, Error as E, Result};
use candle::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::distilbert::{
    Config, DistilBertForMaskedLM, DistilBertModel, DTYPE,
};
use clap::Parser;
use hf_hub::{api::sync::Api, Repo, RepoType};
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Model repository on the Hugging Face hub.
    #[arg(long, default_value = "distilbert-base-uncased")]
    model_id: String,

    #[arg(long, default_value = "main")]
    revision: String,

    /// The text to run through the model.
    #[arg(long, default_value = "The capital of France is [MASK].")]
    prompt: String,

    /// Compare the masked language model logits instead of the hidden states.
    #[arg(long)]
    masked_lm: bool,

    /// Number of timed forward passes per device, after one warm-up pass.
    #[arg(long, default_value = "3")]
    n: usize,

    /// GPU ordinal for both the eager and the lazy device.
    #[arg(long, default_value = "0")]
    ordinal: usize,

    /// Largest absolute difference accepted between the two devices.
    #[arg(long, default_value = "1e-3")]
    tolerance: f32,

    /// Run a single device and report its timing only, for profiling.
    #[arg(long, value_enum, default_value_t = Only::Both)]
    only: Only,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum Only {
    Both,
    Eager,
    Lazy,
}

enum Model {
    Hidden(Box<DistilBertModel>),
    Masked(Box<DistilBertForMaskedLM>),
}

impl Model {
    fn forward(&self, input_ids: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let out = match self {
            Model::Hidden(model) => model.forward(input_ids, attention_mask)?,
            Model::Masked(model) => model.forward(input_ids, attention_mask)?,
        };
        Ok(out)
    }
}

struct Files {
    config: PathBuf,
    tokenizer: PathBuf,
    weights: PathBuf,
}

fn download(model_id: &str, revision: &str) -> Result<Files> {
    let repo = Repo::with_revision(model_id.to_string(), RepoType::Model, revision.to_string());
    let api = Api::new()?.repo(repo);
    Ok(Files {
        config: api.get("config.json")?,
        tokenizer: api.get("tokenizer.json")?,
        weights: api.get("model.safetensors")?,
    })
}

fn eager_device(ordinal: usize) -> Result<Device> {
    if candle::utils::cuda_is_available() {
        Ok(Device::new_cuda(ordinal)?)
    } else if candle::utils::metal_is_available() {
        Ok(Device::new_metal(ordinal)?)
    } else {
        anyhow::bail!("the lazy device needs a cuda or metal build to compare against")
    }
}

/// Inputs for one device: token ids and the attention mask the model expects.
fn inputs(
    tokenizer: &Tokenizer,
    prompt: &str,
    masked_lm: bool,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let encoding = tokenizer.encode(prompt, true).map_err(E::msg)?;
    let ids = encoding.get_ids();
    let seq_len = ids.len();
    let token_ids = Tensor::new(ids, device)?.unsqueeze(0)?;
    let mask = if masked_lm {
        let mask_token_id = tokenizer
            .token_to_id("[MASK]")
            .context("Mask token, \"[MASK]\", not found in tokenizer.")?;
        let mut mask = Vec::with_capacity(seq_len * seq_len);
        for _ in 0..seq_len {
            for id in ids.iter() {
                mask.push(u8::from(*id == mask_token_id));
            }
        }
        Tensor::from_vec(mask, (1, 1, seq_len, seq_len), device)?
    } else {
        let mask: Vec<u8> = (0..seq_len)
            .flat_map(|i| (0..seq_len).map(move |j| u8::from(j > i)))
            .collect();
        Tensor::from_slice(&mask, (seq_len, seq_len), device)?
    };
    Ok((token_ids, mask))
}

/// Forward passes on `device`: the output of the first pass as host values and the mean
/// wall time of the following `n` passes, each read back to the host so lazy graphs run.
fn run(
    args: &Args,
    files: &Files,
    tokenizer: &Tokenizer,
    device: &Device,
) -> Result<(Vec<f32>, Vec<usize>, f64)> {
    let config: Config = serde_json::from_str(&std::fs::read_to_string(&files.config)?)?;
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&files.weights], DTYPE, device)? };
    let model = if args.masked_lm {
        Model::Masked(Box::new(DistilBertForMaskedLM::load(vb, &config)?))
    } else {
        Model::Hidden(Box::new(DistilBertModel::load(vb, &config)?))
    };
    let (token_ids, mask) = inputs(tokenizer, &args.prompt, args.masked_lm, device)?;

    let out = model.forward(&token_ids, &mask)?;
    let dims = out.dims().to_vec();
    let values = out.flatten_all()?.to_vec1::<f32>()?;

    let start = Instant::now();
    for _ in 0..args.n {
        let out = model.forward(&token_ids, &mask)?;
        let _ = out.flatten_all()?.to_vec1::<f32>()?;
    }
    let mean_ms = start.elapsed().as_secs_f64() * 1e3 / args.n.max(1) as f64;
    Ok((values, dims, mean_ms))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let files = download(&args.model_id, &args.revision)?;
    let tokenizer = Tokenizer::from_file(&files.tokenizer).map_err(E::msg)?;

    let eager = eager_device(args.ordinal)?;
    let lazy = Device::new_lazy(args.ordinal)?;

    let single = match args.only {
        Only::Both => None,
        Only::Eager => Some(("eager", &eager)),
        Only::Lazy => Some(("lazy", &lazy)),
    };
    if let Some((name, device)) = single {
        let (_, dims, ms) = run(&args, &files, &tokenizer, device)?;
        println!("output: {dims:?}");
        println!("{name}: {ms:.1} ms per forward ({} passes)", args.n);
        return Ok(());
    }

    let (eager_vals, eager_dims, eager_ms) = run(&args, &files, &tokenizer, &eager)?;
    let (lazy_vals, lazy_dims, lazy_ms) = run(&args, &files, &tokenizer, &lazy)?;

    if eager_dims != lazy_dims {
        anyhow::bail!("output shapes differ: eager {eager_dims:?}, lazy {lazy_dims:?}")
    }
    let mut max_abs = 0f32;
    let mut sum_abs = 0f64;
    let mut over = 0usize;
    for (e, l) in eager_vals.iter().zip(lazy_vals.iter()) {
        let d = (e - l).abs();
        if !d.is_finite() {
            anyhow::bail!("non-finite output: eager {e}, lazy {l}")
        }
        max_abs = max_abs.max(d);
        sum_abs += d as f64;
        if d > args.tolerance {
            over += 1;
        }
    }
    let mean_abs = sum_abs / eager_vals.len().max(1) as f64;

    println!(
        "model: {} ({})",
        args.model_id,
        if args.masked_lm {
            "masked lm logits"
        } else {
            "hidden states"
        }
    );
    println!("output: {eager_dims:?}, {} values", eager_vals.len());
    println!("max abs diff:  {max_abs:.3e}");
    println!("mean abs diff: {mean_abs:.3e}");
    println!("over tolerance {:.1e}: {over}", args.tolerance);
    println!("eager: {eager_ms:.1} ms per forward ({} passes)", args.n);
    println!("lazy:  {lazy_ms:.1} ms per forward ({} passes)", args.n);

    if over > 0 {
        anyhow::bail!("{over} values differ by more than {}", args.tolerance)
    }
    println!("parity ok");
    Ok(())
}
