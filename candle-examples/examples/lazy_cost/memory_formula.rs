//! Closed form memory estimate of a transformer from its configuration, for inference and
//! for a training step, next to what the graph trace measures.

use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::Value;

#[derive(Debug, Clone, Serialize)]
pub struct FormulaConfig {
    pub model_type: String,
    pub vocab: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// SwiGLU style feed forward with three matrices instead of two.
    pub gated_ffn: bool,
    pub tied_embeddings: bool,
    /// Learned absolute position table, if any.
    pub max_positions: Option<usize>,
    /// Per head q and k norms (Qwen3).
    pub qk_norm: bool,
}

fn get_usize(v: &Value, keys: &[&str]) -> Option<usize> {
    keys.iter()
        .find_map(|k| v.get(*k).and_then(|x| x.as_u64()))
        .map(|x| x as usize)
}

impl FormulaConfig {
    /// Reads the fields common to Hugging Face configs; BERT and Llama style names both work.
    pub fn from_json(v: &Value) -> Result<Self> {
        let model_type = v
            .get("model_type")
            .and_then(|x| x.as_str())
            .unwrap_or("unknown")
            .to_string();
        let d_model = get_usize(v, &["hidden_size", "dim", "d_model", "n_embd"])
            .context("config has no hidden size")?;
        let heads = get_usize(v, &["num_attention_heads", "n_heads", "n_head"])
            .context("config has no head count")?;
        let bert_like = matches!(model_type.as_str(), "distilbert" | "bert" | "roberta");
        Ok(FormulaConfig {
            vocab: get_usize(v, &["vocab_size"]).context("config has no vocab_size")?,
            d_ff: get_usize(v, &["intermediate_size", "hidden_dim", "n_inner"])
                .unwrap_or(4 * d_model),
            layers: get_usize(v, &["num_hidden_layers", "n_layers", "n_layer"])
                .context("config has no layer count")?,
            kv_heads: get_usize(v, &["num_key_value_heads"]).unwrap_or(heads),
            head_dim: get_usize(v, &["head_dim"]).unwrap_or(d_model / heads),
            gated_ffn: !bert_like,
            tied_embeddings: v
                .get("tie_word_embeddings")
                .and_then(|x| x.as_bool())
                .unwrap_or(bert_like),
            max_positions: if bert_like {
                get_usize(v, &["max_position_embeddings"])
            } else {
                None
            },
            qk_norm: model_type.starts_with("qwen3"),
            d_model,
            heads,
            model_type,
        })
    }

    pub fn params(&self) -> u64 {
        let d = self.d_model as u64;
        let q = (self.heads * self.head_dim) as u64;
        let kv = (self.kv_heads * self.head_dim) as u64;
        let ff = self.d_ff as u64;
        let attn = d * q + 2 * d * kv + q * d;
        let ffn = if self.gated_ffn {
            3 * d * ff
        } else {
            2 * d * ff
        };
        let norms = 2 * d
            + if self.qk_norm {
                2 * self.head_dim as u64
            } else {
                0
            };
        let per_layer = attn + ffn + norms;
        let embed = self.vocab as u64 * d + self.max_positions.unwrap_or(0) as u64 * d;
        let head = if self.tied_embeddings {
            0
        } else {
            self.vocab as u64 * d
        };
        embed + self.layers as u64 * per_layer + d + head
    }

    /// Activation bytes one layer keeps for backward, after Korthikanti et al. 2022
    /// (34 s b h plus 5 a s^2 b for the attention scores), scaled to the dtype size.
    pub fn layer_activations(&self, seq: usize, batch: usize, sz: usize) -> u64 {
        let s = seq as f64;
        let b = batch as f64;
        let h = self.d_model as f64;
        let a = self.heads as f64;
        let per16 = s * b * h * 34.0 + 5.0 * a * s * s * b;
        (per16 * sz as f64 / 2.0) as u64
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Inference {
    pub dtype_bytes: usize,
    pub weights: u64,
    pub kv_cache: u64,
    /// Two layers of activations live at once.
    pub activations: u64,
    pub logits: u64,
    pub peak: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Training {
    pub dtype_bytes: usize,
    pub weights: u64,
    pub grads: u64,
    /// Adam moments in f32.
    pub optimizer: u64,
    /// f32 master copy when the weights are 16 bit.
    pub master: u64,
    pub activations: u64,
    pub logits: u64,
    pub peak: u64,
}

pub fn inference(cfg: &FormulaConfig, seq: usize, batch: usize, sz: usize) -> Inference {
    let params = cfg.params();
    let weights = params * sz as u64;
    let kv_cache = (2 * cfg.layers * batch * seq * cfg.kv_heads * cfg.head_dim * sz) as u64;
    let activations = 2 * cfg.layer_activations(seq, batch, sz);
    let logits = (batch * seq * cfg.vocab * sz) as u64;
    Inference {
        dtype_bytes: sz,
        weights,
        kv_cache,
        activations,
        logits,
        peak: weights + kv_cache + activations + logits,
    }
}

pub fn training(cfg: &FormulaConfig, seq: usize, batch: usize, sz: usize) -> Training {
    let params = cfg.params();
    let weights = params * sz as u64;
    let grads = weights;
    let optimizer = params * 8;
    let master = if sz < 4 { params * 4 } else { 0 };
    let activations = cfg.layers as u64 * cfg.layer_activations(seq, batch, sz);
    let logits = (batch * seq * cfg.vocab) as u64 * (sz as u64 + 4);
    Training {
        dtype_bytes: sz,
        weights,
        grads,
        optimizer,
        master,
        activations,
        logits,
        peak: weights + grads + optimizer + master + activations + logits,
    }
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// Human readable table for the two dtypes.
pub fn table(cfg: &FormulaConfig, seq: usize, batch: usize) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "config {}: {:.1} M params, {} layers, d {}, ff {}, heads {} (kv {}), head_dim {}, vocab {}\n",
        cfg.model_type,
        cfg.params() as f64 / 1e6,
        cfg.layers,
        cfg.d_model,
        cfg.d_ff,
        cfg.heads,
        cfg.kv_heads,
        cfg.head_dim,
        cfg.vocab
    ));
    s.push_str(&format!("formula at seq {seq}, batch {batch} (GiB):\n"));
    s.push_str(&format!(
        "{:<22} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}\n",
        "", "weights", "kv/grad", "optim", "master", "activ", "peak"
    ));
    for (name, sz) in [("inference bf16", 2usize), ("inference f32", 4)] {
        let i = inference(cfg, seq, batch, sz);
        s.push_str(&format!(
            "{:<22} {:>8.2} {:>8.2} {:>8} {:>8} {:>8.2} {:>8.2}\n",
            name,
            gib(i.weights),
            gib(i.kv_cache),
            "-",
            "-",
            gib(i.activations + i.logits),
            gib(i.peak)
        ));
    }
    for (name, sz) in [("training bf16 mixed", 2usize), ("training f32", 4)] {
        let t = training(cfg, seq, batch, sz);
        s.push_str(&format!(
            "{:<22} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2}\n",
            name,
            gib(t.weights),
            gib(t.grads),
            gib(t.optimizer),
            gib(t.master),
            gib(t.activations + t.logits),
            gib(t.peak)
        ));
    }
    s
}
