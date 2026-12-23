//! Model presets the shape grids are derived from.

use crate::schema::{MlaShape, ModelShape};

pub const PRESETS: &[&str] = &[
    "distilbert",
    "qwen3-0.6b",
    "qwen3-moe-small",
    "deepseek-v3-small",
];

/// Dimensions of a named model. The MoE and DeepSeek entries are scaled down versions of
/// the released architectures, sized to what trains on a single node.
pub fn preset(name: &str) -> Option<ModelShape> {
    let shape = match name {
        "distilbert" => ModelShape {
            d_model: 768,
            d_ff: 3072,
            vocab: 30522,
            heads: 12,
            kv_heads: 12,
            head_dim: 64,
            seq: 512,
            batch: 1,
            experts: None,
            moe_ff: None,
            top_k: None,
            mla: None,
        },
        "qwen3-0.6b" => ModelShape {
            d_model: 1024,
            d_ff: 3072,
            vocab: 151936,
            heads: 16,
            kv_heads: 8,
            head_dim: 128,
            seq: 1024,
            batch: 1,
            experts: None,
            moe_ff: None,
            top_k: None,
            mla: None,
        },
        "qwen3-moe-small" => ModelShape {
            d_model: 1024,
            d_ff: 3072,
            vocab: 151936,
            heads: 16,
            kv_heads: 8,
            head_dim: 128,
            seq: 1024,
            batch: 1,
            experts: Some(64),
            moe_ff: Some(512),
            top_k: Some(8),
            mla: None,
        },
        "deepseek-v3-small" => ModelShape {
            d_model: 1024,
            d_ff: 3072,
            vocab: 129280,
            heads: 16,
            kv_heads: 16,
            head_dim: 192,
            seq: 1024,
            batch: 1,
            experts: Some(64),
            moe_ff: Some(512),
            top_k: Some(6),
            mla: Some(MlaShape {
                q_lora_rank: Some(512),
                kv_lora_rank: 256,
                qk_rope_head_dim: 64,
                qk_nope_head_dim: 128,
                v_head_dim: 128,
            }),
        },
        _ => return None,
    };
    Some(shape)
}
