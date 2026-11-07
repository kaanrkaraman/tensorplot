//! Hugging Face `config.json` → decoder-only transformer spec.

use anyhow::{Context, Result};
use serde_json::Value;

use crate::spec::{Act, Kind, Layer, Spec};

/// First present key among HF's per-family aliases.
fn get(c: &Value, keys: &[&str]) -> Option<u32> {
    keys.iter()
        .find_map(|k| c.get(*k)?.as_u64())
        .and_then(|v| u32::try_from(v).ok())
}

fn layer(kind: Kind, f: impl FnOnce(&mut Layer)) -> Layer {
    let mut l = Layer::new(kind, "");
    f(&mut l);
    l
}

/// # Errors
/// Invalid JSON, or the config lacks hidden size, heads or layer count.
pub fn parse(src: &str) -> Result<Spec> {
    let root: Value = serde_json::from_str(src)?;
    // Multimodal configs nest the language model.
    let c = root.get("text_config").unwrap_or(&root);
    let need =
        |keys: &[&str]| get(c, keys).with_context(|| format!("config.json lacks {}", keys[0]));
    let dim = need(&["hidden_size", "n_embd", "d_model"])?;
    let heads = need(&["num_attention_heads", "n_head"])?;
    let depth = need(&["num_hidden_layers", "n_layer"])?;
    let kv_heads = get(c, &["num_key_value_heads"]).filter(|&k| k != heads);
    let kv_rank = get(c, &["kv_lora_rank"]);
    let hidden = get(c, &["intermediate_size", "n_inner"]).unwrap_or(4 * dim);
    let act_name = ["hidden_act", "activation_function"]
        .iter()
        .find_map(|k| c.get(*k)?.as_str())
        .unwrap_or("silu");
    let act = match act_name {
        "silu" | "swish" => Act::Swiglu,
        a if a.starts_with("gelu") => Act::Gelu,
        _ => Act::Relu,
    };
    let rms = c.get("rms_norm_eps").is_some();
    let experts =
        get(c, &["n_routed_experts", "num_local_experts", "num_experts"]).filter(|&n| n > 1);
    let dense_first = if experts.is_some() {
        get(c, &["first_k_dense_replace"]).unwrap_or(0).min(depth)
    } else {
        depth
    };

    let mut layers = vec![layer(Kind::Embed, |l| {
        l.id = Some("x".into());
        l.dim = Some(dim);
        l.seq = get(c, &["max_position_embeddings", "n_positions"]);
        l.units = get(c, &["vocab_size"]);
    })];
    // Residual stream: each block adds its attention input back after attention,
    // and its FFN input (the attention output) after the FFN.
    let mut pending: Option<String> = None;
    let mut input = "x".to_string();
    let groups = [(dense_first, false), (depth - dense_first, true)];
    for (g, (times, moe)) in groups.into_iter().enumerate().filter(|(_, (t, _))| *t > 0) {
        let attn = format!("attn{g}");
        let ffn = format!("ffn{g}");
        let block = vec![
            layer(Kind::Norm, |l| {
                l.rms = rms;
                l.gap = Some(3.0);
                l.skip.extend(pending.take());
            }),
            layer(Kind::Attention, |l| {
                l.id = Some(attn.clone());
                l.heads = Some(heads);
                l.kv_heads = kv_heads;
                l.kv_rank = kv_rank;
            }),
            layer(Kind::Norm, |l| {
                l.rms = rms;
                l.skip = vec![input.clone()];
            }),
            if moe {
                layer(Kind::Moe, |l| {
                    l.id = Some(ffn.clone());
                    l.hidden = get(c, &["moe_intermediate_size"]).or(Some(hidden));
                    l.experts = experts;
                    l.top_k = get(c, &["num_experts_per_tok"]);
                    l.shared = get(c, &["n_shared_experts", "num_shared_experts"]).unwrap_or(0);
                })
            } else {
                layer(Kind::Ffn, |l| {
                    l.id = Some(ffn.clone());
                    l.hidden = Some(hidden);
                    l.act = act;
                })
            },
        ];
        layers.push(layer(Kind::Repeat, |l| {
            l.name = if experts.is_none() {
                "decoder".into()
            } else if moe {
                "MoE decoder".into()
            } else {
                "dense decoder".into()
            };
            l.times = Some(times);
            l.layers = block;
        }));
        pending = Some(attn);
        input = ffn;
    }
    layers.push(layer(Kind::Norm, |l| {
        l.rms = rms;
        l.gap = Some(3.0);
        l.skip.extend(pending);
    }));
    layers.push(layer(Kind::Fc, |l| {
        l.name = "lm_head".into();
        l.gap = Some(3.0);
        l.units = get(c, &["vocab_size"]);
        l.depth = Some(30.0);
    }));
    layers.push(layer(Kind::Softmax, |_| {}));
    Ok(Spec { layers })
}

#[cfg(test)]
mod tests {
    use crate::scene::{Prim, build};

    fn captions(json: &str) -> Vec<String> {
        let scene = build(&super::parse(json).unwrap()).unwrap();
        scene
            .prims
            .into_iter()
            .filter_map(|p| match p {
                Prim::Text { text, .. } => Some(text),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn llama_gqa_swiglu() {
        let t = captions(include_str!("../examples/hf/llama3-8b.json"));
        assert!(t.iter().any(|s| s == "GQA (32 q, 8 kv heads)"));
        assert!(t.iter().any(|s| s == "SwiGLU FFN (14336)"));
        assert!(t.iter().any(|s| s == "decoder ×32"));
    }

    #[test]
    fn deepseek_mla_moe_dense_first() {
        let t = captions(include_str!("../examples/hf/deepseek-v3.json"));
        assert!(t.iter().any(|s| s == "MLA (128 heads, latent 512)"));
        assert!(t.iter().any(|s| s == "MoE (256 experts, top-8, 1 shared)"));
        assert!(t.iter().any(|s| s == "dense decoder ×3"));
        assert!(t.iter().any(|s| s == "MoE decoder ×58"));
    }

    #[test]
    fn gpt2_aliases() {
        let t = captions(
            r#"{"n_embd":768,"n_head":12,"n_layer":12,"n_positions":1024,"vocab_size":50257,"activation_function":"gelu_new"}"#,
        );
        assert!(t.iter().any(|s| s == "MHA (12 heads)"));
        assert!(t.iter().any(|s| s == "GELU FFN (3072)"));
        assert!(t.iter().any(|s| s == "LayerNorm"));
    }

    #[test]
    fn missing_fields_error() {
        assert!(super::parse("{}").is_err());
    }
}
