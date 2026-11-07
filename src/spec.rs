//! Architecture spec: TOML, or built by the `hf` / `onnx` importers.

use serde::Deserialize;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    #[serde(rename = "layer")]
    pub layers: Vec<Layer>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    #[default]
    Conv,
    Pool,
    Fc,
    Softmax,
    Embed,
    Norm,
    Attention,
    Ffn,
    Moe,
    /// Wraps `layer` in a dashed frame labelled `×times`.
    Repeat,
}

/// Feed-forward activation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Act {
    #[default]
    Swiglu,
    Gelu,
    Relu,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub kind: Kind,
    /// Caption under the block.
    #[serde(default)]
    pub name: String,
    /// Reference name for `from` / `skip`; defaults to `name`.
    pub id: Option<String>,
    /// Inputs (ids). Default: the previous layer. Several = merge.
    #[serde(default)]
    pub from: Vec<String>,
    /// Vertical offset in cm. Default: first input's row, or a new row below when that
    /// input already feeds another layer (a branch).
    pub row: Option<f64>,
    /// Residual connections (ids) added to this layer's input, drawn as arcs over the top.
    #[serde(default)]
    pub skip: Vec<String>,

    /// Conv: output channels of each sub-layer, one box per entry.
    #[serde(default)]
    pub channels: Vec<u32>,
    /// Spatial size (H = W). Conv inherits the previous size, pool halves it.
    pub size: Option<u32>,
    /// Fc / softmax: number of units. Embed: vocabulary size.
    pub units: Option<u32>,
    /// Draw the activation band (PlotNeuralNet `RightBandedBox`).
    #[serde(default)]
    pub relu: bool,

    /// Transformer model width (d_model); inherited.
    pub dim: Option<u32>,
    /// Sequence length; inherited.
    pub seq: Option<u32>,
    /// Attention query heads.
    pub heads: Option<u32>,
    /// Attention key/value heads: = heads → MHA, 1 → MQA, else GQA.
    pub kv_heads: Option<u32>,
    /// Compressed KV latent rank → MLA.
    pub kv_rank: Option<u32>,
    /// FFN / expert intermediate size.
    pub hidden: Option<u32>,
    #[serde(default)]
    pub act: Act,
    /// Norm: RMSNorm instead of LayerNorm.
    #[serde(default)]
    pub rms: bool,
    /// MoE routed experts.
    pub experts: Option<u32>,
    /// MoE experts active per token.
    pub top_k: Option<u32>,
    /// MoE always-on shared experts.
    #[serde(default)]
    pub shared: u32,

    /// Repeat: count.
    pub times: Option<u32>,
    /// Repeat: the repeated layers (`[[layer.layer]]`).
    #[serde(default, rename = "layer")]
    pub layers: Vec<Layer>,

    /// Gap before this layer in cm. Default 2, pool and softmax attach (0).
    pub gap: Option<f64>,
    /// Depth label override, e.g. "K"; "" hides it.
    pub label: Option<String>,
    /// Geometry overrides in raw PlotNeuralNet units (scaled by 0.2).
    pub height: Option<f64>,
    pub depth: Option<f64>,
    pub width: Option<Vec<f64>>,
}

impl Layer {
    #[must_use]
    pub fn new(kind: Kind, name: &str) -> Self {
        Self {
            kind,
            name: name.into(),
            ..Self::default()
        }
    }

    /// Name used by `from` / `skip` references.
    #[must_use]
    pub fn key(&self) -> &str {
        self.id.as_deref().unwrap_or(&self.name)
    }
}

/// # Errors
/// Invalid TOML or unknown fields.
pub fn parse(src: &str) -> Result<Spec, toml::de::Error> {
    toml::from_str(src)
}
