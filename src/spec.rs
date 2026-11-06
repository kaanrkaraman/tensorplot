//! TOML architecture spec.

use serde::Deserialize;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    #[serde(rename = "layer")]
    pub layers: Vec<Layer>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Conv,
    Pool,
    Fc,
    Softmax,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub kind: Kind,
    /// Caption under the block.
    #[serde(default)]
    pub name: String,
    /// Conv: output channels of each sub-layer, one box per entry.
    #[serde(default)]
    pub channels: Vec<u32>,
    /// Spatial size (H = W). Conv inherits the previous size, pool halves it.
    pub size: Option<u32>,
    /// Fc / softmax: number of units.
    pub units: Option<u32>,
    /// Draw the activation band (PlotNeuralNet `RightBandedBox`).
    #[serde(default)]
    pub relu: bool,
    /// Gap before this layer in cm. Default 2, pool and softmax attach (0).
    pub gap: Option<f64>,
    /// Depth label override, e.g. "K"; "" hides it.
    pub label: Option<String>,
    /// Geometry overrides in raw PlotNeuralNet units (scaled by 0.2).
    pub height: Option<f64>,
    pub depth: Option<f64>,
    pub width: Option<Vec<f64>>,
}

/// # Errors
/// Invalid TOML or unknown fields.
pub fn parse(src: &str) -> Result<Spec, toml::de::Error> {
    toml::from_str(src)
}
