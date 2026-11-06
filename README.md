# tensorplot

Neural network architecture diagrams for papers — CNNs to LLMs.
Inspired by [PlotNeuralNet](https://github.com/HarisIqbal88/PlotNeuralNet) (MIT), rewritten in Rust,
same visual style, no LaTeX required (but TikZ output when you want it).

![VGG16](docs/vgg16.png)

## Usage

```sh
cargo run -- examples/vgg16.toml -o vgg16.svg          # SVG
cargo run -- examples/vgg16.toml -o vgg16.png          # PNG
cargo run -- examples/vgg16.toml -o vgg16.tex          # standalone TikZ (pdflatex)
cargo run -- examples/vgg16.toml -o fig.tex --snippet  # bare tikzpicture for \input
```

The snippet needs `\usepackage{tikz}` and `\usetikzlibrary{arrows.meta}` in your preamble.

## Spec

Layers are laid out left to right; sizes are derived from the dimensions.

```toml
[[layer]]
kind = "conv"            # conv | pool | fc | softmax
name = "conv1"           # caption
channels = [64, 64]      # one box per conv
size = 224               # spatial size; conv inherits, pool halves
relu = true              # activation band

[[layer]]
kind = "pool"
```

Optional per layer: `units` (fc/softmax), `gap` (cm before the layer), `label` (depth label, `""` hides),
`height` / `depth` / `width` (raw PlotNeuralNet units).

## Roadmap

- Transformer / LLM layers: attention (MHA/GQA/MQA/MLA), RMSNorm, SwiGLU, MoE, `×N` repeat blocks
- Inputs: Hugging Face `config.json`, ONNX
- Branches and skip connections
- PDF output, WASM playground
