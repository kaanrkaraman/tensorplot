# tensorplot

Neural network architecture diagrams for papers — CNNs to LLMs.
Inspired by [PlotNeuralNet](https://github.com/HarisIqbal88/PlotNeuralNet) (MIT), rewritten in Rust,
same visual style, no LaTeX required (but TikZ output when you want it).

![VGG16](docs/vgg16.png)
![DeepSeek-V3 from its config.json](docs/deepseek-v3.png)

## Usage

```sh
cargo run -- examples/vgg16.toml -o vgg16.svg              # SVG
cargo run -- examples/vgg16.toml -o vgg16.png              # PNG
cargo run -- examples/vgg16.toml -o vgg16.pdf              # vector PDF, fonts embedded
cargo run -- examples/vgg16.toml -o vgg16.tex              # standalone TikZ (pdflatex)
cargo run -- examples/vgg16.toml -o fig.tex --snippet      # bare tikzpicture for \input
cargo run -- examples/hf/deepseek-v3.json -o ds.svg        # Hugging Face config.json
cargo run -- examples/onnx/tiny-resnet.onnx -o resnet.svg  # ONNX model
```

The snippet needs `\usepackage{tikz}` and `\usetikzlibrary{arrows.meta}` in your preamble.

**Playground:** `docs/playground/` runs the same renderer as WASM in the browser: edit a spec,
open a `.json` / `.onnx`, download SVG or TikZ. Serve it with `python3 -m http.server -d docs`
and open `/playground/`. Rebuild with `docs/playground/build.sh` (needs the
`wasm32-unknown-unknown` target).

## Spec

Layers are laid out left to right; sizes are derived from the dimensions.

```toml
[[layer]]
kind = "conv"            # see kinds below
name = "conv1"           # caption
channels = [64, 64]      # one box per conv
size = 224               # spatial size; conv inherits, pool halves
relu = true              # activation band

[[layer]]
kind = "pool"
```

| kind | needs | draws |
|---|---|---|
| `conv` | `channels`, `size` | one box per channel entry |
| `pool` | `size` (inherited) | attached slab, halves size |
| `fc` | `units` | long bar |
| `softmax` | — | attached bar |
| `embed` | `dim`, optional `seq`, `units` (vocab) | token embedding |
| `norm` | `dim`; `rms = true` for RMSNorm | thin slab |
| `attention` | `heads`, `dim`; `kv_heads` (GQA/MQA), `kv_rank` (MLA) | Q, (latent), K, V, O; box width shows head count |
| `ffn` | `hidden`, `dim`; `act = "swiglu" \| "gelu" \| "relu"` | gate/up/down projections |
| `moe` | `experts`, `hidden`, `dim`; `top_k`, `shared` | router, shared and routed experts, active ones banded |
| `repeat` | `times`, nested `[[layer.layer]]` | dashed frame labelled `×N` |

`dim` and `seq` are inherited like `size`. See `examples/llama3-8b.toml`.

**Graph:** every layer can take

- `id` — reference name (defaults to `name`)
- `from = ["a", "b"]` — inputs (default: previous layer). A second consumer of the same input
  branches onto a new row; several inputs merge (`examples/inception.toml`)
- `skip = ["a"]` — residual: `a`'s output is added to this layer's input, drawn as an arc
  (`examples/resnet18.toml`)
- `row` — explicit vertical offset in cm

Optional per layer: `gap` (cm before the layer), `label` (depth label, `""` hides),
`height` / `depth` / `width` (raw PlotNeuralNet units).

## Importers

- **Hugging Face `config.json`** (decoder-only LLMs): Llama, Mistral/Mixtral, Qwen, DeepSeek
  (MLA, dense-then-MoE layers), GPT-2 key aliases, and multimodal `text_config`.
- **ONNX**: Conv, pooling, Gemm/MatMul, Softmax and LayerNorm become layers; activations add the
  band; `Add` of an identity becomes a skip, other `Add`s and `Concat` merge. Other ops pass
  through. Shapes come from the weight initializers and the graph input; no onnxruntime needed.
