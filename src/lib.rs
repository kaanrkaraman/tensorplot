pub mod hf;
pub mod onnx;
pub mod scene;
pub mod spec;
pub mod svg;
pub mod tikz;
#[cfg(target_arch = "wasm32")]
mod wasm;

/// Input format for [`render`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    Toml,
    HfJson,
    Onnx,
}

/// Output format for [`render`]; PNG and PDF live in [`svg`] behind the `cli` feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output {
    Svg,
    Tikz,
    TikzSnippet,
}

/// Source bytes → diagram text.
///
/// # Errors
/// The input fails to parse or lacks dimensions a layer needs.
pub fn render(src: &[u8], input: Input, output: Output) -> anyhow::Result<String> {
    let text = || std::str::from_utf8(src).map_err(|_| anyhow::anyhow!("input is not UTF-8"));
    let spec = match input {
        Input::Toml => spec::parse(text()?)?,
        Input::HfJson => hf::parse(text()?)?,
        Input::Onnx => onnx::parse(src)?,
    };
    let scene = scene::build(&spec)?;
    Ok(match output {
        Output::Svg => svg::render(&scene),
        Output::Tikz => tikz::render(&scene, false),
        Output::TikzSnippet => tikz::render(&scene, true),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_all_inputs_and_outputs() {
        let cases: &[(&[u8], Input)] = &[
            (include_bytes!("../examples/vgg16.toml"), Input::Toml),
            (
                include_bytes!("../examples/hf/llama3-8b.json"),
                Input::HfJson,
            ),
            (
                include_bytes!("../examples/onnx/tiny-resnet.onnx"),
                Input::Onnx,
            ),
        ];
        for &(src, input) in cases {
            assert!(
                render(src, input, Output::Svg)
                    .unwrap()
                    .starts_with("<svg ")
            );
            assert!(
                render(src, input, Output::Tikz)
                    .unwrap()
                    .contains("\\documentclass")
            );
            let snip = render(src, input, Output::TikzSnippet).unwrap();
            assert!(snip.contains("\\begin{tikzpicture}") && !snip.contains("\\documentclass"));
        }
        assert!(render(&[0xff, 0xfe], Input::Toml, Output::Svg).is_err());
    }
}
