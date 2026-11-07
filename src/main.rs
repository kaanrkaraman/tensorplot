use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Parser;
use tensorplot::{hf, onnx, scene, spec, svg, tikz};

/// Neural network architecture diagrams.
#[derive(Parser)]
#[command(version)]
struct Cli {
    /// Architecture: spec (.toml), Hugging Face config (.json) or ONNX model (.onnx).
    input: PathBuf,
    /// Output file; format from extension: .svg, .png, .pdf, .tex.
    #[arg(short, long)]
    output: PathBuf,
    /// TikZ only: emit a bare tikzpicture to \input into a paper.
    #[arg(long)]
    snippet: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let src =
        std::fs::read(&cli.input).with_context(|| format!("reading {}", cli.input.display()))?;
    let text = || std::str::from_utf8(&src).context("input is not UTF-8");
    let spec = match cli.input.extension().and_then(|e| e.to_str()) {
        Some("onnx") => onnx::parse(&src)?,
        Some("json") => hf::parse(text()?)?,
        _ => spec::parse(text()?)?,
    };
    let scene = scene::build(&spec)?;
    let ext = cli
        .output
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    let bytes = match ext {
        "svg" => svg::render(&scene).into_bytes(),
        "png" => svg::png(&scene)?,
        "pdf" => svg::pdf(&scene)?,
        "tex" => tikz::render(&scene, cli.snippet).into_bytes(),
        _ => bail!("unknown output extension {ext:?}; use .svg, .png, .pdf or .tex"),
    };
    std::fs::write(&cli.output, bytes).with_context(|| format!("writing {}", cli.output.display()))
}
