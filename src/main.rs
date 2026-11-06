use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Parser;
use tensorplot::{scene, spec, svg, tikz};

/// Neural network architecture diagrams.
#[derive(Parser)]
#[command(version)]
struct Cli {
    /// Architecture spec (.toml).
    input: PathBuf,
    /// Output file; format from extension: .svg, .png, .tex.
    #[arg(short, long)]
    output: PathBuf,
    /// TikZ only: emit a bare tikzpicture to \input into a paper.
    #[arg(long)]
    snippet: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let src = std::fs::read_to_string(&cli.input)
        .with_context(|| format!("reading {}", cli.input.display()))?;
    let scene = scene::build(&spec::parse(&src)?)?;
    let ext = cli
        .output
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    let bytes = match ext {
        "svg" => svg::render(&scene).into_bytes(),
        "png" => svg::png(&scene)?,
        "tex" => tikz::render(&scene, cli.snippet).into_bytes(),
        _ => bail!("unknown output extension {ext:?}; use .svg, .png or .tex"),
    };
    std::fs::write(&cli.output, bytes).with_context(|| format!("writing {}", cli.output.display()))
}
