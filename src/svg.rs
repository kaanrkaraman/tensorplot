//! SVG and PNG backends. Projection matches TikZ defaults so output equals the `.tex`.

use std::fmt::Write;

use anyhow::{Context, Result};

use crate::scene::{Anchor, EDGE, Font, P3, Prim, Rgb, Scene};

const PT_PER_CM: f64 = 28.3465;
/// TikZ default `z={(-3.85mm,-3.85mm)}`.
const ZK: f64 = 0.385;
/// TikZ default node `inner sep`, 0.333em at 10pt.
const INNER_SEP: f64 = 3.33;
const MARGIN: f64 = 30.0;
const PNG_ZOOM: f32 = 3.0;

/// Page point in pt, y down.
fn proj([x, y, z]: P3) -> (f64, f64) {
    ((x - ZK * z) * PT_PER_CM, -(y - ZK * z) * PT_PER_CM)
}

fn color(Rgb(r, g, b): Rgb) -> String {
    let c = |v: f64| (v * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", c(r), c(g), c(b))
}

#[must_use]
pub fn render(scene: &Scene) -> String {
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    let mut grow = |p: P3| {
        let (x, y) = proj(p);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
    };
    for p in &scene.prims {
        match p {
            Prim::Poly { pts, .. } => pts.iter().copied().for_each(&mut grow),
            Prim::Dashed(a, b) | Prim::Connection(a, b) => [*a, *b].into_iter().for_each(&mut grow),
            Prim::Text { at, .. } => grow(*at),
        }
    }
    if x0 > x1 {
        (x0, y0, x1, y1) = (0.0, 0.0, 0.0, 0.0);
    }
    let (vx, vy, w, h) = (
        x0 - MARGIN,
        y0 - MARGIN,
        x1 - x0 + 2.0 * MARGIN,
        y1 - y0 + 2.0 * MARGIN,
    );

    let mut s = String::new();
    let _ = writeln!(
        s,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w:.1}pt" height="{h:.1}pt" viewBox="{vx:.2} {vy:.2} {w:.2} {h:.2}" font-family="Latin Modern Roman, CMU Serif, Computer Modern, serif" stroke-linejoin="round">"#
    );
    for p in &scene.prims {
        match p {
            Prim::Poly { pts, fill, stroke } => {
                let pts: Vec<String> = pts
                    .iter()
                    .map(|&p| {
                        let (x, y) = proj(p);
                        format!("{x:.2},{y:.2}")
                    })
                    .collect();
                let fill = fill.map_or_else(
                    || r#"fill="none""#.to_string(),
                    |(c, o)| format!(r#"fill="{}" fill-opacity="{o}""#, color(c)),
                );
                let _ = writeln!(
                    s,
                    r#"<polygon points="{}" {fill} stroke="{}" stroke-width="0.4"/>"#,
                    pts.join(" "),
                    color(*stroke)
                );
            }
            Prim::Dashed(a, b) => {
                let ((ax, ay), (bx, by)) = (proj(*a), proj(*b));
                let _ = writeln!(
                    s,
                    r#"<line x1="{ax:.2}" y1="{ay:.2}" x2="{bx:.2}" y2="{by:.2}" stroke="black" stroke-width="0.4" stroke-dasharray="3 2" opacity="0.7"/>"#
                );
            }
            Prim::Connection(a, b) => connection(&mut s, proj(*a), proj(*b)),
            Prim::Text {
                at,
                shift,
                anchor,
                rotate,
                font,
                text,
            } => {
                let (x, y) = proj(*at);
                let (x, y) = (x + shift.0, y - shift.1);
                let size = if *font == Font::Small { 9.0 } else { 10.0 };
                let weight = if *font == Font::Bold {
                    r#" font-weight="bold""#
                } else {
                    ""
                };
                // Baseline offsets approximate TikZ anchors for Latin Modern metrics.
                let (tx, ty, ta) = match anchor {
                    Anchor::North => (0.0, INNER_SEP + 0.72 * size, "middle"),
                    Anchor::East => (-INNER_SEP, 0.35 * size, "end"),
                };
                let _ = writeln!(
                    s,
                    r#"<text transform="translate({x:.2} {y:.2}) rotate({r})" x="{tx:.2}" y="{ty:.2}" font-size="{size}"{weight} text-anchor="{ta}">{}</text>"#,
                    escape(text),
                    r = -rotate
                );
            }
        }
    }
    s.push_str("</svg>\n");
    s
}

/// PNN `connection` + `\midarrow`: ultra thick (1.6pt) line, Stealth tip centered on it.
fn connection(s: &mut String, (ax, ay): (f64, f64), (bx, by): (f64, f64)) {
    let (dx, dy) = (bx - ax, by - ay);
    let len = dx.hypot(dy).max(1e-9);
    let (ux, uy) = (dx / len, dy / len);
    let (mx, my) = ((ax + bx) / 2.0, (ay + by) / 2.0);
    // Stealth for 0.8mm lines: ~12pt long, 9pt wide, inset 3.9pt.
    let at =
        |along: f64, across: f64| (mx + ux * along - uy * across, my + uy * along + ux * across);
    let tip = [at(6.0, 0.0), at(-6.0, 4.5), at(-2.1, 0.0), at(-6.0, -4.5)];
    let tip: Vec<String> = tip.iter().map(|(x, y)| format!("{x:.2},{y:.2}")).collect();
    let c = color(EDGE);
    let _ = writeln!(
        s,
        r#"<g opacity="0.7"><line x1="{ax:.2}" y1="{ay:.2}" x2="{bx:.2}" y2="{by:.2}" stroke="{c}" stroke-width="1.6"/><polygon points="{}" fill="{c}"/></g>"#,
        tip.join(" ")
    );
}

fn escape(t: &str) -> String {
    t.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// # Errors
/// The generated SVG fails to parse or the canvas is empty.
pub fn png(scene: &Scene) -> Result<Vec<u8>> {
    let mut opt = resvg::usvg::Options::default();
    opt.fontdb_mut().load_system_fonts();
    let tree = resvg::usvg::Tree::from_str(&render(scene), &opt)?;
    let size = tree
        .size()
        .to_int_size()
        .scale_by(PNG_ZOOM)
        .context("image too large")?;
    let mut pixmap =
        resvg::tiny_skia::Pixmap::new(size.width(), size.height()).context("empty canvas")?;
    pixmap.fill(resvg::tiny_skia::Color::WHITE);
    resvg::render(
        &tree,
        resvg::tiny_skia::Transform::from_scale(PNG_ZOOM, PNG_ZOOM),
        &mut pixmap.as_mut(),
    );
    Ok(pixmap.encode_png()?)
}
