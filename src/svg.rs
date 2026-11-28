//! SVG and PNG backends. Projection matches TikZ defaults so output equals the `.tex`.

use std::fmt::Write;

#[cfg(feature = "cli")]
use anyhow::{Context, Result};

use crate::scene::{
    Anchor, EDGE, Font, INNER_SEP, P3, PT_PER_CM, Prim, Rgb, Scene, page, text_bbox_cm,
};

const MARGIN: f64 = 30.0;
#[cfg(feature = "cli")]
const PNG_ZOOM: f32 = 3.0;

/// Page point in pt, y down.
fn proj(p: P3) -> (f64, f64) {
    flat(page(p))
}

/// Page cm (y up) → pt (y down).
fn flat((x, y): (f64, f64)) -> (f64, f64) {
    (x * PT_PER_CM, -y * PT_PER_CM)
}

fn color(Rgb(r, g, b): Rgb) -> String {
    let c = |v: f64| (v * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", c(r), c(g), c(b))
}

#[must_use]
pub fn render(scene: &Scene) -> String {
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    let mut grow = |(x, y): (f64, f64)| {
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
    };
    for p in &scene.prims {
        match p {
            Prim::Poly { pts, .. } => pts.iter().map(|&p| proj(p)).for_each(&mut grow),
            Prim::Connection { pts, .. } => pts.iter().map(|&p| proj(p)).for_each(&mut grow),
            Prim::Dashed(a, b) => [*a, *b].into_iter().map(proj).for_each(&mut grow),
            Prim::Frame { lo, hi } => {
                grow(flat(*lo));
                grow(flat(*hi));
            }
            Prim::Text {
                at,
                shift,
                anchor,
                rotate,
                font,
                text,
            } => {
                let (lo, hi) = text_bbox_cm(*at, *shift, *anchor, *rotate, *font, text);
                grow(flat(lo));
                grow(flat(hi));
            }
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
            Prim::Connection { pts, arrow } => connection(&mut s, pts, *arrow),
            Prim::Frame { lo, hi } => {
                let ((x0, y1), (x1, y0)) = (flat(*lo), flat(*hi));
                let _ = writeln!(
                    s,
                    r#"<rect x="{x0:.2}" y="{y0:.2}" width="{:.2}" height="{:.2}" rx="6" fill="none" stroke="black" stroke-width="0.8" stroke-dasharray="4 3" opacity="0.6"/>"#,
                    x1 - x0,
                    y1 - y0
                );
            }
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
                    Anchor::South => (0.0, -INNER_SEP - 0.22 * size, "middle"),
                    Anchor::SouthEast => (-INNER_SEP, -INNER_SEP - 0.22 * size, "end"),
                    Anchor::SouthWest => (INNER_SEP, -INNER_SEP - 0.22 * size, "start"),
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

/// PNN `connection` + `\midarrow`: ultra thick (1.6pt) line, Stealth tip centered on
/// segment `arrow`.
fn connection(s: &mut String, pts: &[P3], arrow: usize) {
    let page: Vec<(f64, f64)> = pts.iter().map(|&p| proj(p)).collect();
    let ((ax, ay), (bx, by)) = (page[arrow], page[arrow + 1]);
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
        r#"<g opacity="0.7"><polyline points="{}" fill="none" stroke="{c}" stroke-width="1.6"/><polygon points="{}" fill="{c}"/></g>"#,
        page.iter()
            .map(|(x, y)| format!("{x:.2},{y:.2}"))
            .collect::<Vec<_>>()
            .join(" "),
        tip.join(" ")
    );
}

fn escape(t: &str) -> String {
    t.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(feature = "cli")]
fn tree(scene: &Scene) -> Result<resvg::usvg::Tree> {
    let mut opt = resvg::usvg::Options::default();
    opt.fontdb_mut().load_system_fonts();
    Ok(resvg::usvg::Tree::from_str(&render(scene), &opt)?)
}

#[cfg(feature = "cli")]
/// Vector PDF with embedded fonts.
///
/// # Errors
/// The generated SVG fails to parse or convert.
pub fn pdf(scene: &Scene) -> Result<Vec<u8>> {
    svg2pdf::to_pdf(
        &tree(scene)?,
        svg2pdf::ConversionOptions::default(),
        svg2pdf::PageOptions::default(),
    )
    .map_err(|e| anyhow::anyhow!("PDF conversion: {e}"))
}

#[cfg(feature = "cli")]
/// # Errors
/// The generated SVG fails to parse or the canvas is empty.
pub fn png(scene: &Scene) -> Result<Vec<u8>> {
    let tree = tree(scene)?;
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
    // Opaque (white background), so drop alpha; tiny-skia's own encoder compresses poorly.
    let rgb: Vec<u8> = pixmap
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[r, g, b, _]| [r, g, b])
        .collect();
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, pixmap.width(), pixmap.height());
    enc.set_color(png::ColorType::Rgb);
    enc.set_compression(png::Compression::High);
    enc.write_header()?.write_image_data(&rgb)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Anchor, Font, Prim, Scene, build, text_bbox_cm};

    fn parse_viewbox(svg: &str) -> [f64; 4] {
        let start = svg.find("viewBox=\"").unwrap() + 9;
        let end = start + svg[start..].find('"').unwrap();
        let nums: Vec<f64> = svg[start..end]
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        [nums[0], nums[1], nums[2], nums[3]]
    }

    #[test]
    fn viewbox_contains_long_and_shifted_captions() {
        let spec = crate::spec::parse(
            r#"
            [[layer]]
            kind = "embed"
            name = "Patch Embedding (16x16)"
            dim = 768
            seq = 197
            "#,
        )
        .unwrap();
        let scene = build(&spec).unwrap();
        let svg = render(&scene);
        let [vx, vy, vw, vh] = parse_viewbox(&svg);
        let (lo, hi) = scene
            .prims
            .iter()
            .find_map(|p| match p {
                Prim::Text {
                    at,
                    shift,
                    anchor,
                    rotate,
                    font,
                    text,
                } if text == "Patch Embedding (16x16)" => {
                    Some(text_bbox_cm(*at, *shift, *anchor, *rotate, *font, text))
                }
                _ => None,
            })
            .unwrap();
        let (x_min, y_max) = flat(lo);
        let (x_max, y_min) = flat(hi);
        assert!(vx < x_min, "viewBox left {vx} clips caption {x_min}");
        assert!(vx + vw > x_max, "viewBox right clips caption");
        assert!(vy < y_min, "viewBox top clips caption");
        assert!(
            vy + vh > y_max,
            "viewBox bottom {vy}+{vh} clips caption {y_max}"
        );
    }

    #[test]
    fn escapes_xml_and_handles_empty_scene() {
        let empty = render(&Scene::default());
        assert!(empty.starts_with("<svg ") && empty.ends_with("</svg>\n"));
        let scene = Scene {
            prims: vec![Prim::Text {
                at: [0.0, 0.0, 0.0],
                shift: (0.0, 0.0),
                anchor: Anchor::North,
                rotate: 0.0,
                font: Font::Normal,
                text: "a & b <c>".into(),
            }],
        };
        let out = render(&scene);
        assert!(out.contains("a &amp; b &lt;c&gt;"));
    }
}
