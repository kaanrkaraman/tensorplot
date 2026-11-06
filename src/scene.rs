//! Layout: spec → backend-neutral 3D scene (cm), drawn in PlotNeuralNet's style.

use anyhow::{Result, bail};

use crate::spec::{Kind, Layer, Spec};

pub type P3 = [f64; 3];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rgb(pub f64, pub f64, pub f64);

// PlotNeuralNet palette: its xcolor `rgb:` mixes, normalized.
pub const CONV: Rgb = Rgb(1.0, 0.8, 0.4);
pub const CONV_RELU: Rgb = Rgb(1.0, 0.667, 0.333);
pub const POOL: Rgb = Rgb(0.769, 0.0, 0.0);
pub const FC: Rgb = Rgb(0.6, 0.4, 0.8);
pub const FC_RELU: Rgb = Rgb(0.643, 0.286, 0.643);
pub const SOFTMAX: Rgb = Rgb(0.417, 0.0, 0.417);
pub const EDGE: Rgb = Rgb(0.083, 0.333, 0.333);
pub const BLACK: Rgb = Rgb(0.0, 0.0, 0.0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    /// Text hangs below the point.
    North,
    /// Text ends left of the point.
    East,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Font {
    Normal,
    Small,
    Bold,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Prim {
    /// Closed polygon, solid 0.4pt stroke, optional translucent fill.
    Poly {
        pts: Vec<P3>,
        fill: Option<(Rgb, f64)>,
        stroke: Rgb,
    },
    /// Hidden box edge: densely dashed, opacity 0.7.
    Dashed(P3, P3),
    /// Ultra-thick edge-colored line with an arrowhead at its middle.
    Connection(P3, P3),
    Text {
        at: P3,
        /// Extra page-space offset in pt (unrotated).
        shift: (f64, f64),
        anchor: Anchor,
        /// Degrees, counter-clockwise on the page.
        rotate: f64,
        font: Font,
        text: String,
    },
}

#[derive(Debug, Default)]
pub struct Scene {
    pub prims: Vec<Prim>,
}

/// PlotNeuralNet's default `scale=.2`.
const SCALE: f64 = 0.2;
/// PNN centers the depth label `7*z` pt along a depth edge whose page length is `z*15.43` pt.
const ZLABEL_T: f64 = 0.4537;
/// Page angle of the depth axis (TikZ default z vector points down-left).
const DEPTH_ANGLE: f64 = 45.0;

struct Style {
    fill: Rgb,
    opacity: f64,
    band: Option<Rgb>,
}

/// One resolved block in raw PNN units.
struct Block {
    widths: Vec<f64>,
    height: f64,
    depth: f64,
    style: Style,
    xlabels: Vec<String>,
    zlabel: Option<String>,
    gap: f64,
}

/// PNN's hand-picked VGG sizes fit `5.1 * log2(size)` (224 → 40, 56 → 30).
fn side(size: u32) -> f64 {
    5.1 * f64::from(size).log2()
}

fn band(relu: bool, c: Rgb) -> Option<Rgb> {
    relu.then_some(c)
}

fn resolve(l: &Layer, size: Option<u32>, prev_depth: Option<f64>) -> Result<Block> {
    let need_size = || match size {
        Some(s) => Ok(s),
        None => bail!(
            "{:?} layer {:?} needs `size` (or a preceding layer with one)",
            l.kind,
            l.name
        ),
    };
    let need_units = || match l.units {
        Some(u) => Ok(u),
        None => bail!("{:?} layer {:?} needs `units`", l.kind, l.name),
    };
    let gap = l.gap.unwrap_or(match l.kind {
        Kind::Pool | Kind::Softmax => 0.0,
        Kind::Conv | Kind::Fc => 2.0,
    });
    let b = match l.kind {
        Kind::Conv => {
            if l.channels.is_empty() && l.width.is_none() {
                bail!("conv layer {:?} needs `channels`", l.name);
            }
            let s = need_size()?;
            Block {
                widths: l
                    .channels
                    .iter()
                    .map(|&c| (f64::from(c).log2() - 4.0).max(1.0))
                    .collect(),
                height: side(s),
                depth: side(s),
                style: Style {
                    fill: CONV,
                    opacity: 0.4,
                    band: band(l.relu, CONV_RELU),
                },
                xlabels: l.channels.iter().map(u32::to_string).collect(),
                zlabel: Some(s.to_string()),
                gap,
            }
        }
        Kind::Pool => {
            let s = need_size()?;
            Block {
                widths: vec![1.0],
                height: side(s),
                depth: side(s),
                style: Style {
                    fill: POOL,
                    opacity: 0.5,
                    band: None,
                },
                xlabels: vec![],
                zlabel: None,
                gap,
            }
        }
        Kind::Fc => {
            let u = need_units()?;
            Block {
                widths: vec![3.0],
                height: 3.0,
                depth: (f64::from(u) / 40.0).clamp(3.0, 100.0),
                style: Style {
                    fill: FC,
                    opacity: 0.4,
                    band: band(l.relu, FC_RELU),
                },
                xlabels: vec!["1".into()],
                zlabel: Some(u.to_string()),
                gap,
            }
        }
        Kind::Softmax => Block {
            widths: vec![1.5],
            height: 3.0,
            depth: l
                .units
                .map(|u| (f64::from(u) / 40.0).clamp(3.0, 100.0))
                .or(prev_depth)
                .unwrap_or(25.0),
            style: Style {
                fill: SOFTMAX,
                opacity: 0.8,
                band: None,
            },
            xlabels: vec![],
            zlabel: None,
            gap,
        },
    };
    Ok(Block {
        widths: l.width.clone().unwrap_or(b.widths),
        height: l.height.unwrap_or(b.height),
        depth: l.depth.or(l.height).unwrap_or(b.depth),
        zlabel: l.label.clone().or(b.zlabel).filter(|t| !t.is_empty()),
        ..b
    })
}

/// Lay layers out left to right and emit primitives.
///
/// # Errors
/// A layer lacks the dimensions its kind needs.
pub fn build(spec: &Spec) -> Result<Scene> {
    let mut prims = Vec::new();
    let mut conns = Vec::new();
    let mut size: Option<u32> = None;
    let mut prev_depth = None;
    let mut east = 0.0;
    for (i, l) in spec.layers.iter().enumerate() {
        size = match l.kind {
            Kind::Conv => l.size.or(size),
            Kind::Pool => l.size.or(size.map(|s| (s / 2).max(1))),
            Kind::Fc | Kind::Softmax => size,
        };
        let b = resolve(l, size, prev_depth)?;
        let west = if i == 0 { 0.0 } else { east + b.gap };
        if i > 0 && b.gap > 0.0 {
            conns.push(Prim::Connection([east, 0.0, 0.0], [west, 0.0, 0.0]));
        }
        let ylabel = (i == 0).then(|| size.map(|s| s.to_string())).flatten();
        east = block(&mut prims, west, &b, ylabel, &l.name);
        prev_depth = Some(b.depth);
    }
    if !spec.layers.is_empty() {
        conns.push(Prim::Connection([east, 0.0, 0.0], [east + 1.5, 0.0, 0.0]));
    }
    prims.extend(conns);
    Ok(Scene { prims })
}

fn poly(pts: Vec<P3>, fill: Option<(Rgb, f64)>, stroke: Rgb) -> Prim {
    Prim::Poly { pts, fill, stroke }
}

fn text(at: P3, anchor: Anchor, rotate: f64, font: Font, text: &str) -> Prim {
    Prim::Text {
        at,
        shift: (0.0, 0.0),
        anchor,
        rotate,
        font,
        text: text.into(),
    }
}

fn lerp(a: P3, b: P3, t: f64) -> P3 {
    [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * t)
}

/// Port of PNN `Box` / `RightBandedBox`, same draw order. Returns east x.
fn block(out: &mut Vec<Prim>, x0: f64, b: &Block, ylabel: Option<String>, caption: &str) -> f64 {
    let (y, z) = (b.height * SCALE / 2.0, b.depth * SCALE / 2.0);
    let fill = Some((b.style.fill, b.style.opacity));
    let bandfill = b.style.band.map(|c| (c, 0.6));
    let mut k = x0;
    for (i, w) in b.widths.iter().enumerate() {
        let l = k;
        k += w * SCALE;
        let r = k - w * SCALE / 3.0;
        let [a, bb, c, d, e, f, g, h] = [
            [l, y, z],
            [l, -y, z],
            [k, -y, z],
            [k, y, z],
            [k, y, -z],
            [k, -y, -z],
            [l, -y, -z],
            [l, y, -z],
        ];
        out.push(poly(vec![d, a, bb, c], fill, BLACK));
        out.push(poly(vec![d, a, h, e], fill, BLACK));
        out.extend([Prim::Dashed(f, g), Prim::Dashed(bb, g), Prim::Dashed(h, g)]);
        if let (Some(bf), Some(bc)) = (bandfill, b.style.band) {
            out.push(poly(vec![d, [r, y, z], [r, -y, z], c], Some(bf), bc));
            out.push(poly(vec![d, [r, y, z], [r, y, -z], e], Some(bf), bc));
            out.push(poly(vec![d, a, bb, c], None, BLACK));
            out.push(poly(vec![d, a, h, e], None, BLACK));
        }
        if let Some(t) = b.xlabels.get(i)
            && !t.is_empty()
        {
            out.push(text(lerp(bb, c, 0.5), Anchor::North, 0.0, Font::Normal, t));
        }
    }
    let east_face = vec![[k, y, z], [k, y, -z], [k, -y, -z], [k, -y, z]];
    out.push(poly(east_face.clone(), fill, BLACK));
    if let (Some(bf), Some(bc)) = (bandfill, b.style.band) {
        out.push(poly(east_face.clone(), Some(bf), bc));
        out.push(poly(east_face, None, BLACK));
    }
    if let Some(t) = &b.zlabel {
        let at = lerp([k, -y, z], [k, -y, -z], ZLABEL_T);
        out.push(text(at, Anchor::North, DEPTH_ANGLE, Font::Small, t));
    }
    if let Some(t) = ylabel {
        out.push(text([x0, 0.0, z], Anchor::East, 0.0, Font::Normal, &t));
    }
    if !caption.is_empty() {
        out.push(Prim::Text {
            at: [(x0 + k) / 2.0, -y, z],
            shift: (0.0, -16.0),
            anchor: Anchor::North,
            rotate: 0.0,
            font: Font::Bold,
            text: caption.into(),
        });
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vgg16_chain_layout() {
        let spec = crate::spec::parse(include_str!("../examples/vgg16.toml")).unwrap();
        let scene = build(&spec).unwrap();
        let conns: Vec<_> = scene
            .prims
            .iter()
            .filter_map(|p| match p {
                Prim::Connection(a, b) => Some((a[0], b[0])),
                _ => None,
            })
            .collect();
        // 5 conv stages + fc6/fc7/fc8 get arrows, plus the output arrow; pools attach.
        assert_eq!(conns.len(), 8);
        // conv1 (2 boxes of 2) + pool (1) = 5 units * 0.2 = 1 cm, then gap 2.
        assert!((conns[0].0 - 1.0).abs() < 1e-9 && (conns[0].1 - 3.0).abs() < 1e-9);
        // every arrow points right
        assert!(conns.iter().all(|(a, b)| b > a));
    }

    #[test]
    fn pool_without_size_errors() {
        let spec = crate::spec::parse("[[layer]]\nkind = \"pool\"").unwrap();
        assert!(build(&spec).is_err());
    }
}
