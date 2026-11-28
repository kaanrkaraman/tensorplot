//! Layout: spec → backend-neutral 3D scene (cm), drawn in PlotNeuralNet's style.

use anyhow::{Result, anyhow, bail};

use crate::spec::{Act, Kind, Layer, Spec};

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
pub const EMBED: Rgb = Rgb(0.4, 0.7, 0.4);
pub const NORM: Rgb = Rgb(0.6, 0.6, 0.6);
pub const QUERY: Rgb = Rgb(0.35, 0.55, 0.9);
pub const KEY: Rgb = Rgb(0.3, 0.75, 0.75);
pub const VALUE: Rgb = Rgb(0.55, 0.45, 0.85);
pub const LATENT: Rgb = Rgb(0.9, 0.5, 0.6);

/// TikZ default `z={(-3.85mm,-3.85mm)}`.
pub const ZK: f64 = 0.385;

/// Page position in cm (y up) under TikZ's default 3D projection.
#[must_use]
pub fn page([x, y, z]: P3) -> (f64, f64) {
    (x - ZK * z, y - ZK * z)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    /// Text hangs below the point.
    North,
    /// Text ends left of the point.
    East,
    /// Text sits above the point.
    South,
    /// Text sits above and ends left of the point.
    SouthEast,
    /// Text sits above and starts right of the point.
    SouthWest,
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
    /// Ultra-thick edge-colored polyline, arrowhead at the middle of segment `arrow`.
    Connection { pts: Vec<P3>, arrow: usize },
    /// Dashed rounded rectangle in page cm (the z = 0 plane): a repeat block.
    Frame { lo: (f64, f64), hi: (f64, f64) },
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
/// TeX points per cm.
pub const PT_PER_CM: f64 = 28.3465;
/// TikZ default node `inner sep`, 0.333em at 10pt.
pub const INNER_SEP: f64 = 3.33;
/// Rough width of a 10pt Latin Modern digit/letter, pt.
const CHAR_PT: f64 = 5.0;
/// Output arrow length after sink layers, cm.
const OUT_ARROW: f64 = 1.5;

fn char_pt(font: Font) -> f64 {
    match font {
        Font::Bold => 5.8,
        Font::Small => 4.8,
        Font::Normal => 5.3,
    }
}

fn caption_half_w_cm(caption: &str) -> f64 {
    if caption.is_empty() {
        0.0
    } else {
        caption.chars().count() as f64 * char_pt(Font::Bold) / 2.0 / PT_PER_CM
    }
}

/// Conservative page-space bounding box of a `Prim::Text` in cm (y up).
#[must_use]
pub(crate) fn text_bbox_cm(
    at: P3,
    shift: (f64, f64),
    anchor: Anchor,
    rotate: f64,
    font: Font,
    text: &str,
) -> ((f64, f64), (f64, f64)) {
    let (px, py) = page(at);
    let (ox, oy) = (px * PT_PER_CM + shift.0, py * PT_PER_CM + shift.1);
    let size = if font == Font::Small { 9.0 } else { 10.0 };
    let w = text.chars().count() as f64 * char_pt(font);
    let (lx0, lx1, ly0, ly1) = match anchor {
        Anchor::North => (
            -w / 2.0,
            w / 2.0,
            -INNER_SEP - size,
            -INNER_SEP + 0.15 * size,
        ),
        Anchor::East => (-INNER_SEP - w, -INNER_SEP, -0.63 * size, 0.50 * size),
        Anchor::South => (
            -w / 2.0,
            w / 2.0,
            INNER_SEP - 0.06 * size,
            INNER_SEP + 1.07 * size,
        ),
        Anchor::SouthEast => (
            -INNER_SEP - w,
            -INNER_SEP,
            INNER_SEP - 0.06 * size,
            INNER_SEP + 1.07 * size,
        ),
        Anchor::SouthWest => (
            INNER_SEP,
            INNER_SEP + w,
            INNER_SEP - 0.06 * size,
            INNER_SEP + 1.07 * size,
        ),
    };
    let (sin, cos) = rotate.to_radians().sin_cos();
    let corners = [(lx0, ly0), (lx1, ly0), (lx1, ly1), (lx0, ly1)].map(|(lx, ly)| {
        (
            (ox + lx * cos - ly * sin) / PT_PER_CM,
            (oy + lx * sin + ly * cos) / PT_PER_CM,
        )
    });
    bbox(corners.into_iter()).unwrap_or(((px, py), (px, py)))
}

struct Style {
    fill: Rgb,
    opacity: f64,
    band: Option<Rgb>,
}

/// One box run in raw PNN units; a layer is one or more of these, attached.
struct Block {
    widths: Vec<f64>,
    height: f64,
    depth: f64,
    style: Style,
    xlabels: Vec<String>,
    zlabel: Option<String>,
}

impl Block {
    fn new(width: f64, height: f64, depth: f64, fill: Rgb, opacity: f64) -> Self {
        Self {
            widths: vec![width],
            height,
            depth,
            style: Style {
                fill,
                opacity,
                band: None,
            },
            xlabels: vec![],
            zlabel: None,
        }
    }

    fn band(mut self, c: Rgb) -> Self {
        self.style.band = Some(c);
        self
    }

    fn x(mut self, t: impl Into<String>) -> Self {
        self.xlabels = vec![t.into()];
        self
    }
}

/// Inherited tensor dimensions at a layer's input.
#[derive(Clone, Copy, Default)]
struct Dims {
    size: Option<u32>,
    dim: Option<u32>,
    seq: Option<u32>,
    depth: Option<f64>,
}

fn lg(n: u32) -> f64 {
    f64::from(n.max(1)).log2()
}

/// PNN's hand-picked VGG sizes fit `5.1 * log2(size)` (224 → 40, 56 → 30).
fn side(size: u32) -> f64 {
    5.1 * lg(size.max(2))
}

/// Transformer box height for a feature width (4096 → 30).
fn tall(n: u32) -> f64 {
    2.5 * lg(n)
}

/// Box width for a head count (32 → 7, 1 → 2).
fn heads_w(n: u32) -> f64 {
    2.0 + lg(n)
}

fn units_depth(u: u32) -> f64 {
    (f64::from(u) / 40.0).clamp(3.0, 100.0)
}

/// Spec layer → boxes + caption.
#[expect(clippy::too_many_lines, reason = "one arm per layer kind")]
fn resolve(l: &Layer, d: Dims) -> Result<(Vec<Block>, String)> {
    let need = |v: Option<u32>, what: &str| {
        v.ok_or_else(|| anyhow!("{:?} layer {:?} needs `{what}`", l.kind, l.name))
    };
    let deep = d.seq.map_or(20.0, tall);
    let (mut blocks, caption) = match l.kind {
        Kind::Conv => {
            if l.channels.is_empty() && l.width.is_none() {
                bail!("conv layer {:?} needs `channels`", l.name);
            }
            let s = need(d.size, "size")?;
            let mut b = Block::new(0.0, side(s), side(s), CONV, 0.4);
            b.widths = l.channels.iter().map(|&c| (lg(c) - 4.0).max(1.0)).collect();
            b.xlabels = l.channels.iter().map(u32::to_string).collect();
            b.zlabel = Some(s.to_string());
            if l.relu {
                b = b.band(CONV_RELU);
            }
            (vec![b], String::new())
        }
        Kind::Pool => {
            let s = need(d.size, "size")?;
            (
                vec![Block::new(1.0, side(s), side(s), POOL, 0.5)],
                String::new(),
            )
        }
        Kind::Fc => {
            let u = need(l.units, "units")?;
            let mut b = Block::new(3.0, 3.0, units_depth(u), FC, 0.4).x("1");
            b.zlabel = Some(u.to_string());
            if l.relu {
                b = b.band(FC_RELU);
            }
            (vec![b], String::new())
        }
        Kind::Softmax => {
            let depth = l.units.map(units_depth).or(d.depth).unwrap_or(25.0);
            (
                vec![Block::new(1.5, 3.0, depth, SOFTMAX, 0.8)],
                String::new(),
            )
        }
        Kind::Embed => {
            let dim = need(d.dim, "dim")?;
            let mut b = Block::new(2.0, tall(dim), deep, EMBED, 0.5).x(dim.to_string());
            b.zlabel = d.seq.map(|s| s.to_string());
            (vec![b], "Embedding".into())
        }
        Kind::Norm => {
            let dim = need(d.dim, "dim")?;
            let name = if l.rms { "RMSNorm" } else { "LayerNorm" };
            (
                vec![Block::new(0.8, tall(dim), deep, NORM, 0.6)],
                name.into(),
            )
        }
        Kind::Attention => {
            let (dim, h) = (need(d.dim, "dim")?, need(l.heads, "heads")?);
            let kv = l.kv_heads.unwrap_or(h);
            let t = tall(dim);
            let mut v = vec![Block::new(heads_w(h), t, deep, QUERY, 0.4).x("Q")];
            let caption = if let Some(r) = l.kv_rank {
                v.push(Block::new(1.0, tall(r), deep, LATENT, 0.6).x("c"));
                format!("MLA ({h} heads, latent {r})")
            } else if kv == h {
                format!("MHA ({h} heads)")
            } else if kv == 1 {
                format!("MQA ({h} q, 1 kv head)")
            } else {
                format!("GQA ({h} q, {kv} kv heads)")
            };
            v.push(Block::new(heads_w(kv), t, deep, KEY, 0.4).x("K"));
            v.push(Block::new(heads_w(kv), t, deep, VALUE, 0.4).x("V"));
            let mut o = Block::new(1.5, t, deep, QUERY, 0.6).x("O");
            o.zlabel = d.seq.map(|s| s.to_string());
            v.push(o);
            (v, caption)
        }
        Kind::Ffn => {
            let (dim, hid) = (need(d.dim, "dim")?, need(l.hidden, "hidden")?);
            let up = || Block::new(4.0, tall(hid), deep, CONV, 0.4);
            let down = Block::new(4.0, tall(dim), deep, CONV, 0.4).x("down");
            match l.act {
                Act::Swiglu => (
                    vec![up().band(CONV_RELU).x("gate"), up().x("up"), down],
                    format!("SwiGLU FFN ({hid})"),
                ),
                Act::Gelu | Act::Relu => {
                    let name = if l.act == Act::Gelu { "GELU" } else { "ReLU" };
                    (
                        vec![up().band(CONV_RELU).x("up"), down],
                        format!("{name} FFN ({hid})"),
                    )
                }
            }
        }
        Kind::Moe => {
            let (dim, hid) = (need(d.dim, "dim")?, need(l.hidden, "hidden")?);
            let n = need(l.experts, "experts")?;
            let k = l.top_k.unwrap_or(1);
            let t = tall(hid);
            // router and shared experts stay unlabelled: too narrow, and the caption says it
            let mut v = vec![Block::new(1.0, tall(dim), deep, POOL, 0.5)];
            v.extend((0..l.shared.min(2)).map(|_| Block::new(2.0, t, deep, EMBED, 0.5)));
            let shown = if n <= 8 { n } else { (k + 2).min(n).min(12) };
            v.extend((0..shown).map(|i| {
                let b = if i < k {
                    Block::new(2.0, t, deep, FC, 0.4).band(FC_RELU)
                } else {
                    Block::new(2.0, t, deep, FC, 0.15)
                };
                b.x(if i + 1 == shown && n > shown {
                    "…"
                } else {
                    ""
                })
            }));
            let shared = match l.shared {
                0 => String::new(),
                s => format!(", {s} shared"),
            };
            (v, format!("MoE ({n} experts, top-{k}{shared})"))
        }
        Kind::Repeat => unreachable!("repeat is expanded by the layout"),
    };
    for b in &mut blocks {
        b.height = l.height.unwrap_or(b.height);
        b.depth = l.depth.or(l.height).unwrap_or(b.depth);
    }
    if let [b] = blocks.as_mut_slice()
        && let Some(w) = &l.width
    {
        b.widths.clone_from(w);
    }
    if let Some(b) = blocks.last_mut() {
        b.zlabel = l
            .label
            .clone()
            .or(b.zlabel.take())
            .filter(|t| !t.is_empty());
    }
    let caption = if l.name.is_empty() {
        caption
    } else {
        l.name.clone()
    };
    Ok((blocks, caption))
}

/// A placed layer.
struct Node {
    key: String,
    west: f64,
    east: f64,
    /// Outgoing arrow start X (advances past an enclosing repeat frame's right border).
    exit_x: f64,
    row: f64,
    /// Half height, cm.
    top: f64,
    /// Half page height incl. depth projection, cm.
    reach: f64,
    /// Half depth, cm.
    front: f64,
    /// Index of its depth label in `Layout::texts`.
    zlabel: Option<usize>,
    dims: Dims,
    consumers: u32,
}

#[derive(Default)]
struct Layout {
    nodes: Vec<Node>,
    prims: Vec<Prim>,
    conns: Vec<Prim>,
    /// Drawn last, so no box hides a label.
    texts: Vec<Prim>,
    /// Finished repeat frames (page cm), so later arcs crossing them clear the label.
    frames: Vec<Rect>,
    /// Repeat frame bounds paired with their title index in `texts`.
    frame_titles: Vec<(Rect, usize)>,
    /// The next layer crosses a frame edge, so it needs a lane clear of both boxes.
    crossing: bool,
    /// True when the next layer is the first layer inside a repeat frame.
    entering_frame: bool,
    /// Consumer count per layer, in placement order (from a pre-pass).
    fanout: Vec<u32>,
    /// Skip arcs as (x0, x1, y) so overlapping ones stack.
    arcs: Vec<(f64, f64, f64)>,
}

impl Layout {
    fn find(&self, key: &str) -> Result<usize> {
        self.nodes
            .iter()
            .rposition(|n| n.key == key)
            .ok_or_else(|| anyhow!("unknown layer reference {key:?}"))
    }

    fn place_all(&mut self, layers: &[Layer]) -> Result<()> {
        for l in layers {
            if l.kind == Kind::Repeat {
                let (p0, c0, t0) = (self.prims.len(), self.conns.len(), self.texts.len());
                self.crossing = true;
                self.entering_frame = true;
                self.place_all(&l.layers)?;
                self.entering_frame = false;
                self.frame(p0, c0, t0, l);
                self.crossing = true;
            } else {
                self.place(l)?;
            }
        }
        Ok(())
    }

    fn place(&mut self, l: &Layer) -> Result<()> {
        let inputs: Vec<usize> = if l.from.is_empty() {
            self.nodes.len().checked_sub(1).into_iter().collect()
        } else {
            l.from.iter().map(|k| self.find(k)).collect::<Result<_>>()?
        };
        let src_i = inputs.first().copied();
        let src = src_i.map(|i| &self.nodes[i]);
        let mut d = src.map(|s| s.dims).unwrap_or_default();
        d.size = match l.kind {
            Kind::Pool => l.size.or(d.size.map(|s| (s / 2).max(1))),
            _ => l.size.or(d.size),
        };
        d.dim = l.dim.or(d.dim);
        d.seq = l.seq.or(d.seq);
        let (blocks, caption) = resolve(l, d)?;
        let box_w: f64 = blocks.iter().flat_map(|b| &b.widths).sum::<f64>() * SCALE;
        let top = blocks.iter().map(|b| b.height).fold(0.0, f64::max) * SCALE / 2.0;
        let front = blocks.iter().map(|b| b.depth).fold(0.0, f64::max) * SCALE / 2.0;
        let reach = top + ZK * front;
        let cap_hw = caption_half_w_cm(&caption);
        // Furthest left page extent of this layer (front face or centered caption).
        let left_overhang = (ZK * front).max(ZK * front + cap_hw - box_w / 2.0 + 0.25);
        let gap = l.gap.unwrap_or(match l.kind {
            Kind::Pool | Kind::Softmax if inputs.len() <= 1 => 0.0,
            _ => 2.0,
        });
        let row = l.row.unwrap_or(match src {
            Some(s) if s.consumers > 0 && inputs.len() == 1 => {
                s.row - f64::from(s.consumers) * (s.reach + reach + 1.2)
            }
            Some(s) => s.row,
            None => 0.0,
        });
        // Row changes, branches and frame crossings need a lane clear of both boxes and captions.
        let west = inputs
            .iter()
            .map(|&i| {
                let s = &self.nodes[i];
                let s_back = s.exit_x.max(s.east + ZK * s.front);
                if s.row == row && self.fanout[i] < 2 && !self.crossing {
                    s.exit_x + gap
                } else {
                    let pad = if self.entering_frame { 1.15 } else { 1.0 };
                    (s.exit_x + gap).max(s_back + left_overhang + pad)
                }
            })
            .reduce(f64::max)
            .unwrap_or(0.0);
        // One shared vertical per branching source or merge, right of every source's back face.
        let lane = inputs
            .iter()
            .map(|&i| {
                let s = &self.nodes[i];
                s.exit_x.max(s.east + ZK * s.front)
            })
            .fold(f64::MIN, f64::max);
        let merge = inputs.len() > 1;
        let mid = if merge {
            f64::midpoint(lane, west - left_overhang)
        } else {
            lane + 0.5
        };

        self.crossing = false;
        self.entering_frame = false;
        let attached = gap == 0.0 && !merge && src.is_some_and(|s| s.row == row);
        for &i in &inputs {
            let s = &self.nodes[i];
            let (a, b) = ([s.exit_x, s.row, 0.0], [west, row, 0.0]);
            if attached {
                continue;
            }
            if s.row == row {
                self.conns.push(Prim::Connection {
                    pts: vec![a, b],
                    arrow: 0,
                });
            } else {
                self.conns.push(Prim::Connection {
                    pts: vec![a, [mid, s.row, 0.0], [mid, row, 0.0], b],
                    // merges point out of each source, so heads don't stack at the target
                    arrow: if merge { 0 } else { 2 },
                });
            }
        }
        // Shortest skips first so nested arcs stack cleanly without crossing.
        let mut skips: Vec<usize> = l.skip.iter().map(|k| self.find(k)).collect::<Result<_>>()?;
        skips.sort_unstable_by(|a, b| b.cmp(a));
        skips.dedup();
        for j in skips {
            self.arc(j, west, row + top);
        }
        for &i in &inputs {
            self.nodes[i].consumers += 1;
        }

        if self.nodes.is_empty()
            && let Some(s) = d.size
        {
            let z = blocks.first().map_or(0.0, |b| b.depth * SCALE / 2.0);
            let t = text(
                [west, row, z],
                Anchor::East,
                0.0,
                Font::Normal,
                &s.to_string(),
            );
            self.texts.push(t);
        }
        let mut east = west;
        let mut zlabel = None;
        for b in &blocks {
            let base = (row - top, front);
            (east, zlabel) = block(&mut self.prims, &mut self.texts, east, row, b, base);
        }
        // An attached layer as deep as its source would hide the source's depth label:
        // move that label to this layer's east face.
        if attached
            && zlabel.is_none()
            && let (Some(s), Some(last)) = (src_i.map(|i| &self.nodes[i]), blocks.last())
            && let Some(idx) = s.zlabel
            && last.depth >= s.dims.depth.unwrap_or(f64::MAX)
            && let Prim::Text { at, .. } = &mut self.texts[idx]
        {
            let (h, z) = (last.height * SCALE / 2.0, last.depth * SCALE / 2.0);
            *at = zlabel_at(east, row - h, z);
            zlabel = Some(idx);
        }
        if !caption.is_empty() {
            self.texts.push(Prim::Text {
                at: [f64::midpoint(west, east), row - top, front],
                shift: (0.0, -16.0),
                anchor: Anchor::North,
                rotate: 0.0,
                font: Font::Bold,
                text: caption,
            });
        }
        d.depth = blocks.last().map(|b| b.depth);
        self.nodes.push(Node {
            key: l.key().to_owned(),
            west,
            east,
            exit_x: east,
            row,
            top,
            reach,
            front,
            zlabel,
            dims: d,
            consumers: 0,
        });
        Ok(())
    }

    /// Residual arc from node `j`'s top over everything up to (`x`, `y_end`).
    fn arc(&mut self, j: usize, x: f64, y_end: f64) {
        let s = &self.nodes[j];
        let start = [s.east, s.row + s.top, 0.0];
        let x0 = s.east;
        // clear every box whose projected span overlaps [x0, x] (incl. an attached taller predecessor)
        let mut y = self
            .nodes
            .iter()
            .filter(|n| n.east + ZK * n.front > x0 - 1e-6 && n.west - ZK * n.front < x + 1e-6)
            .map(|n| n.row + n.reach)
            .fold(y_end, f64::max)
            + 0.4;
        // an arc crossing a frame's side goes over the frame and its label
        for &(lo, hi) in &self.frames {
            let crosses = (x0 < lo.0) != (x < lo.0) || (x0 < hi.0) != (x < hi.0);
            if crosses && x0 < hi.0 && lo.0 < x {
                y = y.max(hi.1 + 0.8);
            }
        }
        while self
            .arcs
            .iter()
            .any(|&(a0, a1, ay)| a0 < x && x0 < a1 && (ay - y).abs() < 0.3)
        {
            y += 0.4;
        }
        self.arcs.push((x0, x, y));
        self.conns.push(Prim::Connection {
            pts: vec![start, [x0, y, 0.0], [x, y, 0.0], [x, y_end, 0.0]],
            arrow: 1,
        });
    }

    /// Dashed frame around prims since `p0`, arcs since `c0`, and labels since `t0`.
    fn frame(&mut self, p0: usize, c0: usize, t0: usize, l: &Layer) {
        let boxes = self.prims[p0..].iter().flat_map(|p| match p {
            Prim::Poly { pts, .. } => pts.iter().copied().map(page).collect(),
            Prim::Dashed(a, b) => vec![page(*a), page(*b)],
            Prim::Frame { lo, hi } => vec![*lo, *hi],
            _ => vec![],
        });
        let Some((lo, hi)) = bbox(boxes) else {
            return;
        };
        let arcs = self.conns[c0..]
            .iter()
            .flat_map(|c| match c {
                Prim::Connection { pts, .. } => pts.clone(),
                _ => vec![],
            })
            .map(page)
            .filter(|&(x, _)| (lo.0..=hi.0).contains(&x));
        let texts = self.texts[t0..].iter().flat_map(|t| match t {
            Prim::Text {
                at,
                shift,
                anchor,
                rotate,
                font,
                text,
            } => {
                let (tlo, thi) = text_bbox_cm(*at, *shift, *anchor, *rotate, *font, text);
                vec![tlo, thi]
            }
            _ => vec![],
        });
        let (lo, hi) = bbox(arcs.chain(texts).chain([lo, hi])).unwrap_or((lo, hi));
        let (lo, hi) = ((lo.0 - 0.35, lo.1 - 0.35), (hi.0 + 0.35, hi.1 + 0.35));
        self.prims.push(Prim::Frame { lo, hi });
        self.frames.push((lo, hi));
        let times = l.times.map(|n| format!("×{n}")).unwrap_or_default();
        let label = format!("{} {times}", l.name);
        let tidx = self.texts.len();
        self.texts.push(Prim::Text {
            // top-right by default; relocated in `build` if a vertical skip arc crosses it
            at: [hi.0, hi.1, 0.0],
            shift: (0.0, 0.0),
            anchor: Anchor::SouthEast,
            rotate: 0.0,
            font: Font::Bold,
            text: label.trim().into(),
        });
        self.frame_titles.push(((lo, hi), tidx));
        if let Some(n) = self.nodes.last_mut() {
            n.exit_x = n.exit_x.max(hi.0);
        }
    }
}

/// Relocate any repeat-frame title crossed by a vertical skip arc riser.
fn place_frame_titles(lay: &mut Layout) {
    let verts: Vec<(f64, f64, f64)> = lay
        .conns
        .iter()
        .flat_map(|c| match c {
            Prim::Connection { pts, .. } => pts
                .windows(2)
                .filter_map(|w| {
                    let (a, b) = (page(w[0]), page(w[1]));
                    ((a.0 - b.0).abs() < 1e-6).then_some((a.0, a.1.min(b.1), a.1.max(b.1)))
                })
                .collect::<Vec<_>>(),
            _ => vec![],
        })
        .collect();
    for &((lo, hi), tidx) in &lay.frame_titles {
        let Prim::Text {
            at, anchor, text, ..
        } = &mut lay.texts[tidx]
        else {
            continue;
        };
        let w = 2.0 * caption_half_w_cm(text) + 2.0 * INNER_SEP / PT_PER_CM;
        let hits = |x0: f64, x1: f64| {
            verts.iter().any(|&(vx, vy0, vy1)| {
                vx >= x0 - 0.15 && vx <= x1 + 0.15 && vy0 < hi.1 + 0.6 && vy1 > hi.1
            })
        };
        if !hits(hi.0 - w, hi.0) {
            continue;
        }
        let mid = f64::midpoint(lo.0, hi.0);
        if !hits(lo.0, lo.0 + w) {
            *at = [lo.0, hi.1, 0.0];
            *anchor = Anchor::SouthWest;
        } else if !hits(mid - w / 2.0, mid + w / 2.0) {
            *at = [mid, hi.1, 0.0];
            *anchor = Anchor::South;
        }
    }
}

/// Lay layers out left to right (branches below, skips above) and emit primitives.
///
/// # Errors
/// A layer lacks the dimensions its kind needs, or references an unknown layer.
pub fn build(spec: &Spec) -> Result<Scene> {
    let mut lay = Layout {
        fanout: fanout(&spec.layers),
        ..Layout::default()
    };
    lay.place_all(&spec.layers)?;
    place_frame_titles(&mut lay);
    for n in lay.nodes.iter().filter(|n| n.consumers == 0) {
        lay.conns.push(Prim::Connection {
            pts: vec![[n.exit_x, n.row, 0.0], [n.exit_x + OUT_ARROW, n.row, 0.0]],
            arrow: 0,
        });
    }
    let mut prims = lay.prims;
    prims.extend(lay.conns);
    prims.extend(lay.texts);
    Ok(Scene { prims })
}

/// How many layers read each layer, in placement order, so a branching source's
/// first consumer already leaves room for the branch lane.
fn fanout(layers: &[Layer]) -> Vec<u32> {
    fn flat<'a>(layers: &'a [Layer], out: &mut Vec<&'a Layer>) {
        for l in layers {
            if l.kind == Kind::Repeat {
                flat(&l.layers, out);
            } else {
                out.push(l);
            }
        }
    }
    let mut all = Vec::new();
    flat(layers, &mut all);
    let mut count = vec![0; all.len()];
    for (n, l) in all.iter().enumerate() {
        if l.from.is_empty() {
            if let Some(p) = n.checked_sub(1) {
                count[p] += 1;
            }
        } else {
            for k in &l.from {
                if let Some(p) = all[..n].iter().rposition(|x| x.key() == k) {
                    count[p] += 1;
                }
            }
        }
    }
    count
}

type Rect = ((f64, f64), (f64, f64));

fn bbox(pts: impl Iterator<Item = (f64, f64)>) -> Option<Rect> {
    pts.fold(None, |acc, (x, y)| {
        let ((x0, y0), (x1, y1)) = acc.unwrap_or(((x, y), (x, y)));
        Some(((x0.min(x), y0.min(y)), (x1.max(x), y1.max(y))))
    })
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

fn zlabel_at(x: f64, yb: f64, z: f64) -> P3 {
    lerp([x, yb, z], [x, yb, -z], ZLABEL_T)
}

/// Port of PNN `Box` / `RightBandedBox`, same draw order, centered on row `cy`.
/// Width labels go on the layer's shared `base` (y, z). Returns east x and the depth
/// label's index in `texts`.
fn block(
    out: &mut Vec<Prim>,
    texts: &mut Vec<Prim>,
    x0: f64,
    cy: f64,
    b: &Block,
    base: (f64, f64),
) -> (f64, Option<usize>) {
    let (h, z) = (b.height * SCALE / 2.0, b.depth * SCALE / 2.0);
    let (yt, yb) = (cy + h, cy - h);
    let fill = Some((b.style.fill, b.style.opacity));
    let bandfill = b.style.band.map(|c| (c, 0.6));
    let mut k = x0;
    for w in &b.widths {
        let l = k;
        k += w * SCALE;
        let r = k - w * SCALE / 3.0;
        let [a, bb, c, d, e, f, g, hh] = [
            [l, yt, z],
            [l, yb, z],
            [k, yb, z],
            [k, yt, z],
            [k, yt, -z],
            [k, yb, -z],
            [l, yb, -z],
            [l, yt, -z],
        ];
        out.push(poly(vec![d, a, bb, c], fill, BLACK));
        out.push(poly(vec![d, a, hh, e], fill, BLACK));
        out.extend([Prim::Dashed(f, g), Prim::Dashed(bb, g), Prim::Dashed(hh, g)]);
        if let (Some(bf), Some(bc)) = (bandfill, b.style.band) {
            out.push(poly(vec![d, [r, yt, z], [r, yb, z], c], Some(bf), bc));
            out.push(poly(vec![d, [r, yt, z], [r, yt, -z], e], Some(bf), bc));
            out.push(poly(vec![d, a, bb, c], None, BLACK));
            out.push(poly(vec![d, a, hh, e], None, BLACK));
        }
    }
    let mut x = x0;
    for (t, w) in label_runs(b) {
        if !t.is_empty() {
            let at = [x + w / 2.0, base.0, base.1];
            texts.push(text(at, Anchor::North, 0.0, Font::Normal, t));
        }
        x += w;
    }
    let east_face = vec![[k, yt, z], [k, yt, -z], [k, yb, -z], [k, yb, z]];
    out.push(poly(east_face.clone(), fill, BLACK));
    if let (Some(bf), Some(bc)) = (bandfill, b.style.band) {
        out.push(poly(east_face.clone(), Some(bf), bc));
        out.push(poly(east_face, None, BLACK));
    }
    let zlabel = b.zlabel.as_ref().map(|t| {
        let at = zlabel_at(k, yb, z);
        texts.push(text(at, Anchor::North, DEPTH_ANGLE, Font::Small, t));
        texts.len() - 1
    });
    (k, zlabel)
}

/// Width labels with their spans (cm). Identical neighbours too narrow for their text
/// share one label centered on the run (`128 128` on thin boxes → one `128`).
fn label_runs(b: &Block) -> Vec<(&str, f64)> {
    let fits = |t: &str, w: f64| CHAR_PT * t.chars().count() as f64 + 4.0 <= w * PT_PER_CM;
    let mut out: Vec<(&str, f64, bool)> = Vec::new();
    for (i, &w) in b.widths.iter().enumerate() {
        let t = b.xlabels.get(i).map_or("", String::as_str);
        let w = w * SCALE;
        match out.last_mut() {
            Some((pt, pw, crowded)) if *pt == t && !t.is_empty() && (*crowded || !fits(t, w)) => {
                *pw += w;
                *crowded = true;
            }
            _ => out.push((t, w, !fits(t, w))),
        }
    }
    out.into_iter().map(|(t, w, _)| (t, w)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conns(scene: &Scene) -> Vec<(Vec<P3>, usize)> {
        scene
            .prims
            .iter()
            .filter_map(|p| match p {
                Prim::Connection { pts, arrow } => Some((pts.clone(), *arrow)),
                _ => None,
            })
            .collect()
    }

    fn build_toml(src: &str) -> Result<Scene> {
        build(&crate::spec::parse(src)?)
    }

    #[test]
    fn vgg16_chain_layout() {
        let scene = build_toml(include_str!("../examples/vgg16.toml")).unwrap();
        let c = conns(&scene);
        // 5 conv stages + fc6/fc7/fc8 get arrows, plus the output arrow; pools attach.
        assert_eq!(c.len(), 8);
        // conv1 (2 boxes of 2) + pool (1) = 5 units * 0.2 = 1 cm, then gap 2.
        assert!((c[0].0[0][0] - 1.0).abs() < 1e-9 && (c[0].0[1][0] - 3.0).abs() < 1e-9);
        assert!(c.iter().all(|(p, _)| p.len() == 2 && p[1][0] > p[0][0]));
    }

    #[test]
    fn pool_without_size_errors() {
        assert!(build_toml("[[layer]]\nkind = \"pool\"").is_err());
    }

    #[test]
    fn unknown_reference_errors() {
        let e = build_toml("[[layer]]\nkind=\"fc\"\nunits=1\nskip=[\"nope\"]").unwrap_err();
        assert!(e.to_string().contains("nope"));
    }

    #[test]
    fn skip_branch_and_merge() {
        let scene = build_toml(
            r#"
            [[layer]]
            kind = "conv"
            name = "a"
            channels = [64]
            size = 32
            [[layer]]
            kind = "conv"
            name = "b"
            channels = [64]
            [[layer]]
            kind = "conv"
            name = "c"
            channels = [64]
            skip = ["a"]
            [[layer]]
            kind = "conv"
            name = "d"
            from = ["a"]
            channels = [64]
            [[layer]]
            kind = "fc"
            units = 10
            from = ["c", "d"]
            "#,
        )
        .unwrap();
        let c = conns(&scene);
        // a→b, b→c, skip a→c (arc), a→d (elbow down), c→fc, d→fc (elbow up), output.
        assert_eq!(c.len(), 7);
        let arc = c.iter().find(|(_, a)| *a == 1).unwrap();
        assert!(arc.0[1][1] > arc.0[0][1], "arc rises over the blocks");
        let elbows: Vec<_> = c
            .iter()
            .filter(|(p, _)| p.len() == 4 && p[0][1] != p[3][1])
            .collect();
        assert_eq!(elbows.len(), 2);
        assert!(elbows[0].0[3][1] < 0.0, "branch d sits on a row below");
    }

    #[test]
    fn repeat_frames_and_attention_variants() {
        let scene = build_toml(
            r#"
            [[layer]]
            kind = "embed"
            dim = 512
            seq = 128
            [[layer]]
            kind = "repeat"
            times = 6
            [[layer.layer]]
            kind = "attention"
            heads = 8
            kv_heads = 2
            [[layer.layer]]
            kind = "moe"
            hidden = 1024
            experts = 16
            top_k = 2
            "#,
        )
        .unwrap();
        let frames = scene
            .prims
            .iter()
            .filter(|p| matches!(p, Prim::Frame { .. }))
            .count();
        assert_eq!(frames, 1);
        let texts: Vec<_> = scene
            .prims
            .iter()
            .filter_map(|p| match p {
                Prim::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(texts.contains(&"×6"));
        assert!(texts.contains(&"GQA (8 q, 2 kv heads)"));
        assert!(texts.contains(&"MoE (16 experts, top-2)"));
    }

    #[test]
    fn repeat_frame_encloses_captions_and_nested_frames() {
        let scene = build_toml(include_str!("../examples/llama3-8b.toml")).unwrap();
        let (flo, fhi) = scene
            .prims
            .iter()
            .find_map(|p| match p {
                Prim::Frame { lo, hi } => Some((*lo, *hi)),
                _ => None,
            })
            .unwrap();
        // First RMSNorm caption sits inside the decoder repeat frame.
        let norm = scene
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
                } if text == "RMSNorm" => {
                    Some(text_bbox_cm(*at, *shift, *anchor, *rotate, *font, text))
                }
                _ => None,
            })
            .unwrap();
        assert!(
            flo.0 < norm.0.0,
            "frame left {flo:?} clears RMSNorm {norm:?}"
        );
        assert!(
            fhi.0 > norm.1.0,
            "frame right {fhi:?} clears RMSNorm {norm:?}"
        );
        assert!(
            flo.1 < norm.0.1,
            "frame bottom {flo:?} clears RMSNorm {norm:?}"
        );

        // Nested repeat frame encloses inner repeat frame.
        let nested = build_toml(
            r#"
            [[layer]]
            kind = "repeat"
            name = "outer"
            times = 2
            [[layer.layer]]
            kind = "repeat"
            name = "inner"
            times = 3
            [[layer.layer.layer]]
            kind = "conv"
            channels = [64]
            size = 16
            "#,
        )
        .unwrap();
        let frames: Vec<_> = nested
            .prims
            .iter()
            .filter_map(|p| match p {
                Prim::Frame { lo, hi } => Some((*lo, *hi)),
                _ => None,
            })
            .collect();
        assert_eq!(frames.len(), 2);
        assert!(frames[1].0.0 < frames[0].0.0 && frames[1].1.0 > frames[0].1.0);
        assert!(frames[1].0.1 < frames[0].0.1 && frames[1].1.1 > frames[0].1.1);
    }

    #[test]
    fn post_repeat_skip_arc_starts_at_box_not_frame() {
        let spec = crate::hf::parse(include_str!("../examples/hf/deepseek-v3.json")).unwrap();
        let scene = build(&spec).unwrap();
        let frames: Vec<_> = scene
            .prims
            .iter()
            .filter_map(|p| match p {
                Prim::Frame { lo, hi } => Some((*lo, *hi)),
                _ => None,
            })
            .collect();
        assert_eq!(frames.len(), 2);
        let dense_frame = frames[0];
        let moe_frame = frames[1];
        assert!(
            moe_frame.0.0 > dense_frame.1.0 + 0.5,
            "adjacent repeat frames do not collide"
        );
        // Every arc crossing out of dense_frame starts inside dense_frame (on a box) and clears its top.
        for (pts, _) in conns(&scene).into_iter().filter(|(_, a)| *a == 1) {
            let (x0, x1, y) = (pts[0][0], pts[3][0], pts[1][1]);
            if x0 < dense_frame.1.0 && x1 > dense_frame.1.0 {
                assert!(y > dense_frame.1.1 + 0.5, "arc clears dense frame label");
            }
            assert!(
                (x0 - dense_frame.1.0).abs() > 0.1,
                "arc must not start floating on frame border"
            );
        }
        // Dense decoder title should not be crossed by any vertical arc riser.
        let (tlo, thi) = scene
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
                } if text == "dense decoder ×3" => {
                    Some(text_bbox_cm(*at, *shift, *anchor, *rotate, *font, text))
                }
                _ => None,
            })
            .unwrap();
        for (pts, _) in conns(&scene) {
            for w in pts.windows(2) {
                let (a, b) = (page(w[0]), page(w[1]));
                if (a.0 - b.0).abs() < 1e-6 {
                    let crosses = a.0 >= tlo.0
                        && a.0 <= thi.0
                        && a.1.min(b.1) < thi.1
                        && a.1.max(b.1) > tlo.1;
                    assert!(
                        !crosses,
                        "vertical arc at x={} crosses dense decoder title",
                        a.0
                    );
                }
            }
        }
    }

    #[test]
    fn skip_arc_clears_taller_predecessor() {
        let scene = build_toml(include_str!("../examples/resnet18.toml")).unwrap();
        let conv1_top = side(112) * SCALE / 2.0 * (1.0 + ZK);
        let first_arc = conns(&scene).into_iter().find(|(_, a)| *a == 1).unwrap();
        assert!(
            first_arc.0[1][1] > conv1_top,
            "first skip arc y={} clears conv1 top={conv1_top}",
            first_arc.0[1][1]
        );
    }

    #[test]
    fn multi_skip_arcs_nest_without_crossing() {
        let scene = build_toml(
            r#"
            [[layer]]
            kind = "conv"
            id = "x0"
            channels = [64]
            size = 32
            [[layer]]
            kind = "conv"
            id = "x1"
            channels = [32]
            [[layer]]
            kind = "conv"
            id = "x2"
            channels = [32]
            [[layer]]
            kind = "conv"
            id = "t"
            channels = [128]
            skip = ["x0", "x1", "x2"]
            "#,
        )
        .unwrap();
        let mut arcs: Vec<(f64, f64)> = conns(&scene)
            .into_iter()
            .filter(|(_, a)| *a == 1)
            .map(|(pts, _)| (pts[3][0] - pts[0][0], pts[1][1]))
            .collect();
        assert_eq!(arcs.len(), 3);
        arcs.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!(arcs[0].1 < arcs[1].1 && arcs[1].1 < arcs[2].1);
    }

    #[test]
    fn branch_lane_clears_wide_target_caption() {
        let scene = build_toml(
            r#"
            [[layer]]
            kind = "norm"
            id = "src"
            dim = 768
            seq = 197
            [[layer]]
            kind = "fc"
            name = "Classification Head (1000 classes)"
            from = ["src"]
            units = 1000
            [[layer]]
            kind = "fc"
            name = "BBox Head"
            from = ["src"]
            units = 4
            "#,
        )
        .unwrap();
        let elbow_x = conns(&scene)
            .into_iter()
            .find_map(|(pts, _)| (pts.len() == 4 && pts[0][1] != pts[3][1]).then_some(pts[1][0]))
            .unwrap();
        let cap = scene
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
                } if text == "Classification Head (1000 classes)" => {
                    Some(text_bbox_cm(*at, *shift, *anchor, *rotate, *font, text))
                }
                _ => None,
            })
            .unwrap();
        assert!(
            elbow_x < cap.0.0,
            "branch lane {elbow_x} stays left of caption {:?}",
            cap.0
        );
    }
}
