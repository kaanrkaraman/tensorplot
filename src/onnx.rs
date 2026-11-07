//! ONNX model → spec. Reads only the protobuf fields it needs (no prost / codegen).
//!
//! Conv, pooling, Gemm/MatMul, Softmax and LayerNorm become layers; activations set the
//! band on their producer; `Add` of an identity becomes a skip arc, other `Add`s and
//! `Concat` merge; every other op passes its first input through.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};

use crate::spec::{Kind, Layer, Spec};

/// Protobuf field value: varint or length-delimited bytes (fixed widths are skipped).
enum Val<'a> {
    Int(u64),
    Bytes(&'a [u8]),
}

fn varint(buf: &mut &[u8]) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let (&b, rest) = buf.split_first().context("truncated varint")?;
        *buf = rest;
        v |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    bail!("varint too long")
}

fn fields(mut buf: &[u8]) -> Result<Vec<(u64, Val<'_>)>> {
    let mut out = Vec::new();
    while !buf.is_empty() {
        let key = varint(&mut buf)?;
        let val = match key & 7 {
            0 => Val::Int(varint(&mut buf)?),
            2 => {
                let n = usize::try_from(varint(&mut buf)?)?;
                let (v, rest) = buf.split_at_checked(n).context("truncated field")?;
                buf = rest;
                Val::Bytes(v)
            }
            w @ (1 | 5) => {
                let n = if w == 1 { 8 } else { 4 };
                buf = buf.get(n..).context("truncated fixed field")?;
                continue;
            }
            w => bail!("unsupported protobuf wire type {w}"),
        };
        out.push((key >> 3, val));
    }
    Ok(out)
}

fn bytes<'a>(f: &[(u64, Val<'a>)], no: u64) -> impl Iterator<Item = &'a [u8]> {
    f.iter().filter_map(move |(n, v)| match v {
        Val::Bytes(b) if *n == no => Some(*b),
        _ => None,
    })
}

fn string(f: &[(u64, Val<'_>)], no: u64) -> String {
    bytes(f, no)
        .next()
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default()
}

/// Repeated int64, packed or not.
fn ints(f: &[(u64, Val<'_>)], no: u64) -> Result<Vec<i64>> {
    let mut out = Vec::new();
    for (n, v) in f {
        if *n != no {
            continue;
        }
        match v {
            Val::Int(i) => out.push(i64::from_ne_bytes(i.to_ne_bytes())),
            Val::Bytes(b) => {
                let mut b = *b;
                while !b.is_empty() {
                    out.push(i64::from_ne_bytes(varint(&mut b)?.to_ne_bytes()));
                }
            }
        }
    }
    Ok(out)
}

fn as_u32(v: i64) -> Option<u32> {
    u32::try_from(v).ok().filter(|&v| v > 0)
}

/// Where a tensor comes from, in layer indices.
#[derive(Clone, Default)]
struct Src {
    from: Vec<usize>,
    skip: Vec<usize>,
    size: Option<u32>,
}

struct Node {
    op: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    /// Attribute name → ints (`i` or `ints`).
    attrs: HashMap<String, Vec<i64>>,
}

impl Node {
    fn attr(&self, name: &str) -> Option<i64> {
        self.attrs.get(name)?.first().copied()
    }
}

fn node(b: &[u8]) -> Result<Node> {
    let f = fields(b)?;
    let mut attrs = HashMap::new();
    for a in bytes(&f, 5) {
        let af = fields(a)?;
        let mut v = ints(&af, 3)?;
        v.extend(ints(&af, 8)?);
        attrs.insert(string(&af, 1), v);
    }
    Ok(Node {
        op: string(&f, 4),
        inputs: bytes(&f, 1)
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect(),
        outputs: bytes(&f, 2)
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect(),
        attrs,
    })
}

/// Height of an `[N, C, H, W]` graph input, if static.
fn input_size(vi: &[u8]) -> Result<(String, Option<u32>)> {
    let f = fields(vi)?;
    let mut dims = Vec::new();
    for t in bytes(&f, 2) {
        for tt in bytes(&fields(t)?, 1) {
            for shape in bytes(&fields(tt)?, 2) {
                for d in bytes(&fields(shape)?, 1) {
                    dims.push(ints(&fields(d)?, 1)?.first().copied());
                }
            }
        }
    }
    let size = (dims.len() == 4)
        .then(|| dims[2].and_then(as_u32))
        .flatten();
    Ok((string(&f, 1), size))
}

fn id(i: usize) -> String {
    format!("n{i}")
}

/// # Errors
/// Malformed protobuf, or a model without a graph.
#[expect(clippy::too_many_lines, reason = "one arm per op family")]
pub fn parse(model: &[u8]) -> Result<Spec> {
    let m = fields(model)?;
    let graph = bytes(&m, 7).next().context("ONNX model has no graph")?;
    let g = fields(graph)?;
    let mut weights: HashMap<String, Vec<i64>> = HashMap::new();
    for t in bytes(&g, 5) {
        let tf = fields(t)?;
        weights.insert(string(&tf, 8), ints(&tf, 1)?);
    }
    let mut tensors: HashMap<String, Src> = HashMap::new();
    for vi in bytes(&g, 11) {
        let (name, size) = input_size(vi)?;
        if !weights.contains_key(&name) {
            tensors.insert(
                name,
                Src {
                    size: size.or(Some(224)),
                    ..Src::default()
                },
            );
        }
    }

    let mut layers: Vec<Layer> = Vec::new();
    let mut consumed: Vec<bool> = Vec::new();
    for nb in bytes(&g, 1) {
        let n = node(nb)?;
        let dynamic: Vec<Src> = n
            .inputs
            .iter()
            .filter_map(|i| tensors.get(i).cloned())
            .collect();
        let first = dynamic.first().cloned().unwrap_or_default();
        let first_name = n.inputs.iter().find(|i| tensors.contains_key(*i)).cloned();
        let before = layers.len();
        let weight = |k: usize| n.inputs.get(k).and_then(|w| weights.get(w));
        let stride = n
            .attrs
            .get("strides")
            .and_then(|s| s.first().copied())
            .or_else(|| n.attrs.get("kernel_shape")?.first().copied())
            .and_then(as_u32)
            .unwrap_or(1);
        let shrink = |s: Option<u32>| s.map(|s| (s / stride).max(1));

        let mut layer = |kind: Kind, size: Option<u32>, f: &dyn Fn(&mut Layer)| {
            let mut l = Layer::new(kind, "");
            l.id = Some(id(layers.len()));
            l.from = first.from.iter().map(|&i| id(i)).collect();
            l.skip = first.skip.iter().map(|&i| id(i)).collect();
            l.size = size;
            f(&mut l);
            for &i in &first.from {
                consumed[i] = true;
            }
            layers.push(l);
            consumed.push(false);
            Src {
                from: vec![layers.len() - 1],
                skip: vec![],
                size,
            }
        };
        let out = match n.op.as_str() {
            "Conv" => {
                let ch = weight(1).and_then(|w| w.first().copied()).and_then(as_u32);
                let size = shrink(first.size);
                layer(Kind::Conv, size, &|l| l.channels = vec![ch.unwrap_or(1)])
            }
            "MaxPool" | "AveragePool" => layer(Kind::Pool, shrink(first.size), &|_| {}),
            "GlobalAveragePool" | "GlobalMaxPool" => layer(Kind::Pool, Some(1), &|_| {}),
            "Gemm" | "MatMul" if weight(1).is_some() => {
                let w = weight(1).map(Vec::as_slice).unwrap_or_default();
                let trans = n.op == "Gemm" && n.attr("transB") == Some(1);
                let units = if trans { w.first() } else { w.last() };
                let units = units.copied().and_then(as_u32).unwrap_or(1);
                layer(Kind::Fc, first.size, &|l| l.units = Some(units))
            }
            "Softmax" | "LogSoftmax" => layer(Kind::Softmax, first.size, &|_| {}),
            "LayerNormalization" | "SimplifiedLayerNormalization" | "RMSNormalization" => {
                let dim = weight(1).and_then(|w| w.last().copied()).and_then(as_u32);
                let rms = n.op != "LayerNormalization";
                layer(Kind::Norm, first.size, &|l| {
                    l.dim = dim.or(Some(512));
                    l.rms = rms;
                })
            }
            "Relu" | "LeakyRelu" | "PRelu" | "Elu" | "Selu" | "Gelu" | "Sigmoid" | "Tanh"
            | "HardSwish" | "HardSigmoid" | "Mish" => {
                if let [i] = first.from.as_slice()
                    && let Some(l) = layers.get_mut(*i)
                {
                    l.relu = true;
                }
                first
            }
            "Add" | "Sum" | "Concat" if dynamic.len() > 1 => {
                let identity = |s: &Src| s.from.iter().any(|&i| consumed[i]);
                let olds: Vec<&Src> = dynamic.iter().filter(|s| identity(s)).collect();
                if n.op != "Concat" && olds.len() == 1 && dynamic.len() == 2 {
                    let (old, main) = if identity(&dynamic[0]) {
                        (&dynamic[0], &dynamic[1])
                    } else {
                        (&dynamic[1], &dynamic[0])
                    };
                    let mut s = main.clone();
                    s.skip.extend(&old.from);
                    s.skip.extend(&old.skip);
                    s
                } else {
                    Src {
                        from: dynamic.iter().flat_map(|s| s.from.clone()).collect(),
                        skip: dynamic.iter().flat_map(|s| s.skip.clone()).collect(),
                        size: first.size,
                    }
                }
            }
            _ => first,
        };
        // a skip lands on the first layer that reads the sum, not on every reader
        if layers.len() > before
            && let Some(t) = first_name.and_then(|f| tensors.get_mut(&f))
        {
            t.skip.clear();
        }
        for o in n.outputs {
            tensors.insert(o, out.clone());
        }
    }
    if layers.is_empty() {
        bail!("ONNX graph has no drawable layers (Conv, Pool, Gemm, MatMul, Softmax, norms)");
    }
    Ok(Spec { layers })
}

#[cfg(test)]
mod tests {
    use crate::scene::{Prim, build};

    #[test]
    fn tiny_resnet_skips_and_downsample_merge() {
        let spec = super::parse(include_bytes!("../examples/onnx/tiny-resnet.onnx")).unwrap();
        let kinds: Vec<_> = spec
            .layers
            .iter()
            .map(|l| format!("{:?}", l.kind))
            .collect();
        assert_eq!(
            kinds,
            [
                "Conv", "Conv", "Conv", "Conv", "Conv", "Conv", "Pool", "Fc", "Softmax"
            ]
        );
        // block 1 identity skip lands on block 2's first conv
        assert_eq!(spec.layers[3].skip, ["n0"]);
        // block 2's add merges the main path and the 1x1 downsample
        assert_eq!(spec.layers[6].from, ["n4", "n5"]);
        assert_eq!(spec.layers[3].size, Some(16));
        assert!(spec.layers[0].relu);
        let scene = build(&spec).unwrap();
        let arcs = scene
            .prims
            .iter()
            .filter(|p| matches!(p, Prim::Connection { arrow: 1, .. }))
            .count();
        assert_eq!(arcs, 1);
    }

    #[test]
    fn garbage_errors() {
        assert!(super::parse(&[0xff, 0xff]).is_err());
    }
}
