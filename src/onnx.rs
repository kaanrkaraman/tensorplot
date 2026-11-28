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

/// True if any index in `ancestors` is reachable backwards from any index in `descendants`.
fn is_ancestor(parents: &[Vec<usize>], ancestors: &[usize], descendants: &[usize]) -> bool {
    if ancestors.is_empty() || descendants.is_empty() {
        return false;
    }
    let mut visited = vec![false; parents.len()];
    let mut stack = descendants.to_vec();
    while let Some(u) = stack.pop() {
        if u >= parents.len() || visited[u] {
            continue;
        }
        visited[u] = true;
        for &p in &parents[u] {
            if ancestors.contains(&p) {
                return true;
            }
            stack.push(p);
        }
    }
    false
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
    let mut parents: Vec<Vec<usize>> = Vec::new();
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
        let explicit_stride = n
            .attrs
            .get("strides")
            .and_then(|s| s.first().copied())
            .and_then(as_u32);
        // ONNX Conv defaults stride to 1; Pool falls back to kernel_shape when strides are omitted.
        let conv_stride = explicit_stride.unwrap_or(1);
        let pool_stride = explicit_stride
            .or_else(|| {
                n.attrs
                    .get("kernel_shape")
                    .and_then(|k| k.first().copied())
                    .and_then(as_u32)
            })
            .unwrap_or(1);
        let shrink = |s: Option<u32>, stride: u32| s.map(|s| (s / stride).max(1));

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
            let mut p = first.from.clone();
            p.extend(&first.skip);
            parents.push(p);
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
                let size = shrink(first.size, conv_stride);
                layer(Kind::Conv, size, &|l| l.channels = vec![ch.unwrap_or(1)])
            }
            "MaxPool" | "AveragePool" => {
                layer(Kind::Pool, shrink(first.size, pool_stride), &|_| {})
            }
            "GlobalAveragePool" | "GlobalMaxPool" => layer(Kind::Pool, Some(1), &|_| {}),
            "Gemm" | "MatMul" if weight(1).is_some() || weight(0).is_some() => {
                let (w, from_lhs) = match weight(1) {
                    Some(w) => (w.as_slice(), false),
                    None => (weight(0).map(Vec::as_slice).unwrap_or_default(), true),
                };
                let trans = if from_lhs {
                    n.op == "Gemm" && n.attr("transA") == Some(1)
                } else {
                    n.op == "Gemm" && n.attr("transB") == Some(1)
                };
                let units = if from_lhs {
                    if trans { w.last() } else { w.first() }
                } else if trans {
                    w.first()
                } else {
                    w.last()
                };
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
                let skip_pair = if n.op != "Concat" && dynamic.len() == 2 {
                    match (identity(&dynamic[0]), identity(&dynamic[1])) {
                        (true, false) => Some((&dynamic[0], &dynamic[1])),
                        (false, true) => Some((&dynamic[1], &dynamic[0])),
                        (true, true) => {
                            let a_anc_b = is_ancestor(&parents, &dynamic[0].from, &dynamic[1].from);
                            let b_anc_a = is_ancestor(&parents, &dynamic[1].from, &dynamic[0].from);
                            match (a_anc_b, b_anc_a) {
                                (true, false) => Some((&dynamic[0], &dynamic[1])),
                                (false, true) => Some((&dynamic[1], &dynamic[0])),
                                _ => None,
                            }
                        }
                        (false, false) => None,
                    }
                } else {
                    None
                };
                if let Some((old, main)) = skip_pair {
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

    fn pb_varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
    }

    fn pb_bytes(field: u64, data: &[u8], out: &mut Vec<u8>) {
        pb_varint((field << 3) | 2, out);
        pb_varint(data.len() as u64, out);
        out.extend_from_slice(data);
    }

    fn pb_int(field: u64, v: i64, out: &mut Vec<u8>) {
        pb_varint(field << 3, out);
        pb_varint(u64::from_ne_bytes(v.to_ne_bytes()), out);
    }

    fn pb_tensor(name: &str, dims: &[i64]) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            pb_int(1, d, &mut t);
        }
        pb_bytes(8, name.as_bytes(), &mut t);
        t
    }

    fn pb_input_nchw(name: &str, h: i64) -> Vec<u8> {
        let mut shape = Vec::new();
        for d in [1, 3, h, h] {
            let mut dim = Vec::new();
            pb_int(1, d, &mut dim);
            pb_bytes(1, &dim, &mut shape);
        }
        let mut tt = Vec::new();
        pb_bytes(2, &shape, &mut tt);
        let mut ty = Vec::new();
        pb_bytes(1, &tt, &mut ty);
        let mut vi = Vec::new();
        pb_bytes(1, name.as_bytes(), &mut vi);
        pb_bytes(2, &ty, &mut vi);
        vi
    }

    fn pb_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
        let mut a = Vec::new();
        pb_bytes(1, name.as_bytes(), &mut a);
        for &v in vals {
            pb_int(8, v, &mut a);
        }
        a
    }

    fn pb_node(op: &str, ins: &[&str], outs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
        let mut n = Vec::new();
        for i in ins {
            pb_bytes(1, i.as_bytes(), &mut n);
        }
        for o in outs {
            pb_bytes(2, o.as_bytes(), &mut n);
        }
        pb_bytes(4, op.as_bytes(), &mut n);
        for a in attrs {
            pb_bytes(5, a, &mut n);
        }
        n
    }

    fn pb_model(inputs: &[Vec<u8>], inits: &[Vec<u8>], nodes: &[Vec<u8>]) -> Vec<u8> {
        let mut g = Vec::new();
        for n in nodes {
            pb_bytes(1, n, &mut g);
        }
        for t in inits {
            pb_bytes(5, t, &mut g);
        }
        for i in inputs {
            pb_bytes(11, i, &mut g);
        }
        let mut m = Vec::new();
        pb_bytes(7, &g, &mut m);
        m
    }

    #[test]
    fn conv_without_strides_does_not_shrink_by_kernel_shape() {
        let model = pb_model(
            &[pb_input_nchw("x", 32)],
            &[
                pb_tensor("w1", &[16, 3, 3, 3]),
                pb_tensor("w2", &[32, 16, 3, 3]),
            ],
            &[
                pb_node(
                    "Conv",
                    &["x", "w1"],
                    &["h1"],
                    &[pb_attr_ints("kernel_shape", &[3, 3])],
                ),
                pb_node(
                    "Conv",
                    &["h1", "w2"],
                    &["y"],
                    &[
                        pb_attr_ints("kernel_shape", &[3, 3]),
                        pb_attr_ints("strides", &[2, 2]),
                    ],
                ),
            ],
        );
        let spec = super::parse(&model).unwrap();
        assert_eq!(spec.layers[0].size, Some(32));
        assert_eq!(spec.layers[1].size, Some(16));
    }

    #[test]
    fn multi_consumer_ancestor_add_becomes_skip_while_parallel_add_merges() {
        // x -> c0 -> c1; c1 also feeds side tap c_aux; Add(c0, c1) -> c_out
        let skip_model = pb_model(
            &[pb_input_nchw("x", 16)],
            &[pb_tensor("w", &[8, 8, 1, 1])],
            &[
                pb_node("Conv", &["x", "w"], &["t0"], &[]),
                pb_node("Conv", &["t0", "w"], &["t1"], &[]),
                pb_node("Conv", &["t1", "w"], &["aux"], &[]),
                pb_node("Add", &["t0", "t1"], &["sum"], &[]),
                pb_node("Conv", &["sum", "w"], &["out"], &[]),
            ],
        );
        let spec = super::parse(&skip_model).unwrap();
        assert_eq!(spec.layers[3].from, ["n1"]);
        assert_eq!(spec.layers[3].skip, ["n0"]);

        // Parallel branches b1 and b2 both consumed by aux taps, then Add(b1, b2) -> out must merge
        let merge_model = pb_model(
            &[pb_input_nchw("x", 16)],
            &[pb_tensor("w", &[8, 8, 1, 1])],
            &[
                pb_node("Conv", &["x", "w"], &["t0"], &[]),
                pb_node("Conv", &["t0", "w"], &["b1"], &[]),
                pb_node("Conv", &["t0", "w"], &["b2"], &[]),
                pb_node("Conv", &["b1", "w"], &["aux1"], &[]),
                pb_node("Conv", &["b2", "w"], &["aux2"], &[]),
                pb_node("Add", &["b1", "b2"], &["sum"], &[]),
                pb_node("Conv", &["sum", "w"], &["out"], &[]),
            ],
        );
        let spec = super::parse(&merge_model).unwrap();
        assert_eq!(spec.layers[5].from, ["n1", "n2"]);
        assert!(spec.layers[5].skip.is_empty());
    }
}
