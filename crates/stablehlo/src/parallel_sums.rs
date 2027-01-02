//! Independent, equal-length reductions can share one variadic StableHLO reduction.
//! Keep each result scalar so no stack, transpose or gather enters the graph.

use super::*;

impl Emitter<'_> {
    fn maximum_shift_input(&self, shifted: &Value) -> Option<&Value> {
        let Pointwise::Binary(sub, x, shift) = &self.pointwise.get(&shifted.ssa)?.op else {
            return None;
        };
        let Pointwise::Reduce(input, 0, op, _) =
            &self.pointwise.get(&self.scalar_source(shift).ssa)?.op
        else {
            return None;
        };
        (sub == "stablehlo.subtract" && op == "stablehlo.maximum" && input.ssa == x.ssa)
            .then_some(x)
    }

    /// A bounded map or a vector already shifted by its own maximum needs
    /// no second pass to choose a shift. In either case exp cannot overflow
    /// and at least one term survives underflow. NaNs propagate through exp.
    pub(crate) fn unshifted_weights(&mut self, v: &Value) -> Option<(Value, Value)> {
        if self.restrict_enzyme_compatible
            || v.elem != ElemKind::Real
            || self.batch_rank(v) != 0
            || !matches!(shape(&v.ty), [Some(1..)])
        {
            return None;
        }
        match &self.pointwise.get(&v.ssa)?.op {
            Pointwise::Unary(op, _)
                if matches!(
                    op.as_str(),
                    "stablehlo.sine" | "stablehlo.cosine" | "stablehlo.tanh" | "stablehlo.logistic"
                ) => {}
            Pointwise::Binary(op, _, _) if op == "stablehlo.atan2" => {}
            Pointwise::ChloUnary(op, _) if op == "chlo.erf" => {}
            _ if self.maximum_shift_input(v).is_some() => {}
            _ => return None,
        }
        let weights = self.exp(v);
        let total = self.reduce_sum(&weights);
        Some((weights, total))
    }

    /// The source pullback spells the normalized weights as exp(x-max(x))
    /// divided by their sum. Share both with the primal in either output order.
    pub(super) fn unshifted_softmax(&mut self, a: &Value, b: &Value) -> Option<Value> {
        if !self.source_derivative || b.ty != MlirTy::Scalar || !matches!(shape(&a.ty), [Some(1..)])
        {
            return None;
        }
        let Pointwise::Reduce(input, 0, add, _) = &self.pointwise.get(&b.ssa)?.op else {
            return None;
        };
        let Pointwise::Unary(exp, shifted) = &self.pointwise.get(&a.ssa)?.op else {
            return None;
        };
        if input.ssa != a.ssa || add != "stablehlo.add" || exp != "stablehlo.exponential" {
            return None;
        }
        let x = self.maximum_shift_input(shifted)?.clone();
        let (weights, total) = self.unshifted_weights(&x)?;
        Some(self.binary("stablehlo.divide", &weights, &total))
    }

    /// sum(f(ifelse(all(mask), x, neutral))) can check each row before f
    /// and select zero once after the reduction. Each passing row must itself
    /// prove f's domain, including when a different row fails the check.
    pub(super) fn masked_sum(&mut self, terms: &Value) -> Option<Value> {
        if self.target != crate::Target::Cpu
            || self.restrict_enzyme_compatible
            || !matches!(shape(&terms.ty), [Some(32..=2048)])
        {
            return None;
        }
        let producer = |v: &Value| self.pointwise.get(&v.ssa).map(|p| &p.op);
        let Pointwise::Unary(op, input) = producer(terms)? else {
            return None;
        };
        let (bound, neutral) = match op.as_str() {
            "stablehlo.log" => (0.0, 1.0),
            "stablehlo.log_plus_one" => (-1.0, 0.0),
            "stablehlo.sqrt" => (0.0, 0.0),
            _ => return None,
        };
        let Pointwise::Select(ok, x, fallback) = producer(input)? else {
            return None;
        };
        let ok = self.scalar_source(ok);
        let Pointwise::Reduce(mask, 0, and, _) = producer(&ok)? else {
            return None;
        };
        let Pointwise::Compare(dir, lhs, rhs) = producer(mask)? else {
            return None;
        };
        if and != "stablehlo.and"
            || mask.ty != x.ty
            || self.constant_real(&self.scalar_source(fallback)) != Some(neutral)
        {
            return None;
        }
        let (threshold, strict) = match dir.as_str() {
            "GT" | "GE" if lhs.ssa == x.ssa => (rhs, dir == "GT"),
            "LT" | "LE" if rhs.ssa == x.ssa => (lhs, dir == "LT"),
            _ => return None,
        };
        let lo = self.constant_real(&self.scalar_source(threshold))?;
        if !(lo > bound || lo == bound && (strict || op == "stablehlo.sqrt")) {
            return None;
        }
        let (op, mask, x, fallback) = (op.clone(), mask.clone(), x.clone(), fallback.clone());
        let safe = self.select(&mask, &x, &fallback);
        let mapped = self.unary(&op, &safe);
        let mapped = self.axes_view(&mapped, self.axes_of(terms));
        let sum = self.reduce_sum(&mapped);
        let zero = self.scalar(0.0);
        Some(self.select(&ok, &sum, &zero))
    }
}

pub(super) struct Reduction<'a> {
    width: u64,
    input: &'a Value,
    op: &'a str,
}

pub(super) fn candidate<'a>(
    out: &Emitter<'_>,
    producer: &'a pointwise::Producer,
) -> Option<Reduction<'a>> {
    let Pointwise::Reduce(v, 0, op, _) = &producer.op else {
        return None;
    };
    let [Some(n)] = shape(&v.ty) else {
        return None;
    };
    // Let GPU codegen fuse mixed reductions itself. A variadic reduction
    // there can require an extra pass over partial results.
    let supported = matches!(
        (out.target, v.elem, op.as_str()),
        (_, ElemKind::Real, "stablehlo.add")
            | (
                crate::Target::Cpu,
                ElemKind::Int,
                "stablehlo.add" | "stablehlo.multiply"
            )
            | (
                crate::Target::Cpu,
                ElemKind::Real,
                "stablehlo.minimum" | "stablehlo.maximum" | "stablehlo.multiply"
            )
            | (
                crate::Target::Cpu,
                ElemKind::Bool,
                "stablehlo.and" | "stablehlo.or"
            )
    );
    if *n < 32 || !supported {
        return None;
    }
    // Large CPU reductions benefit from independent parallel loops. Combining
    // the outer stage of nested reductions can also serialize the inner work.
    if out.target == crate::Target::Cpu && *n > 2048 {
        return None;
    }
    let input = out.pointwise.get(&v.ssa).map(|p| &p.op);
    match (out.target, input) {
        (_, Some(Pointwise::Reduce(..) | Pointwise::Dot(..))) => None,
        // On CPU a mixed reduction over a gather can turn a tree sum
        // into a serial f32 accumulation, losing several bits.
        (crate::Target::Cpu, Some(Pointwise::DynamicGather(..)))
            if matches!(out.dtype, Dtype::F32) =>
        {
            None
        }
        // A GPU reduction should be free to fuse a strided or opaque
        // producer separately from a pointwise one.
        (crate::Target::Gpu, None) => None,
        _ => Some(Reduction {
            width: *n,
            input: v,
            op,
        }),
    }
}

/// Each candidate ends a stage. Its consumers run in later stages, so
/// reductions within a stage are independent of one another.
pub(super) fn combine(
    lines: &[&str],
    reductions: &HashMap<&str, Reduction<'_>>,
    emitter: &Emitter<'_>,
) -> Option<String> {
    if reductions.len() < 2 {
        return None;
    }
    let mut levels = HashMap::with_capacity(lines.len());
    let mut schedule = Vec::with_capacity(lines.len());
    for (i, &line) in lines.iter().enumerate() {
        let (ssa, rhs) = line.split_once(" = ")?;
        let level = packing::ssa_uses(rhs)
            .filter_map(|(_, name)| levels.get(name).copied())
            .max()
            .unwrap_or(0);
        let reduction = reductions.get(ssa);
        levels.insert(ssa, level + usize::from(reduction.is_some()));
        schedule.push((level, reduction.map_or(0, |r| r.width), i, reduction));
    }
    schedule.sort_unstable_by_key(|&(level, width, i, _)| (level, width, i));
    let mut body = String::with_capacity(emitter.body.len());
    let mut combined = false;
    for group in schedule.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
        let width = group[0].1;
        // A short pair fits in the GPU's existing small-reduction fusion.
        // Tying them together can instead force another temporary.
        let min_lanes = if emitter.target == crate::Target::Gpu && width < 256 {
            3
        } else {
            2
        };
        if width != 0 && group.len() >= min_lanes {
            emit_group(&mut body, group, lines, emitter.dtype)?;
            combined = true;
        } else {
            for &(_, _, i, _) in group {
                body.push_str(lines[i]);
                body.push('\n');
            }
        }
    }
    combined.then_some(body)
}

/// Each component keeps its initial value, type, operator and result name.
/// StableHLO takes all inputs first, then all initial values.
fn emit_group(
    body: &mut String,
    group: &[(usize, u64, usize, Option<&Reduction<'_>>)],
    lines: &[&str],
    dtype: Dtype,
) -> Option<()> {
    use std::fmt::Write;

    let n = group.len();
    let mut dest = Vec::with_capacity(n);
    let mut inputs = Vec::with_capacity(n);
    let mut inits = Vec::with_capacity(n);
    let mut scalars = Vec::with_capacity(n);
    let mut vectors = Vec::with_capacity(n);
    for &(_, _, i, reduction) in group {
        let (name, rhs) = lines[i].split_once(" = ")?;
        let v = reduction?.input;
        scalars.push(MlirTy::Scalar.render(dtype, v.elem));
        vectors.push(v.ty.render(dtype, v.elem));
        let mut uses = packing::ssa_uses(rhs);
        dest.push(name);
        inputs.push(uses.next()?.1);
        inits.push(uses.next()?.1);
    }
    let output_types = scalars.join(", ");
    let vector_types = vectors.join(", ");
    let args = ["a", "b"]
        .into_iter()
        .flat_map(|x| (0..n).map(move |j| (x, j)))
        .map(|(x, j)| format!("%{x}{j}: {}", scalars[j]))
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(
        body,
        "{} = \"stablehlo.reduce\"({}, {}) <{{dimensions = array<i64: 0>}}> ({{\n  ^bb0({args}):",
        dest.join(", "),
        inputs.join(", "),
        inits.join(", ")
    )
    .unwrap();
    let mut results = Vec::with_capacity(n);
    for j in 0..n {
        results.push(format!("%c{j}"));
        let op = group[j].3?.op;
        writeln!(body, "    %c{j} = {op} %a{j}, %b{j} : {}", scalars[j]).unwrap();
    }
    writeln!(
        body,
        "    stablehlo.return {} : {output_types}\n}}) : ({vector_types}, {output_types}) -> ({output_types})",
        results.join(", ")
    ).unwrap();
    Some(())
}
