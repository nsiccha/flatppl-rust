//! Graph construction for the shape-dependent terms in math.egg.

use flatppl_core::BuiltinId;
use flatppl_core::graph;
use flatppl_core::{Call, CallHead, Dim, Inputs, Module, Node, NodeId, Ref, RefNs};

use crate::{Emitter, real, tensor};

pub(super) fn structural(op: &str) -> bool {
    matches!(
        op,
        "indexed sum product"
            | "inner product"
            | "outer product"
            | "complex inner product"
            | "complex adjoint product"
            | "complex matrix product"
            | "complex prod"
            | "complex det"
            | "conv"
            | "crosscorr"
            | "cross"
            | "adjoint"
            | "self_outer"
            | "row_gram"
            | "col_gram"
            | "quadform"
            | "l1unit"
            | "l2unit"
            | "softmax"
            | "logsoftmax"
            | "quantile"
            | "median"
            | "linspace"
            | "extlinspace"
            | "bernstein"
            | "stepwise"
            | "polynomial"
            | "l2norm"
            | "l1norm"
            | "linfnorm"
            | "prod"
            | "var"
            | "std"
            | "maximum"
            | "minimum"
            | "trace"
            | "diagmat"
            | "diag"
            | "det"
            | "logabsdet"
            | "inv"
            | "linsolve"
            | "lower_cholesky"
            | "matrix exponential"
    )
}

pub(super) fn dot(module: &mut Module, left: NodeId, right: NodeId) -> NodeId {
    let products = tensor::broadcast(module, BuiltinId::Mul, &[left, right]);
    graph::call(module, BuiltinId::Sum, &[products])
}

pub(super) fn symmetric(module: &mut Module, value: NodeId) -> NodeId {
    let transpose = graph::call(module, BuiltinId::Transpose, &[value]);
    let sum = graph::call(module, BuiltinId::Add, &[value, transpose]);
    let half = real(module, 0.5);
    graph::call(module, BuiltinId::Mul, &[half, sum])
}

pub(super) fn square_size(module: &Module, primal: NodeId) -> Option<i64> {
    match tensor::tangent_axes(module, primal)? {
        [Dim::Static(rows), Dim::Static(cols)] if rows == cols && *rows > 0 => {
            Some(i64::from(*rows))
        }
        _ => None,
    }
}

pub(super) fn matrix_exp_size(module: &Module, primal: NodeId) -> Option<i64> {
    match tensor::real_shape(module, primal)? {
        [Dim::Static(rows), Dim::Static(cols)] if rows == cols && *rows <= i32::MAX as u32 / 2 => {
            Some(i64::from(*rows))
        }
        _ => None,
    }
}

pub(super) fn matrix_exp_frechet(
    emitter: &mut Emitter,
    node: NodeId,
    primal: NodeId,
    base: NodeId,
    direction: NodeId,
) -> Option<NodeId> {
    let n = matrix_exp_size(&emitter.module, primal)?;
    if n == 0 {
        return Some(direction);
    }
    let Node::Call(Call {
        head: CallHead::User(callee),
        ..
    }) = emitter.module.node(node)
    else {
        return None;
    };
    let callee = *callee;
    Some(matrix_exp_frechet_block(
        emitter, callee, n, base, direction,
    ))
}

pub(super) fn matrix_exp_frechet_block(
    emitter: &mut Emitter,
    callee: NodeId,
    n: i64,
    base: NodeId,
    direction: NodeId,
) -> NodeId {
    let base = emitter.primal(base);
    let direction = emitter.primal(direction);
    let m = &mut emitter.module;

    // Bound the direction before building the block. A large direction would
    // otherwise force excess squarings and lose small diagonal perturbations.
    let magnitude = tensor::broadcast(m, BuiltinId::Abs, &[direction]);
    let magnitude = graph::call(m, BuiltinId::Maximum, &[magnitude]);
    let one = real(m, 1.0);
    let scale = graph::call(m, BuiltinId::Max, &[one, magnitude]);
    let direction = tensor::broadcast(m, BuiltinId::Divide, &[direction, scale]);

    // The upper-right block of exp([[A, H], [0, A]]) is D exp(A)[H].
    let all = m.intern("all");
    let all = m.alloc(Node::Const(all));
    let zero = real(m, 0.0);
    let size = tensor::int(m, n);
    let zeros = graph::call(m, BuiltinId::Fill, &[zero, size]);
    let mut top = Vec::new();
    let mut bottom = Vec::new();
    for index in 1..=n {
        let index = tensor::int(m, index);
        let a_row = graph::call(m, BuiltinId::Get, &[base, index, all]);
        let h_row = graph::call(m, BuiltinId::Get, &[direction, index, all]);
        top.push(graph::call(m, BuiltinId::Cat, &[a_row, h_row]));
        bottom.push(graph::call(m, BuiltinId::Cat, &[zeros, a_row]));
    }
    top.extend(bottom);
    let block = stack_rows(m, &top);
    let exponential = m.alloc(Node::Call(Call {
        head: CallHead::User(callee),
        args: Box::new([block]),
        named: Box::new([]),
        inputs: None,
    }));
    let rows = index_vector(m, 1..=n);
    let cols = index_vector(m, n + 1..=2 * n);
    let top = graph::call(m, BuiltinId::Get, &[exponential, rows, all]);
    let derivative = graph::call(m, BuiltinId::Get, &[top, all, cols]);
    graph::call(m, BuiltinId::Mul, &[scale, derivative])
}

pub(super) fn identity(emitter: &mut Emitter, primal: NodeId) -> Option<NodeId> {
    let n = square_size(&emitter.module, primal)?;
    let m = &mut emitter.module;
    let one = real(m, 1.0);
    let n = tensor::int(m, n);
    let ones = graph::call(m, BuiltinId::Fill, &[one, n]);
    Some(graph::call(m, BuiltinId::Diagmat, &[ones]))
}

pub(super) fn triangle_half(
    emitter: &mut Emitter,
    primal: NodeId,
    value: NodeId,
) -> Option<NodeId> {
    let n = square_size(&emitter.module, primal)?;
    let m = &mut emitter.module;
    let indices = index_vector(m, 1..=n);
    let zero_axes = tensor::int(m, 0);
    let one_axis = tensor::int(m, 1);
    let rows = graph::call(m, BuiltinId::Addaxes, &[indices, zero_axes, one_axis]);
    let cols = graph::call(m, BuiltinId::Addaxes, &[indices, one_axis, zero_axes]);
    let below = tensor::broadcast(m, BuiltinId::Lt, &[cols, rows]);
    let diag = tensor::broadcast(m, BuiltinId::Equal, &[cols, rows]);
    let zero = real(m, 0.0);
    let half = real(m, 0.5);
    let halved = graph::call(m, BuiltinId::Mul, &[half, value]);
    let diag = tensor::broadcast(m, BuiltinId::Ifelse, &[diag, halved, zero]);
    Some(tensor::broadcast(
        m,
        BuiltinId::Ifelse,
        &[below, value, diag],
    ))
}

// The native determinant handles singular minors, so no inverse or division
// is needed. Bound the number of generated determinants until a cheaper
// general cofactor algorithm is available.
pub(super) const MAX_COFACTOR_SIZE: u32 = 8;

pub(super) fn cofactor_shape(module: &Module, primal: NodeId) -> bool {
    square_size(module, primal).is_some_and(|size| size <= i64::from(MAX_COFACTOR_SIZE))
}

pub(super) fn cofactors(emitter: &mut Emitter, primal: NodeId) -> Option<NodeId> {
    let n = square_size(&emitter.module, primal)?;
    let primal = emitter.primal(primal);
    let m = &mut emitter.module;
    if n == 1 {
        let one = real(m, 1.0);
        let row = graph::call(m, BuiltinId::Vector, &[one]);
        return Some(stack_rows(m, &[row]));
    }
    let exclusions: Vec<_> = (1..=n)
        .map(|excluded| index_vector(m, (1..=n).filter(|&i| i != excluded)))
        .collect();
    let all = m.intern("all");
    let all = m.alloc(flatppl_core::Node::Const(all));
    let rows: Vec<_> = exclusions
        .iter()
        .enumerate()
        .map(|(i, &row)| {
            let selected = graph::call(m, BuiltinId::Get, &[primal, row]);
            let cells: Vec<_> = exclusions
                .iter()
                .enumerate()
                .map(|(j, &col)| {
                    let minor = graph::call(m, BuiltinId::Get, &[selected, all, col]);
                    let value = graph::call(m, BuiltinId::Det, &[minor]);
                    if (i + j) % 2 == 0 {
                        value
                    } else {
                        graph::call(m, BuiltinId::Neg, &[value])
                    }
                })
                .collect();
            graph::call(m, BuiltinId::Vector, &cells)
        })
        .collect();
    Some(stack_rows(m, &rows))
}

fn index_vector(module: &mut Module, indices: impl IntoIterator<Item = i64>) -> NodeId {
    let indices: Vec<_> = indices
        .into_iter()
        .map(|i| tensor::int(module, i))
        .collect();
    graph::call(module, BuiltinId::Vector, &indices)
}

fn stack_rows(module: &mut Module, rows: &[NodeId]) -> NodeId {
    let rows = graph::call(module, BuiltinId::Vector, rows);
    graph::call(module, BuiltinId::Rowstack, &[rows])
}

pub(super) fn scalar_complex(module: &Module, node: NodeId) -> bool {
    module.type_of(node)
        == Some(&flatppl_core::Type::Scalar(
            flatppl_core::ScalarType::Complex,
        ))
}

pub(super) fn scalar_arithmetic(module: &Module, node: NodeId) -> bool {
    scalar_complex(module, node) || tensor::numeric_shape(module, node) == Some(&[])
}

pub(super) fn complex_rule(
    module: &Module,
    node: NodeId,
    args: &[NodeId],
    op: &str,
) -> Option<&'static str> {
    if tensor::complex_axes(module, node).is_none()
        && !args
            .iter()
            .any(|&arg| tensor::complex_axes(module, arg).is_some())
    {
        return None;
    }
    Some(match op {
        "identity" => "complex identity",
        "neg" => "complex neg",
        "conj" => "complex conj",
        "add" => "complex add",
        "sub" => "complex sub",
        "mul" => "complex mul",
        "matrix product" => "complex matrix product",
        "prod" => "complex prod",
        "det" => "complex det",
        "divide" => "complex divide",
        "real" => "complex real",
        "imag" => "complex imag",
        "complex" => "complex complex",
        "cis" => "complex cis",
        "abs2" => "complex abs2",
        "exp" => "complex exp",
        "log" => "complex log",
        "sqrt" => "complex sqrt",
        "abs" => "complex abs",
        "pow" => "complex pow",
        "sin" => "complex sin",
        "cos" => "complex cos",
        "tan" => "complex tan",
        "sinh" => "complex sinh",
        "cosh" => "complex cosh",
        "tanh" => "complex tanh",
        "asin" => "complex asin",
        "acos" => "complex acos",
        "atan" => "complex atan",
        "asinh" => "complex asinh",
        "acosh" => "complex acosh",
        "atanh" => "complex atanh",
        _ => return None,
    })
}

pub(super) fn complex_rule_name(op: &str) -> bool {
    op.starts_with("complex ")
}

pub(super) fn complex_pushforward(op: &str) -> bool {
    complex_rule_name(op)
        && !matches!(
            op,
            "complex identity" | "complex neg" | "complex conj" | "complex add" | "complex sub"
        )
}

fn coefficient_count(emitter: &Emitter, coefficients: NodeId, x: NodeId) -> Option<i64> {
    match tensor::numeric_shape(&emitter.module, coefficients)? {
        [Dim::Static(n)] if tensor::real_shape(&emitter.module, x) == Some(&[]) => {
            Some(i64::from(*n))
        }
        _ => None,
    }
}

pub(super) fn polynomial_slope(
    emitter: &mut Emitter,
    coefficients: NodeId,
    x: NodeId,
) -> Option<NodeId> {
    let n = coefficient_count(emitter, coefficients, x)?;
    if n <= 1 {
        return Some(real(&mut emitter.module, 0.0));
    }
    let coefficients = emitter.primal(coefficients);
    let x = emitter.primal(x);
    let m = &mut emitter.module;
    let degrees = index_vector(m, 1..n);
    let tail_indices = index_vector(m, 2..=n);
    let tail = graph::call(m, BuiltinId::Get, &[coefficients, tail_indices]);
    let slopes = tensor::broadcast(m, BuiltinId::Mul, &[degrees, tail]);
    Some(graph::call(m, BuiltinId::Polynomial, &[slopes, x]))
}

pub(super) fn polynomial_basis(
    emitter: &mut Emitter,
    coefficients: NodeId,
    x: NodeId,
) -> Option<NodeId> {
    let n = coefficient_count(emitter, coefficients, x)?;
    if n == 0 {
        return emitter.zero_like(coefficients).ok();
    }
    let x = emitter.primal(x);
    let m = &mut emitter.module;
    let degrees = index_vector(m, 0..n);
    Some(tensor::broadcast(m, BuiltinId::Pow, &[x, degrees]))
}

pub(super) fn sample_degrees(module: &Module, primal: NodeId) -> Option<u64> {
    let shape = tensor::real_shape(module, primal)?;
    let count = shape.iter().try_fold(1u64, |acc, dim| match dim {
        Dim::Static(n) => acc.checked_mul(u64::from(*n)),
        Dim::Dynamic => None,
    })?;
    count.checked_sub(1).filter(|&degrees| degrees > 0)
}

pub(super) fn product_partials(emitter: &mut Emitter, primal: NodeId) -> Option<NodeId> {
    let &[Dim::Static(length)] = tensor::tangent_axes(&emitter.module, primal)? else {
        return None;
    };
    let one = real(&mut emitter.module, 1.0);
    if length <= 1 {
        return tensor::fill_like(emitter, one, primal);
    }
    // The partial at each cell is its exclusive prefix times its exclusive
    // suffix. This remains valid with one or several zeros in the input.
    let one = if tensor::complex_axes(&emitter.module, primal).is_some() {
        let zero = real(&mut emitter.module, 0.0);
        graph::call(&mut emitter.module, BuiltinId::Complex, &[one, zero])
    } else {
        one
    };
    let primal = emitter.primal(primal);
    let accumulate = multiply_callback(&mut emitter.module);
    let accumulate = emitter.define("_ad_product_step", accumulate);
    let m = &mut emitter.module;
    let prefix = graph::call(m, BuiltinId::Scan, &[accumulate, one, primal]);
    let reversed = graph::call(m, BuiltinId::Reverse, &[primal]);
    let suffix = graph::call(m, BuiltinId::Scan, &[accumulate, one, reversed]);
    let suffix = graph::call(m, BuiltinId::Reverse, &[suffix]);
    let size = tensor::int(m, i64::from(length - 1));
    let extent = graph::call(m, BuiltinId::Fill, &[one, size]);
    let head = graph::call(m, BuiltinId::Indicesof, &[extent]);
    let offset = tensor::int(m, 1);
    let tail = tensor::broadcast(m, BuiltinId::Add, &[head, offset]);
    let prefix = graph::call(m, BuiltinId::Get, &[prefix, head]);
    let suffix = graph::call(m, BuiltinId::Get, &[suffix, tail]);
    let unit = graph::call(m, BuiltinId::Vector, &[one]);
    let prefix = graph::call(m, BuiltinId::Cat, &[unit, prefix]);
    let suffix = graph::call(m, BuiltinId::Cat, &[suffix, unit]);
    Some(tensor::broadcast(m, BuiltinId::Mul, &[prefix, suffix]))
}

fn multiply_callback(module: &mut Module) -> NodeId {
    let inputs = ["prefix", "cell"].map(|name| {
        let label = module.intern(name);
        let name = module.intern(&format!("_{name}_"));
        (
            label,
            Ref {
                ns: RefNs::Local,
                name,
            },
        )
    });
    let args = inputs.map(|(_, reference)| module.alloc(Node::Ref(reference)));
    let body = graph::call(module, BuiltinId::Mul, &args);
    let function = flatppl_core::BuiltinId::Functionof;
    module.alloc(Node::Call(Call {
        head: CallHead::Builtin(function),
        args: Box::new([body]),
        named: Box::new([]),
        inputs: Some(Inputs::Spec(Box::new(inputs))),
    }))
}
