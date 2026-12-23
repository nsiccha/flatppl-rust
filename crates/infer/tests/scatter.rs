//! §07 "Field and element access" `scatter` / `scatter0`: the result has shape
//! `size`, with one selector per axis. Each index vector or `all` gives `values`
//! one axis. Indices are integers by type, and a written index must lie on its axis.

use flatppl_core::{Dim, Module, ScalarType, Type};
use flatppl_infer::{Diagnostic, Level, Severity, infer_with};

fn run(src: &str) -> (Module, Vec<Diagnostic>) {
    let mut m = flatppl_syntax::parse(src).expect("fixture must parse");
    let errors = infer_with(&mut m, Level::Shape)
        .into_iter()
        .filter(|d| d.severity == Severity::Error)
        .collect();
    (m, errors)
}

fn binding_type(m: &mut Module, name: &str) -> Type {
    let name = m.intern(name);
    let rhs = m.binding(m.binding_by_name(name).unwrap()).rhs;
    m.type_of(rhs).unwrap().clone()
}

fn array(shape: &[u32], kind: ScalarType) -> Type {
    Type::Array {
        shape: shape.iter().map(|&n| Dim::Static(n)).collect(),
        elem: Box::new(Type::Scalar(kind)),
    }
}

fn typed(src: &str, expected: Type) {
    let (mut m, errors) = run(src);
    assert!(errors.is_empty(), "`{src}`: {errors:?}");
    assert_eq!(binding_type(&mut m, "s"), expected, "`{src}`");
}

fn refuses(src: &str, needle: &str) {
    let (_, errors) = run(src);
    assert!(
        errors
            .iter()
            .any(|d| d.message.contains(needle) && d.node.is_some()),
        "`{src}` must refuse, located, with {needle:?}; got: {errors:?}"
    );
}

#[test]
fn the_result_has_shape_size_and_the_kind_of_values() {
    use ScalarType::{Integer, Real};
    typed("x = 2.5\ns = scatter(x, 5, 3)\n", array(&[5], Real));
    typed(
        "s = scatter([1.0, 2.0, 3.0], 4, [2, 4, 2])\n",
        array(&[4], Real),
    );
    typed(
        "s = scatter0([1.0, 2.0, 3.0], 4, [1, 3, 1])\n",
        array(&[4], Real),
    );
    typed("s = scatter([1, 2], 3, [1, 3])\n", array(&[3], Integer));
    typed(
        "i = integer.([1.0, 3.0])\ns = scatter([2.0, 4.0], 4, i)\n",
        array(&[4], Real),
    );
    typed(
        "s = scatter([1.0, 2.0], [2, 3], all, 2)\n",
        array(&[2, 3], Real),
    );
    typed(
        "s = scatter([7.0, 8.0], [2, 3], 2, [3, 1])\n",
        array(&[2, 3], Real),
    );
    typed(
        "s = scatter(rowstack([[1.0, 2.0], [3.0, 4.0]]), [2, 2], [2, 2], all)\n",
        array(&[2, 2], Real),
    );
    typed("s = scatter(1.0, [1, 3], only, 2)\n", array(&[1, 3], Real));
}

/// `[]` is no vector (§05 `ArrayLiteral` has no empty form), so an empty index
/// vector is derived.
#[test]
fn an_empty_index_vector_selects_nothing() {
    typed(
        "i = filter(fn(_ > 5), [1, 2])\nv = filter(fn(_ > 5.0), [1.0, 2.0])\ns = scatter(v, 3, i)\n",
        array(&[3], ScalarType::Real),
    );
}

#[test]
fn a_nested_vector_is_not_a_matrix_of_values() {
    refuses(
        "s = scatter([[1.0, 2.0], [3.0, 4.0]], [2, 2], [2, 2], all)\n",
        "`values` must be shape [2, 2]",
    );
}

#[test]
fn an_index_is_an_integer_by_type() {
    typed("s = scatter(1.0, 3, 2)\n", array(&[3], ScalarType::Real));
    refuses(
        "s = scatter(1.0, 3, 2.0)\n",
        "`scatter`'s selector 1 is a real",
    );
    refuses(
        "s = scatter0([1.0, 2.0], 3, [0.0, 1.0])\n",
        "`scatter0`'s selector 1 vector is a real",
    );
    refuses("s = scatter(1.0, 3.0, 2)\n", "`scatter`'s `size` is a real");
}

#[test]
fn a_written_index_off_its_axis_is_refused() {
    refuses("s = scatter(1.0, 3, 4)\n", "holds index 4, outside 1..=3");
    refuses("s = scatter(1.0, 3, 0)\n", "holds index 0, outside 1..=3");
    refuses("s = scatter0(1.0, 3, 3)\n", "holds index 3, outside 0..=2");
    refuses(
        "s = scatter([1.0, 2.0], [2, 3], all, [1, 4])\n",
        "holds index 4, outside 1..=3",
    );
    typed("s = scatter0(1.0, 3, 0)\n", array(&[3], ScalarType::Real));
}

#[test]
fn selectors_and_values_must_match_size() {
    refuses(
        "s = scatter(1.0, [2, 3], 1)\n",
        "has 1 selector(s) for a `size` with 2 axis/axes",
    );
    refuses(
        "s = scatter([1.0, 2.0], 4, [1, 2, 3])\n",
        "`values` must be shape [3], one element for each selected position (spec §07 `scatter`), but it has shape [2]",
    );
    refuses(
        "s = scatter([1.0, 2.0], 4, 1)\n",
        "`values` must be a scalar, one element",
    );
    refuses(
        "s = scatter([1.0, 2.0], [2, 3], all, [1, 2])\n",
        "must be shape [2, 2]",
    );
    refuses("s = scatter(1.0, [2, 3], only, 1)\n", "axis 1 has length 2");
    refuses(
        "s = scatter([true, false], 3, [1, 2])\n",
        "must hold real, integer or complex numbers",
    );
    refuses("s = scatter(0.0, 0, 1)\n", "requires a positive size");
}

/// The typed call survives FlatPIR `write → read → write` with its head identity.
#[test]
fn flatpir_round_trips_scatter() {
    use flatppl_core::{BuiltinId, Node};
    let src = "v = [1.0, 2.0]\ns = scatter(v, [2, 3], all, 2)\nt = scatter0(v, 4, [0, 0])\n";
    let (m, errors) = run(src);
    assert!(errors.is_empty(), "{errors:?}");
    let text = flatppl_flatpir::write(&m);
    assert!(
        text.contains("(scatter ") && text.contains("(scatter0 "),
        "{text}"
    );
    let back = flatppl_flatpir::read(&text).expect("canonical FlatPIR must re-read");
    assert_eq!(flatppl_flatpir::write(&back), text);
    let heads: Vec<_> = ["s", "t"]
        .iter()
        .map(|name| {
            let sym = back.symbol(name).unwrap();
            let Node::Call(c) = back.node(back.binding(back.binding_by_name(sym).unwrap()).rhs)
            else {
                panic!("`{name}` must stay a call")
            };
            c.head.builtin()
        })
        .collect();
    assert_eq!(heads, [Some(BuiltinId::Scatter), Some(BuiltinId::Scatter0)]);
}
