use flatppl_core::{
    BuiltinId, CallHead, Dim, Inputs, Module, Node, NodeId, Phase, ScalarType, Type,
};
use flatppl_infer::{Severity, infer};

fn checked(source: &str) -> Module {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = infer(&mut module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
    module
}

fn rhs(module: &Module, name: &str) -> NodeId {
    module
        .binding(
            module
                .binding_by_name(module.symbol(name).unwrap())
                .unwrap(),
        )
        .rhs
}

#[test]
fn products_preserve_explicit_boundaries_and_round_trip() {
    let module = checked(
        "x = elementof(reals)\nu = x * x\ny = u * x\ng = gradient(y, x, u)\nd = jvp(y, tangent((x = 2.0, u = 3.0)), x, u)\n",
    );
    let Node::Call(unwrap) = module.node(rhs(&module, "g")) else {
        panic!()
    };
    assert_eq!(unwrap.head, CallHead::Builtin(BuiltinId::Untangent));
    let Node::Call(product) = module.node(unwrap.args[0]) else {
        panic!()
    };
    assert_eq!(product.head, CallHead::Builtin(BuiltinId::Vjp));
    assert_eq!(product.args.len(), 2);
    let Some(Inputs::Spec(entries)) = &product.inputs else {
        panic!()
    };
    assert_eq!(
        entries
            .iter()
            .map(|(n, _)| module.resolve(*n))
            .collect::<Vec<_>>(),
        ["x", "u"]
    );
    let pir = flatppl_flatpir::write(&module);
    assert_eq!(
        pir,
        flatppl_flatpir::write(&flatppl_flatpir::read(&pir).unwrap())
    );
    let json = flatppl_flatpir::to_json(&module);
    assert_eq!(
        pir,
        flatppl_flatpir::write(&flatppl_flatpir::from_json(&json).unwrap())
    );
    let surface = flatppl_syntax::print(&module);
    let printed = checked(&surface);
    assert_eq!(
        module.type_of(rhs(&module, "d")),
        printed.type_of(rhs(&printed, "d"))
    );
}

#[test]
fn mixed_components_keep_tuple_positions_and_real_record_fields() {
    let module = checked(
        "x = elementof(reals)\nr = (count = 3, value = x)\ny = (r, [1, 2], x * x)\nw = cotangent(((value = 1.0), [0.0, 0.0], 2.0))\ng = vjp(y, w, x)\nd = jvp(y, tangent((x = 1.0)), x)\nu = untangent(d)\n",
    );
    let real = Type::Scalar(ScalarType::Real);
    let value = module.symbol("value").unwrap();
    let expected = Type::Tuple(
        vec![
            Type::Record(vec![(value, real.clone())].into()),
            Type::Array {
                shape: Box::new([Dim::Static(2)]),
                elem: Box::new(real.clone()),
            },
            real,
        ]
        .into(),
    );
    assert_eq!(
        module.type_of(rhs(&module, "d")),
        Some(&Type::Tangent(Box::new(expected.clone())))
    );
    assert_eq!(module.type_of(rhs(&module, "u")), Some(&expected));
}

#[test]
fn table_components_retain_rows_and_omit_discrete_columns() {
    let module = checked(
        "x = elementof(cartpow(reals, 2))\ny = table(value = x, count = [1, 2])\nd = jvp(y, tangent((x = [1.0, 2.0])), x)\nz = untangent(2.0 * d + d)\n",
    );
    let expected = Type::Table {
        columns: vec![(
            module.symbol("value").unwrap(),
            Type::Scalar(ScalarType::Real),
        )]
        .into(),
        nrows: Dim::Static(2),
    };
    assert_eq!(module.type_of(rhs(&module, "z")), Some(&expected));
}

#[test]
fn derivative_sets_expose_free_coordinates_and_dynamic_shape() {
    let module = checked(
        "n = elementof(posintegers)\ns = cartprod(value = cartpow(posreals, n), count = cartpow(integers, 2))\nt = elementof(tangentset(s))\nc = external(cotangentset(posreals))\nu = untangent(t)\n",
    );
    let value = module.symbol("value").unwrap();
    let expected = Type::Record(
        vec![(
            value,
            Type::Array {
                shape: Box::new([Dim::Dynamic]),
                elem: Box::new(Type::Scalar(ScalarType::Real)),
            },
        )]
        .into(),
    );
    assert_eq!(module.type_of(rhs(&module, "u")), Some(&expected));
    assert_eq!(
        module.type_of(rhs(&module, "c")),
        Some(&Type::Scalar(ScalarType::Real))
    );
}

#[test]
fn local_derivative_boundaries_remain_in_the_enclosing_callable_scope() {
    let module =
        checked("f(a, b) = gradient(a * a, a, b)\ng = f(2.0, [3.0, 4.0])\nh = f(3.0, 4.0)\n");
    let expected = Type::Record(
        vec![
            (module.symbol("a").unwrap(), Type::Scalar(ScalarType::Real)),
            (
                module.symbol("b").unwrap(),
                Type::Array {
                    shape: Box::new([Dim::Static(2)]),
                    elem: Box::new(Type::Scalar(ScalarType::Real)),
                },
            ),
        ]
        .into(),
    );
    assert_eq!(module.type_of(rhs(&module, "g")), Some(&expected));
    let scalar = Type::Record(
        vec![
            (module.symbol("a").unwrap(), Type::Scalar(ScalarType::Real)),
            (module.symbol("b").unwrap(), Type::Scalar(ScalarType::Real)),
        ]
        .into(),
    );
    assert_eq!(module.type_of(rhs(&module, "h")), Some(&scalar));
}

#[test]
fn derivative_boundary_dependencies_survive_reification_and_keyword_constructors() {
    let module = checked(
        "x = elementof(reals)\nf = functionof(base.gradient(2.0, x))\ng = f(x = 1.0)\nt = tangent(x = (a = 1.0))\nu = untangent(t = t)\ns = external(cotangentset(s = posreals))\n",
    );
    let expected =
        Type::Record(vec![(module.symbol("x").unwrap(), Type::Scalar(ScalarType::Real))].into());
    assert_eq!(module.type_of(rhs(&module, "g")), Some(&expected));
    assert_eq!(
        module.type_of(rhs(&module, "s")),
        Some(&Type::Scalar(ScalarType::Real))
    );
}

#[test]
fn source_products_propagate_stochastic_phase() {
    let module = checked(
        "mu = elementof(reals)\ny ~ Normal(mu, 1.0)\nd = jvp(y, tangent((mu = 1.0)), mu)\ng = gradient(y, mu)\n",
    );
    assert_eq!(module.phase_of(rhs(&module, "d")), Some(Phase::Stochastic));
    assert_eq!(module.phase_of(rhs(&module, "g")), Some(Phase::Stochastic));
}

#[test]
fn invalid_boundary_and_direction_do_not_produce_a_valid_product() {
    for source in [
        "x = 2.0\ny = x * x\ng = gradient(y, x, x)",
        "x = 2.0\na = x\ng = gradient(x * x, x, a)",
        "x = 2\ng = gradient(2.0, x)",
        "x = [2.0, 3.0]\ng = jvp(sum(x), tangent((x = 1.0)), x)",
        "x = 2.0\ng = vjp((a = x), 1.0, x)",
        "x = elementof(tangentset(stdsimplex(3)))",
        "y ~ Normal(0.0, 1.0)\nf = functionof(gradient(1.0, y))",
    ] {
        let mut module = flatppl_syntax::parse(source).unwrap();
        assert!(
            infer(&mut module)
                .iter()
                .any(|d| d.severity == Severity::Error),
            "{source}"
        );
    }
}

#[test]
fn a_failed_gradient_reports_one_error_in_its_own_terms() {
    for (source, expected) in [
        (
            "x = elementof(cartpow(reals, 2))\ng = gradient(x .* x, x)\n",
            "`gradient` requires a real scalar value",
        ),
        (
            "n = 5\na = 2.0\ng = gradient(a * n, n)\n",
            "selected derivative variables must have real coordinates",
        ),
        (
            "x = elementof(reals)\ng = gradient(floor(x), x)\n",
            "the derivative output must have real coordinates",
        ),
    ] {
        let mut module = flatppl_syntax::parse(source).unwrap();
        let errors: Vec<_> = infer(&mut module)
            .into_iter()
            .filter(|d| d.severity == Severity::Error)
            .map(|d| d.message)
            .collect();
        assert_eq!(errors, [expected], "{source}");
    }
    let mut module =
        flatppl_syntax::parse("x = elementof(cartpow(reals, 2))\ng = vjp(x .* x, 1.0, x)\n")
            .unwrap();
    let errors: Vec<_> = infer(&mut module)
        .into_iter()
        .filter(|d| d.severity == Severity::Error)
        .map(|d| d.message)
        .collect();
    assert_eq!(errors, ["`vjp` direction must have type real[2]"]);
}
