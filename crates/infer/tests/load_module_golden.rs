//! Golden integration test for the spec §11 two-module example.
//!
//! `helpers.flatppl` defines `center`, `spread`, `obs_kernel`, and
//! `shifted_value`. `model.flatppl` loads it with a substitution
//! (`center = a`), draws `b`, and forms a likelihood `L`.
//!
//! With a populated bundle the cross-module reference resolves cleanly and `L`
//! must infer to a concrete `Likelihood` type — not `%deferred` or `%failed`.

use std::path::PathBuf;

use flatppl_core::{Mass, ScalarType, Type};
use flatppl_infer::{Level, ModuleBundle, Severity, infer_module};

#[test]
fn named_source_is_never_a_module_locator() {
    for head in ["load_module", "standard_module"] {
        let mut module =
            flatppl_syntax::parse(&format!("m = {head}(source = \"dep.flatppl\")")).unwrap();
        let binding = module.bindings().next().unwrap().1.rhs;
        let flatppl_core::Node::Call(mut call) = module.node(binding).clone() else {
            panic!("expected module call");
        };
        assert!(flatppl_infer::module_source(&module, &call).is_none());
        // Hosts may also receive raw IR with a malformed keyword kind.
        call.named[0].kind = flatppl_core::NamedKind::Kwarg;
        assert!(flatppl_infer::module_source(&module, &call).is_none());
        assert!(
            flatppl_infer::infer(&mut module)
                .iter()
                .any(|diagnostic| diagnostic.severity == Severity::Error)
        );
    }
}

#[test]
fn closed_law_scores_can_supply_external_inputs() {
    let mut bundle = ModuleBundle::new();
    bundle.insert(
        "dep.flatppl",
        std::sync::Arc::new(flatppl_syntax::parse("c = external(reals)\ny = c + 1.0").unwrap()),
    );
    for (body, point) in [
        (
            "f(t) = t * 2.0\na ~ Normal(mu = f(1.0), sigma = 1.0)",
            "0.5",
        ),
        ("f(t) = t * 2.0\na ~ Normal(f(1.0), 1.0)", "0.5"),
        (
            "sf = standard_module(\"special-functions\", \"0.1\")\na ~ Normal(mu = sf.erf(0.5), sigma = 1.0)",
            "0.5",
        ),
        (
            "g(m, s) = record(shape = m^2/s^2, rate = m/s^2)\na ~ Gamma(g(2.0, 1.0))",
            "1.5",
        ),
    ] {
        let src = format!(
            "{body}\nlp = logdensityof(lawof(record(a = a)), record(a = {point}))\n\
             M = load_module(\"dep.flatppl\", c = lp)\nout = M.y"
        );
        let mut m = flatppl_syntax::parse(&src).unwrap();
        let diags = infer_module(&mut m, &bundle, Level::Shape);
        assert!(
            diags.iter().all(|d| d.severity != Severity::Error),
            "{src}: {diags:?}"
        );
        let (_, lp) = m
            .bindings()
            .find(|(_, b)| m.resolve(b.name) == "lp")
            .unwrap();
        assert_eq!(
            m.phase_of(lp.rhs),
            Some(flatppl_core::Phase::Fixed),
            "{src}"
        );
    }
}

#[test]
fn fixed_source_aliases_keep_substitution_validation() {
    let mut bundle = ModuleBundle::new();
    bundle.insert(
        "dep.flatppl",
        std::sync::Arc::new(
            flatppl_syntax::parse("source = external(reals)\nout = source + 1.0").unwrap(),
        ),
    );
    for value in ["2.0", "elementof(reals)"] {
        let prelude = format!("file = \"dep.flatppl\"\npath = file\narg = {value}\n");
        let mut direct = flatppl_syntax::parse(&format!(
            "{prelude}m = load_module(\"dep.flatppl\", source = arg)\nvalue = m.out"
        ))
        .unwrap();
        let mut aliased = flatppl_syntax::parse(&format!(
            "{prelude}m = load_module(path, source = arg)\nvalue = m.out"
        ))
        .unwrap();
        let errors = |module: &mut flatppl_core::Module| {
            infer_module(module, &bundle, Level::Shape)
                .into_iter()
                .filter(|d| d.severity == Severity::Error)
                .map(|d| d.message)
                .collect::<Vec<_>>()
        };
        let direct_errors = errors(&mut direct);
        assert_eq!(errors(&mut aliased), direct_errors);
        assert_eq!(direct_errors.is_empty(), value == "2.0");
        let result = aliased
            .bindings()
            .find(|(_, b)| aliased.resolve(b.name) == "value")
            .unwrap()
            .1
            .rhs;
        assert_eq!(
            aliased.type_of(result),
            Some(&Type::Scalar(ScalarType::Real))
        );
    }
}

#[test]
fn imported_measure_arguments_refuse_until_actual_substitution_is_supported() {
    let mut bundle = ModuleBundle::new();
    bundle.insert(
        "model.flatppl",
        std::sync::Arc::new(
            flatppl_syntax::parse(
                "source = Normal(0, 1)\n\
                 factory = functionof(source, M = source)",
            )
            .unwrap(),
        ),
    );
    for call in [
        "m.factory(m.source)",
        "m.factory(Normal(2, 3))",
        "m.factory(Lebesgue(reals))",
        "m.factory(weighted(2, Normal(0, 1)))",
        "m.factory(M = Normal(2, 3))",
        "m.factory(record(M = Normal(2, 3)))",
        "factory(Normal(2, 3))",
    ] {
        let mut module = flatppl_syntax::parse(&format!(
            "m = load_module(\"model.flatppl\")\nfactory = m.factory\nx ~ {call}"
        ))
        .unwrap();
        let diagnostics = flatppl_infer::infer_module(&mut module, &bundle, Level::Shape);
        assert!(
            diagnostics.iter().any(|d| d.severity == Severity::Error
                && d.message.contains("actual measure substitution")),
            "{call}: {diagnostics:?}"
        );
    }
}

#[test]
fn source_scheme_allowlist_is_a_static_check() {
    for source in [
        "m = load_module(\"ftp://example.test/model.flatppl\")",
        "x = load_data(\"ftp://example.test/data\", reals)",
    ] {
        let mut module = flatppl_syntax::parse(source).unwrap();
        let diags = flatppl_infer::infer(&mut module);
        assert!(
            diags.iter().any(|d| d.severity == Severity::Error
                && d.message.contains("only file, http and https")),
            "{diags:?}"
        );
    }
}

fn read_fixture(name: &str) -> String {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "../../fixtures/flatppl/load_module",
        name,
    ]
    .iter()
    .collect();
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("reading fixture {name}: {e}"))
}

#[test]
fn spec_example_infers_cross_module() {
    let helpers_src = read_fixture("helpers.flatppl");
    let model_src = read_fixture("model.flatppl");

    let helpers = flatppl_syntax::parse(&helpers_src).expect("helpers.flatppl parses");
    let mut bundle = ModuleBundle::new();
    bundle.insert("helpers.flatppl", std::sync::Arc::new(helpers));

    let mut model = flatppl_syntax::parse(&model_src).expect("model.flatppl parses");
    let diags = infer_module(&mut model, &bundle, Level::Shape);

    // No "not found" or "deferred" errors — the bundle satisfies the dependency.
    let unexpected: Vec<_> = diags
        .iter()
        .filter(|d| {
            d.severity == Severity::Error
                && (d.message.contains("not found") || d.message.contains("deferred"))
        })
        .collect();
    assert!(
        unexpected.is_empty(),
        "unexpected error diagnostics: {unexpected:?}"
    );

    // `L` must resolve to a concrete Likelihood type — not Deferred or Failed.
    let lb = model
        .bindings()
        .find(|(_, b)| model.resolve(b.name) == "L")
        .expect("model has an `L` binding")
        .1
        .rhs;
    let ty = model.type_of(lb);
    assert!(
        matches!(
            ty,
            Some(flatppl_core::Type::Likelihood { obstype, .. })
                if **obstype == flatppl_core::Type::Scalar(flatppl_core::ScalarType::Real)
        ),
        "L should be Likelihood over (%scalar real); got {ty:?}; diags: {diags:?}"
    );

    // §11 → "Annotated FlatPIR" prints this very model's `L` as
    // `(%likelihood (%inputs center spread x) (%obstype (%scalar real)))`, and
    // §11 → "Callable types" is normative: "The `%inputs` names are the
    // callable's input names". The names come from the DEPENDENCY's interner, so
    // asserting them is what pins the boundary re-intern.
    let Some(flatppl_core::Type::Likelihood { inputs, .. }) = ty else {
        unreachable!("asserted above");
    };
    let names: Vec<&str> = inputs.iter().map(|&s| model.resolve(s)).collect();
    assert_eq!(
        names,
        ["center", "spread", "x"],
        "L must inherit obs_kernel's input names as `helpers.flatppl` spells them"
    );

    // Also assert the types of helpers' own bindings as standalone inference.
    // Run helpers standalone at Level::Shape so obs_kernel and shifted_value
    // are fully annotated.
    let helpers_src = read_fixture("helpers.flatppl");
    let mut helpers_anno = flatppl_syntax::parse(&helpers_src).expect("helpers parses");
    let _ = infer_module(&mut helpers_anno, &ModuleBundle::new(), Level::Shape);

    // `obs_kernel = functionof(Normal(…), center=…, spread=…, x=…)`
    // Normal(…) is a Measure, so functionof-of-measure is a Kernel.
    let obs_kernel_rhs = helpers_anno
        .bindings()
        .find(|(_, b)| helpers_anno.resolve(b.name) == "obs_kernel")
        .expect("helpers has `obs_kernel`")
        .1
        .rhs;
    let obs_kernel_ty = helpers_anno.type_of(obs_kernel_rhs);
    assert!(
        matches!(obs_kernel_ty, Some(Type::Kernel { .. })),
        "obs_kernel should be Type::Kernel; got {obs_kernel_ty:?}"
    );

    // `shifted_value = center + 1.0` where center = elementof(reals) → Real.
    let shifted_value_rhs = helpers_anno
        .bindings()
        .find(|(_, b)| helpers_anno.resolve(b.name) == "shifted_value")
        .expect("helpers has `shifted_value`")
        .1
        .rhs;
    let shifted_value_ty = helpers_anno.type_of(shifted_value_rhs);
    assert_eq!(
        shifted_value_ty,
        Some(&Type::Scalar(ScalarType::Real)),
        "shifted_value should be (%scalar real); got {shifted_value_ty:?}"
    );

    // Confirm obs_kernel's mass class: at Level::Normalization, Normal is
    // a normalized measure, so the kernel's mass is Normalized.
    // (helpers is re-inferred at Normalization level to check mass.)
    let mut helpers_norm = flatppl_syntax::parse(&helpers_src).expect("helpers parses");
    let _ = infer_module(
        &mut helpers_norm,
        &ModuleBundle::new(),
        Level::Normalization,
    );
    let obs_kernel_norm_rhs = helpers_norm
        .bindings()
        .find(|(_, b)| helpers_norm.resolve(b.name) == "obs_kernel")
        .expect("helpers has `obs_kernel`")
        .1
        .rhs;
    let obs_kernel_norm_ty = helpers_norm.type_of(obs_kernel_norm_rhs);
    assert!(
        matches!(
            obs_kernel_norm_ty,
            Some(Type::Kernel {
                mass: Mass::Normalized,
                ..
            })
        ),
        "obs_kernel at Normalization level should be Kernel{{mass: Normalized}}; got {obs_kernel_norm_ty:?}"
    );
}

/// Cross-module callable APPLICATION (load-module flavor b): module B imports
/// A's reified callable and APPLIES it — concrete argument types from B flow
/// through A's callable body to produce a typed result.
///
/// Setup:
///   A (helpers) defines `obs_kernel = functionof(Normal(...), center=..., x=...)`
///   B (model)   loads A with `center = a` and does `L = likelihoodof(helpers.obs_kernel, obs)`
///
/// The applied result `L` must infer to a concrete `Likelihood` whose obstype is
/// `(%scalar real)` — i.e., the real-valued argument `obs` flowed through
/// `Normal`'s domain inside A's callable body and produced a concrete type.
///
/// If the engine does NOT yet flow concrete args through a cross-module callable
/// body, `L` would be `%deferred` or `%failed` rather than a concrete
/// `Likelihood`; in that case this test is `#[ignore]`'d with a clear reason.
#[test]
fn cross_module_callable_application_yields_concrete_result() {
    // Module A: the kernel is a reified callable over Normal, parameterized by
    // `center` (substituted via load_module) and free variable `x`.
    let a_src = "center = elementof(reals)\nspread = elementof(posreals)\n\
         obs_kernel = functionof(Normal(mu = add(center, _x_), sigma = spread), \
         center = center, spread = spread, x = _x_)";

    // Module B: loads A with a concrete `center` substitution, then applies the
    // imported callable to a concrete scalar observation.
    let b_src = "a = elementof(reals)\n\
         helpers = load_module(\"helpers.flatppl\", center = a)\n\
         obs = 2.5\n\
         L = likelihoodof(helpers.obs_kernel, obs)";

    let helpers = flatppl_syntax::parse(a_src).expect("helpers (module A) parses");
    let mut bundle = ModuleBundle::new();
    bundle.insert("helpers.flatppl", std::sync::Arc::new(helpers));

    let mut model = flatppl_syntax::parse(b_src).expect("model (module B) parses");
    let diags = infer_module(&mut model, &bundle, Level::Normalization);

    // No resolution errors — the bundle satisfies the dependency.
    let unresolved: Vec<_> = diags
        .iter()
        .filter(|d| {
            d.severity == flatppl_infer::Severity::Error
                && (d.message.contains("not found") || d.message.contains("deferred"))
        })
        .collect();
    assert!(
        unresolved.is_empty(),
        "unexpected resolution errors: {unresolved:?}"
    );

    // The applied result `L` must be a concrete Likelihood — NOT Deferred/Failed.
    // Concrete arg types (real obs) must have flowed through A's callable body.
    let lb = model
        .bindings()
        .find(|(_, b)| model.resolve(b.name) == "L")
        .expect("model has an `L` binding")
        .1
        .rhs;
    let ty = model.type_of(lb);
    assert!(
        matches!(
            ty,
            Some(Type::Likelihood { obstype, .. })
                if **obstype == Type::Scalar(ScalarType::Real)
        ),
        "L = likelihoodof(helpers.obs_kernel, obs) must infer to \
         Likelihood{{obstype: (%scalar real)}} after concrete args flow \
         through A's callable body; got {ty:?}; diags: {diags:?}"
    );
}
