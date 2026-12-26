//! Boundary-less reification auto-trace (spec §04, FlatPIR `%autoinputs`).
//!
//! A `functionof` / `kernelof` written with no explicit boundary discovers its
//! inputs as the `elementof` parametric-phase leaves of the body's ancestor
//! subgraph, in **canonical order (sorted by name)** — so a converter's
//! incidental build order never leaks into the input list. These tests pin that
//! discovery (the hs3/pyhf importers emit bare `functionof(model)` and rely on
//! it; before this landed their reifications stayed `%deferred`).

use flatppl_core::{Mass, Type};
use flatppl_infer::{Level, ModuleBundle, Severity, infer_module};

/// Parse + infer with an empty bundle; assert no errors; return the module.
fn infer_src(src: &str, level: Level) -> flatppl_core::Module {
    let mut module = flatppl_syntax::parse(src).expect("source parses");
    let diags = infer_module(&mut module, &ModuleBundle::new(), level);
    assert!(
        diags.iter().all(|d| d.severity != Severity::Error),
        "unexpected errors: {diags:?}"
    );
    module
}

fn binding_ty<'m>(module: &'m flatppl_core::Module, name: &str) -> Option<&'m Type> {
    let rhs = module
        .bindings()
        .find(|(_, b)| module.resolve(b.name) == name)?
        .1
        .rhs;
    module.type_of(rhs)
}

fn input_names<'m>(
    module: &'m flatppl_core::Module,
    inputs: &[flatppl_core::Symbol],
) -> Vec<&'m str> {
    inputs.iter().map(|s| module.resolve(*s)).collect()
}

#[test]
fn broadcast_kernel_draw_defers_mass_until_normalization() {
    let source = "k = m -> Normal(m, 1.0)\nlaw = k.([0.0, 1.0])\ny ~ law";
    for level in [
        Level::Type,
        Level::Valueset,
        Level::Normalization,
        Level::Shape,
    ] {
        let module = infer_src(source, level);
        let expected = if level < Level::Normalization {
            Mass::Deferred
        } else {
            Mass::Normalized
        };
        assert!(
            matches!(binding_ty(&module, "law"), Some(Type::Measure { mass, .. }) if *mass == expected),
            "{level:?}: {:?}",
            binding_ty(&module, "law")
        );
    }
}

#[test]
fn broadcast_kernel_draw_keeps_nonprobability_mass() {
    for (weight, expected) in [("2.0", Mass::Finite), ("m", Mass::Unknown)] {
        for level in [Level::Normalization, Level::Shape] {
            let source = format!(
                "k = m -> weighted({weight}, Normal(m, 1.0))\n\
                 law = k.([0.5, 2.0])\ny ~ law"
            );
            let mut module = flatppl_syntax::parse(&source).unwrap();
            let diagnostics = infer_module(&mut module, &ModuleBundle::new(), level);
            assert!(
                matches!(binding_ty(&module, "law"), Some(Type::Measure { mass, .. }) if *mass == expected)
            );
            assert!(diagnostics.iter().any(|d| d.severity == Severity::Error));
        }
    }
}

/// A boundary-less `functionof` over a measure body is a KERNEL whose inputs are
/// the body's `elementof` leaves, **sorted by name** — not the build order.
#[test]
fn auto_inputs_are_elementof_leaves_sorted_by_name() {
    // `zeta` is bound and used before `alpha`; the input list must still be
    // [alpha, zeta], proving discovery order does not leak.
    let src = r#"
zeta = elementof(reals)
alpha = elementof(posreals)
expected = add(zeta, alpha)
model = functionof(Normal(mu = expected, sigma = alpha))
"#;
    // Normalization level so the kernel's mass slot is filled (Normal ⇒ a
    // Markov kernel) alongside the input list.
    let module = infer_src(src, Level::Normalization);
    match binding_ty(&module, "model") {
        Some(Type::Kernel {
            inputs,
            mass: Mass::Normalized,
        }) => assert_eq!(
            input_names(&module, inputs),
            ["alpha", "zeta"],
            "auto-inputs must be canonical (name-sorted)"
        ),
        other => panic!("model should be a normalized Kernel; got {other:?}"),
    }
}

/// A boundary-less `functionof` over a VALUE body is a Function (not a kernel);
/// its inputs are still the body's `elementof` leaves, deduped across reuse.
#[test]
fn auto_inputs_value_body_is_function_deduped() {
    let src = r#"
a = elementof(reals)
b = elementof(reals)
y = functionof(add(mul(a, a), b))
"#;
    let module = infer_src(src, Level::Type);
    match binding_ty(&module, "y") {
        Some(Type::Function { inputs }) => assert_eq!(
            input_names(&module, inputs),
            ["a", "b"],
            "`a` used twice must appear once"
        ),
        other => panic!("y should be a Function; got {other:?}"),
    }
}

/// A fixed-phase ancestor (no `elementof` under it) is closed over, not an
/// input: only the genuine parametric leaf becomes an input.
#[test]
fn auto_inputs_close_over_fixed_ancestors() {
    let src = r#"
nominal = [5.0, 10.0]
mu = elementof(reals)
expected = broadcast(mul, nominal, mu)
model = functionof(broadcast(Poisson, expected))
"#;
    let module = infer_src(src, Level::Type);
    match binding_ty(&module, "model") {
        Some(Type::Kernel { inputs, .. }) => assert_eq!(
            input_names(&module, inputs),
            ["mu"],
            "the fixed `nominal` data is closed over, not an input"
        ),
        other => panic!("model should be a Kernel; got {other:?}"),
    }
}

#[test]
fn explicit_boundaries_reject_fixed_inputs() {
    for src in [
        "m=0.25\nK=functionof(superpose(Dirac(m),Uniform(interval(0.0,4.0))),m)\ns=densityof(K(0.75),0.75)",
        "m=2\nK=functionof(Dirac(m),x=m)\ns=densityof(K(3),2)",
        "m=external(anything)\nK=functionof(2.0,x=m)",
        "K=functionof(2.0,x=m)\nm=2.0",
        "a=0.125\nm=a+a\ny ~ Normal(m,1.0)\nK=kernelof(y,x=m)",
    ] {
        let (_, diags) = infer_diags(src);
        assert!(
            diags.iter().any(|d| d.severity == Severity::Error
                && d.message.contains("boundary input `m` has fixed phase")),
            "{src}: {diags:?}"
        );
    }
}

#[test]
fn explicit_boundaries_cover_parameters_after_descendant_substitution() {
    for source in [
        "p = elementof(reals)\nf(x) = x + p",
        "p = elementof(reals)\ny ~ Normal(p, 1)\nf(x) = logdensityof(lawof(y), x)",
        "p = elementof(reals)\nz = elementof(reals)\ny ~ Normal(p, 1)\nf = kernelof(y, unused = z)",
    ] {
        let mut module = flatppl_syntax::parse(source).unwrap();
        let diagnostics = infer_module(&mut module, &ModuleBundle::new(), Level::Shape);
        assert!(
            diagnostics.iter().any(|d| d.severity == Severity::Error),
            "{source}"
        );
    }
    let module = infer_src(
        "p = elementof(reals)\nz ~ Normal(p, 1)\ny = z + p\nfixed_offset = 2\n\
         f = functionof(y + fixed_offset, y = y)\n\
         g = kernelof(y, y = y, z = z)\n\
         law = functionof(lawof(z), p = p)\nanswer = f(3.0)",
        Level::Shape,
    );
    assert_eq!(
        binding_ty(&module, "answer"),
        Some(&Type::Scalar(flatppl_core::ScalarType::Real))
    );
}

/// A leaf reached by two distinct paths (a shared sub-expression / diamond) is
/// recorded once: the ancestor walk's visited-set both dedupes the input and
/// stops the second traversal from re-descending the shared subgraph.
#[test]
fn auto_inputs_dedupe_shared_subexpression() {
    let src = r#"
a = elementof(reals)
shared = mul(a, a)
model = functionof(add(shared, shared))
"#;
    let module = infer_src(src, Level::Type);
    match binding_ty(&module, "model") {
        Some(Type::Function { inputs }) => assert_eq!(
            input_names(&module, inputs),
            ["a"],
            "the diamond's shared leaf must appear once"
        ),
        other => panic!("model should be a Function; got {other:?}"),
    }
}

/// The walk descends through an *alias* binding (`b = a`, an RHS that is a bare
/// reference, not a call) to reach the genuine `elementof` leaf behind it.
#[test]
fn auto_inputs_descend_through_alias() {
    let src = r#"
a = elementof(reals)
b = a
model = functionof(add(b, b))
"#;
    let module = infer_src(src, Level::Type);
    match binding_ty(&module, "model") {
        Some(Type::Function { inputs }) => assert_eq!(
            input_names(&module, inputs),
            ["a"],
            "the alias `b` resolves to its leaf `a`"
        ),
        other => panic!("model should be a Function; got {other:?}"),
    }
}

#[test]
fn auto_inputs_follow_long_cached_alias_chains() {
    let mut src = String::from("x0 = elementof(reals)\n");
    for i in 1..=12000 {
        src.push_str(&format!("x{i} = x{}\n", i - 1));
    }
    src.push_str("model = functionof(x12000)\n");
    let module = infer_src(&src, Level::Type);
    match binding_ty(&module, "model") {
        Some(Type::Function { inputs }) => assert_eq!(input_names(&module, inputs), ["x0"]),
        other => panic!("model should be a Function; got {other:?}"),
    }
}

/// The walk descends through a *user-callable application* in the body — the
/// callee is followed and the argument's `elementof` leaf is discovered — so a
/// reification over a body that calls a helper binding still types its inputs.
#[test]
fn auto_inputs_descend_through_user_call() {
    let src = r#"
a = elementof(reals)
helper = functionof(mul(a, a))
applied = helper(a = a)
model = functionof(add(applied, a))
"#;
    let module = infer_src(src, Level::Type);
    match binding_ty(&module, "model") {
        Some(Type::Function { inputs }) => assert_eq!(
            input_names(&module, inputs),
            ["a"],
            "the user-call's leaf must be discovered through callee + args"
        ),
        other => panic!("model should be a Function; got {other:?}"),
    }
}

/// Parse + infer, returning the module and the diagnostics unfiltered.
fn infer_diags(src: &str) -> (flatppl_core::Module, Vec<flatppl_infer::Diagnostic>) {
    let mut module = flatppl_syntax::parse(src).expect("source parses");
    let diags = infer_module(&mut module, &ModuleBundle::new(), Level::Type);
    (module, diags)
}

/// Spec §04 *Placeholders and holes*: "All placeholders must appear both in the
/// expression to be reified and the boundary input keyword arguments." The
/// auto-trace declares NO placeholder — it records `elementof` leaves only — so
/// this module violates the rule, and before this check it inferred with ZERO
/// diagnostics and scored with a dangling `(%ref %local _v_)` inside
/// `builtin_logdensityof`.
#[test]
fn a_placeholder_no_boundary_declares_is_a_static_error() {
    let src = "F = functionof(Normal(mu = _v_, sigma = 1.0))\n\
               lp = logdensityof(lawof(F), 0.5)";
    let (module, diags) = infer_diags(src);
    let errors: Vec<_> = diags
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .collect();
    assert_eq!(errors.len(), 1, "exactly one error: {diags:?}");
    let d = errors[0];
    assert!(
        d.message.contains("placeholder `_v_`")
            && d.message.contains("no boundary input declares it")
            && d.message.contains(
                "All placeholders must appear both in the expression to be reified and the \
                 boundary input keyword arguments"
            )
            && d.message.contains("declare it as `v = _v_`"),
        "the message names the placeholder, quotes §04 and gives the fix: {}",
        d.message
    );
    // Anchored at the placeholder occurrence itself, not the reification.
    let span = module
        .span_of(d.node.expect("anchored"))
        .expect("the placeholder ref carries a span");
    assert_eq!(
        &src[span.start as usize..span.end as usize],
        "_v_",
        "the position is the placeholder occurrence"
    );
}

/// The same body with the placeholder DECLARED is legal and keeps inferring: the
/// error is about the missing declaration, not about placeholders.
#[test]
fn a_declared_placeholder_still_infers() {
    let src = "F = functionof(Normal(mu = _v_, sigma = 1.0), v = _v_)";
    let module = infer_src(src, Level::Type);
    match binding_ty(&module, "F") {
        Some(Type::Kernel { inputs, .. }) => assert_eq!(input_names(&module, inputs), ["v"]),
        other => panic!("F should be a Kernel over `v`; got {other:?}"),
    }
}

/// A lambda's placeholder is declared by the `%specinputs` boundary the sugar
/// emits (`v -> …` becomes `functionof(…, v = _v_)`), so lambdas are untouched.
#[test]
fn a_lambda_placeholder_is_declared_by_its_own_boundary() {
    let src = "M = joint(a = Normal(mu = 0.0, sigma = 1.0), b = Normal(mu = 1.0, sigma = 2.0))\n\
               P = pushfwd(v -> get(v, [\"a\"]), M)\n\
               q = logdensityof(P, 0.5)";
    let _ = infer_src(src, Level::Type);
}

/// §04's own DISALLOWED nesting example. The INNER reification must be the one
/// that errors: "A placeholder in an inner `functionof` or `kernelof` **must**
/// be bound there", so `_c_` being declared by the OUTER boundary does not
/// rescue it. `_d_` IS declared by the boundary that reaches it, and is silent.
#[test]
fn an_inner_reification_must_declare_its_own_placeholder() {
    let src = "b = 2.0\n\
               some_value = 3.0\n\
               g = functionof(functionof(_a_ * b + _c_, a = _a_)(a = some_value) + _d_, \
               c = _c_, d = _d_)";
    let (_, diags) = infer_diags(src);
    let errors: Vec<_> = diags
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .collect();
    assert_eq!(errors.len(), 1, "one error, at the inner scope: {diags:?}");
    assert!(
        errors[0].message.contains("placeholder `_c_`"),
        "`_c_` is the one the inner boundary fails to declare: {}",
        errors[0].message
    );
}

/// §04's LEGAL nesting example, the control for the test above: the same
/// placeholder name in two scopes, each bound where it occurs.
#[test]
fn the_same_placeholder_name_in_two_scopes_is_legal() {
    let src = "b = 2.0\n\
               some_value = 3.0\n\
               g = functionof(functionof(_a_ * b, a = _a_)(a = some_value) + _a_, a = _a_)";
    let _ = infer_src(src, Level::Type);
}

/// The walk follows self-refs, so hiding the placeholder one binding away does
/// not evade the check (§04 forbids such a binding outright — "An expression
/// with placeholders … must *not* appear outside of a `functionof(...)` or
/// `kernelof(...)`" — which nothing enforces yet; this catches it at the use).
#[test]
fn a_placeholder_reached_through_a_self_ref_is_caught() {
    let src = "expr = _v_ * 2.0\n\
               F = functionof(expr)";
    let (_, diags) = infer_diags(src);
    assert!(
        diags
            .iter()
            .any(|d| d.severity == Severity::Error && d.message.contains("placeholder `_v_`")),
        "the ref must be followed: {diags:?}"
    );
}

/// FlatPIR may carry an explicit entry list under `%autoinputs` (the reader
/// accepts one there), and an entry targeting a placeholder declares it exactly
/// as a `%specinputs` entry does — §04 asks only that the placeholder "appear …
/// in the boundary input keyword arguments", not which origin tag records them.
/// No workspace producer emits this shape, hence the hand-written FlatPIR.
#[test]
fn an_autoinputs_entry_declares_its_placeholder() {
    let pir = "(%module\n  \
       (%public F)\n  \
       (%bind F (functionof (Normal (%kwarg mu (%ref %local _v_)) (%kwarg sigma 1.0)) \
       %autoinputs ((v (%ref %local _v_))))))";
    let mut module = flatppl_flatpir::read(pir).expect("hand-written FlatPIR reads");
    let diags = infer_module(&mut module, &ModuleBundle::new(), Level::Type);
    assert!(
        diags.iter().all(|d| d.severity != Severity::Error),
        "the `%autoinputs` entry declares `_v_`: {diags:?}"
    );
}

/// Spec §04 *Specifying reification boundaries*: "Boundary input names must be
/// distinct — a repeated name is a static error, which likewise forbids a lambda
/// or named function from repeating an argument name." Every §05 sugar lowers to
/// the same `%specinputs` boundary, so all three spellings must error. Before
/// this check each inferred with ZERO diagnostics as a function over `(a, a)`.
#[test]
fn a_repeated_boundary_input_name_is_a_static_error() {
    for src in [
        "f(a, a) = add(a, a)",
        "g = (a, a) -> add(a, a)",
        "c = 1.0\nh = functionof(add(c, c), a = c, a = c)",
        "m = elementof(reals)\nx ~ Normal(mu = m, sigma = 1.0)\nk = kernelof(x, a = m, a = m)",
    ] {
        let (_, diags) = infer_diags(src);
        let errors: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .collect();
        assert_eq!(errors.len(), 1, "exactly one error for `{src}`: {diags:?}");
        assert!(
            errors[0]
                .message
                .contains("boundary input `a` is declared more than once")
                && errors[0].message.contains(
                    "Boundary input names must be distinct — a repeated name is a static error"
                ),
            "the message names the input and quotes §04: {}",
            errors[0].message
        );
    }
}

/// The diagnostic is anchored at the reification node. Boundary entries are plain
/// `(Symbol, Ref)` data with no node of their own, so the repeated name has no
/// span of its own to carry; for the `f(a, a) = …` sugar the reification's span is
/// the body, since the surface argument list sits at the binding name and is
/// recoverable from the source text only (`crates/lsp/src/names.rs`).
#[test]
fn a_repeated_boundary_input_is_anchored_at_the_reification() {
    let src = "f(a, a) = add(a, a)";
    let (module, diags) = infer_diags(src);
    let d = diags
        .iter()
        .find(|d| d.severity == Severity::Error)
        .expect("one error");
    let span = module
        .span_of(d.node.expect("anchored"))
        .expect("the reification carries a span");
    assert_eq!(&src[span.start as usize..span.end as usize], "add(a, a)");
}

/// The control: distinct names are silent, and one repeated name is reported
/// once however many times it repeats.
#[test]
fn distinct_boundary_input_names_are_silent() {
    let src = "c = elementof(reals)\nd = elementof(reals)\nh = functionof(add(c, d), p = c, q = d)";
    let (_, diags) = infer_diags(src);
    assert!(
        diags.iter().all(|d| d.severity != Severity::Error),
        "distinct names are legal: {diags:?}"
    );
}

#[test]
fn a_thrice_repeated_boundary_input_reports_once() {
    let src = "c = 1.0\nh = functionof(add(c, c), a = c, a = c, a = c)";
    let (_, diags) = infer_diags(src);
    assert_eq!(
        diags
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .count(),
        1,
        "one error per repeated name: {diags:?}"
    );
}

/// An explicit `%autoinputs` entry list can repeat a name too, and §04's rule is
/// about the boundary, not about which origin tag records it.
#[test]
fn a_repeated_autoinputs_name_is_a_static_error() {
    let pir = "(%module\n  \
       (%public other F)\n  \
       (%bind other (elementof reals))\n  \
       (%bind F (functionof (add (%ref self other) (%ref self other)) \
       %autoinputs ((a (%ref self other)) (a (%ref self other))))))";
    let mut module = flatppl_flatpir::read(pir).expect("hand-written FlatPIR reads");
    let diags = infer_module(&mut module, &ModuleBundle::new(), Level::Type);
    assert!(
        diags.iter().any(|d| d.severity == Severity::Error
            && d.message
                .contains("boundary input `a` is declared more than once")),
        "the `%autoinputs` boundary repeats `a`: {diags:?}"
    );
}

/// The control for the test above: an `%autoinputs` list that does NOT target
/// the placeholder leaves it undeclared, so the §04 check still fires.
#[test]
fn an_autoinputs_list_that_misses_the_placeholder_still_errors() {
    let pir = "(%module\n  \
       (%public other F)\n  \
       (%bind other (elementof reals))\n  \
       (%bind F (functionof (Normal (%kwarg mu (%ref %local _v_)) (%kwarg sigma 1.0)) \
       %autoinputs ((w (%ref self other))))))";
    let mut module = flatppl_flatpir::read(pir).expect("hand-written FlatPIR reads");
    let diags = infer_module(&mut module, &ModuleBundle::new(), Level::Type);
    assert!(
        diags
            .iter()
            .any(|d| d.severity == Severity::Error && d.message.contains("placeholder `_v_`")),
        "an entry for `other` declares no placeholder: {diags:?}"
    );
}

// A callable has fixed phase. Its inputs may be stochastic at a call site,
// but its construction may not capture an unbound draw.
#[test]
fn reification_rejects_free_draws_at_every_construction() {
    for body in [
        "f = functionof(2*z)",
        "f(x) = x + z",
        "f = fn(_ + z)",
        "f = x -> x + self.z",
        "out = broadcast(x -> x+z, [1, 2])",
        "f = x -> lawof((y -> y+z)(x))",
        "f = functionof(draw(Normal(0, 1)))",
        "f = x -> Normal(x, exp(z))",
    ] {
        let source = format!("z ~ Normal(0, 1)\n{body}");
        let mut module = flatppl_syntax::parse(&source).unwrap();
        let diags = infer_module(&mut module, &ModuleBundle::new(), Level::Type);
        assert!(
            diags
                .iter()
                .any(|d| d.severity == Severity::Error && d.message.contains("cannot capture")),
            "{source}: {diags:?}"
        );
    }
}

#[test]
fn reification_cuts_explicit_inputs_and_absorbs_laws() {
    let source = "\
mu = elementof(reals)
z ~ Normal(mu, 1)
f = functionof(2*self.z, z=z)
g = x -> (functionof(2*z, z=z))(x)
F = functionof(lawof(z))
K = kernelof(z, mu=mu)
h = x -> x+1
y = h(z)";
    let module = infer_src(source, Level::Type);
    for (name, phase) in [
        ("f", flatppl_core::Phase::Fixed),
        ("g", flatppl_core::Phase::Fixed),
        ("F", flatppl_core::Phase::Fixed),
        ("K", flatppl_core::Phase::Fixed),
        ("h", flatppl_core::Phase::Fixed),
        ("y", flatppl_core::Phase::Stochastic),
    ] {
        let rhs = module
            .bindings()
            .find(|(_, b)| module.resolve(b.name) == name)
            .unwrap()
            .1
            .rhs;
        assert_eq!(module.phase_of(rhs), Some(phase), "{name}");
    }
    for name in ["F", "K"] {
        match binding_ty(&module, name) {
            Some(Type::Kernel { inputs, .. }) => assert_eq!(input_names(&module, inputs), ["mu"]),
            other => panic!("{name}: {other:?}"),
        }
    }
}

#[test]
fn law_phase_tracks_named_arguments_and_record_fields() {
    let src = r#"
rate = elementof(posreals)
mu = elementof(reals)
z ~ Gamma(shape = 2.0, rate = rate)
obs ~ iid(Normal(mu = 5.0 * mu, sigma = rate), 10)
y ~ Normal(mu, 1.0)
w = y + 1.0
G = functionof(lawof(z))
score = logdensityof(G(rate = 1.5), 0.7)
W = functionof(lawof(record(w = w)))
L = lawof(record(obs = obs))
F = functionof(L)
K = kernelof(record(obs = obs))
fixed = lawof(record(x = draw(Normal(mu = 0.0, sigma = 1.0))))
"#;
    let module = infer_src(src, Level::Shape);
    for (name, expected) in [
        ("G", &["rate"][..]),
        ("W", &["mu"]),
        ("F", &["mu", "rate"]),
        ("K", &["mu", "rate"]),
    ] {
        match binding_ty(&module, name) {
            Some(Type::Kernel { inputs, .. }) => {
                assert_eq!(input_names(&module, inputs), expected, "{name}")
            }
            other => panic!("{name}: {other:?}"),
        }
    }
    for (name, phase) in [
        ("L", flatppl_core::Phase::Parametric),
        ("fixed", flatppl_core::Phase::Fixed),
    ] {
        let (_, binding) = module
            .bindings()
            .find(|(_, b)| module.resolve(b.name) == name)
            .unwrap();
        assert_eq!(module.phase_of(binding.rhs), Some(phase), "{name}");
    }
}

#[test]
fn law_phase_respects_callable_boundaries_and_stochastic_ancestors() {
    use flatppl_core::Phase;
    let src = r#"
p = elementof(reals)
f = functionof(2.0 * p, p = p)
x ~ Normal(0.0, 1.0)
z ~ Normal(mu = f(x), sigma = 1.0)
closed = lawof(z)
chain ~ markovchain(t -> Normal(t, 1.0), 2.0, 3)
transition = lawof(chain)
y ~ Normal(mu = f(p), sigma = 1.0)
open = lawof(record(x = x, y = f(y)))
K = functionof(open)
"#;
    let m = infer_src(src, Level::Shape);
    for (name, expected) in [
        ("closed", Phase::Fixed),
        ("transition", Phase::Fixed),
        ("open", Phase::Parametric),
    ] {
        let (_, b) = m
            .bindings()
            .find(|(_, b)| m.resolve(b.name) == name)
            .unwrap();
        assert_eq!(m.phase_of(b.rhs), Some(expected), "{name}");
    }
    match binding_ty(&m, "K") {
        Some(Type::Kernel { inputs, .. }) => assert_eq!(input_names(&m, inputs), ["p"]),
        other => panic!("K: {other:?}"),
    }
}

#[test]
fn a_deep_shared_draw_does_not_introduce_a_parameter() {
    let mut src = String::from("x0 ~ Normal(0.0, 1.0)\n");
    for i in 0..100 {
        src.push_str(&format!("x{} = x{i} + x0\n", i + 1));
    }
    src.push_str("L = lawof(x100)");
    let m = infer_src(&src, Level::Type);
    assert_eq!(
        m.phase_of(m.bindings().last().unwrap().1.rhs),
        Some(flatppl_core::Phase::Fixed)
    );
}

#[test]
fn closed_reifications_cannot_infer_an_empty_boundary() {
    for op in ["functionof", "kernelof"] {
        let source = format!("a = 5.0\nb = 2.0\nf = {op}(a - b)");
        let mut module = flatppl_syntax::parse(&source).unwrap();
        let diagnostics = infer_module(&mut module, &ModuleBundle::new(), Level::Type);
        assert!(
            diagnostics.iter().any(|d| d.severity == Severity::Error
                && d.message.contains("requires at least one input"))
        );
        let rhs = module.bindings().last().unwrap().1.rhs;
        assert!(module.auto_inputs_of(rhs).is_none());
    }
}

#[test]
fn failed_bodies_do_not_report_an_empty_boundary() {
    for op in ["functionof", "kernelof"] {
        let source = format!("f = {op}(undefined_name + 1)");
        let mut module = flatppl_syntax::parse(&source).unwrap();
        let errors = infer_module(&mut module, &ModuleBundle::new(), Level::Type)
            .into_iter()
            .filter(|d| d.severity == Severity::Error)
            .collect::<Vec<_>>();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(
            errors[0]
                .message
                .contains("unresolvable name `undefined_name`")
        );
    }
}
