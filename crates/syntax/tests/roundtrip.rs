//! FlatPPL surface round-trip tests.
//!
//! Three contracts (all canonical, not source-preserving), checked per
//! fixture at both printer syntax levels:
//!   1. **Semantic preservation** — `parse → print → parse` yields a module
//!      whose FlatPIR projection is byte-identical to the original's.
//!   2. **Printer fixpoint** — `parse → print → parse → print` is byte-stable
//!      (the printed form re-parses to the same text).
//!   3. **FlatPPL → FlatPIR** — lowering to core then writing FlatPIR yields a
//!      module that re-reads to a stable FlatPIR fixpoint.
//!
//! `minimal.flatppl` is copied from the flatppl-js corpus (upstream `be8cc1a`);
//! the rest are hand-written to exercise the supported grammar.

use std::fs;
use std::path::PathBuf;

use flatppl_core::{CallHead, Node};
use flatppl_syntax::{Syntax, parse, print, print_with};

#[test]
fn assignment_rewrites_keep_source_when_a_shared_rhs_needs_declarations() {
    use flatppl_core::{Scalar, graph::build_call};
    use flatppl_syntax::{parse_with_assignment_spans, print_assignment_rewrites};

    let source = "x = 1.0  # keep this assignment\ny = 3.0\n";
    let (original, assignments) = parse_with_assignment_spans(source).unwrap();
    let mut rewritten = original.clone();
    let mut bindings = original.bindings();
    let (x, binding) = bindings.next().unwrap();
    let (y, _) = bindings.next().unwrap();
    let mut shared = binding.rhs;
    for _ in 0..6 {
        shared = build_call(&mut rewritten, "add", &[shared, shared]);
    }
    rewritten.set_binding_rhs(x, shared);
    let new_value = rewritten.alloc(Node::Lit(Scalar::Real(4.0)));
    rewritten.set_binding_rhs(y, new_value);

    assert_eq!(
        print_assignment_rewrites(source, &assignments, &original, &rewritten),
        "x = 1.0  # keep this assignment\ny = 4.0\n"
    );
}

#[test]
fn large_bounds_and_small_coefficients_stay_real() {
    let src = "x = [1.0, 1e30, 2.5e-25]";
    let printed = print(&parse(src).unwrap());
    assert_eq!(printed, src);
    assert_eq!(print(&parse(&printed).unwrap()), printed);
}

#[test]
fn nonfinite_ir_values_print_as_existing_expressions() {
    for (value, expression) in [
        (f64::NAN, "divide(0.0, 0.0)"),
        (f64::INFINITY, "inf"),
        (f64::NEG_INFINITY, "neg(inf)"),
    ] {
        let mut module = parse("x = 0.0").unwrap();
        let binding = module.bindings().next().unwrap().0;
        let value = module.alloc(Node::Lit(flatppl_core::Scalar::Real(value)));
        module.set_binding_rhs(binding, value);
        let expected = flatppl_flatpir::write(&parse(&format!("x = {expression}")).unwrap());
        for syntax in [Syntax::Full, Syntax::Minimal] {
            let reparsed = parse(&print_with(&module, syntax)).unwrap();
            assert_eq!(flatppl_flatpir::write(&reparsed), expected);
        }
    }
}

fn fixture(name: &str) -> String {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "../../fixtures/flatppl", name]
        .iter()
        .collect();
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
}

fn assert_print_roundtrip(name: &str, syntax: Syntax) {
    let src = fixture(name);
    let m1 = parse(&src).unwrap_or_else(|e| panic!("{name}: parse failed: {e}"));
    let t1 = print_with(&m1, syntax);
    let m2 = parse(&t1).unwrap_or_else(|e| {
        panic!("{name}: re-parse of printed form failed: {e}\n--- printed ---\n{t1}")
    });
    assert_eq!(
        flatppl_flatpir::write(&m1),
        flatppl_flatpir::write(&m2),
        "{name}: printing changed the module\n--- printed ---\n{t1}"
    );
    let t2 = print_with(&m2, syntax);
    assert_eq!(t1, t2, "{name}: printer is not idempotent");
}

fn assert_flatpir_stable(name: &str) {
    let m1 = parse(&fixture(name)).unwrap_or_else(|e| panic!("{name}: parse failed: {e}"));
    let pir1 = flatppl_flatpir::write(&m1);
    let m2 = flatppl_flatpir::read(&pir1)
        .unwrap_or_else(|e| panic!("{name}: FlatPIR re-read failed: {e}\n--- FlatPIR ---\n{pir1}"));
    let pir2 = flatppl_flatpir::write(&m2);
    assert_eq!(pir1, pir2, "{name}: FlatPPL→FlatPIR is not stable");
}

macro_rules! roundtrip_tests {
    ($($mod:ident => $file:literal),* $(,)?) => {
        $(mod $mod {
            use super::*;
            #[test] fn full_roundtrip() { assert_print_roundtrip($file, Syntax::Full); }
            #[test] fn minimal_roundtrip() { assert_print_roundtrip($file, Syntax::Minimal); }
            #[test] fn flatpir_stable() { assert_flatpir_stable($file); }
        })*
    };
}

roundtrip_tests! {
    minimal => "minimal.flatppl",
    eight_schools => "eight-schools.flatppl",
    einsum_matmul => "einsum-matmul.flatppl",
    expressions => "expressions.flatppl",
    values => "values.flatppl",
    modules => "modules.flatppl",
    lambdas => "lambdas.flatppl",
    metricsum => "metricsum.flatppl",
}

/// Nested data constructors (spec §03/§04, flatppl-design commit ee232b4):
/// records inside records, tuples inside tuples, and a table whose column is a
/// table. Inlined rather than added to `fixtures/flatppl/` (the cross-engine
/// corpus) so the still-behind flatppl-js harness does not run it — the same
/// reasoning as `full_syntax_wraps_wide_statements`. Verifies Full/Minimal
/// print → re-parse stability and FlatPIR stability.
#[test]
fn nested_data_constructors_roundtrip() {
    let src = "\
r = record(a = record(b = 1.0, c = 2), d = 3.0)
p = tuple(tuple(1.0, 2), true)
t = table(id = [1, 2], hits = table(x = [1.0, 2.0], y = [3.0, 4.0]))
leaf = t[1].hits.x";
    for syntax in [Syntax::Full, Syntax::Minimal] {
        let m1 = parse(src).expect("parse nested constructors");
        let printed = print_with(&m1, syntax);
        let m2 = parse(&printed)
            .unwrap_or_else(|e| panic!("re-parse of printed nested form failed: {e}\n{printed}"));
        assert_eq!(
            flatppl_flatpir::write(&m1),
            flatppl_flatpir::write(&m2),
            "printing changed nested constructors\n--- printed ---\n{printed}"
        );
        assert_eq!(printed, print_with(&m2, syntax), "printer not idempotent");
    }
    let m = parse(src).unwrap();
    let pir1 = flatppl_flatpir::write(&m);
    let pir2 = flatppl_flatpir::write(&flatppl_flatpir::read(&pir1).unwrap());
    assert_eq!(
        pir1, pir2,
        "FlatPPL->FlatPIR not stable for nested constructors"
    );
}

/// Direct positional, keyword, mixed and table arguments roundtrip in both syntaxes.
#[test]
fn ksuperpose_and_its_application_roundtrip() {
    let src = "\
w = [0.3, 1.2]
mus = [-1.0, 2.0]
sigmas = [1.0, 0.5]
params = table(mu = [-1.0, 2.0], sigma = [1.0, 0.5])
mixed = ksuperpose(Normal, w, mus, sigma = sigmas)
kw = normalize(ksuperpose(Normal, w, mu = mus, sigma = sigmas))
pos = ksuperpose(Normal, w, [-1.0, 2.0], [1.0, 0.5])
tbl = ksuperpose(Normal, w, params)
scalar_held = ksuperpose(Normal, w, mu = mus, sigma = 1.0)
labels = [0.0, 1.5]
cat = normalize(ksuperpose(Dirac, w, value = labels))";
    for syntax in [Syntax::Full, Syntax::Minimal] {
        let m1 = parse(src).expect("parse ksuperpose");
        let printed = print_with(&m1, syntax);
        let m2 = parse(&printed)
            .unwrap_or_else(|e| panic!("re-parse of printed ksuperpose failed: {e}\n{printed}"));
        assert_eq!(
            flatppl_flatpir::write(&m1),
            flatppl_flatpir::write(&m2),
            "printing changed the ksuperpose module\n--- printed ---\n{printed}"
        );
        assert_eq!(printed, print_with(&m2, syntax), "printer not idempotent");
    }
    let m = parse(src).unwrap();
    let pir1 = flatppl_flatpir::write(&m);
    let pir2 = flatppl_flatpir::write(&flatppl_flatpir::read(&pir1).unwrap());
    assert_eq!(pir1, pir2, "FlatPPL->FlatPIR not stable for ksuperpose");
}

/// Over-wide Full-syntax statements break at their composition boundaries
/// (call argument lists, dotted-broadcast operator spines, named arguments),
/// while staying semantics-preserving and idempotent. A bare top-level
/// operator chain cannot break (the printer wraps under a LEADING operator,
/// which does not continue a depth-0 line) and is left flat. See
/// `printer_emits_no_trailing_operator_wrap`.
/// Source is inlined rather than added to `fixtures/flatppl/` so it
/// stays out of the cross-engine corpus (these dotted-op forms hit a filed
/// JS eta-expansion divergence orthogonal to printing).
#[test]
fn full_syntax_wraps_wide_statements() {
    let src = "\
m = standard_module(\"particle-physics\", \"0.1\")
a = elementof(reals)
b = elementof(reals)
c = elementof(cartpow(posreals, 2))
expected = [20.0, 10.0] .* m.interp_poly6_exp(0.95, 1.0, 1.05, a) .* b .+ [100.0, 0.0] .* c
obs = Poisson.([20.0, 10.0] .* m.interp_poly6_exp(0.95, 1.0, 1.05, a) .* b .+ [100.0, 0.0] .* m.interp_poly6_exp(0.95, 1.0, 1.05, a) .* c .+ [0.0, 100.0] .* m.interp_poly6_exp(0.95, 1.0, 1.05, b) .* c)
L = joint_likelihood(likelihoodof(obs, [122.0, 112.0]), likelihoodof(Normal(mu = a, sigma = 1.0), 0.0), likelihoodof(Normal(mu = b, sigma = 1.0), 0.0))
dom = cartprod(a = interval(0.0, 10.0), b = interval(-5.0, 5.0), c0 = interval(0.0, 10.0), c1 = interval(0.0, 10.0))";

    let m1 = parse(src).unwrap();
    let printed = print_with(&m1, Syntax::Full);

    // Breakable statements actually broke.
    assert!(
        printed.contains("joint_likelihood(\n"),
        "wide call did not break"
    );
    assert!(
        printed.contains("Poisson.(\n"),
        "wide dot-call did not break"
    );
    assert!(printed.contains("\n  .+ "), "dotted-op spine did not break");

    // Every breakable line is within width; only the bare top-level chain is over.
    for line in printed.lines() {
        let unbreakable = line.starts_with("expected = ");
        assert!(
            line.chars().count() <= 100 || unbreakable,
            "line exceeds width and is breakable: {line}"
        );
    }

    // Semantics-preserving and idempotent.
    let m2 =
        parse(&printed).unwrap_or_else(|e| panic!("wrapped form re-parse failed: {e}\n{printed}"));
    assert_eq!(
        flatppl_flatpir::write(&m1),
        flatppl_flatpir::write(&m2),
        "wrapping changed the module"
    );
    assert_eq!(
        printed,
        print_with(&m2, Syntax::Full),
        "wrapping is not idempotent"
    );
}

/// Trailing-operator line continuation (§05 "Statement separation") is a source
/// form only: the printer never emits it, so a wrapped line always starts with
/// its operator. Source that uses the continuation prints to the flat canonical
/// form and re-parses to the same module.
#[test]
fn printer_emits_no_trailing_operator_wrap() {
    let src = "\
m = standard_module(\"particle-physics\", \"0.1\")
a = elementof(reals)
b = elementof(reals)
c = elementof(cartpow(posreals, 2))
expected = [20.0, 10.0] .*
  m.interp_poly6_exp(0.95, 1.0, 1.05, a) .* b .+
  [100.0, 0.0] .* c
obs = Poisson.([20.0, 10.0] .*
  m.interp_poly6_exp(0.95, 1.0, 1.05, a) .* b .+
  [100.0, 0.0] .* m.interp_poly6_exp(0.95, 1.0, 1.05, a) .* c .+
  [0.0, 100.0] .* m.interp_poly6_exp(0.95, 1.0, 1.05, b) .* c)";

    const CONTINUATION_OPS: &[&str] = &[
        "+", "-", "*", "/", "^", ".+", ".-", ".*", "./", ".^", "<", ">", "==", "!=", "<=", ">=",
        ".<", ".>", ".==", ".!=", ".<=", ".>=", "&&", "||", ".&&", ".||", "in", "->", "=", "~",
        ":=", ":",
    ];

    let m1 = parse(src).expect("parse trailing-operator continuations");
    for syntax in [Syntax::Full, Syntax::Minimal] {
        let printed = print_with(&m1, syntax);
        for line in printed.lines() {
            let last = line.split_whitespace().last().unwrap_or("");
            assert!(
                !CONTINUATION_OPS.contains(&last),
                "printed line ends on a continuation operator: {line}"
            );
        }
        let m2 = parse(&printed)
            .unwrap_or_else(|e| panic!("re-parse of printed form failed: {e}\n{printed}"));
        assert_eq!(
            flatppl_flatpir::write(&m1),
            flatppl_flatpir::write(&m2),
            "printing changed the continued module\n--- printed ---\n{printed}"
        );
        assert_eq!(
            printed,
            print_with(&m2, syntax),
            "printer is not idempotent"
        );
    }
}

/// Pins both printer levels so accidental drift is caught.
#[test]
fn print_level_goldens() {
    let m = parse("x = 1 + 2\ny ~ Normal(0, 1)").unwrap();
    assert_eq!(print(&m), "x = 1 + 2\ny ~ Normal(0, 1)");
    assert_eq!(print(&m), print_with(&m, Syntax::Full));
    assert_eq!(
        print_with(&m, Syntax::Minimal),
        "x = add(1, 2)\ny ~ Normal(0, 1)"
    );
}

/// Full-syntax printing of already-canonical source is the identity —
/// operator precedence, associativity, and parenthesization survive exactly.
#[test]
fn full_syntax_is_identity_on_canonical_source() {
    let src = "\
a = elementof(reals)
b = elementof(reals)
c = elementof(reals)
d = elementof(reals)
p = (a + b) * c
q = a - (b - c)
r = a ^ b ^ c
s = (a + b) ^ 2
t = -a ^ b
u = (-a) ^ b
v = a / b / c
w = a < b && c < d
x = a < b <= c
y = !(a < b) || c < d
z = a .+ b .* c
n = .-a
e = exp.(a)
g = (f, k) -> f(k)
h = a in interval(0.0, 1.0)";
    let m = parse(src).unwrap();
    assert_eq!(print(&m), src);
}

/// Built-in-vs-user call resolution: a call to a module binding is a user call;
/// a call to an unbound name is a built-in.
#[test]
fn user_vs_builtin_calls() {
    let m = parse(&fixture("minimal.flatppl")).unwrap();
    let rhs_head = |name: &str| -> CallHead {
        let id = m
            .bindings()
            .find(|(_, b)| m.resolve(b.name) == name)
            .map(|(id, _)| id)
            .unwrap_or_else(|| panic!("no binding {name}"));
        match m.node(m.binding(id).rhs) {
            Node::Call(c) => c.head,
            other => panic!("{name} RHS is not a call: {other:?}"),
        }
    };
    // `sigma = f_sqrt(sigma2)` — f_sqrt is a binding → user call.
    assert!(matches!(rhs_head("sigma"), CallHead::User(_)));
    // `dist = kernel(kernel_input)` — kernel is a binding → user call.
    assert!(matches!(rhs_head("dist"), CallHead::User(_)));
    // `a = elementof(nonnegreals)` — elementof is a built-in.
    assert!(matches!(rhs_head("a"), CallHead::Builtin(_)));
}

/// A module-level binding shadows a builtin throughout the module. Calling a
/// user function named `load_module` must therefore produce an ordinary value,
/// whose dotted access is record-field access rather than module-member access.
#[test]
fn shadowed_module_loader_is_not_a_module_binding() {
    let src = "load_module(x) = record(y = x)\n\
               m = load_module(1)\n\
               z = m.y";
    let printed = print(&parse(src).unwrap());
    assert!(printed.contains("z = m.y"), "got:\n{printed}");

    let pir = flatppl_flatpir::write(&parse(src).unwrap());
    assert!(pir.contains("(get (%ref self m) \"y\")"), "got:\n{pir}");
    assert!(!pir.contains("(%ref m y)"), "got:\n{pir}");
}

/// `base.foo` always selects the builtin. A qualified builtin loader therefore
/// creates the same module namespace as its unqualified form.
#[test]
fn qualified_builtin_loaders_create_module_bindings() {
    let src = "m = base.load_module(\"x.flatppl\")\n\
               s = base.standard_module(\"particle-physics\", \"0.1\")\n\
               x = m.value\n\
               y = s.Argus";
    let pir = flatppl_flatpir::write(&parse(src).unwrap());
    assert!(pir.contains("(%ref m value)"), "got:\n{pir}");
    assert!(pir.contains("(%ref s Argus)"), "got:\n{pir}");
}

/// `~` round-trips through `draw`: the printed form re-sugars to `~`.
#[test]
fn tilde_resugars() {
    let printed = print(&parse("z ~ Normal(0, 1)").unwrap());
    assert_eq!(printed, "z ~ Normal(0, 1)");
}

/// Reified callables (spec §11): an explicit boundary round-trips as kwargs
/// (`%specinputs`), a boundary-less reify prints bare (`%autoinputs`), and an
/// all-placeholder `functionof` boundary re-sugars to a lambda in full syntax
/// while staying spelled (`_x_`, `%local`) in minimal.
#[test]
fn reification_forms() {
    let src = "a = elementof(reals)\n\
               b = a ^ 0.5\n\
               f = functionof(b)\n\
               g = functionof(b, p = a)\n\
               h = functionof(_x_ * 2, x = _x_)\n\
               k = kernelof(b, p = a)";
    let m = parse(src).unwrap();
    let full = print(&m);
    assert!(full.contains("f = functionof(b)"), "got:\n{full}");
    assert!(full.contains("g = functionof(b, p = a)"), "got:\n{full}");
    assert!(full.contains("h = x -> x * 2"), "got:\n{full}");
    assert!(full.contains("k = kernelof(b, p = a)"), "got:\n{full}");

    let minimal = print_with(&m, Syntax::Minimal);
    assert!(
        minimal.contains("h = functionof(mul(_x_, 2), x = _x_)"),
        "got:\n{minimal}"
    );

    // The FlatPIR projection carries the origin tags.
    let pir = flatppl_flatpir::write(&m);
    assert!(
        pir.contains("(functionof (%ref self b) %autoinputs %deferred)"),
        "got:\n{pir}"
    );
    assert!(
        pir.contains("(functionof (%ref self b) %specinputs ((p (%ref self a))))"),
        "got:\n{pir}"
    );
    assert!(
        pir.contains("%specinputs ((x (%ref %local _x_)))"),
        "got:\n{pir}"
    );

    // A boundary value must be a module binding or a placeholder.
    assert!(parse("f = functionof(x, p = unknown)").is_err());
}

/// Inline application (spec §05 `Postfix Call` / §11 expression-headed
/// `%call`): a callable-valued expression is applied directly — the callee of
/// `(%call <callable> …)` is an expression, a `(%ref …)` in the common case.
#[test]
fn inline_application_lowers() {
    let src = "a = elementof(reals)\n\
               b = a * 2.0\n\
               y = functionof(b, p = a)(2.5)";
    let printed = print(&parse(src).unwrap());
    assert!(
        printed.contains("y = functionof(b, p = a)(2.5)"),
        "got:\n{printed}"
    );
    let pir = flatppl_flatpir::write(&parse(src).unwrap());
    assert!(
        pir.contains("(%call (functionof (%ref self b) %specinputs ((p (%ref self a)))) 2.5)"),
        "got:\n{pir}"
    );

    // Chained application: the result of a call is itself applicable.
    let src = "f = functionof(_x_ * 2, x = _x_)\nz = f(1.0)(2.0)";
    let printed = print(&parse(src).unwrap());
    assert!(printed.contains("z = f(1.0)(2.0)"), "got:\n{printed}");
    let pir = flatppl_flatpir::write(&parse(src).unwrap());
    assert!(
        pir.contains("(%call (%call (%ref self f) 1.0) 2.0)"),
        "got:\n{pir}"
    );
}

/// Member access: `mod.x` is a cross-module ref (never `get`), `self.x` is a
/// current-module ref (prints bare — the canonical form), `base.x` is the
/// built-in (lowers to the bare form, spec §11); each also works as a call
/// head. Field access on a non-module value lowers to `get` and re-sugars to
/// dot syntax in full output only.
#[test]
fn member_access_lowers() {
    let src = "m = load_module(\"x.flatppl\")\n\
               r = record(obs = 1.0)\n\
               y = m.obs\n\
               z = m.f(1.0)\n\
               s = self.y\n\
               b = base.pi\n\
               c = base.add(1, 2)\n\
               f = r.obs";
    let m = parse(src).unwrap();
    let full = print(&m);
    assert!(full.contains("y = m.obs"), "got:\n{full}");
    assert!(full.contains("z = m.f(1.0)"), "got:\n{full}");
    assert!(full.contains("s = y"), "got:\n{full}");
    assert!(full.contains("b = pi"), "got:\n{full}");
    assert!(full.contains("c = 1 + 2"), "got:\n{full}");
    assert!(full.contains("f = r.obs"), "got:\n{full}");

    let minimal = print_with(&m, Syntax::Minimal);
    assert!(minimal.contains("c = add(1, 2)"), "got:\n{minimal}");
    assert!(minimal.contains("f = get(r, \"obs\")"), "got:\n{minimal}");

    let pir = flatppl_flatpir::write(&m);
    assert!(pir.contains("(%ref m obs)"), "got:\n{pir}");
    assert!(pir.contains("(%call (%ref m f) 1.0)"), "got:\n{pir}");
    assert!(pir.contains("(%ref self y)"), "got:\n{pir}");
}

/// Lambda and `fn` hole sugar lower to `functionof` with placeholders
/// (spec §04): lambda args rewrite their free occurrences to `_name_`; each
/// `_` hole is a distinct positional input `arg<n>` in reading order. The
/// minimal printer pins the lowering; full syntax re-sugars to a lambda
/// (`fn` holes canonicalize to a lambda too — indistinguishable once lowered).
#[test]
fn lambda_and_fn_lower() {
    let lower = |src: &str| print_with(&parse(src).unwrap(), Syntax::Minimal);

    assert_eq!(
        lower("f = x -> 2 * x + 1"),
        "f = functionof(add(mul(2, _x_), 1), x = _x_)"
    );
    assert_eq!(
        print(&parse("f = x -> 2 * x + 1").unwrap()),
        "f = x -> 2 * x + 1"
    );

    assert_eq!(
        lower("g = (x, y) -> x * y + 1"),
        "g = functionof(add(mul(_x_, _y_), 1), x = _x_, y = _y_)"
    );
    assert_eq!(
        print(&parse("g = (x, y) -> x * y + 1").unwrap()),
        "g = (x, y) -> x * y + 1"
    );

    // Lambda args shadow module bindings of the same name.
    let printed = lower("x = elementof(reals)\nf = x -> x + x");
    assert!(
        printed.contains("f = functionof(add(_x_, _x_), x = _x_)"),
        "got:\n{printed}"
    );

    // fn holes: each `_` is distinct, left-to-right; full output is a lambda.
    assert_eq!(
        lower("neg = fn(0 - _)"),
        "neg = functionof(sub(0, _arg1_), arg1 = _arg1_)"
    );
    assert_eq!(
        print(&parse("neg = fn(0 - _)").unwrap()),
        "neg = arg1 -> 0 - arg1"
    );

    assert_eq!(
        lower("h = fn((_ / _) ^ 2)"),
        "h = functionof(pow(divide(_arg1_, _arg2_), 2), arg1 = _arg1_, arg2 = _arg2_)"
    );
    assert_eq!(
        print(&parse("h = fn((_ / _) ^ 2)").unwrap()),
        "h = (arg1, arg2) -> (arg1 / arg2) ^ 2"
    );

    // A lambda argument used as a call head becomes a `%local`-headed call.
    let pir = flatppl_flatpir::write(&parse("apply = (f, x) -> f(x)").unwrap());
    assert!(
        pir.contains("(%call (%ref %local _f_) (%ref %local _x_))"),
        "got:\n{pir}"
    );
}

#[test]
fn lambda_and_fn_errors() {
    assert!(parse("f = (x) -> x + 1").is_err()); // parenthesised single arg
    assert!(parse("f = fn(x + 1)").is_err()); // no holes
    assert!(parse("y = 1 + _").is_err()); // hole outside fn
    assert!(parse("f = true -> 1").is_err()); // reserved word as arg
}

/// Function-definition sugar (spec §05 "Function definition syntax"):
/// `f(args) = expr` is exactly the lambda binding `f = (args) -> expr`, so it
/// lowers to the same `functionof` and produces byte-identical FlatPIR. There
/// is no dedicated node or printed form — full syntax re-sugars to the lambda.
#[test]
fn function_definition_lowers() {
    // Multi- and single-argument forms are identical to their lambda bindings.
    for (def, lam) in [
        ("f(x, y) = x * y + 1", "f = (x, y) -> x * y + 1"),
        ("g(x) = 2 * x + 1", "g = x -> 2 * x + 1"),
        // The body type is the output type — a record body is multi-output.
        (
            "h(x, y) = record(p = x + y, q = x * y)",
            "h = (x, y) -> record(p = x + y, q = x * y)",
        ),
    ] {
        assert_eq!(
            flatppl_flatpir::write(&parse(def).unwrap()),
            flatppl_flatpir::write(&parse(lam).unwrap()),
            "`{def}` should lower identically to `{lam}`"
        );
        // Full syntax has no `f(args) =` form; it re-sugars to the lambda.
        assert_eq!(print(&parse(def).unwrap()), lam);
    }

    // Definition args shadow module bindings, exactly as lambda args do.
    assert_eq!(
        print_with(
            &parse("x = elementof(reals)\nf(x) = x + x").unwrap(),
            Syntax::Minimal
        ),
        print_with(
            &parse("x = elementof(reals)\nf = x -> x + x").unwrap(),
            Syntax::Minimal
        ),
    );
}

#[test]
fn function_definition_errors() {
    assert!(parse("f() = 1").is_err()); // no nullary definitions
    assert!(parse("f(x = a) = 1").is_err()); // params are bare names, not kwargs
    assert!(parse("f(true) = 1").is_err()); // reserved word as arg
    assert!(parse("f(_) = 1").is_err()); // placeholder/discard as arg
    assert!(parse("f(x,) = 1").is_err()); // trailing comma, no name
    // A bare call is still not a statement, with or without the new arm.
    assert!(parse("f(a, b)").is_err());
}

/// Spec §04 "Lambda notation" rewrites every free occurrence of a lambda
/// argument to its placeholder, nested reifications included, so the parser
/// accepts an enclosing argument there. Whether the nested reification binds the
/// placeholder is the reification's boundary check, in `infer`
/// (`crates/infer/tests/nested_reification.rs`). A `fn(…)` hole has no name to
/// rewrite, so a hole separated from its `fn(…)` stays a parse error.
#[test]
fn cross_reification_capture_rewrites_to_placeholders() {
    let printed = print_with(
        &parse("f = x -> broadcast(y -> x * y, v)").unwrap(),
        Syntax::Minimal,
    );
    assert!(
        printed.contains("functionof(mul(_x_, _y_), y = _y_)"),
        "got:\n{printed}"
    );
    assert!(parse("f = x -> fn(_ + x)").is_ok());
    // A hole separated from its `fn(…)` by a nested lambda.
    assert!(parse("g = fn(broadcast(y -> _ * y, v))").is_err());

    // Shadowing the same name in the inner lambda stays legal (distinct
    // scopes, spec §04), and so does an inner lambda over module bindings.
    assert!(parse("h = x -> broadcast(x -> 2 * x, v)").is_ok());
    let src = "c = elementof(reals)\nk = x -> broadcast(y -> c * y, x)";
    let printed = print_with(&parse(src).unwrap(), Syntax::Minimal);
    assert!(
        printed.contains("functionof(mul(c, _y_), y = _y_)"),
        "got:\n{printed}"
    );
}

/// Reserved words, reserved modules, and placeholders cannot be bound;
/// `_` discards by binding to a fresh auto-generated private name.
#[test]
fn binding_name_rules() {
    for src in [
        "in = 1",
        "all = 1",
        "only = 1",
        "true = 1",
        "false = 1",
        "self = 1",
        "base = 1",
        "f = self -> self",
        "f(base) = base",
        "f = (x, true) -> x",
        "_x_ = 1",
    ] {
        assert!(parse(src).is_err(), "`{src}` should be rejected");
    }
    let printed = print(&parse("_ = exp(1.0)").unwrap());
    assert_eq!(printed, "__0x1 = exp(1.0)");

    for src in ["x = 1\nx = 2", "a, a = [1, 2]"] {
        let err = parse(src).expect_err("duplicate module binding must be rejected");
        assert!(
            err.to_string().contains("duplicate binding `"),
            "got: {err}"
        );
    }

    let printed = print(&parse("__0x1 = 1\n_ = 2").unwrap());
    assert!(printed.contains("__0x1 = 1"), "got:\n{printed}");
    assert!(printed.contains("__0x2 = 2"), "got:\n{printed}");
}

/// Every built-in name is shadowable, the numeric constants included (spec
/// §04 "Name resolution"): a module binding or lambda argument wins over the
/// built-in, and an unshadowed name still means the built-in.
#[test]
fn numeric_constants_are_shadowable() {
    // A module binding resolves to the binding, not the constant.
    let m = parse("pi = 3.0\ny = pi + 1.0").unwrap();
    let pir = flatppl_flatpir::write(&m);
    assert!(pir.contains("(%ref self pi)"), "got:\n{pir}");
    assert_eq!(
        print_with(&m, Syntax::Minimal),
        "pi = 3.0\ny = add(pi, 1.0)"
    );
    // `base.pi` still selects the constant and prints through `base.`.
    let m = parse("pi = 3.0\ny = base.pi").unwrap();
    assert!(
        print_with(&m, Syntax::Minimal).contains("y = base.pi"),
        "got:\n{}",
        print_with(&m, Syntax::Minimal)
    );
    let y = m.bindings().last().unwrap();
    assert!(matches!(m.node(y.1.rhs), Node::Const(_)));

    for name in ["im", "inf"] {
        let m = parse(&format!("{name} = 2.0\ny = {name}")).unwrap();
        let pir = flatppl_flatpir::write(&m);
        assert!(pir.contains(&format!("(%ref self {name})")), "got:\n{pir}");
    }

    // A bound callable named like a constant is called, not the constant.
    let m = parse("inf = x -> 2 * x\ny = inf(3.0)").unwrap();
    let pir = flatppl_flatpir::write(&m);
    assert!(pir.contains("(%call (%ref self inf) 3.0)"), "got:\n{pir}");

    // A lambda or function-definition argument shadows the constant inside
    // the body only.
    let lower = |src: &str| print_with(&parse(src).unwrap(), Syntax::Minimal);
    assert_eq!(
        lower("f = inf -> inf + 1.0\ny = inf"),
        "f = functionof(add(_inf_, 1.0), inf = _inf_)\ny = inf"
    );
    assert_eq!(
        lower("f(pi, im) = pi * im"),
        "f = functionof(mul(_pi_, _im_), pi = _pi_, im = _im_)"
    );

    // Unshadowed, the names are still the constants.
    let m = parse("y = pi\nz = inf\nw = im").unwrap();
    let pir = flatppl_flatpir::write(&m);
    assert!(!pir.contains("%ref self pi"), "got:\n{pir}");
    assert_eq!(print_with(&m, Syntax::Minimal), "y = pi\nz = inf\nw = im");

    // Shadowed output round-trips: the printed text re-parses to the same IR.
    for src in [
        "pi = 3.0\ny = pi + base.pi",
        "inf = 1.0\nf = x -> x + base.inf",
    ] {
        let first = parse(src).unwrap();
        let printed = print(&first);
        let second = parse(&printed).unwrap();
        assert_eq!(
            flatppl_flatpir::write(&first),
            flatppl_flatpir::write(&second),
            "`{src}` printed as:\n{printed}"
        );
    }
}

/// `:` lowers to the `all` selector, a trailing `!` to `only`, and a `!` not
/// followed by `,` / `]` is unary logical-not (spec §05 disambiguation).
/// `in` lowers to the membership builtin. Full syntax inverts each lowering.
#[test]
fn slicing_and_membership_lower() {
    for (src, minimal) in [
        ("col = M[:, 2]", "col = get(M, all, 2)"),
        ("sole = v[!]", "sole = get(v, only)"),
        ("x = M[!, :]", "x = get(M, only, all)"),
        ("y = v[!false + 1]", "y = get(v, add(lnot(false), 1))"),
        (
            "m = x in interval(0.0, 1.0)",
            "m = in(x, interval(0.0, 1.0))",
        ),
    ] {
        let m = parse(src).unwrap();
        assert_eq!(print_with(&m, Syntax::Minimal), minimal);
        assert_eq!(print(&m), src, "full syntax should invert the lowering");
    }
}

/// The `metric: result[.axes…] := expr` statement lowers to a `metricsum`
/// call; the metric name is a reference, not a binding. Variance markers
/// carry through to `(%uaxis …)` / `(%laxis …)` in FlatPIR (spec §11).
#[test]
fn metricsum_lowers() {
    let src = "g = eye(2)\ng: L[.mu^, .rho_] := T1[.mu^, .nu_] * T2[.nu^, .rho_]";
    let m = parse(src).unwrap();
    let minimal = print_with(&m, Syntax::Minimal);
    assert!(
        minimal.contains(
            "L = metricsum(g, [.mu^, .rho_], \
             mul(get(T1, .mu^, .nu_), get(T2, .nu^, .rho_)))"
        ),
        "got:\n{minimal}"
    );
    // Full syntax restores the statement form exactly.
    assert_eq!(print(&m), src);

    let pir = flatppl_flatpir::write(&m);
    assert!(pir.contains("(%uaxis mu)"), "got:\n{pir}");
    assert!(pir.contains("(%laxis rho)"), "got:\n{pir}");
    // The metric resolves like any name: bound → self-ref.
    assert!(pir.contains("(metricsum (%ref self g)"), "got:\n{pir}");

    // The metric position takes a single name (grammar), and axis names may
    // not end in `_` once the variance marker is stripped.
    assert!(parse("a, b: C[.i] := x").is_err());
    assert!(parse("g: C[.i__] := x").is_err());
}

#[test]
fn reports_malformed() {
    assert!(parse("x = ").is_err()); // missing RHS
    assert!(parse("x + 1").is_err()); // not a binding
}

/// Decomposition lowers to a shared synthetic tmp + positional projections
/// (`_` discarded); `:=` lowers to a sum-aggregate over an axis-array literal.
/// Full syntax restores the `:=` statement form (decomposition stays lowered —
/// the projections are ordinary bindings).
#[test]
fn decomposition_and_aggregate_lower() {
    let m = parse("a, _ = pair").unwrap();
    let minimal = print_with(&m, Syntax::Minimal);
    assert!(minimal.contains("__0x1 = pair"), "got:\n{minimal}");
    assert!(minimal.contains("a = get(__0x1, 1)"), "got:\n{minimal}");
    assert!(print(&m).contains("a = __0x1[1]"), "got:\n{}", print(&m));

    let m = parse("s[] := v").unwrap();
    assert_eq!(print_with(&m, Syntax::Minimal), "s = aggregate(sum, [], v)");
    assert_eq!(print(&m), "s[] := v");

    let m = parse("C[.i, .k] := A[.i, .j] * B[.j, .k]").unwrap();
    assert_eq!(
        print_with(&m, Syntax::Minimal),
        "C = aggregate(sum, [.i, .k], mul(get(A, .i, .j), get(B, .j, .k)))"
    );
    assert_eq!(print(&m), "C[.i, .k] := A[.i, .j] * B[.j, .k]");
}

/// Sugar is re-applied only where the re-parse provably inverts it; these
/// stay in call form.
#[test]
fn full_syntax_guards() {
    // Only the `sum` reduction has the `:=` statement form.
    let printed = print(&parse("s = aggregate(prod, [.i], v)").unwrap());
    assert_eq!(printed, "s = aggregate(prod, [.i], v)");

    // A module-qualified metric is not a single `Name`: no statement form.
    let src = "m = load_module(\"x.flatppl\")\nL = metricsum(m.g, [.i^, .j_], v)";
    let printed = print(&parse(src).unwrap());
    assert!(
        printed.contains("L = metricsum(m.g, [.i^, .j_], v)"),
        "got:\n{printed}"
    );

    // Expression-position aggregates keep the call form (`:=` is a statement).
    let printed = print(&parse("y = 1 + aggregate(sum, [.i], w[.i])").unwrap());
    assert_eq!(printed, "y = 1 + aggregate(sum, [.i], w[.i])");

    // A reserved word is not a surface field name; string-keyed indexing is
    // the fallback (it lowers to the same `get`).
    let printed = print(&parse("z = get(r, \"true\")").unwrap());
    assert_eq!(printed, "z = r[\"true\"]");

    // Dot syntax on a module binding means member access, not field access;
    // again the index form is the safe spelling.
    let src = "m = load_module(\"x.flatppl\")\nz = get(m, \"x\")";
    let printed = print(&parse(src).unwrap());
    assert!(printed.contains("z = m[\"x\"]"), "got:\n{printed}");

    // A built-in shadowed by a module binding prints through `base.` (the
    // bare spelling would re-resolve to the binding).
    let src = "neg = elementof(reals)\ny = base.neg(1.0)";
    let m = parse(src).unwrap();
    assert!(print(&m).contains("y = -1.0"), "got:\n{}", print(&m));
    assert!(
        print_with(&m, Syntax::Minimal).contains("y = base.neg(1.0)"),
        "got:\n{}",
        print_with(&m, Syntax::Minimal)
    );

    // `kernelof` has no lambda form (the body still gets expression sugar).
    let printed = print(&parse("k = kernelof(_x_ * 2, x = _x_)").unwrap());
    assert_eq!(printed, "k = kernelof(_x_ * 2, x = _x_)");
}

/// A binding carries at most one doc-comment, leading or trailing but not
/// both (spec §04 Documentation). Stacked leading docs, a leading+trailing
/// pair, and a doc interrupting a statement are errors — accepting them
/// would silently drop documentation content.
#[test]
fn doc_comment_cardinality() {
    assert!(parse("% one\nx = 1").is_ok());
    assert!(parse("x = 1 % one").is_ok());
    assert!(parse("% one\n% two\nx = 1").is_err());
    assert!(parse("% one\nx = 1 % two").is_err());
    assert!(parse("x = (1 +\n% nope\n2)").is_err());
}

/// A dot-call head that is not postfix-able (a lambda, a numeric literal)
/// is parenthesized so the printed form re-lexes correctly.
#[test]
fn dotcall_head_parenthesized() {
    let src = "mapped = broadcast((a, b) -> a * b, [1.0, 2.0], [3.0, 4.0])";
    assert_eq!(
        print(&parse(src).unwrap()),
        "mapped = ((a, b) -> a * b).([1.0, 2.0], [3.0, 4.0])"
    );
}

/// Spec §11 "Literal values": "A scalar literal carries no leading sign: a
/// negated numeric literal is the call `(neg 1.0)`." Surface `-3` lowers to
/// `neg` (§07) and §11 lowers operators to calls, so nothing folds the sign
/// back into the atom — this is the rust side of the cross-engine round trip.
#[test]
fn negated_literal_emits_a_neg_call() {
    let src = "i = -3\nr = -1.5\nz = -2.0\nv = [1, -3, 5]\nw = record(a = -0.5)";
    let pir = flatppl_flatpir::write(&parse(src).unwrap());
    for form in [
        "(%bind i (neg 3))",
        "(%bind r (neg 1.5))",
        "(%bind z (neg 2.0))",
        "(%bind v (vector 1 (neg 3) 5))",
        "(%bind w (record (%field a (neg 0.5))))",
    ] {
        assert!(pir.contains(form), "missing {form}:\n{pir}");
    }
    assert!(
        !pir.lines().any(|l| l.contains(" -")),
        "no emitted literal carries a leading sign:\n{pir}"
    );
}

#[test]
fn numeric_magnitudes_survive_both_texts_and_json() {
    use flatppl_flatpir::{read, read_json, to_json, write};
    for (token, expected, key) in [
        ("9007199254740993", "9007199254740993", "int"),
        ("0x20000000000001", "9007199254740993", "int"),
        ("0x8000000000000000", "9223372036854775808", "int"),
        ("0x1_0000_0000_0000_0000", "18446744073709551616", "int"),
        ("18446744073709551617", "18446744073709551617", "int"),
        (
            "0xffffffffffffffffffffffffffffffff",
            "340282366920938463463374607431768211455",
            "int",
        ),
        ("1.0000000000000001", "1.0000000000000001", "real"),
        ("0.39894228040143267794", "0.39894228040143267794", "real"),
        (
            "0.0001234567890123456789",
            "0.0001234567890123456789",
            "real",
        ),
        ("9223372036854774784.0", "9223372036854774784.0", "real"),
        ("10000000000000001e-16", "1.0000000000000001", "real"),
        ("9007199254740993.", "9007199254740993.0", "real"),
        ("1e-324", "1e-324", "real"),
        ("1e309", "1e309", "real"),
        (".25e401", "2.5e400", "real"),
    ] {
        let surface = parse(&format!("x = {token}")).unwrap();
        let ir = read(&format!("(%module (%public x) (%bind x {token}))")).unwrap();
        for module in [surface, ir] {
            let text = write(&module);
            assert!(text.contains(&format!("(%bind x {expected})")), "{text}");
            let source = print(&read(&text).unwrap());
            assert_eq!(source.trim(), format!("x = {expected}"));
            assert_eq!(
                write(&flatppl_flatpir::from_json(&to_json(&module)).unwrap()),
                text
            );
            let json = flatppl_flatpir::write_json(&parse(&source).unwrap()).unwrap();
            assert!(json.contains(&format!("\"{key}\":{expected}")), "{json}");
            assert_eq!(write(&read_json(&json).unwrap()), text);
        }
    }
}
