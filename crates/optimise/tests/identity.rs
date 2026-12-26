use flatppl_core::Module;
use flatppl_optimise::{Dtype, Profile, RulePolicy, Target, optimise, optimise_with_rules};

const HOIST_ALIAS: &str = "\
x = external(cartpow(reals, 8))
y = x
inputs = y
full = -x
picked = full[[8, 3, 5]]
";

fn optimise_output(source: &str) -> Option<Module> {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics
            .iter()
            .all(|d| d.severity != flatppl_infer::Severity::Error),
        "{diagnostics:?}"
    );
    let output = module.intern("outputs");
    optimise(
        &module,
        Some(&[output]),
        Profile::StableHlo {
            target: Target::Cpu,
            dtype: Dtype::F32,
        },
    )
}

#[test]
fn opaque_consumer_of_a_promoted_alias_keeps_full_negation() {
    let model = |expr| format!("{HOIST_ALIAS}outputs = {expr}\n");
    assert!(optimise_output(&model("sum(picked)")).is_some());
    assert!(optimise_output(&model("sum(picked) + sum(sin.(y))")).is_none());
}

#[test]
fn other_projections_of_a_promoted_field_keep_nested_selection() {
    let model = "\
r = external(cartprod(x = cartpow(reals, 8)))
wa = external(cartpow(reals, 2))
wb = external(cartpow(reals, 2))
wc = external(cartpow(reals, 2))
inputs = (r, wa, wb, wc)
inner = r.x[[8, 3, 6, 1]]
a = get0(inner, [2, 1])
b = get0(r.x, [5, 2])
c = get0(r.x, [5, 2])
outputs = (sum(b .* wb) + sum(a .* wa)) + sum(c .* wc)
";
    assert!(optimise_output(model).is_none());
}

#[test]
fn alternating_rule_policies_only_affect_the_current_optimisation() {
    let mut model =
        flatppl_syntax::parse("x = external(reals)\ninputs = x\noutputs = identity(x)\n").unwrap();
    assert!(flatppl_infer::infer(&mut model).is_empty());
    let outputs = [model.intern("outputs")];
    let default = RulePolicy::default();
    let keep_identity = RulePolicy::new(&["portable.identity"], &[]).unwrap();
    let keep_negation = RulePolicy::new(&["portable.double-negation"], &[]).unwrap();
    for (rules, removes_identity) in [
        (&default, true),
        (&keep_identity, false),
        (&keep_negation, true),
        (&keep_identity, false),
        (&default, true),
    ] {
        let result = optimise_with_rules(&model, Some(&outputs), Profile::Portable, rules);
        let graph = result.as_ref().unwrap_or(&model);
        assert_eq!(
            flatppl_flatpir::write(graph).contains("(identity "),
            !removes_identity
        );
    }
}

#[test]
fn a_rebuilt_value_keeps_the_span_of_the_written_value() {
    let source = "m = external(cartpow(reals, [4, 3]))\ninputs = m\n\
                  outputs = sum(sum(transpose(transpose(m))))\n";
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics
            .iter()
            .all(|d| d.severity != flatppl_infer::Severity::Error),
        "{diagnostics:?}"
    );
    let output = module.intern("outputs");
    let out = optimise(&module, Some(&[output]), Profile::Portable).expect("rewrite");
    let rhs = |m: &Module| m.binding(m.binding_by_name(output).unwrap()).rhs;
    let (before, after) = (rhs(&module), rhs(&out));
    assert_ne!(before, after);
    assert_eq!(out.span_of(after), module.span_of(before));
    let mut inner = Vec::new();
    out.for_each_child(after, |child| inner.push(child));
    assert!(inner.iter().all(|&child| out.span_of(child).is_some()));
}

#[test]
fn squared_real_magnitudes_drop_the_inner_maps() {
    for (domain, expr) in [
        ("reals", "abs(abs(x) ^ 2)"),
        ("cartpow(reals, 8)", "sum(abs.(x) .^ 2)"),
    ] {
        let source = format!("x = external({domain})\ninputs = x\noutputs = {expr}\n");
        let result = optimise_output(&source).expect(expr);
        let text = flatppl_flatpir::write(&result);
        assert!(!text.contains("abs"), "{text}");
    }
}

#[test]
fn literal_fill_selections_keep_the_filled_value() {
    for expr in ["fill(x, 1)[1]", "get0(fill(x, [5]), 4)"] {
        let model = format!("x = external(reals)\ninputs = x\noutputs = {expr}\n");
        let result = optimise_output(&model).expect(expr);
        let text = flatppl_flatpir::write(&result);
        assert!(!text.contains("fill"), "{text}");
    }
    for expr in ["fill(x, 5)[i]", "fill(x, 5)[6]", "get0(fill(x, 5), 5)"] {
        let model = format!(
            "x = external(reals)\ni = external(integers)\ninputs = (x, i)\noutputs = {expr}\n"
        );
        assert!(optimise_output(&model).is_none(), "{expr}");
    }
}

#[test]
fn real_unit_factors_preserve_the_other_operands_shape() {
    let model = |expr| format!("x = external(cartpow(reals, 8))\ninputs = x\noutputs = {expr}\n");
    for expr in ["fill(1.0, 8) .* x", "x .* fill(1.0, 1)"] {
        let result = optimise_output(&model(expr)).expect(expr);
        let text = flatppl_flatpir::write(&result);
        assert!(!text.contains("broadcast"), "{text}");
    }
    for expr in ["fill(1.0, 8) .* x[1]", "x .* fill(0.0, 8)"] {
        assert!(optimise_output(&model(expr)).is_none(), "{expr}");
    }
    let promoted =
        "x = external(cartpow(reals, 8))\nu = fill(1.0, 8)\ninputs = (x, u)\noutputs = u .* x\n";
    assert!(optimise_output(promoted).is_none());
    let matrix = |op| {
        format!(
            "x = external(cartpow(reals, [2, 2]))\ninputs = x\noutputs = fill(1.0, [2, 2]) {op} x\n"
        )
    };
    assert!(optimise_output(&matrix(".*")).is_some());
    assert!(optimise_output(&matrix("*")).is_none());
}

#[test]
fn repeated_unit_exponents_drop_scalar_and_mapped_powers() {
    let model = |expr| format!("x = external(cartpow(reals, 8))\ninputs = x\noutputs = {expr}\n");
    let expr = "(x .^ (2 - 1.0), x[1] ^ (2 - 1.0), x .^ 1, x[2] ^ 1.0, x[3] ^ (2.0 - 1.0))";
    let result = optimise_output(&model(expr)).expect(expr);
    let text = flatppl_flatpir::write(&result);
    assert!(
        !text.contains("(pow ") && !text.contains("broadcast"),
        "{text}"
    );
    assert!(optimise_output(&model("x .^ (3 - 1.0)")).is_none());
}

#[test]
fn shared_cotangent_reaches_every_branch_of_a_mapped_select() {
    let model = "x = external(cartpow(reals, 8))\ninputs = x\n\
                 u = fill(1.0, 8) .* x\n\
                 outputs = (sum(u) / 3.0, ifelse.(x .> 0.0, u ./ 2.0, u))\n";
    let result = optimise_output(model).expect("unit fill under both divisions");
    let output = result.symbol("outputs").unwrap();
    let outputs = result.binding(result.binding_by_name(output).unwrap()).rhs;
    let mut names = std::collections::HashSet::new();
    result.collect_referenced_names(outputs, &mut names);
    assert!(!names.contains(&result.symbol("u").unwrap()));
}
