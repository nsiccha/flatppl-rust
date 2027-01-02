use flatppl_core::graph::expect_builtin_call;
use flatppl_core::{Module, Node};
use flatppl_optimise::{Dtype, Profile, RulePolicy, Target, optimise, optimise_with_rules};

const HOIST_ALIAS: &str = "\
x = external(cartpow(reals, 8))
y = x
inputs = y
full = -x
picked = full[[8, 3, 5]]
";

fn optimise_output(source: &str) -> Option<Module> {
    optimise_using(source, &RulePolicy::default())
}

fn optimise_using(source: &str, rules: &RulePolicy) -> Option<Module> {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics
            .iter()
            .all(|d| d.severity != flatppl_infer::Severity::Error),
        "{diagnostics:?}"
    );
    let output = module.intern("outputs");
    optimise_with_rules(
        &module,
        Some(&[output]),
        Profile::StableHlo {
            target: Target::Cpu,
            dtype: Dtype::F32,
        },
        rules,
    )
}

#[test]
fn stable_logs_use_real_operands_and_literal_units_only() {
    let m = |expr, inputs| {
        format!("x = external(reals)\np = 1.0\nu = exp(x)\ninputs = {inputs}\noutputs = {expr}\n")
    };
    for (expr, stable) in [
        ("log(1.0 + x)", "log1p"),
        ("log(x + 1)", "log1p"),
        ("log(1 + u)", "softplus"),
        ("log(u + p)", "softplus"),
        ("log1p(exp(x))", "softplus"),
        ("log(1 - exp(x))", "log1mexp"),
        ("log1p(-exp(x))", "log1mexp"),
        ("log(exp(x) + exp(-x))", "logaddexp"),
    ] {
        let out = optimise_output(&m(expr, "x")).expect(expr);
        assert!(
            flatppl_flatpir::write(&out).contains(&format!("({stable} ")),
            "{expr}"
        );
    }
    for expr in ["log(x + p)", "log(u + p)", "log(1.0001 + x)"] {
        assert!(optimise_output(&m(expr, "(x, p)")).is_none(), "{expr}");
    }
    let mut module = flatppl_syntax::parse(&m("log(1.0 + exp(x))", "x")).unwrap();
    flatppl_infer::infer(&mut module);
    let disabled = RulePolicy::new(&[], &["stable-logs"]).unwrap();
    assert!(flatppl_optimise::optimise_lowered(&module, None, &disabled).is_none());
    assert!(flatppl_optimise::optimise_lowered(&module, None, &RulePolicy::default()).is_some());
    let integer = "x = external(integers)\ninputs = x\noutputs = log(1 + x)\n";
    assert!(optimise_output(integer).is_none());
}

#[test]
fn a_shared_exponential_remains_available_to_the_pullback() {
    let m = "x=external(reals)\ne=exp(x)\ninputs=x\noutputs=(log1p(e),e/(1+e))";
    if let Some(out) = optimise_output(m) {
        assert!(!flatppl_flatpir::write(&out).contains("(softplus "));
    }
}

#[test]
fn setup_pays_only_when_the_query_reuses_the_table_and_it_fits() {
    let source = "t=[0.1,0.2,0.3,0.4]\ni=external(integers)\ninputs=i\noutputs=log(t[i])";
    let planned = |uses, bytes| {
        let policy = RulePolicy::default()
            .with_evaluations(uses)
            .with_table_budget(bytes);
        optimise_using(source, &policy)
            .is_some_and(|m| flatppl_flatpir::write(&m).contains("(broadcast log "))
    };
    assert!(!planned(1, 16));
    assert!(planned(32, 16));
    assert!(planned(u64::MAX, 16));
    assert!(!planned(32, 15));
}

#[test]
fn log_lookup_pays_for_a_baked_table_once_and_keeps_the_live_index() {
    let model = |width, inputs, output| {
        format!(
            "p = 0.125\nt = [p, 0.25, 0.5, 1.0]\ni = external(cartpow(integers, {width}))\ninputs = {inputs}\na = get0(t, i)\noutputs = {output}\n"
        )
    };
    let lookup = "log.(a)";
    let out = optimise_output(&model(3, "i", lookup)).expect("three reads amortise four logs");
    let text = flatppl_flatpir::write(&out);
    let output = text.split_once("(%bind outputs ").unwrap().1;
    assert!(
        output.contains("(get0 ")
            && output.contains("(broadcast log ")
            && output.contains("(%ref self i)"),
        "{text}"
    );

    // At two reads the setup ties. A second root reusing the gather makes
    // another gather more expensive than leaving the logs in place.
    assert!(optimise_output(&model(2, "i", lookup)).is_none());
    assert!(optimise_output(&model(3, "i", "(log.(a), a)")).is_none());
    // Double reversal merges a cyclic spelling into the table class.
    let cyclic = optimise_output(&model(3, "i", "(log.(a), reverse(reverse(t)))")).unwrap();
    assert!(
        flatppl_flatpir::write(&cyclic)
            .split_once("(%bind outputs ")
            .unwrap()
            .1
            .contains("(get0 ")
    );
    for inputs in ["(i, p)", "(i, t)"] {
        assert!(optimise_output(&model(8, inputs, lookup)).is_none());
    }
    let small = "i = external(integers)\ninputs = i\noutputs = log([0.25][i])\n";
    assert!(optimise_output(small).is_some());
    for unsupported in ["0.0", "1.0e-50", "1.0e50", "0.25, 0.5, 1.0"] {
        assert!(optimise_output(&small.replace("0.25", unsupported)).is_none());
    }
}

#[test]
fn two_sparse_reads_pay_for_one_table_together() {
    let source = "t = [0.125, 0.25, 0.5]\ni = external(integers)\nj = external(integers)\ninputs = (i, j)\noutputs = (log(t[i]), log(get0(t, j)))\n";
    let out = optimise_output(source).expect("two calls of both reads save one log");
    let text = flatppl_flatpir::write(&out);
    assert!(!text.contains("(log "), "{text}");
}

#[test]
fn oversized_table_does_not_prevent_sharing_a_smaller_one() {
    let source = "t = [0.125, 0.25, 0.5]\ns = [0.1, 0.2, 0.3, 0.4]\n\
                  i = external(integers)\nj = external(integers)\ninputs = (i, j)\n\
                  outputs = (log(t[i]), log(get0(t, j)), log(s[i]))";
    let out = optimise_using(source, &RulePolicy::default().with_table_budget(12)).unwrap();
    let text = flatppl_flatpir::write(&out);
    assert_eq!(text.matches("(log ").count(), 1, "{text}");
}

#[test]
fn unary_lookup_checks_every_literal_at_target_precision() {
    let model = |op, x| {
        format!(
            "i = external(cartpow(integers, 8))\ninputs = i\noutputs = {op}.([{x}, 0.125, 1.0][i])\n"
        )
    };
    for (op, x, rejected) in [
        ("exp", "-0.5", "90.0"),
        ("expm1", "-0.5", "90.0"),
        ("log1p", "-0.5", "-0.999999999"),
        ("loggamma", "3.0", "1.0e38"),
        ("sqrt", "0.0", "-1.0"),
    ] {
        assert!(optimise_output(&model(op, x)).is_some(), "{op}");
        assert!(optimise_output(&model(op, rejected)).is_none(), "{op}");
    }
    let active = "p = 0.25\ni = external(cartpow(integers, 8))\ninputs = (i, p)\noutputs = exp.([-p, 1.0][i])\n";
    assert!(optimise_output(active).is_none());
    // One certified map cannot grant a different operation the same proof.
    let mixed = "t = [0.0, 0.25]\ni = external(cartpow(integers, 8))\ninputs = i\na = t[i]\noutputs = (log1p.(a), log.(a))\n";
    let text = flatppl_flatpir::write(&optimise_output(mixed).unwrap());
    assert!(text.contains("(broadcast log (%ref self a))"), "{text}");
}

fn mapped_read(out: &Module, head: &str, indices: &[&str]) -> bool {
    let output = out
        .bindings()
        .find(|(_, b)| out.resolve(b.name) == "outputs")
        .unwrap()
        .1
        .rhs;
    let Some(read) = expect_builtin_call(out, output, head) else {
        return false;
    };
    expect_builtin_call(out, read.args[0], "broadcast").is_some()
        && read.args.len() == indices.len() + 1
        && read.args[1..]
            .iter()
            .zip(indices)
            .all(|(&x, &name)| matches!(out.node(x),Node::Ref(r) if out.resolve(r.name)==name))
}

#[test]
fn tabulation_composes_maps_on_the_same_checked_index() {
    let model = |expr| {
        format!(
            "t = [0.125, 0.25, 0.5, 1.0]\ns = [1.0, 2.0, 3.0, 4.0]\ni = external(cartpow(integers, 8))\nj = external(cartpow(integers, 8))\np = 2.0\ninputs = (i, j, p)\na = t[i]\noutputs = {expr}\n"
        )
    };
    for expr in [
        "sqrt.(a .+ 0.5)",
        "log.(s[i] .* a)",
        "2.0 ./ a",
        "abs.(-a)",
        "log.(reverse(t)[i])",
        "log.(fill(0.25, 4)[i])",
        "log.(sqrt.(a))",
        "a .+ sum(s)",
        "min.(a, 0.125)",
        "max.(a, 0.125)",
        "a .- 1.0",
    ] {
        let out = optimise_output(&model(expr)).expect(expr);
        assert!(
            mapped_read(&out, "get", &["i"]),
            "{expr}: {}",
            flatppl_flatpir::write(&out)
        );
    }
    for expr in [
        "a .+ p",
        "a .* s[j]",
        "a .* get0(s, i)",
        "a ./ 0.0",
        "a .* 1.0e39",
        "a .+ sum([p, 2.0])",
    ] {
        assert!(optimise_output(&model(expr)).is_none(), "{expr}");
    }
}

#[test]
fn only_a_grounded_equivalent_table_can_be_precomputed() {
    let model = |test| {
        format!(
            "t = [0.125, 0.25, 0.5, 1.0]\nx = external(cartpow(reals, 4))\ni = external(cartpow(integers, 8))\ninputs = (x, i)\na = ifelse({test}, t, x)\noutputs = log.(a[i])\n"
        )
    };
    let out = optimise_output(&model("true")).expect("static arm");
    assert!(mapped_read(&out, "get", &["i"]));
    if let Some(out) = optimise_output(&model("false")) {
        assert!(!mapped_read(&out, "get", &["i"]));
    }
}

#[test]
fn two_axis_table_keeps_both_selectors() {
    let source = "t = rowstack([[1.0, 2.0], [3.0, 4.0]])\ni = external(cartpow(integers, 8))\nj = external(cartpow(integers, 8))\ninputs = (i, j)\noutputs = log.(get0(t, i, j))\n";
    let out = optimise_output(source).expect("two-dimensional table");
    assert!(mapped_read(&out, "get0", &["i", "j"]));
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
fn many_identities_use_the_promoted_input() {
    let mut source =
        String::from("x = external(cartpow(reals, 500))\nq = identity(x)\ninputs = (x, q)\n");
    for i in 1..=500 {
        source.push_str(&format!("t_{i} = identity(q[{i}])\n"));
    }
    let mut model = flatppl_syntax::parse(&source).unwrap();
    assert!(flatppl_infer::infer(&mut model).is_empty());
    let result = optimise(&model, None, Profile::Portable).expect("all 500 projections simplify");
    let text = flatppl_syntax::print(&result);
    assert_eq!(text.matches("identity(").count(), 1);
    assert_eq!(text.matches("q[").count(), 500);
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

#[test]
fn guarded_rate_competes_with_another_live_exponential() {
    let source = "x=external(reals)\ny=external(integers)\ninputs=(x,y)\n\
        score=builtin_logdensityof(Poisson, record(rate=exp(x)), y)\n\
        slope=ifelse(y .>= 0, 1.0 * (y - exp(x)), 0.0)\n";
    for (outputs, masked) in [("(slope,score)", true), ("(score,slope,exp(x))", false)] {
        let module = optimise_output(&format!("{source}outputs={outputs}")).unwrap();
        let text = flatppl_flatpir::write(&module);
        let output = text.split_once("(%bind outputs ").unwrap().1;
        if masked {
            assert_eq!(output.matches("(ifelse ").count(), 2, "{output}");
        } else {
            assert!(output.contains("(%ref self slope)"), "{output}");
        }
    }
}
