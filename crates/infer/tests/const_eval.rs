//! The value domain of the inference trace (engine-concepts §17 / §17.1): the
//! demand-driven const-eval of fixed-phase expressions at shape positions. This
//! is the "(mini-)interpreter" that resolves shapes the spec lets depend on
//! fixed-phase values (`zeros(sizeof(M))`, `iid(M, prod(sizeof(M)))`).
//!
//! Two properties are pinned here:
//!  - **generalization beyond integers** — `sizeof` yields a fixed *vector*, and
//!    reductions over it (`prod`/`sum`) feed a shape;
//!  - **the op-gap / `%dynamic` distinction** (§17.1 "the fixed-value boundary"):
//!    a genuinely-unknowable value stays `%dynamic` (no error), but a fixed op
//!    the evaluator cannot fold is a LOUD diagnostic, never a silent `%dynamic`.
//!
//! Per the testing conventions (ARCHITECTURE): distinct, non-coincidental magic
//! dims per axis (2 vs 5 — a swapped/mis-derived axis must show), and assertions
//! encode the spec rule, not merely today's output.

use flatppl_infer::{Diagnostic, Level, infer_with};

fn ir_at(src: &str, level: Level) -> String {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let _ = infer_with(&mut m, level);
    flatppl_flatpir::write(&m)
}

fn diags_at(src: &str, level: Level) -> Vec<Diagnostic> {
    let mut m = flatppl_syntax::parse(src).unwrap();
    infer_with(&mut m, level)
}

// ---- generalization: sizeof → fixed vector, feeding a multi-dim shape ----

/// `sizeof(M)` of a static 2×5 matrix is the fixed vector `[2, 5]`;
/// `zeros(sizeof(M))` must recover the 2×5 shape (the value flows through
/// `count_dims`, which now consumes a const-evaluated size vector, not just a
/// syntactic `[…]` literal). The first slice (integers only) left this rank-1
/// `%dynamic`.
#[test]
fn sizeof_value_resolves_a_multidim_shape() {
    let out = ir_at("M = fill(0.0, [2, 5])\nz = zeros(sizeof(M))", Level::Shape);
    assert!(
        out.contains("(%bind z (%meta ((%array 2 (2 5) (%scalar real))"),
        "zeros(sizeof(2x5)) should resolve to a 2x5 real matrix, got:\n{out}"
    );
}

#[test]
fn runtime_size_vector_retains_its_known_rank() {
    let src = "n = elementof(cartpow(posintegers, 2))\nA = fill(1, n)";
    let out = ir_at(src, Level::Shape);
    assert!(
        out.contains("(%bind A (%meta ((%array 2 (%dynamic %dynamic) (%scalar integer))"),
        "{out}"
    );
}

#[test]
fn checked_sizes_require_a_successful_fixed_assertion() {
    // §07: the check preserves the value, including in a size position.
    let source = "v = [4, 4, 4]\nk = checked(4, lall(v .== 4))\nz = zeros(k)";
    let out = ir_at(source, Level::Shape);
    assert!(
        out.contains("(%bind z (%meta ((%array 1 (4) (%scalar real))"),
        "{out}"
    );
    assert!(diags_at(source, Level::Shape).is_empty());
    let any = source.replace(
        "checked(4, lall(v .== 4))",
        "checked(condition = lany(xs = v .== 4), value = 4)",
    );
    assert!(ir_at(&any, Level::Shape).contains("(%bind z (%meta ((%array 1 (4) (%scalar real))"));
    let mismatch = source.replace("[4, 4, 4]", "[4, 3, 5]");
    let errors = diags_at(&mismatch, Level::Shape);
    assert!(
        errors
            .iter()
            .any(|e| e.message.contains("`checked` assertion failed")),
        "{errors:?}"
    );
    let live = format!("{source}\ninputs = v");
    assert!(ir_at(&live, Level::Shape).contains("(%array 1 (%dynamic) (%scalar real))"));
    assert!(diags_at(&live, Level::Shape).is_empty());
}

/// A field projection (§03) demands only that field's fixed value (§17.1).
/// An unrelated, still-unbound external must not hide a known shape.
#[test]
fn fixed_record_fields_supply_scalar_and_vector_sizes() {
    let src = r#"
        count = 8
        sizes = record(n = count - 1, axes = [2, 5])
        data = record(other = external(posintegers), sizes = sizes)
        alias = data.sizes
        x = zeros([alias.n, get0(data.sizes, "n") - 3])
        y = zeros(data.sizes.axes)
    "#;
    let out = ir_at(src, Level::Shape);
    for (name, dims) in [("x", "7 4"), ("y", "2 5")] {
        assert!(
            out.contains(&format!(
                "(%bind {name} (%meta ((%array 2 ({dims}) (%scalar real))"
            )),
            "{out}"
        );
    }
    assert!(diags_at(src, Level::Shape).is_empty());
}

#[test]
fn promoted_record_or_field_dependency_cannot_fix_a_size() {
    for input in ["alias", "count"] {
        let src = format!(
            "count = 8\ndata = record(n = count - 1)\nalias = data\n\
             inputs = {input}\nx = zeros(data.n)"
        );
        let out = ir_at(&src, Level::Shape);
        assert!(
            out.contains("(%bind x (%meta ((%array 1 (%dynamic) (%scalar real))"),
            "{out}"
        );
        assert!(diags_at(&src, Level::Shape).is_empty());
    }
}

/// A reduction over a fixed shape vector resolves a scalar dim: `prod(sizeof(M))`
/// = 2·5 = 10 (the total element count), driving an `iid` length. Exercises the
/// value-domain past scalars — a `prod` folding a `FixedValue::Vec`.
#[test]
fn prod_of_sizeof_resolves_iid_count() {
    let out = ir_at(
        "M = fill(0.0, [2, 5])\nx ~ iid(Normal(0.0, 1.0), prod(sizeof(M)))",
        Level::Shape,
    );
    assert!(
        out.contains("(%array 1 (10) (%scalar real))"),
        "iid(_, prod(sizeof(2x5))) should resolve to a length-10 array, got:\n{out}"
    );
}

// ---- the op-gap vs %dynamic distinction (§17.1) ----

/// A fixed op the evaluator cannot fold at a shape position is a LOUD diagnostic
/// (never a silent `%dynamic` that hides the gap). `pow` is fixed-phase and
/// integer-valued but not (yet) in the const-eval table, so it must report —
/// mentioning the op and that a shape needs it.
///
/// (When `pow` joins the const-eval table this flips to assert resolution — a
/// deliberate gap-documenting test, per the testing conventions.)
#[test]
fn op_gap_at_shape_position_is_a_loud_diagnostic() {
    let ds = diags_at("x ~ iid(Normal(0.0, 1.0), pow(6, 2))", Level::Shape);
    assert!(
        ds.iter()
            .any(|d| d.message.contains("pow") && d.message.contains("shape")),
        "an unfoldable fixed op at a shape position should emit a loud diagnostic, got: {:?}",
        ds.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
}

/// `div`/`mod` fold at a shape position (spec §07: floor division / modulo).
/// `div(7, 2) = 3`, `mod(7, 2) = 1` — distinct results so a swapped op shows.
#[test]
fn div_mod_resolve_at_shape_position() {
    let out = ir_at("x ~ iid(Normal(0.0, 1.0), div(7, 2))", Level::Shape);
    assert!(
        out.contains("(%array 1 (3) (%scalar real))"),
        "div(7, 2) should resolve to dim 3, got:\n{out}"
    );
    let out = ir_at("x ~ iid(Normal(0.0, 1.0), mod(7, 2))", Level::Shape);
    assert!(
        out.contains("(%array 1 (1) (%scalar real))"),
        "mod(7, 2) should resolve to dim 1, got:\n{out}"
    );
}

/// `min`/`max` of two integers fold at a shape position. Both operand orders, so
/// an extremum that returns its first or last operand shows; the operands may be
/// shape observers, and `max(1, …)` clamps a size that would be negative.
#[test]
fn min_max_resolve_at_shape_position() {
    for (size, dim) in [
        ("min(6, 2)", 2),
        ("min(2, 6)", 2),
        ("max(6, 2)", 6),
        ("max(2, 6)", 6),
        ("min(2, lengthof(v))", 2),
        ("min(7, lengthof(v))", 5),
        ("max(2, lengthof(v) - 1)", 4),
        ("max(1, lengthof(v) - 9)", 1),
        ("min(sizeof(A)[1], sizeof(A)[2])", 3),
    ] {
        let src = format!(
            "v = [1.0, 2.0, 3.0, 4.0, 5.0]\nA = fill(0.0, [3, 7])\n\
             x ~ iid(Normal(0.0, 1.0), {size})"
        );
        let out = ir_at(&src, Level::Shape);
        assert!(
            out.contains(&format!(
                "(%bind x (%meta ((%array 1 ({dim}) (%scalar real))"
            )),
            "{size} should resolve to dim {dim}, got:\n{out}"
        );
    }
}

/// A fixed predicate can select a size, including a size observed from a
/// runtime vector. Check ties and both outcomes of the signed division correction.
#[test]
fn fixed_conditions_select_sizes() {
    for (condition, dim) in [
        ("lengthof(v) < 5", 7),
        ("5 <= 5", 2),
        ("-1 > 0", 7),
        ("-1 >= -1", 2),
        ("(3 == 3) == true", 2),
        ("(3 != 3) || lnot(true)", 7),
        ("lxor(false, true)", 2),
        ("ifelse(false, false, true)", 2),
        ("((-7 < 0) != (2 < 0)) && (mod(-7, 2) != 0)", 2),
        ("((-6 < 0) != (2 < 0)) && (mod(-6, 2) != 0)", 7),
    ] {
        let src = format!(
            "v = elementof(cartpow(reals, 5))\n\
             x = zeros(ifelse({condition}, 2, 7))"
        );
        let out = ir_at(&src, Level::Shape);
        assert!(
            out.contains(&format!(
                "(%bind x (%meta ((%array 1 ({dim}) (%scalar real))"
            )),
            "{condition} should select {dim}, got:\n{out}"
        );
    }
}

/// A condition or branch that depends on a runtime value keeps the size
/// dynamic (§17.1). An unsupported fixed operation still reports its own gap.
#[test]
fn conditional_sizes_preserve_the_fixed_value_boundary() {
    for size in [
        "ifelse(n < 2, 3, 5)",
        "ifelse(true, 3, n)",
        "ifelse(n < 2, pow(6, 2), 5)",
    ] {
        let src = format!("n = elementof(posintegers)\nx = zeros({size})");
        let out = ir_at(&src, Level::Shape);
        assert!(
            out.contains("(%array 1 (%dynamic) (%scalar real))"),
            "{size}: {out}"
        );
        let ds = diags_at(&src, Level::Shape);
        assert!(ds.is_empty(), "{size}: {ds:?}");
    }
    let ds = diags_at("x = zeros(ifelse(pow(6, 2) > 5, 3, 7))", Level::Shape);
    assert!(
        ds.iter()
            .any(|d| d.message.contains("pow") && d.message.contains("shape")),
        "{ds:?}"
    );
}

/// A name stands for its value (§04), so a size bound first equals the size
/// written inline. A shape observer is known from the type of a parametric
/// input (§17.1).
#[test]
fn a_size_reads_through_the_name_of_a_known_length() {
    for (bindings, size, dims) in [
        ("n = lengthof(v)", "n", "5"),
        ("n = lengthof(v)", "div(n + 1, 2)", "3"),
        ("n = lengthof(v) - 2\nm = n", "m", "3"),
        ("s = sizeof(A)", "s", "3 7"),
        ("s = sizeof(A)", "s[2]", "7"),
        ("d = record(n = lengthof(v), p = 2)", "[d.n, d.p]", "5 2"),
        ("n = lengthof(v)\nshort = n < 5", "ifelse(short, 2, 4)", "4"),
    ] {
        let src = format!(
            "v = elementof(cartpow(reals, 5))\nA = elementof(cartpow(reals, [3, 7]))\n\
             {bindings}\nx = zeros({size})"
        );
        let out = ir_at(&src, Level::Shape);
        let rank = dims.split(' ').count();
        assert!(
            out.contains(&format!(
                "(%bind x (%meta ((%array {rank} ({dims}) (%scalar real))"
            )),
            "{bindings}: {size} should have extents {dims}, got:\n{out}"
        );
        assert!(diags_at(&src, Level::Shape).is_empty(), "{bindings}");
    }
}

/// The caller's value replaces a named length, as an input of the module, a function
/// or a kernel (§04). The authored length 5 must not survive there, directly or
/// through another name, and must not refuse an observation of another length.
#[test]
fn a_replaced_named_length_does_not_keep_its_authored_value() {
    let src = "v = elementof(cartpow(reals, 5))\nn = lengthof(v)\ninputs = (v, n)\nx = zeros(n)";
    let out = ir_at(src, Level::Shape);
    assert!(
        out.contains("(%bind x (%meta ((%array 1 (%dynamic) (%scalar real))"),
        "{out}"
    );
    assert!(diags_at(src, Level::Shape).is_empty());

    let src = "v = elementof(cartpow(reals, 5))\nn = lengthof(v)\n\
               m = n - 1\nf = functionof(zeros([n, m]), n = n)\nx = f(3)";
    let out = ir_at(src, Level::Shape);
    assert!(
        ["3 2", "%dynamic %dynamic"]
            .iter()
            .any(|dims| out.contains(&format!(
                "(%bind x (%meta ((%array 2 ({dims}) (%scalar real))"
            ))),
        "{out}"
    );
    assert!(diags_at(src, Level::Shape).is_empty());

    for size in ["n", "m"] {
        let src = format!(
            "v = elementof(cartpow(reals, 5))\nn = lengthof(v)\nm = n + 0\nmu = elementof(reals)\n\
             b = draw(iid(Normal(mu, 1.0), {size}))\n\
             K = kernelof(record(b = b), n = n, mu = mu)\n\
             L = likelihoodof(K, record(b = [0.9, 1.1, 0.3]))\n\
             lp = logdensityof(L, record(n = 3, mu = 0.5))"
        );
        let ds = diags_at(&src, Level::Shape);
        assert!(ds.is_empty(), "{size}: {ds:?}");
    }
}

/// A named size that depends on a runtime value stays unknown without a
/// diagnostic, also when the expression contains an unsupported operation.
#[test]
fn a_varying_named_size_stays_dynamic() {
    for size in [
        "k",
        "min(lengthof(v), k)",
        "lengthof(v) + k",
        "k + pow(6, 2)",
        "ifelse(k < 2, 3, 4)",
    ] {
        let src = format!(
            "v = elementof(cartpow(reals, 5))\nk = elementof(posintegers)\n\
             n = {size}\nx = zeros(n)"
        );
        let out = ir_at(&src, Level::Shape);
        assert!(
            out.contains("(%bind x (%meta ((%array 1 (%dynamic) (%scalar real))"),
            "{size}: {out}"
        );
        let ds = diags_at(&src, Level::Shape);
        assert!(ds.is_empty(), "{size}: {ds:?}");
    }
}

/// Each name in this chain reads the previous one twice. The walk ends at the first
/// varying operand, so the work grows with the chain and not with its 2^30 paths.
#[test]
fn a_chain_of_varying_names_is_read_once_per_level() {
    let mut src = "k0 = elementof(posintegers)\n".to_string();
    for i in 1..=30 {
        src.push_str(&format!("k{i} = k{0} + k{0}\n", i - 1));
    }
    src.push_str("x = zeros(k30)");
    let out = ir_at(&src, Level::Shape);
    assert!(
        out.contains("(%bind x (%meta ((%array 1 (%dynamic) (%scalar real))"),
        "{out}"
    );
}

/// An extremum of a size that varies between evaluations stays `%dynamic` with
/// no diagnostic, whichever operand is fixed.
#[test]
fn min_max_of_a_parametric_size_stays_dynamic() {
    for size in ["min(2, n)", "max(n, 2)"] {
        let src = format!("n = elementof(posintegers)\nx ~ iid(Normal(0.0, 1.0), {size})");
        let out = ir_at(&src, Level::Shape);
        assert!(
            out.contains("(%array 1 (%dynamic) (%scalar real))"),
            "{size} should stay %dynamic, got:\n{out}"
        );
        let ds = diags_at(&src, Level::Shape);
        assert!(ds.is_empty(), "{size}: {ds:?}");
    }
}

/// Indexing a fixed shape vector folds (1-based `get`): `sizeof(A)[2]` selects
/// A's second axis. A is 3×7 (distinct axes) → `sizeof(A)[2] = 7`.
#[test]
fn get_indexes_a_fixed_shape_vector() {
    let out = ir_at(
        "A = fill(0.0, [3, 7])\nn = sizeof(A)[2]\nx ~ iid(Normal(0.0, 1.0), n)",
        Level::Shape,
    );
    assert!(
        out.contains("(%array 1 (7) (%scalar real))"),
        "sizeof(3x7)[2] should resolve to dim 7, got:\n{out}"
    );
}

/// Value-level `cat` folds a fixed shape vector (spec §07): concatenating fixed
/// vectors (`cat([2], [5])`) or scalars (`cat(2, 5)`) both yield the shape
/// `[2, 5]` → a 2×5 array. (Exercises nested `vector` const-eval too.)
#[test]
fn cat_folds_a_fixed_shape_vector() {
    let out = ir_at("z = zeros(cat([2], [5]))", Level::Shape);
    assert!(
        out.contains("(%array 2 (2 5) (%scalar real))"),
        "zeros(cat([2], [5])) should be a 2x5 real matrix, got:\n{out}"
    );
    let out = ir_at("z = zeros(cat(2, 5))", Level::Shape);
    assert!(
        out.contains("(%array 2 (2 5) (%scalar real))"),
        "zeros(cat(2, 5)) should be a 2x5 real matrix, got:\n{out}"
    );
}

/// The op-gap doctrine applies at EVERY shape-demand site, not just `iid`/
/// `zeros`: a gapped `addaxes` axis count reports loudly instead of silently
/// deferring. `pow` is unfolded, so `addaxes(v, pow(1, 2), 0)` must diagnose.
#[test]
fn addaxes_gap_count_is_a_loud_diagnostic() {
    let ds = diags_at(
        "v = [1.0, 2.0, 3.0]\nx = addaxes(v, pow(1, 2), 0)",
        Level::Shape,
    );
    assert!(
        ds.iter()
            .any(|d| d.message.contains("pow") && d.message.contains("shape")),
        "a gapped addaxes count should emit a loud diagnostic, got: {:?}",
        ds.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
}

/// A genuinely-unknowable size stays `%dynamic` with NO diagnostic — the
/// op-gap error must not fire for a parametric (non-fixed) ancestor. This is
/// the other side of the §17.1 boundary: `%dynamic` is legitimate here.
#[test]
fn parametric_size_stays_dynamic_without_a_gap_error() {
    let src = "n = elementof(nonnegintegers)\nx ~ iid(Normal(0.0, 1.0), n)";
    let out = ir_at(src, Level::Shape);
    assert!(
        out.contains("(%array 1 (%dynamic) (%scalar real))"),
        "parametric n should stay %dynamic, got:\n{out}"
    );
    let ds = diags_at(src, Level::Shape);
    assert!(
        !ds.iter().any(|d| d.message.contains("shape")),
        "a legitimately-dynamic size must NOT raise an op-gap error, got: {:?}",
        ds.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
}

/// `%dynamic` wins over a gap: if a size expression mixes a genuinely-dynamic
/// operand with an unfoldable op, the result is `%dynamic` with NO error — we
/// only nag about an op-gap when the value would otherwise be fully known. Here
/// `add(n, pow(6, 2))` has a parametric `n` (dynamic) and an unfoldable
/// `pow` (gap); dynamic dominates, so no diagnostic fires.
#[test]
fn dynamic_dominates_a_gap_no_error() {
    let src = "n = elementof(nonnegintegers)\nx ~ iid(Normal(0.0, 1.0), add(n, pow(6, 2)))";
    let ds = diags_at(src, Level::Shape);
    assert!(
        !ds.iter().any(|d| d.message.contains("shape")),
        "a dynamic operand must suppress the op-gap error, got: {:?}",
        ds.iter().map(|d| &d.message).collect::<Vec<_>>()
    );
    let out = ir_at(src, Level::Shape);
    assert!(
        out.contains("(%array 1 (%dynamic) (%scalar real))"),
        "add(dynamic, gap) should stay %dynamic, got:\n{out}"
    );
}

// ---- `lengthof(filter(...))` over fixed data with a fixed mask (§07 `filter`) ----

/// A `filter` over a fixed vector with a fixed predicate has a fixed length,
/// which its type (`%dynamic` in general) cannot carry; `lengthof` folds it.
/// Data [1.0, 5.0, -2.0, 0.5, 1.5]: each predicate keeps a different count, so
/// a mis-read predicate or element shows.
#[test]
fn lengthof_a_fixed_filter_resolves_a_shape() {
    for (pred, kept) in [
        ("fn(_ in interval(0.0, 2.0))", 3),
        ("fn(_ in window)", 3),
        ("fn(_ > 0.75)", 3),
        ("fn(1.0 <= _)", 3),
        ("fn(lnot(_ < 1.0))", 3),
        ("x -> x < 0.0 || x > 4.0", 2),
        ("x -> x >= 0.5 && x <= 1.0", 2),
        ("fn(_ in interval(-3.0, -1.0))", 1),
        ("x -> x > min(0, 1)", 4),
        ("x -> x > max(0, 1)", 2),
    ] {
        let src = format!(
            "data = [1.0, 5.0, -2.0, 0.5, 1.5]\nwindow = interval(0.0, 2.0)\n\
             kept = filter({pred}, data)\nz = zeros(lengthof(kept))"
        );
        let out = ir_at(&src, Level::Shape);
        assert!(
            out.contains(&format!(
                "(%bind z (%meta ((%array 1 ({kept}) (%scalar real))"
            )),
            "{pred}: zeros(lengthof(filter)) should have length {kept}, got:\n{out}"
        );
    }
}

/// A predicate outside the folded shapes, or non-fixed data, leaves the length
/// `%dynamic` with no diagnostic — exactly as before the fold.
#[test]
fn lengthof_an_unfoldable_filter_stays_dynamic() {
    for (data, pred) in [
        ("[1.0, 5.0, -2.0]", "fn(sin(_) > 0.0)"),
        ("load_data(\"d.csv\", cartpow(reals, 3))", "fn(_ > 0.0)"),
    ] {
        let src = format!("data = {data}\nkept = filter({pred}, data)\nz = zeros(lengthof(kept))");
        let out = ir_at(&src, Level::Shape);
        assert!(
            out.contains("(%bind z (%meta ((%array 1 (%dynamic) (%scalar real))"),
            "{pred}: the length should stay %dynamic, got:\n{out}"
        );
        assert!(
            diags_at(&src, Level::Shape)
                .iter()
                .all(|d| d.severity != flatppl_infer::Severity::Error),
            "{pred}: no error expected"
        );
    }
}

/// A fixed index whose offset from the `get` base overflows `i64` is out of range,
/// like any index outside the vector: it does not fold, the dim stays `%dynamic`,
/// and inference neither panics nor reports an op gap.
#[test]
fn an_extreme_index_is_out_of_range_not_an_overflow() {
    for src in [
        "v = [2, 5, 7]\ni = -9223372036854775807 - 1\nz = fill(0.0, get(v, i))",
        "v = [2, 5, 7]\ni = 9223372036854775807\nz = fill(0.0, get(v, i))",
    ] {
        let errors: Vec<_> = diags_at(src, Level::Shape)
            .into_iter()
            .filter(|d| d.severity == flatppl_infer::Severity::Error)
            .collect();
        assert!(errors.is_empty(), "{src}: {errors:?}");
        let out = ir_at(src, Level::Shape);
        assert!(
            out.contains("(%bind z (%meta ((%array 1 (%dynamic) (%scalar real))"),
            "an out-of-range index must leave the dim dynamic, got:\n{out}"
        );
    }
}

#[test]
fn data_shape_observer_resolves_grid_counts_at_shape_level() {
    let source = "data=load_data(\"data.json\",cartprod(cases=cartpow(nonnegintegers,5)))\n\
                  n=lengthof(data.cases)-1\nx=linspace(-1.0,1.0,n)\ne=extlinspace(-1.0,1.0,n)";
    let shaped = ir_at(source, Level::Shape);
    assert!(
        shaped.contains("(%bind x (%meta ((%array 1 (4) (%scalar real))"),
        "{shaped}"
    );
    assert!(
        shaped.contains("(%bind e (%meta ((%array 1 (6) (%scalar real))"),
        "{shaped}"
    );
    let typed = ir_at(source, Level::Type);
    assert!(
        typed.contains("(%bind x (%meta ((%array 1 (%dynamic) (%scalar real))"),
        "{typed}"
    );
}
