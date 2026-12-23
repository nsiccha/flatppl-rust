//! §07 array and index operations as emitter heads: `fill`, `onehot`, `reverse`, `tile`,
//! `splitblocks`, `joinblocks`, `partition`, `blockdiagmat`, `bandedmat`,
//! `bincounts`, `selectbins` and `filter`. Structural only: the
//! values and gradients are checked by executing the modules under Enzyme-JAX
//! against numpy in the PR.

use flatppl_stablehlo::{Mode, emit};

const PRE: &str = "v = [1.0, z0, 3.0]\nw = [4.0, 5.0, z0]\n\
    A = rowstack([[1.0, z0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])\nB = rowstack([[9.0]])\n";

fn emitted(expr: &str) -> Result<String, String> {
    emitted_with("", expr)
}

fn emitted_with(defs: &str, expr: &str) -> Result<String, String> {
    let src = format!(
        "flatppl_compat = \"0.1\"\nz0 = elementof(reals)\n{PRE}{defs}x = {expr}\ninputs = (z0)\noutputs = (x)"
    );
    let mut m = flatppl_syntax::parse(&src).unwrap();
    let diags = flatppl_infer::infer(&mut m);
    assert!(
        diags
            .iter()
            .all(|d| d.severity != flatppl_infer::Severity::Error),
        "inference errors: {diags:?}"
    );
    let syms: Vec<flatppl_core::Symbol> =
        ["inputs", "outputs"].iter().map(|r| m.intern(r)).collect();
    let d = flatppl_determinizer::determinize_with_roots(
        &m,
        &flatppl_infer::ModuleBundle::new(),
        Some(&syms),
    )
    .expect("must lower, not refuse");
    emit(&d, Mode::LogDensity, &Default::default()).map_err(|e| e.msg)
}

fn returns(expr: &str, ty: &str) {
    let out = emitted(expr).unwrap_or_else(|e| panic!("{expr} must emit: {e}"));
    assert!(
        out.contains(&format!("-> {ty}")),
        "{expr} returns {ty}:\n{out}"
    );
}

fn refuses(expr: &str, needle: &str) {
    let e = emitted(expr).expect_err("must refuse");
    assert!(e.contains(needle), "{expr}: {e}");
}

#[test]
fn shapes_follow_the_written_sizes() {
    returns("onehot(2, 3)", "tensor<3xf32>");
    returns("fill(v, 2)", "tensor<2x3xf32>");
    returns("fill(A, [2, 1])", "tensor<2x1x2x4xf32>");
    returns("reverse(v)", "tensor<3xf32>");
    returns("reverse([v, w])", "tensor<2x3xf32>");
    returns(
        "broadcast(x -> scatter([x,x], 4, [1,1]), v)",
        "tensor<3x4xf32>",
    );
    returns(
        "broadcast(i -> scatter(1.0, 3, i), [2,3])",
        "tensor<2x3xf32>",
    );
    returns("tile(v, 3)", "tensor<9xf32>");
    returns(
        "broadcast(x -> tile([x, x + 1.0], 3), v)",
        "tensor<3x6xf32>",
    );
    returns("tile(A, [2, 3])", "tensor<4x12xf32>");
    returns("splitblocks([1.0, 2.0, 3.0, z0], 2)", "tensor<2x2xf32>");
    returns("splitblocks(A, [1, 2])", "tensor<2x2x1x2xf32>");
    returns("joinblocks([v, w])", "tensor<6xf32>");
    returns(
        "broadcast(x -> joinblocks([x, x]), [v, w])",
        "tensor<2x6xf32>",
    );
    returns("joinblocks(splitblocks(A, [1, 2]))", "tensor<2x4xf32>");
    returns(
        "partition([1.0, 2.0, 3.0, 4.0, 5.0, z0], 3)",
        "tensor<2x3xf32>",
    );
    returns(
        "partition([1.0, 2.0, 3.0, 4.0, 5.0, z0], [2, 2, 2])",
        "tensor<3x2xf32>",
    );
    returns("blockdiagmat([A, B])", "tensor<3x5xf32>");
    returns("bandedmat(v, 3)", "tensor<3x5xf32>");
    returns(
        "bincounts([0.0, 1.0, 2.0], [0.5, z0, 2.0])",
        "tensor<2xi32>",
    );
}

// A predicate known for every element at emit time keeps a static number of
// elements; one that reads a run-time value does not (see the refusals below).
#[test]
fn filter_over_fixed_data_keeps_a_static_count() {
    returns("filter(fn(_ > 1.5), [1.0, 2.0, 3.0])", "tensor<2xf32>");
    returns(
        "filter(k -> [1.0, 0.0, 1.0, 1.0][k] > 0.5, [1, 2, 3, 4])",
        "tensor<3xi32>",
    );
}

// Helper functions, integer `div`/`mod`, index comparisons and Boolean
// connectives over fixed data still fix the predicate at emit time. The
// expected counts are the kept elements, worked by hand.
#[test]
fn filter_with_helper_predicates_keeps_a_static_count() {
    let cells = "indicesof(zeros(6))";
    // Column-major cells of a 3 x 2 mask: cells 1, 2 and 6 hold 1.0.
    let pre = "mask = rowstack([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])\n\
        day(k) = mod(k - 1, 3) + 1\ncountry(k) = div(k - 1, 3) + 1\n\
        keep(k) = mask[day(k), country(k)] > 0.0\n";
    let out = emitted_with(pre, &format!("filter(keep, {cells})")).unwrap();
    assert!(out.contains("-> tensor<3xi32>"), "{out}");
    // Day d of country c is in the window when start[c] <= d <= stop[c]:
    // cells 2, 3, 4 and 5.
    let pre = "start = [2, 1]\nstop = [3, 2]\ndays = indicesof(zeros(3))\n\
        window = ifelse.(land.(addaxes(days, 0, 1) .>= addaxes(start, 1, 0), \
        addaxes(days, 0, 1) .<= addaxes(stop, 1, 0)), 1.0, 0.0)\n\
        day(k) = mod(k - 1, 3) + 1\ncountry(k) = div(k - 1, 3) + 1\n\
        keep(k) = window[day(k), country(k)] > 0.0\n";
    let out = emitted_with(pre, &format!("filter(keep, {cells})")).unwrap();
    assert!(out.contains("-> tensor<4xi32>"), "{out}");
    returns(
        &format!("filter(k -> lor(k < 2, k > 4), {cells})"),
        "tensor<3xi32>",
    );
    returns(
        &format!("filter(k -> lnot(k == 3), {cells})"),
        "tensor<5xi32>",
    );
    returns(
        &format!("filter(k -> lxor(k < 4, k > 2), {cells})"),
        "tensor<5xi32>",
    );
    // A transposed fixed matrix read at two computed indices, as a column-major
    // `load_data` table reads: transpose(M) is [[1, 0, 1], [0, 1, 1]], so cells
    // 1, 3, 5 and 6 are kept.
    let pre = "M = rowstack([[1, 0], [0, 1], [1, 1]])\nT = transpose(M)\n\
        row(k) = div(k - 1, 3) + 1\ncol(k) = mod(k - 1, 3) + 1\n";
    let out = emitted_with(pre, &format!("filter(k -> T[row(k), col(k)] > 0, {cells})")).unwrap();
    assert!(out.contains("-> tensor<4xi32>"), "{out}");
    // Reversed, sliced and gathered fixed data: V reversed and V[[4, 3, 2, 1]]
    // are [1, 0, 0, 1], N[2, :] is [0, 1] and N[:, 1] is [1, 0, 1].
    let pre = "V = [1, 0, 0, 1]\nN = rowstack([[1, 0], [0, 1], [1, 1]])\n";
    for (expr, ty) in [
        (
            "filter(k -> reverse(V)[k] > 0, [1, 2, 3, 4])",
            "tensor<2xi32>",
        ),
        (
            "filter(k -> V[[4, 3, 2, 1]][k] > 0, [1, 2, 3, 4])",
            "tensor<2xi32>",
        ),
        ("filter(k -> N[2, :][k] > 0, [1, 2])", "tensor<1xi32>"),
        ("filter(k -> N[k, 1] > 0, [1, 2, 3])", "tensor<2xi32>"),
    ] {
        let out = emitted_with(pre, expr).unwrap_or_else(|e| panic!("{expr} must emit: {e}"));
        assert!(
            out.contains(&format!("-> {ty}")),
            "{expr} returns {ty}:\n{out}"
        );
    }
}

// Bins are [eᵢ, eᵢ₊₁), the last closed (§07 "Binning"). A bin that only touches a
// region at its own open end, or `posreals` at its open zero, does not meet it.
#[test]
fn selectbins_keeps_the_bins_that_meet_the_region() {
    let c = "[5.0, z0, 7.0]";
    returns(
        &format!("selectbins([0.0, 1.0, 2.0, 3.0], interval(0.5, 1.5), {c})"),
        "tensor<2xf32>",
    );
    returns(
        &format!("selectbins([0.0, 1.0, 2.0, 3.0], interval(2.0, 2.5), {c})"),
        "tensor<1xf32>",
    );
    returns(
        &format!("selectbins([0.0, 1.0, 2.0, 3.0], interval(3.0, 4.0), {c})"),
        "tensor<1xf32>",
    );
    returns(
        &format!("selectbins([-1.0, 0.0, 1.0, 2.0], posreals, {c})"),
        "tensor<2xf32>",
    );
    returns(
        "selectbins([-10.0, 10.0], interval(5.0, 3.0), [z0])",
        "tensor<0xf32>",
    );
}

// Fixed edges and bounds may be infinite: `interval(a, inf)`, `interval(-inf, b)`
// (§03) and `extlinspace`'s overflow edges (§07) are fixed literals.
#[test]
fn selectbins_reads_infinite_edges_and_bounds_as_fixed() {
    let (e, c) = ("[-inf, 0.0, 1.0, inf]", "[5.0, z0, 7.0]");
    returns(
        &format!("selectbins({e}, interval(-inf, -1.0), {c})"),
        "tensor<1xf32>",
    );
    returns(
        &format!("selectbins({e}, interval(0.0, inf), {c})"),
        "tensor<2xf32>",
    );
    let (e, c) = ("extlinspace(0.0, 2.0, 3)", "[4.0, 5.0, z0, 7.0]");
    returns(
        &format!("selectbins({e}, interval(0.5, 1.5), {c})"),
        "tensor<2xf32>",
    );
    returns(
        &format!("selectbins({e}, interval(2.0, inf), {c})"),
        "tensor<1xf32>",
    );
}

// Inference types these results by the element kind of their operands, and the
// lowering must agree: an integer result indexes, compares exactly and divides.
#[test]
fn integer_and_boolean_operands_keep_their_element_kind() {
    returns("bandedmat([1, 2], 2)", "tensor<2x3xi32>");
    returns("bandedmat([true, false], 2)", "tensor<2x3xi1>");
    returns(
        "blockdiagmat([rowstack([[1, 2], [3, 4]]), rowstack([[5, 6], [7, 8]])])",
        "tensor<4x4xi32>",
    );
    returns("get(w, bandedmat([1, 2], 2)[1, 2])", "tensor<f32>");
    returns(
        "ifelse(bandedmat([1, 2], 2)[1, 2] == 2, z0, 1.0)",
        "tensor<f32>",
    );
    returns("div(bandedmat([1, 2], 2)[1, 2], 2)", "tensor<i32>");
}

#[test]
fn fixed_empty_selections_preserve_their_element_type() {
    returns("filter(fn(_ > 9.0), [1.0, 2.0])", "tensor<0xf32>");
    returns("filter(value -> false, [1, 2])", "tensor<0xi32>");
    returns(
        "filter(value -> true, filter(value -> false, [true]))",
        "tensor<0xi1>",
    );
    returns(
        "selectbins([0.0, 1.0, 2.0], interval(3.0, 4.0), [1, 2])",
        "tensor<0xi32>",
    );
    returns(
        "selectbins([0.0], reals, filter(value -> false, [0.0]))",
        "tensor<0xf32>",
    );
    returns("lengthof(filter(value -> false, [0.0]))", "tensor<i32>");
    returns("indicesof(filter(value -> false, [0.0]))", "tensor<0xi32>");
    returns(
        "partition(filter(x -> false, v), indicesof(filter(x -> false, v)))",
        "tensor<0x0xf32>",
    );
    returns("tile(A, [lengthof(v) - lengthof(v), 2])", "tensor<0x8xf32>");
    returns(
        "scan((state, x) -> state, filter(value -> false, [0.0]), [1.0, 2.0])",
        "tensor<2x0xf32>",
    );
}

#[test]
fn what_has_no_static_shape_refuses_with_its_reason() {
    refuses("onehot(5, 4)", "onehot: index 5 is outside 1..4");
    refuses("onehot(0, 4)", "onehot: index 0 is outside 1..4");
    refuses("onehot(get([5, 1], 1), 4)", "index 5 is outside 1..4");
    refuses(
        "partition([1.0, 2.0, 3.0, 4.0, 5.0, z0], [2, 2])",
        "the group sizes sum to 4, but the vector has length 6",
    );
    refuses("partition(v, [1])", "the group sizes sum to 1");
    returns("partition(v, [lengthof(v)])", "tensor<1x3xf32>");
    refuses(
        "partition(v, lengthof(v) - lengthof(v))",
        "does not split into groups of 0",
    );
    refuses(
        "splitblocks(v, lengthof(v) - lengthof(v))",
        "divisible by its block size",
    );
    refuses(
        "broadcast(n -> tile([1.0, 2.0], n), [1, 2])",
        "statically known integer size",
    );
    refuses(
        "partition([1.0, 2.0, 3.0, 4.0, 5.0, z0], 4)",
        "a vector of length 6 does not split into groups of 4",
    );
    refuses(
        "partition([1.0, 2.0, 3.0, 4.0, 5.0], [2, 3])",
        "ragged array",
    );
    refuses(
        "filter(fn(_ > 1.5), v)",
        "data-dependent number of elements",
    );
    refuses(
        "onehot.([1, 2], 3)",
        "`onehot` under a broadcast has no lowering here",
    );
    refuses("reverse(A)", "`reverse` lowers a vector here");
    refuses(
        "splitblocks([1.0, 2.0, 3.0], 2)",
        "divisible by its block size",
    );
}
