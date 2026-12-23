//! `scatter` is linear in `values`: its pullback is the `get` gather with the
//! same selectors, and its pushforward scatters the tangent.

use flatppl_autodiff::{determinize_query, gradient, jvp};
use flatppl_core::Module;
use flatppl_infer::{ModuleBundle, Severity};

fn lower(source: &str) -> Module {
    let mut module = flatppl_syntax::parse(source).unwrap();
    assert_inferred(&mut module);
    determinize_query(&module, &ModuleBundle::new()).unwrap()
}

fn assert_inferred(module: &mut Module) {
    let diagnostics = flatppl_infer::infer(module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
}

fn reparses(text: &str) {
    let mut reparsed = flatppl_syntax::parse(text).unwrap();
    assert_inferred(&mut reparsed);
    flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
}

#[test]
fn the_pullback_gathers_with_the_same_selectors() {
    for (head, gather, selectors) in [
        ("scatter", "_ad_bar_2[", "[2, 4, 2]"),
        ("scatter0", "get0(_ad_bar_2, ", "[1, 3, 1]"),
    ] {
        let module = lower(&format!(
            "x = elementof(cartpow(reals, 3))\nw = [1.0, 2.0, 3.0, 4.0]\n\
             s = {head}(x, 4, {selectors})\ninputs = x\noutputs = sum(s .* s .* w)\n"
        ));
        let text = flatppl_syntax::print(&gradient(&module, &["x"]).unwrap());
        assert!(text.contains(&format!("d_x = {gather}_ad_value")), "{text}");
        assert!(!text.contains("aggregate("), "{text}");
        reparses(&text);
    }
}

#[test]
fn an_all_axis_gathers_its_whole_axis() {
    let module = lower(
        "c = elementof(cartpow(reals, 2))\nW = rowstack([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])\n\
         S = scatter(c, [2, 3], all, 2)\ninputs = c\noutputs = sum(S .* S .* W)\n",
    );
    let text = flatppl_syntax::print(&gradient(&module, &["c"]).unwrap());
    assert!(text.contains("d_c = _ad_bar_2[:, 2]"), "{text}");
    reparses(&text);
}

#[test]
fn the_pushforward_scatters_the_tangent() {
    let module = lower(
        "x = elementof(cartpow(reals, 3))\ns = scatter(x, 4, [2, 4, 2])\n\
         inputs = x\noutputs = sum(s .* s)\n",
    );
    let text = flatppl_syntax::print(&jvp(&module, &["x"]).unwrap());
    assert!(text.contains("scatter(tangent_x, 4, "), "{text}");
    reparses(&text);
}

/// A matrix gather keeps the trailing axis implicit; its transpose names it `all`.
#[test]
fn a_row_gather_scatters_back_with_all() {
    let module = lower(
        "A = elementof(cartpow(reals, [3, 2]))\nB = A[[3, 1, 3]]\n\
         inputs = A\noutputs = sum(B .* B)\n",
    );
    let text = flatppl_syntax::print(&gradient(&module, &["A"]).unwrap());
    assert!(text.contains("scatter("), "{text}");
    assert!(text.contains("[3, 2]"), "{text}");
    assert!(text.contains(", all)"), "{text}");
    reparses(&text);
}
