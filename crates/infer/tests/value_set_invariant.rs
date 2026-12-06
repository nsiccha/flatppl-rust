//! The spec-§11 value-set refinement invariant, enforced as a regression guard.
//!
//! §11: a value-typed node's value-set is "a sound statically inferred set
//! containing the node's possible values … a subset of the type's natural
//! extent, defaulting to that extent when nothing tighter is known." So
//! `natural_of` (in `flatppl-core`) is THE canonical type→value-set mapping, and
//! every producer (`elementof`, `cartprod`, `load_data`, `iid`, `softmax`, …)
//! must only *refine* it. trace.rs makes `natural_of` the single fallback
//! chokepoint, but nothing checked that producers actually stay refinements —
//! and that is exactly the gap that let the tuple / table value-sets drift.
//!
//! This guard asserts `valueset ⊆ natural_of(type)` for every value-typed
//! binding across a corpus chosen to exercise the producers most prone to drift.
//! A producer that disagrees with the natural extent (as `load_data` did with
//! the pre-fix `natural_of(Table)`) fails here.

use flatppl_core::{Type, ValueSet};
use flatppl_infer::infer;

#[test]
fn interval_support_reads_predefined_and_named_scalar_bounds() {
    let mut module = flatppl_syntax::parse(
        "lo=-pi\nhi=pi\nalias=hi\na=Uniform(interval(-pi,pi))\nb=Uniform(interval(lo,alias))",
    )
    .unwrap();
    let _ = infer(&mut module);
    for name in ["a", "b"] {
        let binding = module
            .binding_by_name(module.symbol(name).unwrap())
            .unwrap();
        assert_eq!(
            module.valueset_of(module.binding(binding).rhs),
            Some(&ValueSet::Interval(
                -std::f64::consts::PI,
                std::f64::consts::PI
            ))
        );
    }
}

fn check_invariant(src: &str) {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let _ = infer(&mut m);
    let ids: Vec<_> = m.bindings().map(|(id, _)| id).collect();
    for id in ids {
        let name = m.resolve(m.binding(id).name).to_string();
        let node = m.binding(id).rhs;
        let (Some(ty), Some(vs)) = (m.type_of(node), m.valueset_of(node)) else {
            continue;
        };
        let natural = ValueSet::natural_of(ty);
        // A claim only exists for a value-typed node (natural extent known) with
        // a concrete value-set.
        if matches!(natural, ValueSet::Unknown)
            || matches!(vs, ValueSet::Deferred | ValueSet::Unknown)
        {
            continue;
        }
        let vs_s = m.display_valueset(vs);
        let nat_s = m.display_valueset(&natural);
        assert!(
            vs.subset_of(&natural),
            "binding `{name}`: value-set `{vs_s}` is not a subset of the type's natural \
             extent `{nat_s}` — a producer has drifted from `natural_of` (spec §11)"
        );
    }
}

/// Every producer's value-set is a refinement of the type's natural extent.
#[test]
fn value_sets_are_refinements_of_natural_extent() {
    for src in [
        // refinements tighter than the type's natural extent
        "x = elementof(posreals)",
        "v = elementof(cartpow(reals, 3))",
        "s = elementof(stdsimplex(4))",
        "o = elementof(ordered(4))",
        "zs = elementof(zerosum(4))",
        "cc = elementof(corrcholesky(3))",
        "lc ~ LKJCholesky(3, 2.0)",
        "w = [0.2, 0.3, 0.5]\nsm = softmax(w)",
        // positional cartprod: CartProd value-set vs an array type (CartPow nat)
        "p = elementof(cartprod(reals, integers))",
        // all-vector cartprod: members `cat`, so blocks concatenate into a flat
        // 5-vector (spec §03) — its CartProd([cartpow 2, cartpow 3]) value-set
        // must still prove ⊆ cartpow(reals, 5) (block lengths sum, not count)
        "pv = elementof(cartprod(cartpow(reals, 2), cartpow(reals, 3)))",
        // heterogeneous block element sets: reals ++ integers, still a real vec
        "ph = elementof(cartprod(cartpow(reals, 2), cartpow(integers, 3)))",
        // keyword cartprod / records
        "r = elementof(cartprod(a = reals, b = posreals))",
        "rec = record(a = 1.0, b = record(c = 2))",
        // tables (natural fallback) + load_data (a producer whose value-set must
        // agree with natural_of(Table) — the drift the §03 fix removed)
        "t = table(a = [1.0, 2.0], b = [3, 4])",
        "tn = table(id = [1, 2], hits = table(x = [1.0, 2.0]))",
        "ld = load_data(source = \"d.csv\", valueset = cartprod(a = reals, b = posreals))",
        "lc = load_data(source = \"d.csv\", valueset = cartpow(posreals, 3))",
        // The TABLE producer: a power of a record set now types as `Table`, so its
        // value-set must still prove ⊆ natural_of(Table) = cartpow(record, nrows).
        // This is the exact drift the guard exists to catch, on every construct
        // that can declare the set.
        "lt = load_data(source = \"d.csv\", valueset = cartpow(cartprod(a = reals, b = posreals), 4))",
        "et = elementof(cartpow(cartprod(a = reals, b = posreals), 4))",
        "xt = external(cartpow(cartprod(a = reals, b = posreals), 4))",
        // An array-valued column under the row axis (§03: "a vector column's
        // elements may themselves be arrays").
        "lv = load_data(source = \"d.csv\", valueset = cartpow(cartprod(a = cartpow(reals, 3), b = reals), 4))",
        // measures: the support is a refinement of the domain extent
        "m = truncate(Normal(mu = 0.0, sigma = 1.0), interval(0.0, 1.0))",
        "obs = iid(Normal(mu = 0.0, sigma = 1.0), 5)",
    ] {
        check_invariant(src);
    }
}

/// spec §03 "Cartesian power": `cartpow(S, size)` REQUIRES the size — 1-arg
/// `cartpow(S)` is invalid. The type arm already rejects it (`Type::Failed`,
/// `infer/src/ops.rs`'s `cartpow` arm); `set_call_valueset` must agree rather
/// than leniently default the missing size to `%dynamic` and synthesize a
/// plausible `CartPow(_, Dynamic)` value-set for an ill-formed call.
/// `cartpow(S, size)` (2-arg) is unaffected.
#[test]
fn cartpow_one_arg_fails_type_and_valueset_consistently() {
    let mut bad = flatppl_syntax::parse("s = cartpow(reals)").unwrap();
    let _ = infer(&mut bad);
    let rhs = bad.binding(bad.bindings().next().unwrap().0).rhs;
    assert!(
        matches!(bad.type_of(rhs), Some(Type::Failed(_))),
        "1-arg cartpow must fail the type arm (spec §03 requires the size), got {:?}",
        bad.type_of(rhs)
    );
    assert_eq!(
        bad.valueset_of(rhs),
        Some(&ValueSet::Unknown),
        "1-arg cartpow's value-set must not default to a plausible CartPow(_, Dynamic) for \
         an ill-formed call, got {:?}",
        bad.valueset_of(rhs)
    );

    let mut ok = flatppl_syntax::parse("s = cartpow(reals, 3)").unwrap();
    let _ = infer(&mut ok);
    let rhs_ok = ok.binding(ok.bindings().next().unwrap().0).rhs;
    assert!(
        !matches!(ok.type_of(rhs_ok), Some(Type::Failed(_))),
        "cartpow(reals, 3) must type-check, got {:?}",
        ok.type_of(rhs_ok)
    );
    assert!(
        matches!(ok.valueset_of(rhs_ok), Some(ValueSet::CartPow(_, _))),
        "cartpow(reals, 3) must still yield a concrete CartPow value-set, got {:?}",
        ok.valueset_of(rhs_ok)
    );
}

/// `Lebesgue`/`Counting` accept their `support` set either positionally or by
/// the documented `support =` keyword (spec §06 "Fundamental measures" table:
/// parameter name `support`). Sibling of the `%mass` fix in PR #159 —
/// `call_valueset`'s Lebesgue/Counting arm read `args.first()` only, so the
/// keyword spelling's nested `.valueset()` query degraded to `%unknown` while
/// the positional spelling resolved fine.
#[test]
fn lebesgue_counting_keyword_support_valueset_matches_positional() {
    let src = "p_reals = Lebesgue(reals)\n\
               k_reals = Lebesgue(support = reals)\n\
               p_unit = Lebesgue(interval(0.0, 1.0))\n\
               k_unit = Lebesgue(support = interval(0.0, 1.0))\n\
               p_counting = Counting(integers)\n\
               k_counting = Counting(support = integers)";
    let mut m = flatppl_syntax::parse(src).unwrap();
    let _ = infer(&mut m);

    let vset = |m: &flatppl_core::Module, name: &str| -> ValueSet {
        let rhs = m
            .bindings()
            .find(|(_, b)| m.resolve(b.name) == name)
            .unwrap_or_else(|| panic!("binding {name} not found"))
            .1
            .rhs;
        m.valueset_of(rhs)
            .cloned()
            .unwrap_or_else(|| panic!("binding {name} has no value-set"))
    };

    let p_reals = vset(&m, "p_reals");
    let k_reals = vset(&m, "k_reals");
    assert_ne!(
        k_reals,
        ValueSet::Unknown,
        "Lebesgue(support = reals) must not degrade to %unknown"
    );
    assert_eq!(
        k_reals, p_reals,
        "Lebesgue(support = reals) must match the positional spelling's value-set"
    );

    let p_unit = vset(&m, "p_unit");
    let k_unit = vset(&m, "k_unit");
    assert_ne!(
        k_unit,
        ValueSet::Unknown,
        "Lebesgue(support = interval(0.0, 1.0)) must not degrade to %unknown"
    );
    assert_eq!(
        k_unit, p_unit,
        "Lebesgue(support = interval(0.0, 1.0)) must match the positional spelling's value-set"
    );

    let p_counting = vset(&m, "p_counting");
    let k_counting = vset(&m, "k_counting");
    assert_ne!(
        k_counting,
        ValueSet::Unknown,
        "Counting(support = integers) must not degrade to %unknown"
    );
    assert_eq!(
        k_counting, p_counting,
        "Counting(support = integers) must match the positional spelling's value-set"
    );
}
