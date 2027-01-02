//! Size-bounded grouping for verified ordered GPU scans.

use crate::{RulePolicy, engine::integer_plan_rows};

const RULES: &str = include_str!("rules/ordered_scan.egg");

/// Choose an ordered block width for an already eligible GPU scalar scan.
/// Callback size includes its distinct syntax nodes, before repeated lowering.
pub fn ordered_scan_width(length: u64, body_nodes: usize) -> u64 {
    ordered_scan_width_with_rules(length, body_nodes, &RulePolicy::default())
}

/// Choose a block width using the caller's egglog rules.
pub fn ordered_scan_width_with_rules(length: u64, body_nodes: usize, rules: &RulePolicy) -> u64 {
    ordered_scalar_width_with_rules(length, body_nodes, 0, rules)
}

/// Count a double-precision transcendental call as two single-precision calls.
pub fn ordered_scalar_width_with_rules(
    length: u64,
    body_nodes: usize,
    math_cost: usize,
    rules: &RulePolicy,
) -> u64 {
    if length < 64 || !(1..=48).contains(&body_nodes) || math_cost > body_nodes * 2 {
        return 4;
    }
    let Ok(length) = i64::try_from(length) else {
        return 4;
    };
    block_width(
        "ordered-scalar-scan",
        &[length, body_nodes as i64, math_cost as i64],
        rules,
    )
    .unwrap_or(4)
}

/// Group a short vector carry only when the extra steps fit the code budget.
pub fn ordered_vector_width_with_rules(length: u64, body_nodes: usize, rules: &RulePolicy) -> u64 {
    if length < 32 || !(1..=512).contains(&body_nodes) {
        return 1;
    }
    let Ok(length) = i64::try_from(length) else {
        return 1;
    };
    block_width("ordered-vector-scan", &[length, body_nodes as i64], rules).unwrap_or(1)
}

fn block_width(kind: &str, args: &[i64], rules: &RulePolicy) -> Option<u64> {
    let plans = integer_plan_rows(
        "ordered_scan.egg",
        RULES,
        "ordered-scan",
        &[(kind, args)],
        "ordered-block-choice",
        rules,
    )?;
    plans
        .iter()
        .filter_map(|plan| match plan.as_slice() {
            [width] => u64::try_from(*width).ok(),
            _ => None,
        })
        .max()
}

/// Use a counter-derived item for a fixed integer sequence in an ordered scan.
/// The caller supplies endpoints of a verified unit-stride sequence.
pub fn plan_ordered_scan_index(
    first: i64,
    last: i64,
    length: u64,
    width: u64,
) -> Option<(i64, i64)> {
    plan_ordered_scan_index_with_rules(first, last, length, width, &RulePolicy::default())
}

/// Plan a counter-derived scan item using the caller's egglog rules.
pub fn plan_ordered_scan_index_with_rules(
    first: i64,
    last: i64,
    length: u64,
    width: u64,
    rules: &RulePolicy,
) -> Option<(i64, i64)> {
    last.checked_sub(first)?.checked_abs()?;
    let length = i64::try_from(length).ok()?;
    let width = i64::try_from(width).ok()?;
    integer_plan_rows(
        "ordered_scan.egg",
        RULES,
        "ordered-scan-index",
        &[
            ("ordered-scan-range", &[length, first, last]),
            ("ordered-scan-width", &[length, width]),
        ],
        "ordered-index-choice",
        rules,
    )?
    .iter()
    .find_map(|plan| match plan.as_slice() {
        [first, last] => Some((*first, *last)),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        RulePolicy, ordered_scalar_width_with_rules, ordered_vector_width_with_rules,
        plan_ordered_scan_index,
    };

    #[test]
    fn scalar_blocks_limit_expensive_calls_and_respect_rule_selection() {
        let width = |length, cost| {
            ordered_scalar_width_with_rules(length, 18, cost, &RulePolicy::default())
        };
        assert_eq!(width(63, 1), 4);
        assert_eq!(width(64, 2), 8);
        assert_eq!(width(512, 0), 16);
        assert_eq!(width(512, 1), 8);
        assert_eq!(width(512, 3), 4);
        let disabled = RulePolicy::new(&["ordered-scan.choose-width"], &[]).unwrap();
        assert_eq!(ordered_scalar_width_with_rules(512, 18, 1, &disabled), 4);
    }

    #[test]
    fn vector_blocks_budget_the_unrolled_tail_and_obey_rule_selection() {
        let width =
            |length, nodes| ordered_vector_width_with_rules(length, nodes, &RulePolicy::default());
        assert_eq!(width(31, 1), 1);
        assert_eq!(width(32, 250), 4);
        assert_eq!(width(33, 250), 2);
        assert_eq!(width(33, 400), 1);
        assert_eq!(width(128, 40), 8);
        let disabled = RulePolicy::new(&["ordered-scan.choose-vector-width"], &[]).unwrap();
        assert_eq!(ordered_vector_width_with_rules(128, 40, &disabled), 1);
    }

    #[test]
    fn range_plan_requires_a_valid_width_and_matching_interval() {
        assert_eq!(plan_ordered_scan_index(2, 500, 499, 4), Some((2, 500)));
        assert_eq!(plan_ordered_scan_index(-2, 32, 35, 4), Some((-2, 32)));
        assert_eq!(plan_ordered_scan_index(32, -2, 35, 4), Some((32, -2)));
        assert_eq!(plan_ordered_scan_index(32, -2, 34, 4), None);
        assert_eq!(plan_ordered_scan_index(2, 500, 499, 1), Some((2, 500)));
        assert_eq!(plan_ordered_scan_index(2, 500, 499, 0), None);
        assert_eq!(plan_ordered_scan_index(2, 500, 500, 4), None);
        assert_eq!(plan_ordered_scan_index(1, 2, 2, 4), None);
        assert_eq!(plan_ordered_scan_index(i64::MIN, i64::MAX, 35, 4), None);
    }
}
