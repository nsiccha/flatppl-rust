//! Log-densities shared by the formula frontend and the determinizer.
use flatppl_core::BuiltinId;
use flatppl_core::MemberId;
use flatppl_core::Module;
use flatppl_core::graph;
use flatppl_core::graph::{member_ref, special_functions_alias};
use flatppl_core::id::{NodeId, Symbol};
use flatppl_core::member::members::SpecialFunctions;
use flatppl_core::node::{Call, CallHead, NamedArg, Node, Scalar};

/// Build the log-density of the sum of Exponential(λ) and Normal(0, σ) at `y`,
/// with `z = (λσ² − y)/(√2·σ)`:
///
/// ```text
/// z < 0:  log λ − log 2 − λy + (λσ)²/2 + log erfc(z)
/// z ≥ 0:  log λ − log 2 − y²/(2σ²)    + log erfcx(z)
/// ```
///
/// Both are `log λ − log 2 − λy + (λσ)²/2 − z² + log erfcx(z)`, since `erfcx(z) =
/// exp(z²)·erfc(z)`. `erfc(z)` underflows for large positive `z` and `erfcx(z)`
/// overflows for large negative `z`, so each side uses the function that stays in
/// range. Each side reads `z` clamped to its own half-line, so the side `ifelse`
/// drops is finite and adds no `NaN` to a gradient. Both functions are §09
/// `special-functions` members, reached through [`special_functions_alias`].
pub fn exponentially_modified_normal_logpdf(
    m: &mut Module,
    rate: NodeId,
    sigma: NodeId,
    y: NodeId,
) -> NodeId {
    let rate_sigma = graph::call(m, BuiltinId::Mul, &[rate, sigma]);
    let center = graph::call(m, BuiltinId::Mul, &[rate_sigma, sigma]);
    let dev = graph::call(m, BuiltinId::Sub, &[center, y]);
    let sqrt2 = real(m, std::f64::consts::SQRT_2);
    let width = graph::call(m, BuiltinId::Mul, &[sqrt2, sigma]);
    let z = graph::call(m, BuiltinId::Divide, &[dev, width]);
    let zero = real(m, 0.0);
    let left = graph::call(m, BuiltinId::Lt, &[z, zero]);
    let z_left = graph::call(m, BuiltinId::Ifelse, &[left, z, zero]);
    let z_right = graph::call(m, BuiltinId::Ifelse, &[left, zero, z]);
    let alias = special_functions_alias(m);

    let half = real(m, 0.5);
    let square = graph::call(m, BuiltinId::Mul, &[rate_sigma, rate_sigma]);
    let shift = graph::call(m, BuiltinId::Mul, &[half, square]);
    let decay = graph::call(m, BuiltinId::Mul, &[rate, y]);
    let exponent = graph::call(m, BuiltinId::Sub, &[shift, decay]);
    let erfc = special_function_call(m, alias, SpecialFunctions::Erfc, z_left);
    let log_erfc = graph::call(m, BuiltinId::Log, &[erfc]);
    let left_tail = graph::call(m, BuiltinId::Add, &[exponent, log_erfc]);

    let y2 = graph::call(m, BuiltinId::Mul, &[y, y]);
    let two = real(m, 2.0);
    let var = graph::call(m, BuiltinId::Mul, &[sigma, sigma]);
    let twice_var = graph::call(m, BuiltinId::Mul, &[two, var]);
    let gauss = graph::call(m, BuiltinId::Divide, &[y2, twice_var]);
    let erfcx = special_function_call(m, alias, SpecialFunctions::Erfcx, z_right);
    let log_erfcx = graph::call(m, BuiltinId::Log, &[erfcx]);
    let right_tail = graph::call(m, BuiltinId::Sub, &[log_erfcx, gauss]);

    let tail = graph::call(m, BuiltinId::Ifelse, &[left, left_tail, right_tail]);
    let log_rate = graph::call(m, BuiltinId::Log, &[rate]);
    let total = graph::call(m, BuiltinId::Add, &[log_rate, tail]);
    let ln2 = real(m, std::f64::consts::LN_2);
    graph::call(m, BuiltinId::Sub, &[total, ln2])
}

/// `alias.member(arg)` for a `special-functions` member.
fn special_function_call(
    m: &mut Module,
    alias: Symbol,
    member: SpecialFunctions,
    arg: NodeId,
) -> NodeId {
    let callee = member_ref(m, alias, MemberId::SpecialFunctions(member));
    m.alloc(Node::Call(Call {
        head: CallHead::User(callee),
        args: vec![arg].into(),
        named: Vec::<NamedArg>::new().into(),
        inputs: None,
    }))
}

/// A real literal node.
fn real(m: &mut Module, v: f64) -> NodeId {
    m.alloc(Node::Lit(Scalar::Real(v)))
}
