use flatppl_core::BuiltinId;
use flatppl_core::DistId;
use flatppl_core::graph;
use flatppl_core::{Call, ConstRef, Module, NodeId};

use crate::{Boundary, Key};

pub(super) fn args(
    module: &Module,
    query: &Boundary,
    call: &Call,
    op: Option<BuiltinId>,
) -> Option<(&'static str, Vec<NodeId>)> {
    let &[kernel, parameters, value] = call.args.as_ref() else {
        return None;
    };
    if !call.named.is_empty() {
        return None;
    }
    let Some(ConstRef::Builtin(kernel)) = module.const_ref(kernel) else {
        return None;
    };
    let normal = &["mu", "sigma"][..];
    let cauchy = &["location", "scale"][..];
    let (rule, fields): (&str, &[&str]) = match (op?, kernel) {
        (BuiltinId::BuiltinTouniform, BuiltinId::Dist(DistId::Normal)) => ("Normal CDF", normal),
        (BuiltinId::BuiltinTouniform, BuiltinId::Dist(DistId::Cauchy)) => ("Cauchy CDF", cauchy),
        (BuiltinId::BuiltinTouniform, BuiltinId::Dist(DistId::Exponential)) => {
            ("Exponential CDF", &["rate"])
        }
        (BuiltinId::BuiltinTouniform, BuiltinId::Dist(DistId::Logistic)) => {
            ("Logistic CDF", &["mu", "s"])
        }
        (BuiltinId::BuiltinTouniform, BuiltinId::Dist(DistId::LogNormal)) => {
            ("LogNormal CDF", normal)
        }
        (BuiltinId::BuiltinTonormal, BuiltinId::Dist(DistId::LogNormal)) => {
            ("LogNormal to normal", normal)
        }
        (BuiltinId::BuiltinFromnormal, BuiltinId::Dist(DistId::LogNormal)) => {
            ("LogNormal from normal", normal)
        }
        (BuiltinId::BuiltinTonormal, BuiltinId::Dist(DistId::Normal)) => {
            ("Normal to normal", normal)
        }
        (BuiltinId::BuiltinFromnormal, BuiltinId::Dist(DistId::Normal)) => {
            ("Normal from normal", normal)
        }
        (BuiltinId::BuiltinFromnormal, BuiltinId::Dist(DistId::Gamma)) => {
            ("Gamma from normal", &["shape", "rate"])
        }
        (BuiltinId::BuiltinFromnormal, BuiltinId::Dist(DistId::Beta)) => {
            ("Beta from normal", &["alpha", "beta"])
        }
        (BuiltinId::BuiltinFromnormal, BuiltinId::Dist(DistId::Cauchy)) => {
            ("Cauchy from normal", cauchy)
        }
        (BuiltinId::BuiltinFromnormal, BuiltinId::Dist(DistId::Logistic)) => {
            ("Logistic from normal", &["mu", "s"])
        }
        (BuiltinId::BuiltinFromuniform, BuiltinId::Dist(DistId::Beta)) => {
            ("Beta quantile", &["alpha", "beta"])
        }
        (BuiltinId::BuiltinFromuniform, BuiltinId::Dist(DistId::Cauchy)) => {
            ("Cauchy quantile", cauchy)
        }
        (BuiltinId::BuiltinFromuniform, BuiltinId::Dist(DistId::Exponential)) => {
            ("Exponential quantile", &["rate"])
        }
        (BuiltinId::BuiltinFromuniform, BuiltinId::Dist(DistId::Logistic)) => {
            ("Logistic quantile", &["mu", "s"])
        }
        _ => return None,
    };
    let Key::Node(parameters) = query.key(module, parameters).ok()? else {
        return None;
    };
    let record = graph::expect_call(module, parameters, BuiltinId::Record)?;
    let mut args = fields
        .iter()
        .map(|name| {
            record
                .named
                .iter()
                .find(|arg| module.resolve(arg.name) == *name)
                .map(|arg| arg.value)
        })
        .collect::<Option<Vec<_>>>()?;
    args.push(value);
    Some((rule, args))
}
