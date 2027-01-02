//! A checked runtime partition shared by portable family summaries.

use super::grouped::{fixed_indices, gather_parts};
use super::grouped_moments::{Groups, MAX_ROWS};
use super::{Expr, Factor, Reducer, map, materialize, op, resolve};
use flatppl_core::{Dim, Module, NodeId, ScalarType, Symbol, Type};

pub(super) fn size(m: &Module, id: NodeId, kind: ScalarType) -> Option<u32> {
    match m.type_of(id)? {
        Type::Array { shape, elem } if **elem == Type::Scalar(kind) => match **shape {
            [Dim::Static(n)] => Some(n),
            _ => None,
        },
        _ => None,
    }
}

/// Zip the points and parameters directly. Source AD recognizes the mapped
/// density without expanding one callback (and gather) per group.
pub(super) fn anchors(
    r: &Reducer,
    m: &mut Module,
    f: &Factor,
    parameters: &[(Symbol, Expr)],
    points: Expr,
) -> Expr {
    let locals = parameters
        .iter()
        .enumerate()
        .map(|(i, (name, _))| (*name, materialize(m, Expr::Held(i))))
        .collect::<Vec<_>>();
    let body = r.anchor(m, f, &locals, Expr::Local);
    Expr::Cells(
        Box::new(body),
        Box::new(points),
        parameters.iter().map(|(_, x)| x.clone()).collect(),
    )
}

pub(super) fn column(matrix: &Expr, index: i64) -> Expr {
    op(
        "get",
        [matrix.clone(), Expr::Constant("all"), Expr::Integer(index)],
    )
}

pub(super) struct Partition {
    pub parameters: Vec<(Symbol, NodeId, bool)>,
    pub labels: Groups,
    pub count: u32,
}

impl Partition {
    pub fn new(m: &Module, f: &Factor, r: &Reducer, kind: ScalarType) -> Option<Self> {
        let count = size(m, f.observed, kind)?;
        if count == 0 || !r.data_only(m, f.observed) {
            return None;
        }
        let mut partition = None;
        let mut parameters = Vec::new();
        for &(name, value) in &f.parameters {
            if let Some(value) = r.scalar(m, value) {
                parameters.push((name, value, false));
                continue;
            }
            let (array, indices, origin) = gather_parts(m, value, r)?;
            let groups = size(m, array, ScalarType::Real)?;
            let indices = resolve(m, indices, &r.boundary);
            if partition.is_some_and(|(previous, base, extent)| {
                base != origin
                    || extent != groups
                    || r.data_key(m, previous) != r.data_key(m, indices)
            }) || size(m, indices, ScalarType::Integer)? != count
                || !r.data_only(m, indices)
                || fixed_indices(m, indices, r).is_some()
            {
                return None;
            }
            partition = Some((indices, origin, groups));
            parameters.push((name, array, true));
        }
        let (indices, origin, groups) = partition?;
        // Preserve small partitions with unused levels. Larger summaries
        // should shrink the row axis and keep integer counts representable.
        if groups == 0
            || (groups > 64 && groups >= count)
            || count > i32::MAX as u32
            || (!matches!(m.resolve(f.constructor), "Bernoulli" | "Binomial") && count > MAX_ROWS)
        {
            return None;
        }
        Some(Self {
            parameters,
            labels: Groups {
                groups,
                indices,
                origin,
            },
            count,
        })
    }

    pub fn keys(&self, m: &mut Module, observed: NodeId) -> [NodeId; 4] {
        let [indices, size, base] = self.labels.key(m);
        [observed, indices, size, base]
    }

    pub fn counts(&self, r: &mut Reducer, m: &mut Module) -> Expr {
        self.labels.counts(m, r, self.count)
    }

    /// One heavily populated bin can lose most of the low bits of an f32
    /// scatter. Sum partial bins with a tree reduction. A block has at least
    /// as many rows as groups, so there are at most N + G partials.
    pub fn sum(&self, values: Expr) -> Expr {
        let block = self.labels.groups.max(128);
        let chunks = self.count.div_ceil(block);
        if chunks == 1 {
            return self.labels.sum(values);
        }
        let rows = op("indicesof0", [Expr::Node(self.labels.indices)]);
        let chunk = map("div", [rows, Expr::Integer(block.into())]);
        let partials = self.scatter_bins(chunks, chunk, values);
        map(
            "sum",
            [op("partition", [partials, Expr::Integer(chunks.into())])],
        )
    }

    pub fn outcomes(&self, width: u32, outcomes: Expr) -> Expr {
        self.scatter_bins(
            width,
            outcomes,
            op("fill", [Expr::Integer(1), Expr::Integer(self.count.into())]),
        )
    }

    /// Check the original selectors before encoding (group, outcome) pairs.
    /// A failed gather must not wrap into an adjacent, valid bin.
    fn scatter_bins(&self, width: u32, outcomes: Expr, values: Expr) -> Expr {
        let indices = self.labels.rows(op("indicesof0", [self.axes()]));
        let bins = i64::from(self.labels.groups) * i64::from(width);
        let code = map(
            "add",
            [map("mul", [indices, Expr::Integer(width.into())]), outcomes],
        );
        op("scatter0", [values, Expr::Integer(bins), code])
    }

    pub fn axes(&self) -> Expr {
        op(
            "indicesof",
            [op(
                "fill",
                [
                    Expr::Integer(0),
                    Expr::Integer(i64::from(self.labels.groups)),
                ],
            )],
        )
    }
}
