//! Reuse a thin QR for changing observations. Project the actual residual
//! after centering, avoiding subtraction of nearly equal squared norms.
use super::{Expr, Module, column_scales, dot, get, map, num, op, safe_scales, setup, vector};

// Subtract a value in the intercept direction before estimating a reference.
// Otherwise a large constant offset leaks into every slope through Qᵀy.
pub(super) fn shift(m: &mut Module, columns: &[Expr], response: Expr) -> Expr {
    let ones = vector(
        columns
            .iter()
            .map(|x| op("lall", [map("iszero", [map("sub", [x.clone(), num(1.)])])])),
    );
    let mask = super::named(m, map("ifelse", [ones, num(1.), num(0.)]), super::SHARED);
    // Duplicate intercepts still need just one shift.
    let first = map(
        "iszero",
        [map("sub", [op("cumsum", [mask.clone()]), num(1.)])],
    );
    let intercept = super::named(m, map("ifelse", [first, mask, num(0.)]), super::DESIGN);
    setup(m, map("mul", [intercept, get(response, 0)]))
}

pub(super) struct DesignQr {
    q: Expr,
    r: Expr,
    scales: Expr,
    root_n: Expr,
    p: usize,
}

impl DesignQr {
    pub(super) fn new(m: &mut Module, columns: &[Expr], count: usize) -> Self {
        let p = columns.len();
        let scales = super::named(m, safe_scales(column_scales(columns)), super::DESIGN);
        let normalized = vector(
            columns
                .iter()
                .cloned()
                .enumerate()
                .map(|(j, x)| map("divide", [x, get(scales.clone(), j)])),
        );
        let root_n = op("sqrt", [num(count as f64)]);
        let matrix = map("divide", [op("colstack", [normalized]), root_n.clone()]);
        let qr = super::named(m, op("qr", [matrix]), super::SHARED);
        let q = super::named(m, op("get", [qr.clone(), Expr::Text("Q")]), super::DESIGN);
        let r = super::named(m, op("get", [qr, Expr::Text("R")]), super::DESIGN);
        Self {
            q,
            r,
            scales,
            root_n,
            p,
        }
    }

    pub(super) fn scales(&self, m: &mut Module, y: Expr) -> Expr {
        let scale = safe_scales(column_scales(&[y]));
        setup(m, op("cat", [self.scales.clone(), scale]))
    }

    pub(super) fn augment(&self, m: &mut Module, y: Expr, scales: Expr, residual: bool) -> Expr {
        let y = map("divide", [y, get(scales, self.p)]);
        let y = setup(m, map("divide", [y, self.root_n.clone()]));
        let projected = setup(m, op("mul", [op("transpose", [self.q.clone()]), y.clone()]));
        let remainder = if residual {
            let prediction = op("mul", [self.q.clone(), projected.clone()]);
            let error = setup(m, op("sub", [y, prediction]));
            op("sqrt", [dot(error.clone(), error)])
        } else {
            // The reference solve reads only the first p rows.
            num(0.)
        };
        let last = op("cat", [projected, vector([remainder])]);
        let columns = (0..self.p).map(|j| {
            let col = op(
                "get",
                [
                    self.r.clone(),
                    Expr::Constant("all"),
                    Expr::Integer(j as i64 + 1),
                ],
            );
            op("cat", [col, vector([num(0.)])])
        });
        setup(m, op("colstack", [vector(columns.chain([last]))]))
    }
}
