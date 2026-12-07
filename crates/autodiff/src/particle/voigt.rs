//! Analytic Voigt scores from the Faddeeva equation and wing expansion.

use flatppl_core::BuiltinId;
use flatppl_core::voigt::{FADDEEVA_A, FADDEEVA_L};

use super::{Graph, NodeId, real};

type Pair = [NodeId; 2];

pub(super) fn score(
    g: &mut Graph<'_>,
    mean: NodeId,
    width: NodeId,
    sigma: NodeId,
    x: NodeId,
    slot: usize,
) -> NodeId {
    let delta = op!(g, BuiltinId::Sub, x, mean);
    let half = real(g.module, 0.5);
    let gamma = op!(g, BuiltinId::Mul, half, width);
    let inv_root2 = real(g.module, std::f64::consts::FRAC_1_SQRT_2);
    let x = op!(
        g,
        BuiltinId::Mul,
        inv_root2,
        op!(g, BuiltinId::Divide, delta, sigma)
    );
    let y = op!(
        g,
        BuiltinId::Mul,
        inv_root2,
        op!(g, BuiltinId::Divide, gamma, sigma)
    );
    let eight = real(g.module, 8.0);
    let far = op!(
        g,
        BuiltinId::Gt,
        op!(g, BuiltinId::Max, op!(g, BuiltinId::Abs, x), y),
        eight
    );
    let zero = real(g.module, 0.0);
    let one = real(g.module, 1.0);
    let xx = op!(g, BuiltinId::Ifelse, far, zero, x);
    let yy = op!(g, BuiltinId::Ifelse, far, one, y);
    let central = center(g, xx, yy, sigma, slot);
    let delta = op!(g, BuiltinId::Ifelse, far, delta, eight);
    let gamma = op!(g, BuiltinId::Ifelse, far, gamma, eight);
    let s = op!(g, BuiltinId::Ifelse, far, sigma, one);
    let wing = wing(g, delta, gamma, s, slot);
    let result = op!(g, BuiltinId::Ifelse, far, wing, central);
    match slot {
        0 => op!(g, BuiltinId::Neg, result),
        1 => op!(g, BuiltinId::Mul, half, result),
        _ => result,
    }
}

fn mul(g: &mut Graph<'_>, [a, b]: Pair, [c, d]: Pair) -> Pair {
    [
        op!(
            g,
            BuiltinId::Sub,
            op!(g, BuiltinId::Mul, a, c),
            op!(g, BuiltinId::Mul, b, d)
        ),
        op!(
            g,
            BuiltinId::Add,
            op!(g, BuiltinId::Mul, a, d),
            op!(g, BuiltinId::Mul, b, c)
        ),
    ]
}

fn scaled(g: &mut Graph<'_>, [x, y]: Pair, c: NodeId) -> Pair {
    [op!(g, BuiltinId::Mul, c, x), op!(g, BuiltinId::Mul, c, y)]
}

fn add(g: &mut Graph<'_>, [a, b]: Pair, [c, d]: Pair) -> Pair {
    [op!(g, BuiltinId::Add, a, c), op!(g, BuiltinId::Add, b, d)]
}

fn center(g: &mut Graph<'_>, x: NodeId, y: NodeId, s: NodeId, slot: usize) -> NodeId {
    let two = real(g.module, 2.0);
    let one = real(g.module, 1.0);
    let zero = real(g.module, 0.0);
    let minus_two = real(g.module, -2.0);
    let normal = real(g.module, 1.0 / std::f64::consts::PI.sqrt());
    let small = real(g.module, 0.01);
    let near_axis = op!(g, BuiltinId::Lt, y, small);
    let w_rational = rational(g, x, y, normal);
    // Avoid cancellation in a very narrow Lorentzian wing by starting
    // the Taylor expansion at the exact real value exp(-x²) on the axis.
    let axis_y = op!(g, BuiltinId::Ifelse, near_axis, y, zero);
    let wi = rational(g, x, zero, normal)[1];
    let mut prev = [
        op!(
            g,
            BuiltinId::Exp,
            op!(g, BuiltinId::Neg, op!(g, BuiltinId::Mul, x, x))
        ),
        wi,
    ];
    let ax = op!(g, BuiltinId::Mul, minus_two, x);
    let source = op!(g, BuiltinId::Mul, two, normal);
    let mut coefficient = scaled(g, prev, ax);
    coefficient[1] = op!(g, BuiltinId::Add, coefficient[1], source);
    let step = [zero, axis_y];
    let mut power = step;
    let term = mul(g, coefficient, power);
    let mut series = add(g, prev, term);
    for k in 1..12 {
        let a = scaled(g, coefficient, ax);
        let b = scaled(g, prev, minus_two);
        let total = add(g, a, b);
        let inverse = real(g.module, 1.0 / (k + 1) as f64);
        let next = scaled(g, total, inverse);
        power = mul(g, power, step);
        let term = mul(g, next, power);
        series = add(g, series, term);
        prev = coefficient;
        coefficient = next;
    }
    let w = [
        op!(g, BuiltinId::Ifelse, near_axis, series[0], w_rational[0]),
        op!(g, BuiltinId::Ifelse, near_axis, series[1], w_rational[1]),
    ];
    // w'(z) = -2 z w(z) + 2i/sqrt(pi).
    let zw = mul(g, [x, y], w);
    let derivative = [
        op!(g, BuiltinId::Mul, minus_two, zw[0]),
        op!(
            g,
            BuiltinId::Sub,
            source,
            op!(g, BuiltinId::Mul, two, zw[1])
        ),
    ];
    let result = if slot == 2 {
        let zder = mul(g, [x, y], derivative);
        op!(
            g,
            BuiltinId::Neg,
            op!(
                g,
                BuiltinId::Add,
                one,
                op!(g, BuiltinId::Divide, zder[0], w[0])
            )
        )
    } else {
        let v = if slot == 1 {
            op!(g, BuiltinId::Neg, derivative[1])
        } else {
            derivative[0]
        };
        let factor = real(g.module, std::f64::consts::FRAC_1_SQRT_2);
        op!(
            g,
            BuiltinId::Mul,
            factor,
            op!(g, BuiltinId::Divide, v, w[0])
        )
    };
    op!(g, BuiltinId::Divide, result, s)
}

fn rational(g: &mut Graph<'_>, x: NodeId, y: NodeId, c: NodeId) -> Pair {
    let l = real(g.module, FADDEEVA_L);
    let a = op!(g, BuiltinId::Add, l, y);
    let norm = op!(
        g,
        BuiltinId::Add,
        op!(g, BuiltinId::Mul, a, a),
        op!(g, BuiltinId::Mul, x, x)
    );
    let inverse = [
        op!(g, BuiltinId::Divide, a, norm),
        op!(g, BuiltinId::Divide, x, norm),
    ];
    let twice = real(g.module, 2.0 * FADDEEVA_L);
    let z = scaled(g, inverse, twice);
    let one = real(g.module, 1.0);
    let z = [op!(g, BuiltinId::Sub, z[0], one), z[1]];
    let square = mul(g, inverse, inverse);
    let z4 = mul(g, z, z);
    let z4 = mul(g, z4, z4);
    let zero = real(g.module, 0.0);
    let mut polynomial = [zero, zero];
    // Group Horner into four-term blocks to keep source expression depth
    // bounded while retaining the coefficients used by primal lowering.
    let (chunks, []) = FADDEEVA_A.as_chunks::<4>() else {
        unreachable!("Faddeeva coefficients fill four-term blocks");
    };
    for chunk in chunks {
        let mut block = [zero, zero];
        for &coefficient in chunk {
            block = mul(g, block, z);
            let coefficient = real(g.module, coefficient);
            block[0] = op!(g, BuiltinId::Add, block[0], coefficient);
        }
        polynomial = mul(g, polynomial, z4);
        polynomial = add(g, polynomial, block);
    }
    let poly = mul(g, polynomial, square);
    let two = real(g.module, 2.0);
    let poly = scaled(g, poly, two);
    let direct = scaled(g, inverse, c);
    add(g, poly, direct)
}

fn wing(g: &mut Graph<'_>, delta: NodeId, gamma: NodeId, sigma: NodeId, slot: usize) -> NodeId {
    let two = real(g.module, 2.0);
    let one = real(g.module, 1.0);
    let zero = real(g.module, 0.0);
    let root2 = real(g.module, std::f64::consts::SQRT_2);
    let c = real(g.module, -1.0 / std::f64::consts::PI.sqrt());
    let scale = op!(g, BuiltinId::Max, op!(g, BuiltinId::Abs, delta), gamma);
    let r = op!(g, BuiltinId::Divide, delta, scale);
    let i = op!(g, BuiltinId::Divide, gamma, scale);
    let norm = op!(
        g,
        BuiltinId::Add,
        op!(g, BuiltinId::Mul, r, r),
        op!(g, BuiltinId::Mul, i, i)
    );
    let q = [
        op!(g, BuiltinId::Divide, r, norm),
        op!(g, BuiltinId::Neg, op!(g, BuiltinId::Divide, i, norm)),
    ];
    let a = op!(
        g,
        BuiltinId::Mul,
        root2,
        op!(g, BuiltinId::Divide, sigma, scale)
    );
    let inv_z = scaled(g, q, a);
    let second = mul(g, inv_z, inv_z);
    let mut term = q;
    let mut total = q;
    let minus_one = real(g.module, -1.0);
    let mut derivative = if slot == 2 {
        [zero, zero]
    } else {
        scaled(g, q, minus_one)
    };
    for n in 1..=32 {
        term = mul(g, term, second);
        let factor = real(g.module, n as f64 - 0.5);
        term = scaled(g, term, factor);
        total = add(g, total, term);
        let slope = real(
            g.module,
            if slot == 2 {
                2.0 * n as f64
            } else {
                -2.0 * n as f64 - 1.0
            },
        );
        let contribution = scaled(g, term, slope);
        derivative = add(g, derivative, contribution);
    }
    let base = op!(g, BuiltinId::Mul, c, total[1]);
    let numerator = if slot == 2 {
        op!(
            g,
            BuiltinId::Divide,
            op!(g, BuiltinId::Mul, c, derivative[1]),
            sigma
        )
    } else {
        let derivative = mul(g, derivative, q);
        let component = if slot == 1 {
            derivative[0]
        } else {
            derivative[1]
        };
        op!(
            g,
            BuiltinId::Divide,
            op!(g, BuiltinId::Mul, c, component),
            scale
        )
    };

    // Near the real axis a Gaussian wing can dominate for very small width.
    // On this branch x≤32 and y<0.01 before forming the elementary products.
    let small = real(g.module, 0.01);
    let thirty_two = real(g.module, 32.0);
    let gaussian_branch = op!(
        g,
        BuiltinId::Land,
        op!(g, BuiltinId::Lt, i, op!(g, BuiltinId::Mul, a, small)),
        op!(
            g,
            BuiltinId::Lt,
            op!(g, BuiltinId::Abs, r),
            op!(g, BuiltinId::Mul, a, thirty_two)
        )
    );
    let r = op!(g, BuiltinId::Ifelse, gaussian_branch, r, zero);
    let i = op!(g, BuiltinId::Ifelse, gaussian_branch, i, zero);
    let a = op!(g, BuiltinId::Ifelse, gaussian_branch, a, one);
    let x = op!(g, BuiltinId::Divide, r, a);
    let y = op!(g, BuiltinId::Divide, i, a);
    let x2 = op!(g, BuiltinId::Mul, x, x);
    let y2 = op!(g, BuiltinId::Mul, y, y);
    let exponent = op!(g, BuiltinId::Sub, y2, x2);
    let phase = op!(g, BuiltinId::Mul, two, op!(g, BuiltinId::Mul, x, y));
    let exp = op!(
        g,
        BuiltinId::Divide,
        op!(
            g,
            BuiltinId::Ifelse,
            gaussian_branch,
            op!(g, BuiltinId::Exp, exponent),
            zero
        ),
        a
    );
    let cosine = op!(g, BuiltinId::Cos, phase);
    let sine = op!(g, BuiltinId::Sin, phase);
    let correction = op!(g, BuiltinId::Mul, exp, cosine);
    let gaussian = match slot {
        2 => op!(
            g,
            BuiltinId::Add,
            op!(
                g,
                BuiltinId::Mul,
                op!(
                    g,
                    BuiltinId::Sub,
                    op!(g, BuiltinId::Mul, two, op!(g, BuiltinId::Neg, exponent)),
                    one
                ),
                cosine
            ),
            op!(g, BuiltinId::Mul, op!(g, BuiltinId::Mul, two, phase), sine)
        ),
        1 => op!(
            g,
            BuiltinId::Mul,
            root2,
            op!(
                g,
                BuiltinId::Sub,
                op!(g, BuiltinId::Mul, y, cosine),
                op!(g, BuiltinId::Mul, x, sine)
            )
        ),
        _ => op!(
            g,
            BuiltinId::Neg,
            op!(
                g,
                BuiltinId::Mul,
                root2,
                op!(
                    g,
                    BuiltinId::Add,
                    op!(g, BuiltinId::Mul, x, cosine),
                    op!(g, BuiltinId::Mul, y, sine)
                )
            )
        ),
    };
    let corrected = op!(
        g,
        BuiltinId::Divide,
        op!(g, BuiltinId::Mul, exp, gaussian),
        sigma
    );
    op!(
        g,
        BuiltinId::Divide,
        op!(g, BuiltinId::Add, numerator, corrected),
        op!(g, BuiltinId::Add, base, correction)
    )
}
