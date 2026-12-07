//! Scores of normalized §09 particle-physics densities.

use flatppl_core::BuiltinId;
use flatppl_core::graph;
use flatppl_core::{Module, NodeId};

use crate::{Emitter, Step, callbacks, real, rules::special_call, tensor};
use flatppl_core::member::members::SpecialFunctions;

// Evaluate child expressions before borrowing the graph builder.
macro_rules! op {
    ($graph:ident, $head:path, $($arg:expr),+ $(,)?) => {{
        let args = [$($arg),+];
        $graph.call($head, &args)
    }};
}

mod argus;
mod voigt;

struct Graph<'a> {
    module: &'a mut Module,
    pointwise: bool,
}

impl Graph<'_> {
    fn call(&mut self, head: BuiltinId, args: &[NodeId]) -> NodeId {
        if self.pointwise {
            tensor::broadcast(self.module, head, args)
        } else {
            graph::call(self.module, head, args)
        }
    }
}

pub(super) fn partial(emitter: &mut Emitter, step: &Step<'_>, slot: usize) -> Option<NodeId> {
    let args: Vec<_> = step.args.iter().map(|&arg| emitter.primal(arg)).collect();
    let pointwise = step.pointwise(&emitter.module);
    if let ("Argus log density", &[m, c, p, x]) = (step.op, args.as_slice())
        && pointwise
        && matches!(slot, 1 | 2)
    {
        let module = &mut emitter.module;
        let mut entries = Vec::new();
        let m_cell = callbacks::callback_input(module, "argus_endpoint", &mut entries);
        let c_cell = callbacks::callback_input(module, "argus_slope", &mut entries);
        let p_cell = callbacks::callback_input(module, "argus_power", &mut entries);
        let x_cell = callbacks::callback_input(module, "argus_observation", &mut entries);
        let cell = argus(
            &mut Graph {
                module,
                pointwise: false,
            },
            m_cell,
            c_cell,
            p_cell,
            x_cell,
            slot,
        );
        let f = callbacks::reify(module, cell, entries);
        return Some(graph::call(module, BuiltinId::Broadcast, &[f, m, c, p, x]));
    }
    let g = &mut Graph {
        module: &mut emitter.module,
        pointwise,
    };
    match (step.op, args.as_slice()) {
        ("Voigtian log density", &[mean, width, sigma, x]) => {
            Some(voigt::score(g, mean, width, sigma, x, slot))
        }

        ("Landau log density", &[loc, scale, x]) => Some(landau(g, loc, scale, x, slot)),

        ("Argus log density", &[m, c, p, x]) => Some(argus(g, m, c, p, x, slot)),
        ("BifurcatedNormal log density", &[m, sl, sr, x]) => {
            Some(bifurcated(g, m, [sl, sr], x, slot))
        }
        ("RelativisticBreitWigner log density", &[m, w, x]) => Some(breit_wigner(g, m, w, x, slot)),
        ("CrystalBall log density", &[m, s, a, n, x]) => Some(crystal(g, m, [s, a, n], x, slot)),
        ("DoubleSidedCrystalBall log density", &[m, sl, sr, al, ar, nl, nr, x]) => {
            Some(double_crystal(g, m, [[sl, al, nl], [sr, ar, nr]], x, slot))
        }
        _ => None,
    }
}

fn bifurcated(g: &mut Graph<'_>, m: NodeId, widths: [NodeId; 2], x: NodeId, slot: usize) -> NodeId {
    let [sl, sr] = widths;
    let left = op!(g, BuiltinId::Lt, x, m);
    let width = op!(g, BuiltinId::Ifelse, left, sl, sr);
    let t = op!(g, BuiltinId::Divide, op!(g, BuiltinId::Sub, x, m), width);
    let mean = op!(g, BuiltinId::Divide, t, width);
    match slot {
        0 => mean,
        3 => op!(g, BuiltinId::Neg, mean),
        1 | 2 => {
            let one = real(g.module, 1.0);
            let zero = real(g.module, 0.0);
            let local = op!(g, BuiltinId::Mul, t, mean);
            let local = if slot == 1 {
                op!(g, BuiltinId::Ifelse, left, local, zero)
            } else {
                op!(g, BuiltinId::Ifelse, left, zero, local)
            };
            op!(
                g,
                BuiltinId::Sub,
                local,
                op!(g, BuiltinId::Divide, one, op!(g, BuiltinId::Add, sl, sr))
            )
        }
        _ => unreachable!("bifurcated score coordinate"),
    }
}

fn breit_wigner(g: &mut Graph<'_>, m: NodeId, w: NodeId, x: NodeId, slot: usize) -> NodeId {
    let zero = real(g.module, 0.0);
    let one = real(g.module, 1.0);
    let two = real(g.module, 2.0);
    let valid = op!(g, BuiltinId::Gt, x, zero);
    let x = op!(g, BuiltinId::Ifelse, valid, x, m);
    let offset = op!(
        g,
        BuiltinId::Mul,
        op!(g, BuiltinId::Sub, x, m),
        op!(g, BuiltinId::Add, x, m)
    );
    let mw = op!(g, BuiltinId::Mul, m, w);
    let r = hypot(g, offset, mw);
    let fit = op!(g, BuiltinId::Divide, offset, r);
    let tail = op!(g, BuiltinId::Divide, mw, r);
    let tail2 = op!(g, BuiltinId::Mul, tail, tail);
    let four = real(g.module, 4.0);
    let score = match slot {
        2 => op!(
            g,
            BuiltinId::Neg,
            op!(
                g,
                BuiltinId::Mul,
                four,
                op!(g, BuiltinId::Mul, fit, op!(g, BuiltinId::Divide, x, r))
            )
        ),
        0 | 1 => {
            // Write the normalization using h=hypot(m,w), so gamma=m*h.
            // log(1/M) = const + 3/2 log(m) + log(w) + log(h)
            //            - 1/2 log(m+h).
            let h = hypot(g, m, w);
            let parameter = if slot == 0 { m } else { w };
            let dh = op!(g, BuiltinId::Divide, parameter, h);
            let correction = if slot == 0 {
                op!(g, BuiltinId::Add, one, dh)
            } else {
                dh
            };
            let correction = op!(
                g,
                BuiltinId::Divide,
                correction,
                op!(g, BuiltinId::Mul, two, op!(g, BuiltinId::Add, m, h))
            );
            let log_h = op!(g, BuiltinId::Divide, dh, h);
            let direct = real(g.module, if slot == 0 { 1.5 } else { 1.0 });
            let normalizer = op!(
                g,
                BuiltinId::Sub,
                op!(
                    g,
                    BuiltinId::Add,
                    op!(g, BuiltinId::Divide, direct, parameter),
                    log_h
                ),
                correction
            );
            let scale = op!(
                g,
                BuiltinId::Divide,
                op!(g, BuiltinId::Mul, two, tail2),
                parameter
            );
            let offset = if slot == 0 {
                op!(
                    g,
                    BuiltinId::Mul,
                    four,
                    op!(g, BuiltinId::Mul, fit, op!(g, BuiltinId::Divide, m, r))
                )
            } else {
                zero
            };
            op!(
                g,
                BuiltinId::Sub,
                op!(g, BuiltinId::Add, normalizer, offset),
                scale
            )
        }
        _ => unreachable!("Breit-Wigner score coordinate"),
    };
    op!(g, BuiltinId::Ifelse, valid, score, zero)
}

// The unnormalized side score at distance u. The tail is written as
// exp(-a²/2) * (1+a*(u-a)/n)^(-n), continuous with the Gaussian at u=a.
fn crystal_local(g: &mut Graph<'_>, u: NodeId, a: NodeId, n: NodeId, slot: usize) -> NodeId {
    let zero = real(g.module, 0.0);
    let one = real(g.module, 1.0);
    let tail = op!(g, BuiltinId::Gt, u, a);
    let gap = op!(g, BuiltinId::Max, zero, op!(g, BuiltinId::Sub, u, a));
    let z = op!(g, BuiltinId::Mul, op!(g, BuiltinId::Divide, a, n), gap);
    let denominator = op!(g, BuiltinId::Add, one, z);
    let local = match slot {
        0 => op!(g, BuiltinId::Neg, op!(g, BuiltinId::Divide, a, denominator)),
        1 => {
            // -a - (u-2a)/denominator; use gap to avoid forming 2a.
            op!(
                g,
                BuiltinId::Sub,
                op!(
                    g,
                    BuiltinId::Divide,
                    op!(g, BuiltinId::Sub, a, gap),
                    denominator
                ),
                a
            )
        }
        2 => op!(
            g,
            BuiltinId::Sub,
            op!(g, BuiltinId::Divide, z, denominator),
            op!(g, BuiltinId::Log1p, z)
        ),
        _ => unreachable!("Crystal Ball side score coordinate"),
    };
    let core = if slot == 0 {
        op!(g, BuiltinId::Neg, u)
    } else {
        zero
    };
    op!(g, BuiltinId::Ifelse, tail, local, core)
}

// Half a Gaussian core plus the matching integrated power tail.
fn crystal_area(g: &mut Graph<'_>, a: NodeId, n: NodeId, slot: usize) -> NodeId {
    let half = real(g.module, -0.5);
    let one = real(g.module, 1.0);
    let e = op!(
        g,
        BuiltinId::Exp,
        op!(g, BuiltinId::Mul, half, op!(g, BuiltinId::Mul, a, a))
    );
    let n1 = op!(g, BuiltinId::Sub, n, one);
    let tail = op!(
        g,
        BuiltinId::Mul,
        op!(g, BuiltinId::Divide, e, a),
        op!(g, BuiltinId::Divide, n, n1)
    );
    match slot {
        0 => {
            let root2 = real(g.module, std::f64::consts::SQRT_2);
            let factor = real(g.module, (std::f64::consts::PI / 2.0).sqrt());
            let t = op!(g, BuiltinId::Divide, a, root2);
            let erf = special_call(g.module, SpecialFunctions::Erf, vec![t], g.pointwise);
            op!(g, BuiltinId::Add, op!(g, BuiltinId::Mul, factor, erf), tail)
        }
        1 => op!(
            g,
            BuiltinId::Sub,
            e,
            op!(
                g,
                BuiltinId::Mul,
                tail,
                op!(g, BuiltinId::Add, a, op!(g, BuiltinId::Divide, one, a))
            )
        ),
        2 => op!(
            g,
            BuiltinId::Neg,
            op!(g, BuiltinId::Divide, op!(g, BuiltinId::Divide, tail, n), n1)
        ),
        _ => unreachable!("Crystal Ball normalizer coordinate"),
    }
}

fn crystal(g: &mut Graph<'_>, m: NodeId, side: [NodeId; 3], x: NodeId, slot: usize) -> NodeId {
    let [s, a, n] = side;
    let u = op!(g, BuiltinId::Divide, op!(g, BuiltinId::Sub, m, x), s);
    match slot {
        0 | 4 => {
            let du = crystal_local(g, u, a, n, 0);
            let d = op!(g, BuiltinId::Divide, du, s);
            if slot == 0 {
                d
            } else {
                op!(g, BuiltinId::Neg, d)
            }
        }
        1 => {
            let du = crystal_local(g, u, a, n, 0);
            let one = real(g.module, 1.0);
            op!(
                g,
                BuiltinId::Divide,
                op!(
                    g,
                    BuiltinId::Sub,
                    op!(g, BuiltinId::Neg, op!(g, BuiltinId::Mul, u, du)),
                    one
                ),
                s
            )
        }
        2 | 3 => {
            let area = crystal_area(g, a, n, 0);
            let half = real(g.module, (std::f64::consts::PI / 2.0).sqrt());
            let darea = crystal_area(g, a, n, slot - 1);
            let local = crystal_local(g, u, a, n, slot - 1);
            op!(
                g,
                BuiltinId::Sub,
                local,
                op!(
                    g,
                    BuiltinId::Divide,
                    darea,
                    op!(g, BuiltinId::Add, area, half)
                )
            )
        }
        _ => unreachable!("Crystal Ball score coordinate"),
    }
}

fn double_crystal(
    g: &mut Graph<'_>,
    m: NodeId,
    sides: [[NodeId; 3]; 2],
    x: NodeId,
    slot: usize,
) -> NodeId {
    let [[sl, al, nl], [sr, ar, nr]] = sides;
    let left = op!(g, BuiltinId::Lt, x, m);
    let s = op!(g, BuiltinId::Ifelse, left, sl, sr);
    let a = op!(g, BuiltinId::Ifelse, left, al, ar);
    let n = op!(g, BuiltinId::Ifelse, left, nl, nr);
    let u = op!(
        g,
        BuiltinId::Divide,
        op!(g, BuiltinId::Abs, op!(g, BuiltinId::Sub, x, m)),
        s
    );
    if matches!(slot, 0 | 7) {
        let local = crystal_local(g, u, a, n, 0);
        let local = op!(g, BuiltinId::Divide, local, s);
        let negative = op!(g, BuiltinId::Neg, local);
        return if slot == 0 {
            op!(g, BuiltinId::Ifelse, left, local, negative)
        } else {
            op!(g, BuiltinId::Ifelse, left, negative, local)
        };
    }
    let hl = crystal_area(g, al, nl, 0);
    let hr = crystal_area(g, ar, nr, 0);
    let total = op!(
        g,
        BuiltinId::Add,
        op!(g, BuiltinId::Mul, sl, hl),
        op!(g, BuiltinId::Mul, sr, hr)
    );
    let zero = real(g.module, 0.0);
    let index = (slot - 1) % 2;
    let coordinate = (slot - 1) / 2;
    let [side_s, side_a, side_n] = sides[index];
    let (local, dtotal) = if coordinate == 0 {
        let du = crystal_local(g, u, a, n, 0);
        let local = op!(
            g,
            BuiltinId::Neg,
            op!(g, BuiltinId::Divide, op!(g, BuiltinId::Mul, u, du), s)
        );
        (local, [hl, hr][index])
    } else {
        let local = crystal_local(g, u, a, n, coordinate);
        let area = crystal_area(g, side_a, side_n, coordinate);
        (local, op!(g, BuiltinId::Mul, side_s, area))
    };
    let local = if index == 0 {
        op!(g, BuiltinId::Ifelse, left, local, zero)
    } else {
        op!(g, BuiltinId::Ifelse, left, zero, local)
    };
    op!(
        g,
        BuiltinId::Sub,
        local,
        op!(g, BuiltinId::Divide, dtotal, total)
    )
}

fn hypot(g: &mut Graph<'_>, a: NodeId, b: NodeId) -> NodeId {
    let a = op!(g, BuiltinId::Abs, a);
    let b = op!(g, BuiltinId::Abs, b);
    let hi = op!(g, BuiltinId::Max, a, b);
    let lo = op!(g, BuiltinId::Min, a, b);
    let t = op!(g, BuiltinId::Divide, lo, hi);
    let one = real(g.module, 1.0);
    op!(
        g,
        BuiltinId::Mul,
        hi,
        op!(
            g,
            BuiltinId::Sqrt,
            op!(g, BuiltinId::Add, one, op!(g, BuiltinId::Mul, t, t))
        )
    )
}

fn argus(g: &mut Graph<'_>, m: NodeId, c: NodeId, p: NodeId, x: NodeId, slot: usize) -> NodeId {
    let zero = real(g.module, 0.0);
    let one = real(g.module, 1.0);
    let half = real(g.module, 0.5);
    let two = real(g.module, 2.0);
    let valid = op!(
        g,
        BuiltinId::Land,
        op!(g, BuiltinId::Gt, x, zero),
        op!(g, BuiltinId::Lt, x, m)
    );
    let x = op!(
        g,
        BuiltinId::Ifelse,
        valid,
        x,
        op!(g, BuiltinId::Mul, half, m)
    );
    let ratio = op!(g, BuiltinId::Divide, x, m);
    let q = op!(g, BuiltinId::Mul, ratio, ratio);
    let u = op!(
        g,
        BuiltinId::Mul,
        op!(g, BuiltinId::Divide, op!(g, BuiltinId::Sub, m, x), m),
        op!(g, BuiltinId::Add, one, ratio)
    );
    let score = match slot {
        0 | 3 => {
            let kernel = op!(g, BuiltinId::Add, op!(g, BuiltinId::Divide, p, u), c);
            let slope = op!(g, BuiltinId::Mul, two, op!(g, BuiltinId::Mul, q, kernel));
            if slot == 0 {
                op!(g, BuiltinId::Divide, op!(g, BuiltinId::Sub, slope, two), m)
            } else {
                op!(g, BuiltinId::Divide, op!(g, BuiltinId::Sub, one, slope), x)
            }
        }
        1 | 2 => {
            let c = op!(g, BuiltinId::Ifelse, valid, c, zero);
            let p = op!(g, BuiltinId::Ifelse, valid, p, one);
            let (endpoint, expectation) = argus::normalizer_moment(g, c, p, slot);
            if slot == 1 {
                op!(
                    g,
                    BuiltinId::Ifelse,
                    endpoint,
                    op!(g, BuiltinId::Sub, expectation, q),
                    op!(g, BuiltinId::Sub, u, expectation)
                )
            } else {
                op!(g, BuiltinId::Add, op!(g, BuiltinId::Log, u), expectation)
            }
        }
        _ => unreachable!("Argus score coordinate"),
    };
    op!(g, BuiltinId::Ifelse, valid, score, zero)
}

fn landau(g: &mut Graph<'_>, loc: NodeId, scale: NodeId, x: NodeId, slot: usize) -> NodeId {
    use flatppl_core::landau::{C0, REGIONS};

    let zero = real(g.module, 0.0);
    let one = real(g.module, 1.0);
    let two = real(g.module, 2.0);
    let half = real(g.module, 0.5);
    let minus_five = real(g.module, -5.0);
    let twenty = real(g.module, 20.0);
    let z = op!(g, BuiltinId::Divide, op!(g, BuiltinId::Sub, x, loc), scale);
    let finite = op!(g, BuiltinId::Isfinite, z);
    let z = op!(g, BuiltinId::Ifelse, finite, z, zero);
    let left = op!(g, BuiltinId::Min, z, minus_five);
    let exp_arg = op!(g, BuiltinId::Add, left, one);
    let exp_derivative = op!(g, BuiltinId::Exp, op!(g, BuiltinId::Neg, exp_arg));
    let coefficient = real(g.module, 2.0 / (-4.0_f64).exp());
    let du = op!(
        g,
        BuiltinId::Mul,
        coefficient,
        op!(g, BuiltinId::Exp, exp_arg)
    );
    let u = op!(g, BuiltinId::Sub, du, one);
    let correction = chebyshev_derivative(g, u, C0);
    let mut score = op!(
        g,
        BuiltinId::Add,
        op!(g, BuiltinId::Sub, exp_derivative, half),
        op!(g, BuiltinId::Mul, du, correction)
    );
    let right = op!(g, BuiltinId::Ge, z, twenty);
    let right_z = op!(g, BuiltinId::Max, z, twenty);
    let log_right = op!(g, BuiltinId::Log, right_z);
    for region in REGIONS {
        let raw = if region.logarithmic { log_right } else { z };
        let lo = real(g.module, region.lower);
        let hi = real(g.module, region.upper);
        let within = op!(
            g,
            BuiltinId::Land,
            op!(g, BuiltinId::Ge, raw, lo),
            op!(g, BuiltinId::Le, raw, hi)
        );
        let within = if region.logarithmic {
            op!(g, BuiltinId::Land, within, right)
        } else {
            within
        };
        let midpoint = real(g.module, 0.5 * (region.lower + region.upper));
        let factor = real(g.module, 2.0 / (region.upper - region.lower));
        let guarded = op!(g, BuiltinId::Ifelse, within, raw, midpoint);
        let t = op!(
            g,
            BuiltinId::Mul,
            factor,
            op!(g, BuiltinId::Sub, guarded, midpoint)
        );
        let slope = chebyshev_derivative(g, t, region.coefficients);
        let slope = op!(g, BuiltinId::Mul, factor, slope);
        let slope = if region.logarithmic {
            op!(
                g,
                BuiltinId::Divide,
                op!(g, BuiltinId::Sub, slope, two),
                right_z
            )
        } else {
            slope
        };
        score = op!(g, BuiltinId::Ifelse, within, slope, score);
    }
    // Differentiate the same Watson tail used by the primal approximation.
    let threshold = real(g.module, 1e8);
    let far = op!(g, BuiltinId::Ge, z, threshold);
    let far_z = op!(g, BuiltinId::Max, z, threshold);
    let inv = op!(g, BuiltinId::Divide, one, far_z);
    let ln = op!(g, BuiltinId::Log, far_z);
    let euler = std::f64::consts::EULER_GAMMA;
    let c1 = real(g.module, 2.0 * euler - 3.0);
    let c2 = real(g.module, euler - 11.0 / 6.0);
    let c3 = real(g.module, std::f64::consts::PI.powi(2) / 2.0 + 49.0 / 12.0);
    let three = real(g.module, 3.0);
    let six = real(g.module, 6.0);
    let p = op!(g, BuiltinId::Add, op!(g, BuiltinId::Mul, two, ln), c1);
    let offset = op!(g, BuiltinId::Add, ln, c2);
    let q = op!(
        g,
        BuiltinId::Sub,
        op!(
            g,
            BuiltinId::Mul,
            three,
            op!(g, BuiltinId::Mul, offset, offset)
        ),
        c3
    );
    let r = op!(
        g,
        BuiltinId::Mul,
        inv,
        op!(g, BuiltinId::Add, p, op!(g, BuiltinId::Mul, inv, q))
    );
    let dr = op!(
        g,
        BuiltinId::Mul,
        inv,
        op!(
            g,
            BuiltinId::Add,
            op!(g, BuiltinId::Sub, two, p),
            op!(
                g,
                BuiltinId::Mul,
                inv,
                op!(
                    g,
                    BuiltinId::Sub,
                    op!(g, BuiltinId::Mul, six, offset),
                    op!(g, BuiltinId::Mul, two, q)
                )
            )
        )
    );
    let far_score = op!(
        g,
        BuiltinId::Mul,
        inv,
        op!(
            g,
            BuiltinId::Sub,
            op!(g, BuiltinId::Divide, dr, op!(g, BuiltinId::Add, one, r)),
            two
        )
    );
    let score = op!(g, BuiltinId::Ifelse, far, far_score, score);
    let score = match slot {
        0 => op!(g, BuiltinId::Neg, op!(g, BuiltinId::Divide, score, scale)),
        1 => op!(
            g,
            BuiltinId::Neg,
            op!(
                g,
                BuiltinId::Divide,
                op!(g, BuiltinId::Add, one, op!(g, BuiltinId::Mul, z, score)),
                scale
            )
        ),
        2 => op!(g, BuiltinId::Divide, score, scale),
        _ => unreachable!("Landau score coordinate"),
    };
    op!(g, BuiltinId::Ifelse, finite, score, zero)
}

fn chebyshev_derivative(g: &mut Graph<'_>, t: NodeId, coefficients: &[f64]) -> NodeId {
    // d/dt of a Chebyshev series is itself a Chebyshev series. Evaluate
    // its coefficients with the same Clenshaw recurrence as the primal.
    let degree = coefficients.len() - 1;
    let mut derivative = vec![0.; coefficients.len() + 1];
    for i in (0..degree).rev() {
        derivative[i] = derivative[i + 2] + 2.0 * (i + 1) as f64 * coefficients[i + 1];
    }
    derivative[0] *= 0.5;
    let two = real(g.module, 2.0);
    let twice = op!(g, BuiltinId::Mul, two, t);
    let mut b1 = real(g.module, 0.0);
    let mut b2 = b1;
    for &c in derivative[1..degree].iter().rev() {
        let c = real(g.module, c);
        let b0 = op!(
            g,
            BuiltinId::Add,
            c,
            op!(g, BuiltinId::Sub, op!(g, BuiltinId::Mul, twice, b1), b2)
        );
        b2 = b1;
        b1 = b0;
    }
    let c = real(g.module, derivative[0]);
    op!(
        g,
        BuiltinId::Add,
        c,
        op!(g, BuiltinId::Sub, op!(g, BuiltinId::Mul, t, b1), b2)
    )
}
