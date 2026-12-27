//! Host batches replay typed recipes instead of looping a scalar cell per lane.

use flatppl_host::{BatchSpec, Context, EmitOptions, Target};

fn batched(source: &str, options: &EmitOptions) -> Result<String, Box<dyn std::error::Error>> {
    let query = Context::default().parse(source, None, None)?;
    let leaves = query.compile(options)?.inputs.len();
    let exported = query.compile_batched(
        options,
        &BatchSpec {
            shape: vec![8],
            input_axes: vec![vec![Some(0)]; leaves],
        },
    )?;
    Ok(exported.stablehlo)
}

fn assert_tensorized(module: &str, op: &str) {
    assert!(module.contains(op), "{op} missing:\n{module}");
    assert!(!module.contains("_cell("), "lane loop:\n{module}");
    assert!(!module.contains("stablehlo.while"), "lane loop:\n{module}");
}

#[test]
fn poisson_exponent_split_bitcasts_every_lane() -> Result<(), Box<dyn std::error::Error>> {
    let module = batched(
        "rate = elementof(posreals)\ninputs = (rate)\noutputs = logdensityof(Poisson(rate), 100)\n",
        &EmitOptions::default(),
    )?;
    assert_tensorized(&module, "stablehlo.bitcast_convert");
    Ok(())
}

#[test]
fn diagonal_iotas_are_lane_invariant() -> Result<(), Box<dyn std::error::Error>> {
    // The Enzyme-restricted GPU profile unrolls the 2x2 Cholesky factor.
    let options = EmitOptions {
        restrict_enzyme_compatible: true,
        target: Target::Gpu,
        ..EmitOptions::default()
    };
    let module = batched(
        "mu = elementof(cartpow(reals, 2))\ncov = elementof(cartpow(reals, [2, 2]))\na = draw(MvNormal(mu = mu, cov = cov))\ninputs = (mu, cov)\noutputs = logdensityof(lawof(record(a = a)), record(a = [0.2, 0.1]))\n",
        &options,
    )?;
    assert_tensorized(&module, "stablehlo.iota");
    Ok(())
}

#[test]
fn metric_contractions_map_every_lane() -> Result<(), Box<dyn std::error::Error>> {
    let module = batched(
        "m = elementof(cartpow(reals, 4))\nv = elementof(cartpow(reals, 2))\ng = rowstack([[m[1], m[2]], [m[3], m[4]]])\ng: norm[] := v[.i^]*v[.i_]\ninputs = (m, v)\noutputs = norm\n",
        &EmitOptions::default(),
    )?;
    assert_tensorized(&module, "stablehlo.dot_general");
    Ok(())
}

#[test]
fn scalar_predicates_select_every_lane() -> Result<(), Box<dyn std::error::Error>> {
    let module = batched(
        "b = elementof(cartpow(reals, 2))\nA = rowstack([[3.0, 1.0], [2.0, 2.0]])\nx = linsolve(A, b)\ninputs = (b)\noutputs = x[1] + 3.0 * x[2]\n",
        &EmitOptions::default(),
    )?;
    assert_tensorized(&module, "stablehlo.select");
    Ok(())
}

#[test]
fn native_factorizations_batch_every_lane() -> Result<(), Box<dyn std::error::Error>> {
    let source = "mu = elementof(cartpow(reals, 3))\ncov = elementof(cartpow(reals, [3, 3]))\na = draw(MvNormal(mu = mu, cov = cov))\ninputs = (mu, cov)\noutputs = logdensityof(lawof(record(a = a)), record(a = [0.2, 0.1, -0.3]))\n";
    // The Enzyme-restricted GPU profile unrolls matrices up to 8x8.
    for (target, restrict_enzyme_compatible) in [(Target::Cpu, true), (Target::Gpu, false)] {
        let options = EmitOptions {
            target,
            restrict_enzyme_compatible,
            ..EmitOptions::default()
        };
        let module = batched(source, &options)?;
        assert_tensorized(&module, "stablehlo.cholesky");
        assert_tensorized(&module, "\"stablehlo.triangular_solve\"");
    }
    Ok(())
}

#[test]
fn sparse_categorical_batches_keep_the_gpu_tensorized_forward()
-> Result<(), Box<dyn std::error::Error>> {
    let source = "a=external(cartpow(stdsimplex(3),24))
b=external(cartpow(stdsimplex(32),3))
mix(t,P)=transpose(P)*t
inputs=(a,b)
rows=get(mix.(a,fill(rowstack(b),24)),[3,3,7,2])
outputs=sum(builtin_logdensityof.(Categorical0,broadcast(record,p=rows),[2,2,4,0]))
";
    let cpu = batched(source, &EmitOptions::default())?;
    assert!(cpu.contains("tensor<4x3xf32>, tensor<4x3xf32>) -> tensor<4xf32>"));
    let gpu = batched(
        source,
        &EmitOptions {
            target: Target::Gpu,
            ..Default::default()
        },
    )?;
    assert_tensorized(&gpu, "stablehlo.dot_general");
    assert!(!gpu.contains("\"stablehlo.case\""));
    Ok(())
}

#[test]
fn scanned_steps_map_helpers_that_multiply() -> Result<(), Box<dyn std::error::Error>> {
    // The body of a mapped helper is typed at the arguments of its call. The name of its
    // parameter, `$`, does not matter, even when the step uses the same one.
    let vectors = "u = elementof(cartpow(cartpow(reals, 2), 3))\n";
    let cells = "u = elementof(cartpow(cartpow(cartpow(reals, 2), 2), 3))\n";
    let scalars = "u = elementof(cartpow(reals, 3))\n";
    for (input, functions) in [
        (vectors, "h($) = 2.0 * $\nstep(x, y) = x + sum(h.(y))\n"),
        (vectors, "h($) = 2.0 * $\nstep(y, x) = y + sum(h.(x))\n"),
        (cells, "h($) = sum(2.0 * $)\nstep(y, x) = y + sum(h.(x))\n"),
        (
            scalars,
            "h($) = 2.0 * $\nstep(x, y) = x + y * sum(h.([1.0, 2.0]))\n",
        ),
        (
            vectors,
            "h(k, $) = sum(k * $)\nstep(x, y) = 0.5 * x + h(x + 1.0, y)\n",
        ),
        (
            vectors,
            "h($) = exp($) + 0.25\nstep(x, y) = x + sum(h.(y))\n",
        ),
        (
            vectors,
            "h($, k) = k * $\nstep(x, y) = x + sum(broadcast(h, k = 3.0, $ = y))\n",
        ),
        (
            cells,
            "g($) = 2.0 * $\nh(b) = sum(g.(b)) * b[1]\nstep(x, y) = x + sum(h.(y))\n",
        ),
    ] {
        let source = format!("{input}{functions}inputs = (u)\noutputs = sum(scan(step, 0.0, u))\n");
        let distinct = batched(&source.replace('$', "a"), &EmitOptions::default())?;
        let shared = batched(&source.replace('$', "y"), &EmitOptions::default())?;
        assert!(
            !distinct.contains("_cell("),
            "lane loop:\n{functions}{distinct}"
        );
        assert_eq!(distinct, shared, "{functions}");
    }
    Ok(())
}

#[test]
fn mapped_matrix_products_keep_the_lane_loop() -> Result<(), Box<dyn std::error::Error>> {
    let source = "u = elementof(cartpow(cartpow(reals, 2), 3))\nh($) = sum($ * $)\nstep(y, x) = y + sum(h.([rowstack([x, x])]))\ninputs = (u)\noutputs = sum(scan(step, 0.0, u))\n";
    for name in ["a", "y"] {
        let module = batched(&source.replace('$', name), &EmitOptions::default())?;
        assert!(module.contains("_cell("), "{name}:\n{module}");
    }
    Ok(())
}
