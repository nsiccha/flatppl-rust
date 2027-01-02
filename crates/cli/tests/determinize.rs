use std::process::Command;

mod common;

fn flatppl() -> Command {
    Command::new(env!("CARGO_BIN_EXE_flatppl"))
}

#[test]
fn determinize_lowers_a_gaussian_to_stdout() {
    let dir = std::env::temp_dir().join(format!("flatppl-det-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("g.flatppl");
    std::fs::write(
        &input,
        "a = draw(Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(lawof(record(a = a)), record(a = 0.5))\n",
    )
    .unwrap();
    let out = flatppl().arg("determinize").arg(&input).output().unwrap();
    assert!(
        out.status.success(),
        "exit 0; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("builtin_logdensityof"),
        "emitted FlatPDL:\n{stdout}"
    );
}

#[test]
fn determinize_preserves_normal_interval_tails_in_both_formats() {
    let dir = common::Scratch::new("interval-tail");
    let input = dir.path("score.flatppl");
    std::fs::write(
        &input,
        "p = elementof(reals)\ninputs = p\n\
         outputs = logdensityof(normalize(truncate(Normal(0.0, 1.0), \
         interval(p, p + 1.0))), p + 0.5)\n",
    )
    .unwrap();
    // At p = 20 even binary64 rounds both ordinary CDFs to one.
    for form in ["flatppl", "flatpir"] {
        let out = flatppl()
            .args(["determinize", "--emit", form])
            .arg(&input)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.contains("log_ndtr"), "{text}");
        if form == "flatpir" {
            let pir = dir.path("score.flatpir");
            std::fs::write(&pir, text).unwrap();
            let converted = flatppl()
                .arg("convert")
                .arg(&pir)
                .arg(dir.path("roundtrip.flatppl"))
                .output()
                .unwrap();
            let diagnostics = String::from_utf8_lossy(&converted.stderr);
            assert!(converted.status.success(), "{diagnostics}");
            assert!(!diagnostics.contains("unused-binding"), "{diagnostics}");
        }
    }
}

#[test]
fn determinize_reflects_tails_in_the_base_coordinate() {
    let dir = common::Scratch::new("log-tail");
    let input = dir.path("score.flatppl");
    for (law, point, bounds, cdf) in [
        (
            "LogNormal",
            "exp(p + 0.5)",
            "exp(p), exp(p + 1.0)",
            "log_ndtr",
        ),
        ("Logistic", "p + 0.5", "p, p + 1.0", "softplus"),
    ] {
        std::fs::write(&input, format!(
            "p = elementof(reals)\ninputs = p\n\
             outputs = logdensityof(normalize(truncate({law}(0.0, 1.0), interval({bounds}))), {point})\n"
        )).unwrap();
        let out = flatppl().arg("determinize").arg(&input).output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.contains(cdf), "{text}");
        assert!(text.contains("log1mexp"), "{text}");
    }
}

#[test]
fn binned_interval_mass_shares_the_endpoint_work_within_each_callback() {
    let dir = common::Scratch::new("binned-tail");
    let input = dir.path("score.flatppl");
    std::fs::write(
        &input,
        "mu = elementof(reals)\nsigma = elementof(posreals)\nedge = elementof(posreals)\n\
         M = weighted(5.0, normalize(truncate(Normal(mu, sigma), interval(-0.5, edge))))\n\
         inputs = (mu, sigma, edge)\n\
         outputs = logdensityof(BinnedPoissonProcess([-2,-1,0,1], M), [0,0,2])\n",
    )
    .unwrap();
    for form in ["flatppl", "flatpir"] {
        let out = flatppl()
            .args(["determinize", "--emit", form])
            .arg(&input)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8(out.stdout).unwrap();
        // Two endpoints per interval, once for the bin and once for the normalizer.
        let calls = text.matches("log_ndtr").count();
        assert!((1..=4).contains(&calls), "{form}: {calls} log CDF calls");
    }
}

/// `densityof` has no dedicated `builtin_*` primitive (§07 lists six
/// `builtin_*`, only `builtin_logdensityof` for density); it lowers as
/// `exp(<the logdensityof lowering>)` (§06). Self-contained CLI-corpus
/// regression: a `densityof` query over a record-of-draws prior must lower
/// (exit 0) to FlatPDL containing both `exp(` and `builtin_logdensityof`,
/// mirroring `determinize_lowers_a_gaussian_to_stdout` above but for the
/// plain-density query form.
#[test]
fn determinize_lowers_a_densityof_query_to_stdout() {
    let dir =
        std::env::temp_dir().join(format!("flatppl-det-cli-densityof-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("d.flatppl");
    std::fs::write(
        &input,
        "a = draw(Normal(mu = 0.0, sigma = 1.0))\nd = densityof(lawof(record(a = a)), record(a = 0.5))\n",
    )
    .unwrap();
    let out = flatppl().arg("determinize").arg(&input).output().unwrap();
    assert!(
        out.status.success(),
        "exit 0; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("builtin_logdensityof"),
        "emitted FlatPDL:\n{stdout}"
    );
    assert!(
        stdout.contains("exp("),
        "densityof must lower to exp(<logdensity>); emitted FlatPDL:\n{stdout}"
    );
}

/// `determinize` resolves a `load_module` cross-module measure ref: the CLI
/// must assemble the `ModuleBundle` (same cache-only resolver as `infer`) and
/// pass it to `determinize_with`, or this refuses on an unresolved module ref
/// instead of lowering. Mirrors `crates/determinizer/tests/crossmodule_golden.rs`'s
/// `cross_module_likelihood_lowers`, but through the real CLI binary and
/// filesystem-resolved `load_module` (not an in-process `ModuleBundle`).
#[test]
fn determinize_resolves_cross_module_load_module() {
    let dir = std::env::temp_dir().join(format!("flatppl-det-cli-xmod-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("helpers.flatppl"),
        "flatppl_compat = \"0.1\"\n\
         center = elementof(reals)\n\
         obs_kernel = functionof(Normal(mu = center, sigma = 1.0), center = center)\n",
    )
    .unwrap();
    let input = dir.join("model.flatppl");
    std::fs::write(
        &input,
        "flatppl_compat = \"0.1\"\n\
         a = elementof(reals)\n\
         helpers = load_module(\"helpers.flatppl\", center = a)\n\
         input_data = 2.5\n\
         L = likelihoodof(helpers.obs_kernel, input_data)\n\
         lp = logdensityof(L, record(center = 0.0))\n",
    )
    .unwrap();
    let out = flatppl().arg("determinize").arg(&input).output().unwrap();
    assert!(
        out.status.success(),
        "exit 0; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("builtin_logdensityof"),
        "emitted FlatPDL did not resolve the cross-module kernel:\n{stdout}"
    );
}

/// `determinize` resolves a `load_module` cross-module `%autoinputs`
/// (keyword/auto-traced) kernel APPLICATION: the submodule's boundary-less
/// `k = functionof(Normal(mu = center, sigma = 1.0))` auto-traces its input
/// `center`, and the host scores the keyword application `logdensityof(m.k(center
/// = 0.0), 0.5)`. Mirrors `determinize_resolves_cross_module_load_module`, but the
/// grafted kernel is keyword-only (§04): the CLI must graft, re-infer (repopulating
/// `auto_inputs_of` on the grafted node), and β-reduce the keyword bind — or this
/// refuses on the auto-traced boundary instead of lowering.
#[test]
fn determinize_resolves_cross_module_autoinputs_kernel() {
    let dir =
        std::env::temp_dir().join(format!("flatppl-det-cli-autoinputs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("helpers.flatppl"),
        "flatppl_compat = \"0.1\"\n\
         center = elementof(reals)\n\
         k = functionof(Normal(mu = center, sigma = 1.0))\n",
    )
    .unwrap();
    let input = dir.join("model.flatppl");
    std::fs::write(
        &input,
        "flatppl_compat = \"0.1\"\n\
         m = load_module(\"helpers.flatppl\")\n\
         lp = logdensityof(m.k(center = 0.0), 0.5)\n",
    )
    .unwrap();
    let out = flatppl().arg("determinize").arg(&input).output().unwrap();
    assert!(
        out.status.success(),
        "exit 0; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("builtin_logdensityof"),
        "emitted FlatPDL did not resolve the cross-module %autoinputs kernel application:\n{stdout}"
    );
}

/// Expected outcome for a fixture in the checked-in query corpus below.
enum Expect {
    /// `determinize` exits 0 and the emitted FlatPDL contains `builtin_logdensityof`.
    Lowers,
    /// `determinize` exits 3 (refuse) and stderr contains `determinize: refuse`.
    RefusesExit3,
}

/// Regression corpus over the checked-in `fixtures/flatppl/queries/*.flatppl`
/// query modules: each `load_module`s a real base fixture and queries a
/// cross-module handle (reified kernel, keyword/record joint prior, or
/// positional-constructor `normalize`), plus one documented spec-correct
/// refuse. Keeps the controller-verified "these lower on the real checked-in
/// base fixtures" claim durable — a regression here means a query form that
/// used to lower (or refuse) now behaves differently.
#[test]
fn fixture_query_corpus_lowers_or_documented_refuse() {
    let corpus_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/flatppl/queries");
    let cases: &[(&str, Expect)] = &[
        ("bayesian_inference_1_likelihood.flatppl", Expect::Lowers),
        ("bayesian_inference_1_prior.flatppl", Expect::Lowers),
        ("eight_schools_prior.flatppl", Expect::Lowers),
        ("pushfwd_exp_lognormal.flatppl", Expect::Lowers),
        ("pushfwd_arbitrary_f_refuses.flatppl", Expect::RefusesExit3),
        ("nested_crossmodule.flatppl", Expect::Lowers),
        ("xmodule_kernel_application.flatppl", Expect::Lowers),
        ("bayesian_inference_1_posterior.flatppl", Expect::Lowers),
        ("bayesian_inference_2_posterior.flatppl", Expect::Lowers),
        ("eight_schools_posterior.flatppl", Expect::Lowers),
        ("bayesian_inference_3_posterior.flatppl", Expect::Lowers),
        ("bayesian_inference_4_posterior.flatppl", Expect::Lowers),
    ];
    for (filename, expect) in cases {
        let path = corpus_dir.join(filename);
        let out = flatppl().arg("determinize").arg(&path).output().unwrap();
        match expect {
            Expect::Lowers => {
                assert!(
                    out.status.success(),
                    "{filename}: expected exit 0; stderr: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(
                    stdout.contains("builtin_logdensityof"),
                    "{filename}: expected `builtin_logdensityof` in stdout:\n{stdout}"
                );
            }
            Expect::RefusesExit3 => {
                assert_eq!(
                    out.status.code(),
                    Some(3),
                    "{filename}: expected refuse exit 3; stderr: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert!(
                    stderr.contains("determinize: refuse"),
                    "{filename}: expected `determinize: refuse` in stderr:\n{stderr}"
                );
            }
        }
    }
}

/// `--keep <name>` (repeatable) runs root-based DCE through the real CLI
/// binary. Without `--keep`, the unreachable `dead1 = 42.0` binding survives
/// (zeroed-or-as-is, current keep-all behavior); with `--keep __score__`, only
/// `__score__` (and its
/// transitive deps — here none, since it lowers to a self-contained
/// `builtin_logdensityof` call) survives, and the unreachable `dead1` binding
/// is dropped entirely from the emitted FlatPPL.
#[test]
fn determinize_keep_flag_drops_unreachable_binding() {
    let dir = std::env::temp_dir().join(format!("flatppl-det-cli-keep-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("m.flatppl");
    std::fs::write(
        &input,
        "a = draw(Normal(mu = 0.0, sigma = 1.0))\n\
         dead1 = 42.0\n\
         __score__ = logdensityof(lawof(record(a = a)), record(a = 0.5))\n",
    )
    .unwrap();

    // No `--keep`: today's keep-all behavior — the unreachable binding survives.
    let out_all = flatppl().arg("determinize").arg(&input).output().unwrap();
    assert!(
        out_all.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_all.stderr)
    );
    let stdout_all = String::from_utf8_lossy(&out_all.stdout);
    assert!(
        stdout_all.contains("dead1"),
        "control: no --keep must retain the unreachable binding:\n{stdout_all}"
    );

    // `--keep __score__`: root-based DCE drops `dead1`, keeps the requested root.
    let out_keep = flatppl()
        .arg("determinize")
        .arg("--keep")
        .arg("__score__")
        .arg(&input)
        .output()
        .unwrap();
    assert!(
        out_keep.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_keep.stderr)
    );
    let stdout_keep = String::from_utf8_lossy(&out_keep.stdout);
    assert!(
        stdout_keep.contains("__score__") && stdout_keep.contains("builtin_logdensityof"),
        "--keep __score__ must keep the requested root:\n{stdout_keep}"
    );
    assert!(
        !stdout_keep.contains("dead1"),
        "--keep __score__ must drop the unreachable binding:\n{stdout_keep}"
    );
}

#[test]
fn log_mass_prunes_the_bypassed_mass_binding_for_explicit_roots() {
    let dir = common::Scratch::new("keep-log-mass");
    let input = dir.path("posterior.flatppl");
    std::fs::write(
        &input,
        "p=elementof(unitinterval)\na=external(posreals)\nK=functionof(Bernoulli(p),p=p)\n\
         P=bayesupdate(likelihoodof(K,true),joint(p=Beta(a,1.0)))\nZ=totalmass(P)\n\
         inputs=a\noutputs=log(Z)",
    )
    .unwrap();
    for (roots, keep_mass) in [
        (vec![], true),
        (vec!["--keep", "inputs", "--keep", "outputs"], false),
    ] {
        let out = flatppl()
            .args(["determinize", "--emit", "flatpir"])
            .args(roots)
            .arg(&input)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let ir = String::from_utf8(out.stdout).unwrap();
        assert_eq!(ir.contains("(%bind Z "), keep_mass);
        assert!(ir.contains("(%bind outputs "));
    }
}

#[test]
fn determinize_refuses_with_exit_3() {
    let dir = std::env::temp_dir().join(format!("flatppl-det-cli-refuse-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("r.flatppl");
    // A continuous-latent kchain marginal where the latent feeds the likelihood
    // SCALE (non-conjugate — no closed-form marginal) → refuse. (A latent feeding
    // the Normal mean is the Normal–Normal conjugate case, which now lowers.)
    std::fs::write(
        &input,
        "z = draw(Normal(mu = 0.0, sigma = 1.0))\nk = kernelof(record(y = draw(Normal(mu = 1.0, sigma = z))), z = z)\npp = kchain(lawof(z), k)\nlp = logdensityof(pp, record(y = 0.5))\n",
    )
    .unwrap();
    let out = flatppl().arg("determinize").arg(&input).output().unwrap();
    assert_eq!(
        out.status.code(),
        Some(3),
        "refuse must exit 3; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("determinize: refuse"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// `--emit flatpir` renders FlatPIR (§11) instead of surface syntax, and surface
/// syntax stays the default. The distinction matters to an external gate: the
/// surface printer spells a builtin call and a user call the same way — `f(x)`
/// either way — so only FlatPIR shows which one a determinised module carries.
#[test]
fn determinize_emit_flatpir_renders_flatpir() {
    let dir = std::env::temp_dir().join(format!("flatppl-det-cli-emit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("e.flatppl");
    std::fs::write(
        &input,
        "a = draw(Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(lawof(record(a = a)), record(a = 0.5))\n",
    )
    .unwrap();

    let pir = flatppl()
        .arg("determinize")
        .arg(&input)
        .arg("--emit")
        .arg("flatpir")
        .output()
        .unwrap();
    assert!(
        pir.status.success(),
        "exit 0; stderr: {}",
        String::from_utf8_lossy(&pir.stderr)
    );
    let pir_out = String::from_utf8_lossy(&pir.stdout);
    assert!(
        pir_out.contains("(%module") && pir_out.contains("(%bind lp"),
        "--emit flatpir must render FlatPIR S-expressions:\n{pir_out}"
    );

    let default = flatppl().arg("determinize").arg(&input).output().unwrap();
    assert!(default.status.success());
    let default_out = String::from_utf8_lossy(&default.stdout);
    assert!(
        !default_out.contains("(%module"),
        "surface syntax must stay the default:\n{default_out}"
    );
}

/// Determinize `src` with `--keep lp`, failing if it runs past `limit`. The bound
/// is generous for a debug build under load; the walks it guards were exponential.
fn determinize_within(name: &str, src: &str, limit: std::time::Duration) -> std::process::Output {
    let dir = std::env::temp_dir().join(format!("flatppl-det-cli-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("m.flatppl");
    std::fs::write(&input, src).unwrap();
    let mut child = flatppl()
        .arg("determinize")
        .arg(&input)
        .args(["--keep", "lp", "-o"])
        .arg(dir.join("out.flatppl"))
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + limit;
    while child.try_wait().unwrap().is_none() {
        if std::time::Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("{name}: determinize ran past {limit:?}");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    child.wait_with_output().unwrap()
}

/// `x_i` reads `x_{i-1}` once per `prev` in `step`, so a walk without a visited
/// set expands that many paths per level.
fn shared_value_dag(n: usize, base: &str, step: &str) -> String {
    let mut src = String::from(base);
    for i in 1..=n {
        let prev = format!("x{}", i - 1);
        src += &format!("x{i} = {}\n", step.replace("prev", &prev));
    }
    src + &format!("lp = logdensityof(Normal(mu = x{n}, sigma = 1.0), 0.5)\n")
}

const PARAMETER: &str = "p0 = elementof(reals)\nx0 = p0\n";

#[test]
fn determinize_walks_a_shared_value_dag_in_linear_time() {
    let limit = std::time::Duration::from_secs(10);
    for (name, n, base, step) in [
        ("dag-double", 30, "x0 = 1.0\n", "prev + prev"),
        ("dag-triple", 22, PARAMETER, "prev * prev + prev"),
    ] {
        let out = determinize_within(name, &shared_value_dag(n, base, step), limit);
        assert!(
            out.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn determinize_walks_a_deep_value_chain_without_overflow() {
    let src = shared_value_dag(80_000, PARAMETER, "prev + 1.0");
    let out = determinize_within("chain", &src, std::time::Duration::from_secs(120));
    assert!(
        out.status.success(),
        "a deep chain must lower, not overflow: {:?} {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}
