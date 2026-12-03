//! A sampler's parameters may themselves depend on draws from other streams.
use flatppl_stablehlo::{EmitOptions, Mode};

fn emit(source: &str, check_parameters: bool) -> String {
    let mut model = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut model);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let roots = [model.intern("inputs"), model.intern("outputs")];
    let model = flatppl_determinizer::determinize_with_options(
        &model,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
        &flatppl_stablehlo::LOWERING_OPTIONS,
    )
    .unwrap();
    flatppl_stablehlo::emit(
        &model,
        Mode::Sample,
        &EmitOptions {
            restrict_enzyme_compatible: false,
            check_parameters,
            ..Default::default()
        },
    )
    .unwrap()
}

fn input_keys(hlo: &str) -> Vec<&str> {
    hlo.lines()
        .find(|line| line.contains("func.func @sample("))
        .unwrap()
        .split_once('(')
        .unwrap()
        .1
        .split_once(')')
        .unwrap()
        .0
        .split(", ")
        .map(|arg| arg.split_once(':').unwrap().0)
        .collect()
}

fn draws(hlo: &str) -> Vec<(&str, &str, &str)> {
    hlo.lines()
        .filter_map(|line| line.split_once(" = stablehlo.rng_bit_generator "))
        .map(|(results, args)| {
            (
                results.trim().split(',').next().unwrap(),
                args.split(',').next().unwrap(),
                args,
            )
        })
        .collect()
}

#[test]
fn the_implicit_final_key_belongs_to_the_outer_draw() {
    for outputs in ["b", "(a, b)"] {
        let hlo = emit(
            &format!(
                "s = rnginit(0)\nt = rnginit(1)\n\
                 a, s2 = rand(Normal(0, 1), s)\n\
                 b, t2 = rand(Normal(a, 1), t)\n\
                 inputs = (s, t)\noutputs = {outputs}"
            ),
            true,
        );
        let keys = input_keys(&hlo);
        let calls = draws(&hlo);
        assert_eq!(calls.len(), 2, "{hlo}");
        assert_eq!(calls[0].1, keys[0], "{hlo}");
        assert_eq!(calls[1].1, keys[1], "{hlo}");
        let returned_key = hlo
            .lines()
            .find_map(|line| line.trim().strip_prefix("return "))
            .unwrap()
            .split(" : ")
            .next()
            .unwrap()
            .rsplit(", ")
            .next()
            .unwrap();
        assert_eq!(returned_key, calls[1].0, "{hlo}");
    }
}

#[test]
fn iid_parameters_keep_scalar_draws_and_the_outer_batch() {
    for check_parameters in [false, true] {
        let hlo = emit(
            "s = rnginit(0)\nt = rnginit(1)\n\
             a, s2 = rand(Normal(0, 1), s)\n\
             b, t2 = rand(iid(Normal(a, 1), 3), t)\n\
             inputs = (s, t)\noutputs = (b, t2, a, s2)",
            check_parameters,
        );
        let keys = input_keys(&hlo);
        let calls = draws(&hlo);
        assert_eq!(calls.len(), 2, "{hlo}");
        assert_eq!(calls[0].1, keys[0], "{hlo}");
        assert_eq!(calls[1].1, keys[1], "{hlo}");
        assert!(calls[0].2.ends_with("tensor<ui32>)"), "{hlo}");
        assert!(calls[1].2.ends_with("tensor<3xui32>)"), "{hlo}");
    }
}

#[test]
fn a_parameter_scan_or_rejection_sampler_cannot_replace_the_outer_key() {
    for (law, mean) in [
        ("Gamma(2.0, 1.0)", "a"),
        (
            "markovchain((x, rho) -> Normal(rho * x, 1.0), 0.5, 6, 0.3)",
            "sum(a)",
        ),
    ] {
        for check_parameters in [false, true] {
            let hlo = emit(
                &format!(
                    "s = rnginit(0)\nt = rnginit(1)\n\
                     a, s2 = rand({law}, s)\n\
                     b, t2 = rand(Normal({mean}, 1.0), t)\n\
                     inputs = (s, t)\noutputs = (b, t2, a, s2)"
                ),
                check_parameters,
            );
            assert!(hlo.contains("stablehlo.while("), "{hlo}");
            let keys = input_keys(&hlo);
            let calls = draws(&hlo);
            assert_eq!(calls.last().unwrap().1, keys[1], "{hlo}");
        }
    }
}
