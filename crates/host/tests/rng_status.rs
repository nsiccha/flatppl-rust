use flatppl_host::{BatchSpec, Context, Dtype, EmitOptions};

#[test]
fn dependent_draws_keep_their_own_keys_in_both_output_orders() {
    for (outputs, reversed) in [("(a, s2, b, t2)", false), ("(b, t2, a, s2)", true)] {
        for check_parameters in [false, true] {
            let source = format!(
                "s = rnginit(0)\nt = rnginit(1)\n\
                 a, s2 = rand(Normal(0.0, 1.0), s)\n\
                 b, t2 = rand(Normal(a, 1.0), t)\n\
                 inputs = (s, t)\noutputs = {outputs}"
            );
            let query = Context::default().parse(&source, None, None).unwrap();
            let hlo = query
                .compile(&EmitOptions {
                    dtype: Dtype::F64,
                    restrict_enzyme_compatible: false,
                    check_parameters,
                    ..Default::default()
                })
                .unwrap()
                .stablehlo;
            let draws = hlo
                .lines()
                .filter_map(|line| line.split_once(" = stablehlo.rng_bit_generator "))
                .map(|(results, args)| {
                    (
                        results.trim().split(',').next().unwrap(),
                        args.split(',').next().unwrap(),
                    )
                })
                .collect::<Vec<_>>();
            assert_eq!(draws.len(), 2, "{hlo}");
            assert_eq!(draws[0].1, "%arg0", "{hlo}");
            assert_eq!(draws[1].1, "%arg1", "{hlo}");
            let returns = hlo
                .lines()
                .find_map(|line| line.trim().strip_prefix("return "))
                .unwrap()
                .split(" : ")
                .next()
                .unwrap()
                .split(", ")
                .collect::<Vec<_>>();
            let (s_slot, t_slot) = if reversed { (3, 1) } else { (1, 3) };
            assert_eq!(returns[s_slot], draws[0].0, "{hlo}");
            assert_eq!(returns[t_slot], draws[1].0, "{hlo}");
        }
    }
}

#[test]
fn seed_validation_reports_status_for_each_host_call() -> Result<(), Box<dyn std::error::Error>> {
    for source in [
        "seed = elementof(integers)\ninputs = seed\noutputs = rnginit(seed)\n",
        "seed = elementof(cartpow(integers, [8]))\ninputs = seed\noutputs = rnginit(seed)\n",
    ] {
        let query = Context::default().parse(source, None, None)?;
        let options = EmitOptions::default();
        let ordinary = query.compile(&options)?;
        let status = ordinary.runtime_status.as_ref().expect("runtime status");
        assert_eq!(status.index, 1);
        assert_eq!(status.dtype, "int32");
        assert!(status.shape.is_empty());
        assert!(ordinary.stablehlo.contains("dense<6>"));
        let mapped = query.compile_batched(
            &options,
            &BatchSpec {
                shape: vec![3],
                input_axes: vec![vec![Some(0)]],
            },
        )?;
        assert_eq!(mapped.runtime_status.as_ref().unwrap().shape, [3]);
    }
    Ok(())
}
