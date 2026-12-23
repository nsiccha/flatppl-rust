use flatppl_stablehlo::{EmitOptions, Mode};

fn emit(source: &str) -> String {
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
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn wishart_samples_keep_matrix_cells_through_iid_and_broadcast() {
    for ctor in ["Wishart", "InverseWishart"] {
        let scale = "rowstack([[2.0, 0.3], [0.3, 1.0]])";
        for (law, axes) in [
            (format!("{ctor}(1,eye(1))"), "1x1"),
            (format!("{ctor}(2.5,{scale})"), "2x2"),
            (format!("iid({ctor}(3.5,{scale}),[2,3])"), "2x3x2x2"),
            (
                format!("iid(iid({ctor}(3.5,{scale}),[1,2]),[3,1])"),
                "3x1x1x2x2x2",
            ),
            (format!("{ctor}.([3.5,4.0],[{scale},eye(2)])"), "2x2x2"),
        ] {
            let out = emit(&format!(
                "s=external(integers)\na,r=rand({law},rnginit(s))\nb,t=rand(Normal(0.0,1.0),r)\ninputs=s\noutputs=(a,b,t)"
            ));
            let signature = out
                .lines()
                .find(|line| line.contains("func.func @sample"))
                .unwrap();
            assert!(
                signature.contains(&format!("tensor<{axes}xf32>")),
                "{law}: {signature}"
            );
            assert_eq!(out.matches("stablehlo.while").count(), 1, "{law}");
        }
    }
}

#[test]
fn wishart_iid_and_equivalent_broadcast_use_the_same_rng_shapes() {
    // Threefry may assign different f32 bits to the same lane when the
    // RNG tensor changes rank. Compare every advance, including the next draw.
    let stream = |law| {
        emit(&format!(
            "s=external(integers)\na,r=rand({law},rnginit(s))\nb,t=rand(Normal(0.0,1.0),r)\ninputs=s\noutputs=(a,b,t)"
        ))
        .lines()
        .filter(|line| line.contains("stablehlo.rng_bit_generator"))
        .map(|line| line.split_once(" -> ").unwrap().1.to_owned())
        .collect::<Vec<_>>()
    };
    for ctor in ["Wishart", "InverseWishart"] {
        let direct = stream(format!("iid({ctor}(3.5,eye(2)),[2,3])"));
        let dotted = stream(format!("{ctor}.(fill(3.5,[2,3]),fill(eye(2),[2,3]))"));
        assert!(!direct.is_empty());
        assert_eq!(direct, dotted);
    }
}

#[test]
fn lkj_sampling_matches_cholesky_row_gram_and_successor_state() {
    for n in [1, 3] {
        let prefix = "eta = external(posreals)\n";
        let suffix = "next_value, next_state = rand(Normal(0, 1), state)\n\
                      inputs = eta\noutputs = (value, next_value, next_state)";
        let direct = format!("{prefix}value, state = rand(LKJ({n}, eta), rnginit(23))\n{suffix}");
        let composed = format!(
            "{prefix}factor, state = rand(LKJCholesky({n}, eta), rnginit(23))\n\
             value = row_gram(factor)\n{suffix}"
        );
        assert_eq!(emit(&direct), emit(&composed), "n = {n}");
    }
}

#[test]
fn iid_lkj_keeps_matrix_cells_and_cholesky_rng_consumption() {
    let source = |constructor| {
        format!(
            "eta = external(posreals)\ninputs = eta\n\
             outputs = rand(iid({constructor}(3, eta), [2, 3]), rnginit(23))"
        )
    };
    let direct = emit(&source("LKJ"));
    let cholesky = emit(&source("LKJCholesky"));
    assert!(direct.contains("tensor<2x3x3x3xf32>"), "{direct}");
    assert!(
        direct.contains("batching_dims = [0] x [0], contracting_dims = [2] x [1]"),
        "each matrix contracts within its independent batch lane: {direct}"
    );
    assert_eq!(
        direct.matches("stablehlo.rng_bit_generator").count(),
        cholesky.matches("stablehlo.rng_bit_generator").count(),
        "the Gram adds no random draws"
    );
}

#[test]
fn lkj_cholesky_draws_every_row_in_one_rejection_loop() {
    let source = |n: u64, law: &str| {
        format!(
            "eta = external(posreals)\ninputs = eta\n\
             outputs = rand({law}, rnginit(23))",
            law = law.replace('N', &n.to_string())
        )
    };
    for law in ["LKJCholesky(N, eta)", "iid(LKJCholesky(N, eta), 7)"] {
        let small = emit(&source(3, law));
        let large = emit(&source(20, law));
        for module in [&small, &large] {
            assert_eq!(module.matches("stablehlo.while").count(), 1, "{module}");
            // Gamma normals, Gamma uniforms, the boost uniform, the directions.
            assert_eq!(
                module.matches("stablehlo.rng_bit_generator").count(),
                4,
                "{module}"
            );
        }
        assert_eq!(
            small.lines().count(),
            large.lines().count(),
            "the module size must not grow with n"
        );
    }
}

#[test]
fn lkj_cholesky_of_order_one_draws_nothing() {
    let module = emit(
        "eta = external(posreals)\ninputs = eta\n\
         outputs = rand(iid(LKJCholesky(1, eta), 3), rnginit(23))",
    );
    assert_eq!(
        module.matches("stablehlo.rng_bit_generator").count(),
        0,
        "{module}"
    );
    assert!(module.contains("tensor<3x1x1xf32>"), "{module}");
}
