//! §03 positional products concatenate vector members into a single point.

use flatppl_host::{Constant, Context, Dtype, EmitOptions};
use serde_json::json;

#[test]
fn block_density_and_coordinates_use_bound_sizes() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let model = context.parse(
        "size = external(posintegers)\n\
         seed = cartpow(interval(0.0, inf), 1)\n\
         support = cartprod(seed, cartpow(reals, size - 1))\n\
         point = elementof(cartprod(x = support))\n\
         inputs = point\noutputs = logdensityof(Lebesgue(support), point.x)",
        None,
        None,
    )?;
    let options = EmitOptions {
        dtype: Dtype::F64,
        ..Default::default()
    };
    for size in [2, 3, 65] {
        let query = context.set(&model, &[("size".into(), Constant::Integer(size))])?;
        let score = query.compile(&options)?;
        let ir = &score.stablehlo;
        // A singleton stays a vector. The tail has one reduction at every size.
        assert!(ir.contains("[0:1]"), "{ir}");
        assert!(ir.contains(&format!("[1:{size}]")), "{ir}");
        assert_eq!(ir.matches("stablehlo.slice ").count(), 2, "{ir}");
        assert_eq!(ir.matches("applies stablehlo.and").count(), 2, "{ir}");

        let maps = context.transform(&query, true)?;
        let free = maps.unconstrained.compile(&options)?;
        let forward = maps.constrain.compile(&options)?;
        let inverse = maps.unconstrain.compile(&options)?;
        for export in [&score, &free, &forward, &inverse] {
            let input = json!(export.inputs);
            assert_eq!(
                input[0]["value"]["fields"][0]["value"]["shape"],
                json!([size])
            );
        }
    }
    Ok(())
}

#[test]
fn batched_products_keep_joint_constraints() -> Result<(), Box<dyn std::error::Error>> {
    let query = Context::default().parse(
        "x = elementof(cartpow(cartpow(reals, 7), 4))\ninputs = x\n\
         left = cartprod(ordered(2), cartpow(unitinterval, [3]))\n\
         outputs = broadcast(t -> t in cartprod(left, zerosum(2)), x)",
        None,
        None,
    )?;
    let ir = query.compile(&EmitOptions::default())?.stablehlo;
    for range in ["0:2", "2:5", "5:7"] {
        assert!(ir.contains(&format!("[0:4, {range}]")), "{ir}");
    }
    assert!(
        ir.contains("applies stablehlo.and across dimensions = [1]"),
        "{ir}"
    );
    assert!(ir.contains("-> tensor<4xi1> {"), "{ir}");
    Ok(())
}

#[test]
fn product_blocks_must_cover_the_point_exactly() -> Result<(), Box<dyn std::error::Error>> {
    // Both an overrun and an unused suffix would test a different §03 product.
    for n in [3, 5] {
        let query = Context::default().parse(
            &format!(
                "x = elementof(cartpow(reals, {n}))\ninputs = x\n\
                 outputs = x in cartprod(cartpow(reals, 2), cartpow(posreals, 2))"
            ),
            None,
            None,
        )?;
        let Err(error) = query.compile(&EmitOptions::default()) else {
            panic!("accepted a point of length {n}");
        };
        assert!(error.to_string().contains("component sizes"), "{error}");
    }
    Ok(())
}
