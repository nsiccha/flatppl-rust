use flatppl_host::{BatchSpec, Context, EmitOptions};

#[test]
fn shared_design_contracts_all_points_and_residuals_at_once()
-> Result<(), Box<dyn std::error::Error>> {
    let source = "x=external(cartpow(reals,[13,3]))
b=elementof(cartpow(reals,3))
y=external(cartpow(reals,13))
s=logdensityof(Normal.(x*b,1.0),y)
inputs=(x,b,y)
outputs=(s,gradient(s,b).b)";
    let query = Context::default().parse(source, None, None)?;
    let export = query.compile_batched(
        &EmitOptions::default(),
        &BatchSpec {
            shape: vec![7],
            input_axes: vec![vec![None], vec![Some(1)], vec![None]],
        },
    )?;
    let ir = export.stablehlo;
    assert!(
        ir.contains("(tensor<7x3xf32>, tensor<13x3xf32>) -> tensor<7x13xf32>"),
        "{ir}"
    );
    assert!(
        ir.contains("(tensor<7x13xf32>, tensor<3x13xf32>) -> tensor<7x3xf32>"),
        "{ir}"
    );
    Ok(())
}

#[test]
fn cartesian_products_zip_only_the_common_axis() -> Result<(), Box<dyn std::error::Error>> {
    let source = "x=external(cartpow(reals,[13,3]))
b=elementof(cartpow(reals,3))
inputs=(x,b)
outputs=x*b";
    let query = Context::default().parse(source, None, None)?;
    let export = query.compile_batched(
        &EmitOptions::default(),
        &BatchSpec {
            shape: vec![2, 5, 7],
            input_axes: vec![vec![Some(0), None, Some(1)], vec![None, Some(0), Some(1)]],
        },
    )?;
    let ir = export.stablehlo;
    assert!(
        ir.contains("batching_dims = [1] x [1], contracting_dims = [3] x [2]"),
        "{ir}"
    );
    assert!(
        ir.contains("dims = [1, 3, 0, 2] : (tensor<7x2x13x5xf32>) -> tensor<2x5x7x13xf32>"),
        "{ir}"
    );
    Ok(())
}

#[test]
fn source_broadcast_axes_stay_paired_across_host_points() -> Result<(), Box<dyn std::error::Error>>
{
    let source = "x=external(cartpow(cartpow(reals,[13,3]),4))
b=elementof(cartpow(cartpow(reals,3),4))
f(m,v)=m*v
inputs=(x,b)
outputs=f.(x,b)";
    let query = Context::default().parse(source, None, None)?;
    let export = query.compile_batched(
        &EmitOptions::default(),
        &BatchSpec {
            shape: vec![5],
            input_axes: vec![vec![None], vec![Some(0)]],
        },
    )?;
    let ir = export.stablehlo;
    assert!(
        ir.contains("batching_dims = [1] x [0], contracting_dims = [2] x [2]"),
        "{ir}"
    );
    assert!(
        ir.contains("dims = [1, 0, 2] : (tensor<4x5x13xf32>) -> tensor<5x4x13xf32>"),
        "{ir}"
    );
    Ok(())
}
