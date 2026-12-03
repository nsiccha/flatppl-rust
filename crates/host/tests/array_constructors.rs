use flatppl_host::{BatchSpec, Context, EmitOptions};
use serde_json::json;

#[test]
fn array_constructor_preserves_callable_and_host_batch_axes()
-> Result<(), Box<dyn std::error::Error>> {
    let options = EmitOptions::default();
    for kind in ["reals", "complexes"] {
        for (domain, output, cell) in [
            (format!("cartpow({kind}, 6)"), "make(v)", vec![]),
            (
                format!("cartpow(cartpow({kind}, 6), 4)"),
                "broadcast(make, v)",
                vec![4],
            ),
            (
                format!("cartpow(cartpow(cartpow({kind}, 6), 4), 3)"),
                "broadcast(xs -> broadcast(make, xs), v)",
                vec![3, 4],
            ),
        ] {
            for order in ["[1, 2]", "[2, 1]"] {
                let source = format!(
                    "v = elementof({domain})\n\
                     make(x) = array(x, [2, 3], {order})\n\
                     total(x) = sum(make(x))\n\
                     inputs = v\noutputs = ({output}, {})",
                    output.replace("make", "total")
                );
                let query = Context::default().parse(&source, None, None)?;
                let plain = query.compile(&options)?;
                let batched = query.compile_batched(
                    &options,
                    &BatchSpec {
                        shape: vec![5, 2],
                        input_axes: vec![vec![Some(0), Some(1)]],
                    },
                )?;
                for (export, prefix) in [(plain, vec![]), (batched, vec![5, 2])] {
                    let schema = serde_json::to_value(&export)?;
                    let shape = [prefix, cell.clone()].concat();
                    let fields = &schema["output"]["items"];
                    assert_eq!(
                        fields[0]["shape"],
                        json!([shape.clone(), vec![2, 3]].concat()),
                        "{source}"
                    );
                    assert_eq!(fields[1]["shape"], json!(shape), "{source}");
                }
            }
        }
    }
    Ok(())
}
