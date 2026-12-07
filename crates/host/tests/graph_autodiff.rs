use flatppl_host::{Context, EmitOptions, Target};

#[test]
fn expression_derivatives_compile_through_the_host_query_abi() {
    for source in [
        "x=elementof(reals)\nu=x*x\ny=u*x\ninputs=x\noutputs=gradient(y,x,u)\n",
        "x=elementof(reals)\ny=x*x\ninputs=x\noutputs=untangent(jvp(y,tangent((x=2.0)),x))\n",
        "mu=elementof(reals)\ny~Normal(mu,2.0)\ninputs=mu\noutputs=gradient(y,mu)\n",
        "mu=elementof(reals)\ny~iid(Normal(mu,2.0),3)\ninputs=mu\noutputs=gradient(sum(y),mu)\n",
    ] {
        let query = Context::default().parse(source, None, None).unwrap();
        for target in [Target::Cpu, Target::Gpu] {
            let export = query
                .compile(&EmitOptions {
                    target,
                    ..EmitOptions::default()
                })
                .unwrap_or_else(|error| panic!("{source}: {error}"));
            let inputs = serde_json::to_value(&export.inputs).unwrap();
            assert_eq!(inputs.as_array().unwrap().len(), 1, "{inputs}");
            assert!(!export.stablehlo.contains("rng_bit_generator"));
        }
    }
}

#[test]
fn callable_derivatives_use_independent_formals_before_application() {
    for (source, expected) in [
        (
            "f(a,b)=gradient(a*b,a).a\noutputs=f(3.0,3.0)\n",
            "outputs=3.0\n",
        ),
        (
            "f(a,b)=gradient(a*b,a).a\ng(t)=f(t,t)\noutputs=g(3.0)\n",
            "outputs=3.0\n",
        ),
        (
            "f(v)=gradient(sum(v.*v),v).v\nu=f([2.0,3.0])\nv=f([1.0,4.0,5.0])\noutputs=land(land(iszero(u[1]-4.0),iszero(u[2]-6.0)),land(land(iszero(v[1]-2.0),iszero(v[2]-8.0)),iszero(v[3]-10.0)))\n",
            "outputs=true\n",
        ),
        (
            "a=elementof(reals)\nb=a*a\nf=functionof(gradient(a*b,a).a,a,b)\noutputs=f(3.0,3.0)\n",
            "outputs=3.0\n",
        ),
        (
            "a=elementof(reals)\nb=elementof(reals)\nK=kernelof(draw(Normal(gradient(a*b,a).a,1.0)),a,b)\noutputs=rand(K(3.0,3.0),rnginit(17))\n",
            "outputs=rand(Normal(3.0,1.0),rnginit(17))\n",
        ),
    ] {
        let compile = |source| {
            Context::default()
                .parse(source, None, None)
                .unwrap()
                .compile(&EmitOptions {
                    restrict_enzyme_compatible: false,
                    ..EmitOptions::default()
                })
                .unwrap_or_else(|error| panic!("{source}: {error}"))
                .stablehlo
        };
        let actual = compile(source);
        if expected == "outputs=true\n" {
            assert!(
                actual.contains("stablehlo.constant dense<true>"),
                "{actual}"
            );
            assert_eq!(actual.matches("stablehlo.constant").count(), 1, "{actual}");
        } else {
            assert_eq!(actual, compile(expected), "{source}");
        }
    }
}
