//! Fixed data is held packed: one node per array, whatever its length, and a
//! packed vector lowers exactly as the same `vector` call of literals.

use flatppl_core::{Module, Node, Packed};

fn infer(source: &str, pack: bool) -> Module {
    let mut module = flatppl_syntax::parse(source).unwrap();
    if pack {
        assert!(module.pack_literal_vectors() > 0, "nothing to pack");
    }
    let errors = flatppl_infer::infer(&mut module);
    assert!(
        !errors
            .iter()
            .any(|d| d.severity == flatppl_infer::Severity::Error),
        "{errors:?}"
    );
    module
}

fn try_lower(module: &mut Module) -> Result<Module, flatppl_determinizer::RefuseError> {
    let roots = [module.intern("inputs"), module.intern("outputs")];
    flatppl_determinizer::determinize_with_options(
        module,
        &Default::default(),
        Some(&roots),
        &flatppl_determinizer::LoweringOptions {
            preserve_rand_tuple: true,
            ..Default::default()
        },
    )
}

fn lower(mut module: Module) -> Module {
    try_lower(&mut module).unwrap()
}

fn emit(module: &Module) -> String {
    let options = flatppl_stablehlo::EmitOptions {
        dtype: flatppl_stablehlo::Dtype::F64,
        ..Default::default()
    };
    flatppl_stablehlo::emit(module, flatppl_stablehlo::Mode::LogDensity, &options).unwrap()
}

/// SSA values renumbered in order of first use, so programs that differ only in
/// how many dead definitions consumed numbers compare equal.
fn canonical(text: &str) -> String {
    let mut names = std::collections::HashMap::new();
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('%') {
        out.push_str(&rest[..at]);
        let tail = &rest[at + 1..];
        let digits = tail.bytes().take_while(u8::is_ascii_digit).count();
        if digits == 0 {
            out.push('%');
            rest = tail;
            continue;
        }
        let next = names.len();
        let id = *names.entry(&tail[..digits]).or_insert(next);
        out.push_str(&format!("%v{id}"));
        rest = &tail[digits..];
    }
    out.push_str(rest);
    out
}

fn reduced(source: &str, pack: bool) -> String {
    let mut lowered = lower(infer(source, pack));
    flatppl_determinizer::sufficient_statistics(&mut lowered);
    canonical(&emit(&lowered))
}

fn data_source(rows: usize) -> (String, Vec<u8>) {
    let x: Vec<Vec<f64>> = (0..rows)
        .map(|i| (0..3).map(|j| ((i * 3 + j) as f64 * 0.37).sin()).collect())
        .collect();
    let y: Vec<i64> = (0..rows).map(|i| (i % 7) as i64).collect();
    let json = serde_json::json!({ "x": x, "y": y, "n": rows });
    let source = format!(
        "flatppl_compat = \"0.1\"\n\
         d = load_data(\"data.json\", cartprod(x = cartpow(reals, [{rows}, 3]), \
         y = cartpow(nonnegintegers, {rows})))\n\
         beta = elementof(cartpow(reals, 3))\n\
         inputs = beta\n\
         outputs = logdensityof(Poisson.(exp.(d.x * beta)), d.y)\n"
    );
    (source, serde_json::to_vec(&json).unwrap())
}

fn loaded(rows: usize) -> Module {
    let (source, bytes) = data_source(rows);
    let mut lowered = lower(infer(&source, false));
    flatppl_host::load_fixed_data(&mut lowered, |name| {
        assert_eq!(name, "data.json");
        Ok(bytes.clone())
    })
    .unwrap();
    lowered
}

#[test]
fn fixed_data_costs_one_node_per_array_whatever_its_length() {
    let small = loaded(40);
    let large = loaded(1200);
    assert_eq!(small.node_count(), large.node_count());
    let lengths = |m: &Module| {
        let mut lengths = (0..m.node_count())
            .filter_map(|i| {
                match m.node(<flatppl_core::NodeId as flatppl_core::Idx>::from_usize(i)) {
                    Node::Packed(p) if p.len() >= 40 => Some((p.scalar_type(), p.len())),
                    _ => None,
                }
            })
            .collect::<Vec<_>>();
        lengths.sort_by_key(|&(_, n)| n);
        lengths
    };
    use flatppl_core::ScalarType::{Integer, Real};
    assert_eq!(lengths(&large), [(Integer, 1200), (Real, 3600)]);
    // The data reach the program as one dense constant each.
    let text = emit(&large);
    assert!(text.contains("tensor<3600xf64>"), "{text}");
    assert!(text.contains("tensor<1200x"), "{text}");
}

#[test]
fn packing_preserves_exact_decimal_spellings() {
    let mut m =
        flatppl_syntax::parse("a = [1.0, 1.0000000000000001]\nb = [1e-324, 0.0]\nc = [1.0, 2.0]")
            .unwrap();
    let original = flatppl_syntax::print(&m);
    assert!(original.contains("1.0000000000000001"));
    assert!(original.contains("1e-324"));
    assert_eq!(m.pack_literal_vectors(), 1);
    let c = m.intern("c");
    assert!(matches!(
        m.node(m.binding(m.binding_by_name(c).unwrap()).rhs),
        Node::Packed(_)
    ));
    assert_eq!(flatppl_syntax::print(&m), original);
}

#[test]
fn packed_vectors_lower_as_their_literal_vectors() {
    // Twelve groups of three fixed observations and two singleton groups.
    let mut g: Vec<usize> = (0..36).map(|i| i / 3 + 1).collect();
    g.extend([13, 14]);
    let y: Vec<String> = (0..g.len())
        .map(|i| format!("{:.4}", (0.7 * i as f64).sin()))
        .collect();
    let g: Vec<String> = g.iter().map(ToString::to_string).collect();
    let partition = format!(
        "mu=elementof(cartpow(reals,14))\nsigma=elementof(posreals)\ng=[{}]\ninputs=(mu,sigma)\noutputs=logdensityof(Normal.(mu[g],sigma),[{}])",
        g.join(","),
        y.join(",")
    );
    let histogram = "lambda=elementof(posreals)\ninputs=lambda\n\
                     outputs=logdensityof(iid(Poisson(lambda),12),[1,2,2,3,1,1,2,0,0,1,2,3])"
        .to_string();
    let repeated = "a=elementof(reals)\nb=elementof(reals)\ninputs=(a,b)\n\
                    x=[0.5,1.5,0.5,1.5,0.5,2.5]\n\
                    outputs=logdensityof(Bernoulli.(invlogit.(a .+ b .* x)),[true,false,true,true,false,true])"
        .to_string();
    let regression =
        "beta=elementof(cartpow(reals,2))\nsigma=elementof(posreals)\ninputs=(beta,sigma)\n\
                      design=rowstack([[1.0,0.3],[1.0,0.7],[1.0,1.9],[1.0,2.4]])\n\
                      outputs=logdensityof(Normal.(design*beta,sigma),[0.1,0.9,2.2,2.6])"
            .to_string();
    let plain = "mu=elementof(reals)\ninputs=mu\n\
                 outputs=logdensityof(Normal.(mu,[1.0,2.0,0.5]),[0.25,-1.5,3.0])"
        .to_string();
    // Seventy sites with five small counts each: an indexed Poisson score the
    // emitter's rules partition by site.
    let sites = |cell: &dyn Fn(usize) -> String| (0..350).map(cell).collect::<Vec<_>>().join(",");
    let indexed_poisson = format!(
        "alpha=elementof(cartpow(reals,70))\nsite=[{}]\ninputs=alpha\n\
         outputs=logdensityof(Poisson.(exp.(alpha[site])),[{}])",
        sites(&|i| (i % 70 + 1).to_string()),
        sites(&|i| ((i * 7) % 5).to_string()),
    );
    // A fixed vector stacked as the single column of a matrix.
    let stacked = "x=[0.5,1.5,2.5]\nb=elementof(cartpow(reals,1))\ninputs=b\n\
                   outputs=sum(colstack([x])*b)"
        .to_string();
    // Events of two cells each, and scalar events of a mixture: both score every
    // distinct event once.
    let events = "w=elementof(unitinterval)\np=elementof(cartpow(unitinterval,2))\n\
                  law=normalize(superpose(weighted(w,Bernoulli.(p)),weighted(1-w,Dirac([false,false]))))\n\
                  inputs=(w,p)\n\
                  outputs=logdensityof(iid(law,6),[[0,1],[1,0],[0,1],[1,0],[0,1],[0,0]])"
        .to_string();
    let counts = format!(
        "p=elementof(unitinterval)\ninputs=p\n\
         law=normalize(superpose(weighted(p,Binomial(30,p)),weighted(1-p,Dirac(0))))\n\
         outputs=logdensityof(iid(law,93),[{}])",
        (0..93)
            .map(|i| (i % 31).to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
    // One trial count per observation, and an element read of a fixed slice.
    let trials = "p=elementof(unitinterval)\ninputs=p\n\
                  outputs=logdensityof(Binomial.([5,7,5,9],p),[1,2,3,4])"
        .to_string();
    let slice = "x=elementof(cartpow(reals,4))\ninputs=x\n\
                 outputs=get(get0(x,[3,0,2]),2)*get0(get(x,[4,1]),0)"
        .to_string();
    let scatter = "p=elementof(reals)\ninputs=p\n\
                   outputs=sum(scatter([1.0,2.0,3.0],4,[2,4,2]) .* p)"
        .to_string();
    for source in [
        partition,
        histogram,
        repeated,
        regression,
        plain,
        indexed_poisson,
        stacked,
        events,
        counts,
        trials,
        slice,
        scatter,
    ] {
        assert_eq!(reduced(&source, false), reduced(&source, true), "{source}");
    }
}

#[test]
fn packed_design_matrices_group_the_same_rows_in_both_storage_orders() {
    // Measure the first reduction here. Ordinary lowering already groups
    // repeated rows, so a second pass over that result would report zero.
    let unreduced = |query: &str, pack| {
        let mut m = infer(query, pack);
        let roots = [m.intern("inputs"), m.intern("outputs")];
        flatppl_determinizer::determinize_with_options(
            &m,
            &Default::default(),
            Some(&roots),
            &flatppl_determinizer::LoweringOptions {
                disable_sufficient_statistics: true,
                disable_lowered_stage: true,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let rows = ["[1.0,2.0]", "[1.0,3.0]", "[1.0,2.0]"].repeat(4).join(",");
    let flat = rows.replace(['[', ']'], "");
    let first = ["1.0"; 12].join(",");
    let second = ["2.0", "3.0", "2.0"].repeat(4).join(",");
    for matrix in [
        format!("rowstack([{rows}])"),
        format!("colstack([[{first}],[{second}]])"),
        format!("array([{flat}],[12,2],[1,2])"),
        format!("array([{first},{second}],[12,2],[2,1])"),
    ] {
        let query =
            format!("X={matrix}\nb=elementof(cartpow(reals,2))\ninputs=b\noutputs=sum(exp.(X*b))");
        let mut packed = unreduced(&query, true);
        let mut written = unreduced(&query, false);
        assert_eq!(
            flatppl_determinizer::sufficient_statistics(&mut packed),
            1,
            "{matrix}"
        );
        assert_eq!(flatppl_determinizer::sufficient_statistics(&mut written), 1);
        assert!(flatppl_syntax::print(&packed).contains("[8.0, 4.0]"));
        assert_eq!(
            canonical(&emit(&packed)),
            canonical(&emit(&written)),
            "{matrix}"
        );
        assert_eq!(flatppl_determinizer::sufficient_statistics(&mut packed), 0);
        let mut live = unreduced(&query.replace("inputs=b", "inputs=(b,X)"), true);
        assert_eq!(
            flatppl_determinizer::sufficient_statistics(&mut live),
            0,
            "{matrix}"
        );
    }
}

/// A literal index into a fixed vector resolves to its element in either
/// spelling, 1-based `get` through a name included: an interval bound read
/// from fixed data is then a written number, as a chart needs it.
#[test]
fn literal_indices_into_packed_vectors_resolve_to_their_elements() {
    let source =
        "limits=[1.0,4.0]\nx=elementof(interval(limits[1],limits[2]))\ninputs=x\noutputs=x";
    for pack in [false, true] {
        let mut module = infer(source, pack);
        flatppl_determinizer::resolve_fixed_values(&mut module);
        let x = module.intern("x");
        let rhs = module.binding(module.binding_by_name(x).unwrap()).rhs;
        let Node::Call(call) = module.node(rhs) else {
            panic!("x is not a call");
        };
        assert!(
            matches!(
                module.valueset_of(call.args[0]),
                Some(flatppl_core::ValueSet::Interval(lo, hi)) if *lo == 1.0 && *hi == 4.0
            ),
            "pack={pack}: {:?}",
            module.valueset_of(call.args[0])
        );
    }
}

/// Loaded observations are fixed data in the packed spelling. A rule that asks
/// for fixed observations takes them as it takes the written vector: eighty
/// distinct predictor rows are more groups than runtime observations may have.
#[test]
fn loaded_observations_take_the_rules_of_written_ones() -> Result<(), Box<dyn std::error::Error>> {
    use flatppl_host::{Context, ReductionOutcome};
    let rows = 640;
    let cells = |cell: &dyn Fn(usize) -> String| (0..rows).map(cell).collect::<Vec<_>>().join(",");
    let g = cells(&|i| ((i / 8) % 40 + 1).to_string());
    let x = cells(&|i| format!("{:.1}", (i / 320) as f64));
    let y = cells(&|i| format!("{:.4}", (0.37 * i as f64).sin()));
    let path =
        std::env::temp_dir().join(format!("flatppl-packed-rows-{}.json", std::process::id()));
    std::fs::write(&path, format!("{{\"g\":[{g}],\"x\":[{x}],\"y\":[{y}]}}"))?;
    let written = format!("data=record(g=[{g}],x=[{x}],y=[{y}])");
    let loaded = format!(
        "data=load_data({path:?},cartprod(g=cartpow(posintegers,{rows}),\
         x=cartpow(reals,{rows}),y=cartpow(reals,{rows})))"
    );
    let mut context = Context::default();
    for data in [written, loaded] {
        let query = context.parse(
            &format!(
                "mu=elementof(cartpow(reals,40))\nb=elementof(reals)\nsigma=elementof(posreals)\n\
                 {data}\ninputs=(mu,b,sigma)\n\
                 outputs=logdensityof(Normal.(mu[data.g] .+ b .* data.x,sigma),data.y)"
            ),
            None,
            None,
        )?;
        let report = context.analyze_query(&query, &[], false, true)?;
        let partition =
            report
                .reductions
                .decisions
                .iter()
                .find_map(|decision| match &decision.outcome {
                    ReductionOutcome::Reduced {
                        rule: "repeated predictor rows",
                        partition,
                    } => partition.as_ref(),
                    _ => None,
                });
        assert_eq!(
            partition.map(|p| (p.observations, p.groups, p.singletons)),
            Some((640, 80, 0)),
            "{}",
            &data[..40]
        );
    }
    std::fs::remove_file(path)?;
    Ok(())
}

/// Why inference or lowering refuses `source`, or `None` when both accept it.
fn refusal(source: &str, pack: bool) -> Option<String> {
    let mut module = flatppl_syntax::parse(source).unwrap();
    if pack {
        assert!(module.pack_literal_vectors() > 0, "nothing to pack");
    }
    let errors: Vec<_> = flatppl_infer::infer(&mut module)
        .iter()
        .filter(|d| d.severity == flatppl_infer::Severity::Error)
        .map(|d| d.message.to_string())
        .collect();
    if errors.is_empty() {
        try_lower(&mut module).err().map(|e| e.reason)
    } else {
        Some(errors.join("\n"))
    }
}

/// A check that reads written entries reads packed ones, reals and integers
/// alike, and refuses with the same words. The last case of each is accepted.
#[test]
fn packed_entries_are_refused_as_written_ones() {
    let scaled = |scale: &str| {
        format!(
            "t = elementof(reals)\na = {scale}\n\
             d = pushfwd(x -> x .* a, iid(Normal(mu = 0.0, sigma = 1.0), 3))\n\
             inputs = t\noutputs = t + logdensityof(d, [0.7, -1.2, 2.5])"
        )
    };
    let mixture = |weights: &str| {
        format!(
            "s = rnginit(0)\nw = {weights}\n\
             d = normalize(ksuperpose(Normal, w, mu = [0.5, 1.5], sigma = 1.0))\n\
             inputs = s\noutputs = rand(d, s)"
        )
    };
    let seeded = |seed: &str| {
        format!(
            "t = elementof(reals)\ns = rnginit({seed})\n\
             inputs = t\noutputs = rand(Normal(mu = t, sigma = 1.0), s)"
        )
    };
    for (source, expected) in [
        (scaled("[2.0, 0.0, 1.5]"), Some("zero scale entry")),
        (scaled("[2, 0, 1]"), Some("zero scale entry")),
        (scaled("[2.0, 1.0, 1.5]"), None),
        (mixture("[0.0, 0.0]"), Some("all-zero weights")),
        (mixture("[0, 0]"), Some("all-zero weights")),
        (mixture("[0.0, 1.0]"), None),
        (
            seeded("[42, 256, 0]"),
            Some("has element 256, outside 0..255"),
        ),
        (seeded("[42, 255, 0]"), None),
    ] {
        let written = refusal(&source, false);
        assert_eq!(refusal(&source, true), written, "{source}");
        match (&written, expected) {
            (Some(reason), Some(text)) => assert!(reason.contains(text), "{source}: {reason}"),
            (reason, expected) => assert_eq!(reason.as_deref(), expected, "{source}"),
        }
    }
}

#[test]
fn packed_literals_read_back_as_their_values() {
    let module = infer("x = [1.5, 2.5, 3.0]\ny = [true, false]\n", true);
    for (name, expected) in [
        ("x", Packed::Real([1.5, 2.5, 3.0].into())),
        ("y", Packed::Bool([true, false].into())),
    ] {
        let binding = module
            .bindings()
            .find(|(_, b)| module.resolve(b.name) == name)
            .unwrap()
            .1;
        assert_eq!(module.node(binding.rhs), &Node::Packed(expected));
    }
    // Printed source spells the array literal the packed node stands for.
    let printed = flatppl_syntax::print(&module);
    assert!(printed.contains("[1.5, 2.5, 3.0]"), "{printed}");
}
