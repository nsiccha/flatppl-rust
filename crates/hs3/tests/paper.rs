//! Integration tests for HS3 paper appendix examples A.1 and A.2.
use flatppl_syntax::{Syntax, parse, print_with};

const FIXTURE_GAUSSIAN: &str = include_str!("fixtures/paper_gaussian.json");
const FIXTURE_PRODUCT: &str = include_str!("fixtures/paper_product.json");
const FIXTURE_HISTFACTORY: &str = include_str!("fixtures/paper_histfactory.json");

/// HS3 paper A.1: single gaussian_dist + unbinned data (1 entry) + sigma const:true.
#[test]
fn paper_gaussian_converts() {
    let m =
        flatppl_hs3::read(FIXTURE_GAUSSIAN).expect("paper_gaussian.json must parse and convert");
    let text = print_with(&m, Syntax::Minimal);

    // Univariate gaussian lowers to a bare measure (no relabel); the observable
    // name `x` is carried by the data table / domain below.
    assert!(
        text.contains("gauss_x = Normal(mu = mu, sigma = sigma)"),
        "expected bare Normal lowering, got:\n{text}"
    );
    // The unbinned data (one entry, 1.27) is embedded as a single-column `table`
    // keyed by the observable axis `x` (spec §03 data carrier).
    assert!(
        text.contains("obs_gaussian_channel = table(x = [1.27])"),
        "observed-data table mismatch (expected table(x = [1.27])), got:\n{text}"
    );
    // The data axis carries no min/max here, so its domain is the unbounded reals.
    assert!(
        text.contains("obs_gaussian_channel_domain = cartprod(x = interval(neg(inf), inf))"),
        "data domain mismatch, got:\n{text}"
    );
    assert!(
        text.contains("elementof"),
        "missing elementof (free param), got:\n{text}"
    );
    // sigma is const:true -> fixed(...)
    assert!(text.contains("fixed"), "missing fixed(sigma), got:\n{text}");
    // The single observation over one observable is observed against the table
    // column vector under a one-row iid plate.
    assert!(
        text.contains("obs = likelihoodof(iid(gauss_x, 1), get(obs_gaussian_channel, \"x\"))"),
        "likelihood wiring mismatch, got:\n{text}"
    );

    // Round-trip: emitted FlatPPL must re-parse without error.
    let parsed = parse(&text);
    assert!(
        parsed.is_ok(),
        "emitted FlatPPL must re-parse cleanly: {:?}\n\nEmitted text:\n{text}",
        parsed.err()
    );
}

/// HS3 paper A.3: native histfactory_dist (3 samples, normsys + normfactor +
/// staterror) + binned observation.
#[test]
fn paper_histfactory_converts() {
    let module = flatppl_hs3::read(FIXTURE_HISTFACTORY).expect("read failed");
    let text = print_with(&module, Syntax::Minimal);
    eprintln!("=== A.3 conversion ===\n{text}\n=== end ===");

    assert!(text.contains("Poisson"), "missing Poisson, got:\n{text}");
    assert!(
        text.contains("hepphys.interp_poly6_exp(") || text.contains("interp_"),
        "missing normsys interp, got:\n{text}"
    );
    assert!(
        text.contains("Normal"),
        "missing Normal (aux), got:\n{text}"
    );
    assert!(
        text.contains("joint_likelihood"),
        "missing joint_likelihood, got:\n{text}"
    );
    // Observed bin contents [122.0, 112.0], in order, bound as the channel's
    // observed counts and fed to its observation term. Pin the exact bracketed
    // vector so a reordered observation array fails.
    assert!(
        text.contains("model_channel1_observed = [122.0, 112.0]")
            && text.contains(
                "model_channel1_likelihood = \
                 likelihoodof(model_channel1_model, model_channel1_observed)"
            ),
        "observed-data likelihood mismatch (expected [122.0, 112.0]), got:\n{text}"
    );
    assert!(!text.contains("fn("), "not point-free, got:\n{text}");

    // staterror aux: ROOT-default Poisson (Barlow–Beeston) constraint on the
    // per-bin mcstat scales, emitted as a ContinuedPoisson. Numerical
    // conformance vs ROOT/pyhf is covered in the flatppl-js cross-engine suite.
    assert!(
        text.contains("hepphys.ContinuedPoisson") && text.contains("mcstat"),
        "expected a ContinuedPoisson staterror constraint on mcstat, got:\n{text}"
    );

    // Round-trip parse.
    let parsed = parse(&text);
    assert!(
        parsed.is_ok(),
        "round-trip parse failed: {:?}\n\nEmitted text:\n{text}",
        parsed.err()
    );
}

/// HS3 paper A.2: product_dist (g1,g2) + unbinned data (10 entries).
#[test]
fn paper_product_converts() {
    let m = flatppl_hs3::read(FIXTURE_PRODUCT).expect("paper_product.json must parse and convert");
    let text = print_with(&m, Syntax::Minimal);

    // product_dist over the SAME observable x → normalized pointwise density
    // product (§12), not a joint.
    assert!(
        text.contains(
            "prod = normalize(logweighted(functionof(logdensityof(_parameters_, _x_), x = _x_, parameters = _parameters_), g1, g2))"
        ),
        "shared-variate product_dist lowering mismatch, got:\n{text}"
    );
    assert!(
        !text.contains("joint("),
        "same-variate product must not lower to joint, got:\n{text}"
    );
    // two Normal distributions (g1 and g2)
    let normal_count = text.matches("Normal").count();
    assert!(
        normal_count >= 2,
        "expected at least 2 Normal calls, got {normal_count}:\n{text}"
    );
    // likelihoodof from likelihood
    assert!(
        text.contains("likelihoodof"),
        "missing likelihoodof, got:\n{text}"
    );
    // The 10 unbinned toy-data entries become the `toy` table's `x` column, in
    // order. Pin the exact column RHS (a reordered or truncated array fails),
    // its companion data domain, and the wiring into likelihoodof.
    assert!(
        text.contains(
            "toy = table(x = [-0.028567328469794262, -0.09758959924367261, 0.8301414329794277, \
             -0.18001364208465098, 0.8853988033587967, -0.2791754160017632, 1.168603380508273, \
             2.290388749097474, 0.18297688463530193, 1.8448742587493427])"
        ),
        "toy-data table mismatch, got:\n{text}"
    );
    assert!(
        text.contains("toy_domain = cartprod(x = interval(-10.0, 10.0))"),
        "toy data domain mismatch, got:\n{text}"
    );
    // 10 unbinned entries over one observable = N iid observations: the model is
    // plated `iid(prod, 10)`, observed against the table column `toy.x`.
    assert!(
        text.contains("likelihood = likelihoodof(iid(prod, 10), get(toy, \"x\"))"),
        "toy-data likelihood wiring mismatch, got:\n{text}"
    );

    // Round-trip: emitted FlatPPL must re-parse without error.
    let parsed = parse(&text);
    assert!(
        parsed.is_ok(),
        "emitted FlatPPL must re-parse cleanly: {:?}\n\nEmitted text:\n{text}",
        parsed.err()
    );
}
