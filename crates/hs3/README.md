# flatppl-hs3

This crate imports native HS3 documents into FlatPPL. It reads the declared HS3 version and supports the 0.3 format and legacy ROOT files. The `hs3` feature enables the importer in the FlatPPL CLI.

```sh
flatppl convert --from hs3 --check model.json
flatppl convert --from hs3 model.json model.flatppl
flatppl convert --from hs3 --hs3-strict model.json model.flatppl
```

`--check` checks the HS3 0.3 specification and exits without writing output. Diagnostics identify the offending fields by JSON Pointer. Normal conversion runs the same checks. For an input named `*.hs3.json`, the CLI infers the input format.

Some ROOT exports omit fixed parameters from the domains and parameter point selected by an analysis. By default, the converter recovers a missing constant from a fixed axis in `default_domain` or a constant entry in `default_values`. The CLI warns for each recovered value. `--check` and `--hs3-strict` report these omissions as errors.

## Likelihoods

The likelihood retains its HS3 name. Evaluate it at a record of free parameters, for example `logdensityof(L, record(mu = 1.0))`. The converter binds fixed parameters to their selected values. It normalizes each distribution on its paired data range or selected domain and retains data-only terms in the log likelihood.

A likelihood with `data: null` groups the model measures and auxiliary scores for later use. An analysis with an explicit prior and observed data also exposes its posterior. When several analyses select one likelihood, each analysis exposes its own view. The likelihood name denotes the first listed analysis's likelihood. Conflicting analysis names receive a numeric suffix.

A pure-model analysis with a prior exposes the pair `(model, prior)`. Empty domains and parameter points declare no parameters and generate no preset binding.

HistFactory predictions use the modifier parameters in the document. Constraint densities enter exactly where the likelihood lists them. Weighted event datasets retain their exponents. An extended event dataset contributes one total-count term, including for a present empty dataset.

Categorical axes support selection keys and histogram bins. A free parameter over string labels requires a finite categorical set in FlatPPL and produces a conversion error. Provisional data uncertainties also produce a conversion error because HS3 leaves their likelihood undefined. Numerical normalization of a general density requires an executor with integration support.

The official HS3TestSuite fixtures at [26c042d](https://github.com/hep-statistics-serialization-standard/HS3TestSuite/tree/26c042da7aad9a0f950c231a928cab4718d32c9d) declare version 0.2. Legacy FFT convolution produces an explicit error. The 0.3 checks also exercise documents exported by RooFit.

## Rust API

| Function | Result |
| --- | --- |
| `read_hs3(source)` | Converted native HS3 module with ROOT compatibility |
| `read_hs3_with(source, Hs3Mode::Strict)` | Converted module, warnings and legacy-analysis status |
| `check_hs3(source)` | Strict HS3 0.3 validation |
| `read(source)` | Native HS3 or a pyhf workspace, selected by its top-level `channels` key |

See the [released HS3 specification](https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/tree/v0.3), the [HS3TestSuite fixtures](https://github.com/hep-statistics-serialization-standard/HS3TestSuite) and the [distribution reference checks](ORACLES.md).
