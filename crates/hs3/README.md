# flatppl-hs3

This crate imports native HS3 documents into FlatPPL. It reads the declared HS3 version and supports the 0.3 format and legacy ROOT files. The `hs3` feature enables the importer in the FlatPPL CLI.

```sh
flatppl convert --from hs3 --check model.json
flatppl convert --from hs3 model.json model.zip
flatppl convert --from hs3 model.json model.flatppl
flatppl convert --from hs3 --hs3-strict model.json model.flatppl
```

`--check` checks the HS3 0.3 specification and exits without writing output. Diagnostics identify the offending fields by JSON Pointer. Normal conversion runs the same checks. For an input named `*.hs3.json`, the CLI infers the input format.

## Workspaces

For HS3 0.3, a `.zip` output keeps the analyses together in `main.flatppl`. The module reads observations from JSON files in `data/`. Combined datasets refer to their components. Empty event lists and categorical event data stay in the module. A `.flatppl` output embeds the data.

HistFactory templates live in `templates/`. The converter uses Safetensors when it takes less space than JSON before ZIP compression. It stores coefficients as 64-bit floats and indices as 64-bit integers.

Select an analysis by name. For example, if `observed` and `expected` each take a single parameter `mu`, one query can compare both at the same point.

```flatppl
flatppl_compat = "0.1"
model = load_module("model.zip")
mu = elementof(reals)
point = (mu = mu)
inputs = mu
outputs = (observed = logdensityof(model.observed, point),
           expected = logdensityof(model.expected, point))
```

## ROOT compatibility

The default mode recovers omitted constants from fixed axes in `default_domain` or constant entries in `default_values`. For ROOT exports, a missing free parameter with a matching initial value and range remains free. The converter also recognizes derived auxiliary variables, paired modifier labels and `**` powers. The CLI summarizes warnings by section. Use `--check` for all locations or `--hs3-strict` to reject these extensions.

RooFit can use one Gaussian response for two measurements. With `x = reading` and `mean = signal`, a dataset containing `reading` scores the reading at a given signal. A dataset containing only `signal` scores the signal at a given reading. Each likelihood normalizes over its observed axis.

The converter warns when it exchanges `x` and `mean`. This requires a ROOT export, two direct variables and a width independent of the observed mean. For ROOT 0.2 files with such a pairing, the converter reads observations from entries and ranges from domains, then applies the 0.3 checks.

For ROOT exports, HistFactory clips a negative interpolated shape to zero before applying sample scales. Strict mode uses the HS3 sum of additive shifts without clipping.

When a document lists ROOT in `metadata.packages` and has no likelihoods, the converter can infer standalone distribution ranges from unbinned data. All datasets must agree on axis names and ranges, and each axis must match `default_domain`. The CLI warns which axes it used. This creates no likelihood and leaves free parameters visible. Strict mode disables this inference.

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
| `read_hs3_workspace(source, mode)` | HS3 0.3 conversion and a map of relative data paths to JSON bytes |
| `check_hs3(source)` | Strict HS3 0.3 validation |
| `read(source)` | Native HS3 or a pyhf workspace, selected by its top-level `channels` key |

See the [released HS3 specification](https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/tree/v0.3), the [HS3TestSuite fixtures](https://github.com/hep-statistics-serialization-standard/HS3TestSuite) and the [distribution reference checks](ORACLES.md).
