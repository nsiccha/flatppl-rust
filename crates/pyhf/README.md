# flatppl-pyhf — pyhf / HistFactory → FlatPPL importer

Import pyhf JSON models and workspaces into [`flatppl-core`](../core), following the
HistFactory part of the HS³/RooFit profile in flatppl-design §12. Import only.

* `read_pyhf(json)` — pyhf models or workspaces (top-level `channels`).
* `read_pyhf_with(json, &PyhfOptions)` — the same, with a selected measurement,
  external observations or external constraint centres.

Covers the histfactory modifiers normfactor / shapesys / normsys / histosys / lumi /
staterror / shapefactor. Out-of-scope constructs fail loud rather than mis-convert, and every
emitted module is re-parsed to validate it. The HistFactory channel lowering is also what
[`flatppl-hs3`](../hs3) uses for a native HS3 `histfactory_dist`; that crate depends on this
one, never the reverse.

Drives the `flatppl convert --from pyhf` verb in [`flatppl-cli`](../cli).

Model-only JSON accepts `channels` and optional top-level `parameters`. It uses
the same modifier and auxiliary-constraint lowering as workspace JSON. Each
channel exposes an observed-count input, for example
`singlechannel_observed = external(cartpow(nonnegreals, 2))`.
Supply it through the host or an ordinary module load:

```flatppl
model = load_module("model.flatppl", singlechannel_observed = [5.0, 10.0])
```

These inputs accept integer or fractional counts, so model-only likelihoods use
`hepphys.ContinuedPoisson`. This is a density extension, not a sampling distribution.
Auxiliary observations use the modifier defaults or configured `auxdata`, just
as workspace imports do. Fit settings (`inits`, `bounds`, `fixed`) do not change
the likelihood. Model-only input declares no parameter of interest.

Workspace imports with bound observations require observations for every channel.
Integer-count workspaces keep `Poisson`; fractional-count channels use `ContinuedPoisson`.

`PyhfOptions` changes three things. `measurement` selects a workspace measurement
by name, where pyhf takes the first. `Observations::External` leaves a workspace's
observed counts as external inputs, like a model-only document, with
`ContinuedPoisson`. `Auxiliary::External` makes each constraint's centre a field
of one record external, for example
`pyhf_auxdata = external(cartprod(alpha = reals, gamma = cartpow(nonnegreals, 2)))`.
Its fields follow pyhf's `auxdata_order`, so its flat layout is pyhf's
`config.auxdata`. Gaussian centres are reals and Poisson centres are non-negative
reals. The nominal values are the settings record's `auxdata`. The CLI flags are
`--measurement NAME`, `--observations external` and `--auxiliary external` on
`flatppl convert --from pyhf`.

Each workspace measurement becomes a literal record named
`pyhf_measurement_<name>`, with the name sanitized like a channel name. A
model-only document gets one `pyhf_measurement`. No query reads the record, so
it never changes emitted StableHLO. Its fields:

* `name`, `selected` (the measurement the likelihood uses), and `poi`, the
  emitted parameter name as a string. `poi` is absent when none is declared.
* `parameters`, in pyhf's registration order (`config.par_order`). Each entry
  has `pyhf` (the original name), `type` (the pyhf modifier type: `normfactor`,
  `normsys`, `histosys`, `shapesys`, `staterror`, `shapefactor` or `lumi`),
  `init`, `lo`, `hi` and `fixed`, and for a constrained parameter `constraint`
  (`"normal"` or `"poisson"`), `width` and nominal `auxdata`. A name that
  normsys and histosys share is one parameter of type `histosys`, the first in
  pyhf's registration order of types. pyhf's per-modifier
  defaults apply first, then the measurement's `inits`, `bounds`, `fixed`,
  `auxdata`, `sigmas` and `factors`. Scalar parameters have scalar values,
  vector parameters one value per component.
* `channels`: per channel, `name`, `bins`, and the `observed` and `expected`
  binding names.

The full pyhf likelihood batches consecutive channels with the same count
distribution. It preserves parameter order and shared nuisance parameters.
Named channel models and likelihoods remain available for individual queries.

Independent oracle values for the HistFactory constructs are in
[`../hs3/ORACLES.md`](../hs3/ORACLES.md).
