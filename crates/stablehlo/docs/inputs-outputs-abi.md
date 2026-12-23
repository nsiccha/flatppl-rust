# The `inputs` / `outputs` compilation ABI

`flatppl-stablehlo` emits a StableHLO `func.func` from a determinized FlatPDL
module. FlatPDL has no marker for *which* binding is a function argument or
*which* is the result, so the emitter needs to be told. This document describes
the explicit ABI a model declares with two reserved bindings, `inputs` and
`outputs`, and the default convention used when they are absent.

## Default convention (no `inputs` / `outputs`)

With neither binding present, `@logdensity` is emitted from a convention:

- every `elementof` parameter becomes an argument, in source order;
- the **last public binding** is the single result (it must contain a density
  term, else emission refuses).

This is adequate for a self-contained scoring model whose density is the last
binding. It is fragile once cross-module grafting (a `load_module` query
scoring a foreign `posterior`) reorders bindings, and it offers no way to make
observed data a runtime argument — data reached by the query is emitted as
`stablehlo.constant`. The CLI prints a one-line deprecation warning on this
path and encourages declaring the ABI explicitly.

## Declaring the ABI

```
inputs  = v | (v1, v2, …)
outputs = v | (v1, v2, …)
```

Both are reserved top-level binding names; each is a single value or a tuple,
and **tuple order is the ABI order** of the emitted function. When a model
declares either binding:

- dead-code elimination is rooted on `{inputs, outputs}` — the emitted module
  keeps the backward cone feeding the outputs plus the declared inputs, and
  drops everything else (a constant that feeds an output but descends from no
  input is kept — it is needed to compute the result);
- the emitter reads the ABI off the determinized module directly, rather than
  guessing positionally.

The ABI applies to `--mode logdensity` only; `--mode sample` ignores it.

### `inputs` — the arguments

Each `inputs` entry becomes a `func.func` argument, typed by its FlatPPL phase:

| Entry | Emitted argument |
|---|---|
| `elementof(S)` parameter | argument (inferred element kind: real / int / bool) |
| `external(S)` input | argument typed from `S` |
| `load_data(source, S)` input | argument(s) shaped from the declared valueset `S` — **`source` is never read**, and the values are never baked; they are the runtime argument |

A `load_data` input's shape comes from its declared `valueset` and nothing else
(spec §07 `load_data`: "`valueset` fully determines the result's shape"; §13
`sec:determinization-signature`: "function argument (shape from its `valueset`,
contents at runtime)"). The emitter never opens the file, so a model emits
whether or not the source exists. `anything` declares no shape and refuses.

An aggregate valueset — a table `cartpow(cartprod(a = S1, b = S2, …), N)` or a
record `cartprod(a = S1, …)` — has no single tensor form, so **one `inputs` entry
becomes one argument per tensor leaf, depth-first in declared field order**: a
scalar column of an `N`-row table is `tensor<N×f32>`, a `cartpow(reals, k)`
column is `tensor<N×k×f32>`, a scalar field of a record is `tensor<f32>`, and a
nested record field contributes its own leaves in place. Field access on the
binding (`data.y`, `p.inner.v`) resolves to that leaf's argument, and argument
numbering runs over the flattened list, so an entry after a destructured one
shifts by its leaf count. No `stablehlo.tuple` is used.

**A dynamic row count emits `?` columns, and nothing checks them at run time.**
A valueset whose power is non-literal — `cartpow(cartprod(x, y), n)` with
`n = external(posintegers)` — has no statically known row count, so its column
arguments type `tensor<?xf32>`. The `n` argument is emitted alongside them as an
ordinary `tensor<i32>` input, but **nothing ties the runtime length of those
columns to the value passed as `n`**: the host is responsible for supplying
consistent shapes, and a mismatch is neither refused here nor detected by the
emitted module. A model that needs the length pinned at compile time should
declare a literal row count.

`inputs` is **authoritative and exhaustive**: every `elementof` parameter in
the module must appear in it, or emission refuses. A binding that is neither an
`elementof` parameter nor a fixed `external`/`load_data` input (e.g. a literal
or a derived computation) cannot be an argument and refuses. A fixed-phase input
the query reaches but that is not listed in `inputs` refuses, pointing at the
ABI.

### `outputs` — the results

Each `outputs` entry is a `logdensityof(M, point)` query (spec §06 — a measure
and the point to evaluate it at) or any other deterministic value.
Determinization reduces each to a deterministic expression before emission. The
function returns the outputs in declared order (a single value, or several
results for multiple outputs).

A record-valued output — a `record(...)`, a §07 table reduction such as
`sum(data)`, a table row `data[i]` — contributes **one result per tensor leaf,
depth-first in declared field order**, the same flattening the inputs use.
`flatppl-host` records each leaf's path in the query `Schema`.

```
data = elementof(cartpow(cartprod(x = reals, y = reals), 4))
inputs  = data
outputs = record(m = mean(data), first = data[1])
```

```mlir
func.func @logdensity(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>)
    -> (tensor<f32>, tensor<f32>, tensor<f32>, tensor<f32>)
```

The results are `m.x`, `m.y`, `first.x`, `first.y`.

### Machine-readable signature

Use `flatppl stablehlo model.flatppl --metadata abi.json -o model.mlir`
in logdensity mode. The emitter writes the function name (`entry`) and
the ordered `inputs` and `outputs` as JSON. Each leaf has a dotted `name`,
a physical `dtype` and a `shape`. A scalar has shape `[]`.
A runtime dimension uses `null`. A tuple path uses one-based positions.

For a declared `x = external(cartpow(reals, [n, 2]))` with an input `n`,
the input entry for `x` at double precision is

```json
{"name":"x","dtype":"f64","shape":[null,2],"extent_inputs":["n",null],"parameter":false}
```

An `extent_inputs` entry names a scalar input used directly as an axis
length. A `null` entry carries no such constraint. The `parameter` flag
marks leaves of `elementof` inputs. With `--ad-wrt`, the output list also
includes the derivative leaves. The separate `runtime_status` entry is
either `null` or an object with `index`, `dtype`, `shape` and `codes`.

## Random states (`--mode sample`)

`@sample` takes the random state first, as `%key: tensor<2xui64>`, then the free
parameters. It returns the draws, then the advanced state:

```
func.func @sample(%key: tensor<2xui64>, %arg0: tensor<f32>) -> (tensor<f32>, tensor<2xui64>)
```

Pass the returned state to the next call. A state is opaque (§07): take it from
`rnginit(seed)` or from an earlier call, and never write one by hand. Internally, a
THREE_FRY state is `[key, counter]`, so two hand-written states that differ only in
the counter word give overlapping streams, and their draws are correlated. `rnginit`
hashes its seed, so distinct seeds give separate streams.

To get the state for a seed, emit a query whose output is `rnginit(seed)`:

```
seed = elementof(nonnegintegers)
state = rnginit(seed)
inputs = (seed)
outputs = (state)
```

Its `@logdensity` maps an integer seed to the `tensor<2xui64>` state, followed by
the [runtime status](#runtime-status).

## Runtime status

Programs with runtime checks return one trailing integer status after the
authored result leaves. The module attribute `flatppl.runtime_status` gives its
zero-based result index. `flatppl-host` also exports `runtime_status` metadata
with its `index`, `dtype`, `shape` and the sorted nonzero `codes` the status can
report. The authored output schema excludes it.
Programs without checks retain their original result signature.

| Status | Meaning |
|---|---|
| 0 | No error |
| 1 | Source index outside the selected axis |
| 2 | Real-to-integer conversion outside the target integer width |
| 3 | Quantile probability outside [0, 1]; NaN propagates without an error |
| 4 | Linear system has no nonsingular factorization |
| 5 | Inverse-uniform variate outside [0, 1] |
| 6 | RNG seed outside its integer or byte-vector domain |
| 7 | Categorical probabilities with a negative or non-finite cell, or a zero total; this includes the weights of a sampled `ksuperpose` mixture |
| 8 | `bincounts` edges that do not strictly increase; this includes the `__bin_edge_check_<n>` term a determinized `BinnedPoissonProcess` keeps for edges known only at run time |
| 9 | A distribution parameter outside its declared value set |

The status uses `i32` for float32 emission and `i64` for float64 emission.
It is scalar for an ordinary call. Host batching adds the host batch shape,
with one status per call. Authored array axes and callable batch axes reduce
into that call's status. Executed loop iterations preserve the first error.

Status 9 checks each parameter of a §08 or §09 distribution against the value
set that section declares, for example `sigma = elementof(posreals)` for
`Normal`. A scalar set on a vector parameter applies to each element.
`stdsimplex(n)` requires nonnegative cells with a finite sum within
`8 n ε max(sum, 1)` of one, the tolerance of `in(p, stdsimplex(n))`, with `ε` the
machine epsilon of the emitted precision. A NaN parameter propagates
without an error, as for status 3, so a `reals` parameter has no check. A
positive definite matrix requires a Cholesky factor with a positive, finite
diagonal. The check reads the factor that the density or sampler computes anyway.
A matrix that is not positive definite gives a NaN factor, so a NaN matrix also
reports status 9. A Categorical sample checks status 7 first, so `p` with a
negative, non-finite or zero-total cell reports 7 and only a total away from one
reports 9. No check is emitted for a parameter whose value set is known at
emit time:

- A constant inside its set. A constant outside its set refuses emission.
- A result of a function whose §07 result set lies inside the parameter's set:
  `exp(a)` for `posreals`, `invlogit(a)` for `unitinterval`, `softmax(v)` for
  `stdsimplex(n)`. The dotted form applies the same rule to each element.

Input arguments are always checked. The ABI does not enforce the set an `inputs`
entry declares. `flatppl stablehlo --check-parameters=false`
(`EmitOptions::check_parameters`) emits no runtime parameter checks. Constants
are still checked at emit time.

Checks execute inside StableHLO before clamping gathers or unsafe conversions.
Invalid calls use safe internal operands, but their returned values are not
valid results. Hosts must reject any nonzero status, including unknown codes,
before exposing those values. For status 9 a host may instead replace the call's
results with NaN, which an MCMC sampler rejects as a proposal. A density of `-inf`
is not an error.

The Python adapter exposes the status through JAX `checkify`. A host may carry
the status through a larger compiled computation and check it once afterward.
Rust emits the program and metadata. It does not execute these checks.

## Worked examples

Ordered arguments, single result — `inputs` names the three parameters, so they
become `%arg0..%arg2` in that order:

```
alpha = elementof(reals)
beta  = elementof(reals)
sigma = elementof(posreals)
mu    = alpha .+ beta .* [1.0, 2.0]
y     = draw(Normal.(mu, sigma))
inputs  = (alpha, beta, sigma)
outputs = logdensityof(lawof(record(y = y)), record(y = [1.1, 2.2]))
```

```mlir
func.func @logdensity(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<f32>) -> tensor<f32>
```

Multiple outputs — the function returns a tuple in `outputs` order (here a
likelihood and a posterior, both functions of the one input `mu`):

```
mu = elementof(reals)
inputs  = mu
outputs = (logdensityof(L, record(a = mu)), logdensityof(post, record(a = 0.5)))
```

```mlir
func.func @logdensity(%arg0: tensor<f32>) -> (tensor<f32>, tensor<f32>)
```

Data as a runtime argument — a `load_data` input listed in `inputs` is a tensor
shaped from its valueset, so one compiled module scores any length-3 data vector
without re-emitting; the data is not a constant:

```
mu = elementof(reals)
y  = load_data("d.csv", cartpow(reals, 3))
inputs  = (mu, y)
outputs = logdensityof(post, record(a = mu))
```

```mlir
func.func @logdensity(%arg0: tensor<f32>, %arg1: tensor<3xf32>) -> tensor<f32>
```

One CSV holding several columns — the single `data` entry destructures into its
two columns in declared order, so `data.y` is `%arg2`:

```
mu   = elementof(reals)
data = load_data("d.csv", cartpow(cartprod(x = reals, y = reals), 3))
inputs  = (mu, data)
outputs = logdensityof(L, record(a = mu))
```

```mlir
func.func @logdensity(%arg0: tensor<f32>, %arg1: tensor<3xf32>, %arg2: tensor<3xf32>) -> tensor<f32>
```

Fallback — a model with neither binding still emits, from the last-public-binding
convention, with a deprecation warning:

```
mu = elementof(reals)
lp = logdensityof(lawof(record(a = draw(Normal(mu = mu, sigma = 1.0)))), record(a = 0.5))
```

```
warning: no inputs/outputs bindings; using the legacy last-public-binding query — declare inputs/outputs for an explicit ABI
```

```mlir
func.func @logdensity(%arg0: tensor<f32>) -> tensor<f32>
```

## Query modules (`load_module`)

A common use is a small query module that composes a pristine model and scores
it:

```
m = load_module("model.flatppl")
t_alpha = elementof(reals)
t_beta  = elementof(reals)
inputs  = (t_alpha, t_beta)
outputs = logdensityof(m.posterior, record(alpha = t_alpha, beta = t_beta))
```

Note the free-parameter **binding** names are prefixed (`t_alpha`, not
`alpha`): a bare `alpha` would collide with the loaded model's own `alpha`
binding across the independent module namespaces and refuse. The record
**field** names stay the variate names the model itself uses.

## Where this lives in the code

- `modes::read_abi` — reads the `inputs`/`outputs` bindings into an `Abi`
  (input binding symbols in order; output query nodes in order); `None` when
  neither binding is present (the fallback signal).
- `modes::emit_logdensity_abi` — the ABI emission path: exhaustiveness check,
  ordered arguments, ordered results.
- `modes::bind_input` / `modes::bind_leaves` — the argument(s) one
  `inputs` entry contributes, including the depth-first destructuring;
  `Emitter::bind_field` / `Emitter::lower_field` route a field access to its
  argument.
- `modes::lower_output` — the result(s) one output contributes; a record
  output flattens through `Emitter::lower_value`.
- The CLI verb (`flatppl stablehlo`) recognizes `inputs`/`outputs` on the
  surface model and roots determinization DCE on them. It reads no data file.
