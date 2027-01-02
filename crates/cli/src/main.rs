//! `flatppl` — the FlatPPL command-line driver.
//!
//! Thin wiring over the library crates: argument parsing, format dispatch by
//! file extension, and I/O. All conversion logic lives in the library crates —
//! `flatppl-syntax` / `flatppl-flatpir` for FlatPPL text and IR, and
//! `flatppl-hs3` for HS3 / pyhf import — the libraries are the test target, the
//! CLI is the surface. Later toolchain capabilities (infer, lower, check)
//! arrive as further subcommands.

use std::process::ExitCode;

#[cfg(any(
    feature = "convert",
    feature = "infer",
    feature = "determinize",
    feature = "stablehlo",
    feature = "stan"
))]
use std::fs;
#[cfg(any(
    feature = "convert",
    feature = "infer",
    feature = "determinize",
    feature = "stablehlo",
    feature = "stan"
))]
use std::path::Path;
#[cfg(any(
    feature = "convert",
    feature = "infer",
    feature = "prepare",
    feature = "determinize",
    feature = "stablehlo",
    feature = "stan"
))]
use std::path::PathBuf;

#[cfg(any(feature = "convert", feature = "infer"))]
use clap::ValueEnum;
use clap::{CommandFactory, Parser, Subcommand};
#[cfg(any(
    feature = "convert",
    feature = "infer",
    feature = "prepare",
    feature = "determinize",
    feature = "stablehlo",
    feature = "stan"
))]
use flatppl_cli::Failure;
#[cfg(any(
    feature = "convert",
    feature = "infer",
    feature = "determinize",
    feature = "stablehlo",
    feature = "stan"
))]
use flatppl_cli::Format;
#[cfg(feature = "convert")]
use flatppl_cli::SyntaxLevel;
#[cfg(any(feature = "convert", feature = "infer"))]
use flatppl_cli::banner;
use flatppl_cli::report;
#[cfg(any(feature = "infer", feature = "prepare"))]
use flatppl_cli::resolve::CliResolver;
#[cfg(any(feature = "convert", feature = "optimise"))]
use flatppl_cli::write_module;
#[cfg(feature = "fmtlint")]
use flatppl_cli::{run_fmt, run_lint};
#[cfg(any(feature = "infer", feature = "prepare"))]
use flatppl_fileaccess::Location;
#[cfg(any(
    feature = "optimise",
    feature = "determinize",
    feature = "stablehlo",
    feature = "stan"
))]
use flatppl_optimise::{RulePolicy, RuleSelector};

#[derive(Parser)]
#[command(name = "flatppl", version, about = "FlatPPL toolchain driver")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Report structural components, Normal coordinates, and Rust StableHLO posterior sampling.
    #[cfg(feature = "determinize")]
    Analyze {
        input: PathBuf,
        /// Declare a query input as data. Other inputs remain parameters.
        #[arg(long = "data-input")]
        data_inputs: Vec<String>,
    },
    /// Write a portable ZIP containing a FlatPPL model, its imports, and its data.
    /// Remote sources must already be cached with `flatppl prepare`.
    #[cfg(any(feature = "infer", feature = "prepare"))]
    Pack {
        input: PathBuf,
        /// New archive path. Existing files are never overwritten.
        output: PathBuf,
    },
    /// Extract a bundle into a new directory. Existing directories are never reused.
    #[cfg(any(feature = "infer", feature = "prepare"))]
    Unpack {
        input: PathBuf,
        destination: PathBuf,
    },
    /// Convert between FlatPPL, FlatPIR, and the FlatPIR JSON encoding, or
    /// render a model as mathematics (`.html`, `.md`, `.tex`, `.typ`).
    ///
    /// Formats are inferred from the file extensions (`.flatppl` / `.flatpir` /
    /// `.flatpir.json`, `.html` / `.md` / `.markdown` / `.tex` / `.typ` for
    /// mathematics, and `.hs3.json` / `.pyhf.json` / `.formula.json` for import).
    /// Converting to the same format canonicalizes the file. `.flatpir.json` is
    /// an alternate representation of FlatPIR (same content, including `%meta`
    /// annotations). `--from hs3` / `--from pyhf` force HS3 / pyhf import of any
    /// JSON file (and override the extension); both need the optional `hs3` feature.
    /// Formula input needs the `formula` feature and accepts a table in JSON or `--data`.
    #[cfg(feature = "convert")]
    Convert {
        /// Input file (`.flatppl`, `.flatpir`, `.flatpir.json`, native HS3 JSON
        /// with `--from hs3`, or pyhf model/workspace JSON with `--from pyhf`). A local
        /// path — a model with remote `load_module` deps must be pre-fetched
        /// with `flatppl prepare`.
        input: PathBuf,
        /// Output file (`.flatppl`, `.flatpir`, `.flatpir.json`, `.html`, `.md`, `.markdown`, `.tex`, `.typ`).
        /// For HS3 0.3, use `.zip` to bundle the model and its separate data files.
        #[arg(required_unless_present = "check")]
        output: Option<PathBuf>,
        /// HS3 input only. Report HS3 specification violations and exit without writing output.
        #[arg(long)]
        check: bool,
        /// HS3 input only. Reject ROOT compatibility exceptions.
        #[arg(long)]
        hs3_strict: bool,
        /// FlatPPL output syntax level (ignored for FlatPIR output):
        /// `full` re-applies all syntactic sugar (operators, indexing,
        /// lambdas, `:=`); `minimal` emits the lowered function-call form.
        #[arg(long, value_enum, default_value_t = SyntaxLevel::Full)]
        syntax: SyntaxLevel,
        /// Input format: `auto` infers from the file extension (`.flatppl` /
        /// `.flatpir`, and `.hs3.json` / `.pyhf.json`); `hs3` reads a native HS3
        /// JSON document (`distributions`, `likelihoods`, …); `pyhf` reads a pyhf
        /// model or workspace JSON document (top-level `channels` array). `formula`
        /// reads a formula specification. Explicit formats override the extension.
        #[arg(long, value_enum, default_value_t = FromFormat::Auto)]
        from: FromFormat,
        /// pyhf input only: the workspace measurement whose configuration the
        /// model uses. pyhf takes the first.
        #[arg(long)]
        measurement: Option<String>,
        /// pyhf input only: `external` leaves every channel's observed counts
        /// as an external input of a workspace, to supply when loading.
        #[arg(long, value_enum, default_value_t = ObservationsArg::Bound)]
        observations: ObservationsArg,
        /// pyhf input only: `external` makes every auxiliary constraint's
        /// centre a field of one record external, `pyhf_auxdata`.
        #[arg(long, value_enum, default_value_t = ObservationsArg::Bound)]
        auxiliary: ObservationsArg,
        /// Formula input only: CSV, JSON, or Arrow IPC data file. Cannot be
        /// combined with data embedded in the specification. Arrow needs `formula-arrow`.
        #[arg(long)]
        data: Option<PathBuf>,
        /// Omit the leading "do not edit" banner comment (a single line, no
        /// timestamp/user/host/platform/command — included by default). The
        /// targeted FlatPPL version is recorded in-model as `flatppl_compat`,
        /// not in the banner.
        #[arg(long)]
        no_header: bool,
    },
    /// Infer types and phases; emit annotated FlatPIR.
    ///
    /// Runs the type/shape/phase trace over the module and writes FlatPIR
    /// with `(%meta <type> <phase>)` annotations (spec §11). Inference notes
    /// (honest `%deferred` gaps) go to stderr; inference errors (cycles,
    /// unresolved names) fail the command.
    #[cfg(feature = "infer")]
    Infer {
        /// Input file (`.flatppl` or `.flatpir`). A local path; `infer` resolves
        /// the model's `load_module` dependencies from the local cache only —
        /// run `flatppl prepare` first if it has remote deps.
        input: PathBuf,
        /// Output file (`.flatpir` — FlatPPL cannot carry annotations)
        output: PathBuf,
        /// Inference level — a hierarchy, each including the previous:
        /// `phase` classifies bindings only (types stay `%deferred`);
        /// `type` adds structural types (literal dims only); `valueset`
        /// adds the strongest known value set per node (the third `%meta`
        /// slot); `normalization` adds total-mass classes on measure and
        /// kernel types; `shape` also resolves fixed-phase dims (`iid`
        /// counts, distribution lengths).
        #[arg(long, value_enum, default_value_t = InferLevel::Shape)]
        level: InferLevel,
        /// Omit the leading provenance header comment (see `convert --no-header`).
        #[arg(long)]
        no_header: bool,
    },
    /// Optimise a model while keeping it in the FlatPPL language.
    #[cfg(feature = "optimise")]
    #[command(visible_alias = "optimize")]
    Optimise {
        /// Input model (`.flatppl` or `.flatpir`). Imported modules must be available locally.
        input: PathBuf,
        /// Output file. Writes to stdout if omitted.
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Output form: FlatPPL source or annotated FlatPIR.
        #[arg(long, value_enum, default_value_t = EmitForm::Flatppl)]
        emit: EmitForm,
        #[command(flatten)]
        egglog: EgglogArgs,
    },
    /// List selectors for `--disable-egglog`.
    #[cfg(any(
        feature = "optimise",
        feature = "determinize",
        feature = "stablehlo",
        feature = "stan"
    ))]
    EgglogRules,
    /// Prepare a model for offline use: fetch its remote dependencies into the cache.
    ///
    /// Walks each input model's transitive `load_module` (and `load_data`)
    /// dependencies and downloads the `http`/`https` ones into the shared cache
    /// (`$FLATPPL_CACHEDIR`), so `convert`/`infer` — which never touch the
    /// network — can then resolve them locally. Arguments are local files;
    /// purely-local models with no remote deps need no fetch.
    #[cfg(feature = "prepare")]
    Prepare {
        /// Model files to fetch dependencies for (`.flatppl` / `.flatpir`).
        files: Vec<PathBuf>,
        /// Re-fetch dependencies even if already cached (refresh).
        #[arg(long)]
        update: bool,
    },
    /// Determinize a FlatPPL model to the deterministic FlatPDL profile
    /// (eliminate the measure layer). Refuses (exit 3) any construct it cannot
    /// legalize, per refuse-don't-mislower.
    #[cfg(feature = "determinize")]
    Determinize {
        /// Write a separate data-preparation query in the selected output form.
        #[arg(long, requires = "data_inputs")]
        prepare_data: Option<PathBuf>,
        /// Runtime data input to summarize (repeatable).
        #[arg(long = "data-input", requires = "prepare_data")]
        data_inputs: Vec<String>,
        /// Pack same-type scalar summaries into vector inputs.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set,
              num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        pack_summaries: bool,
        /// Input FlatPPL file.
        input: PathBuf,
        /// Output file (`.flatppl`, or `.flatpir` with `--emit flatpir`);
        /// stdout if omitted.
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Requested-output binding name to keep (repeatable). Bindings not
        /// reachable from any `--keep` root are removed. With no `--keep`, all
        /// bindings are kept (backward-compatible).
        #[arg(long = "keep")]
        keep: Vec<String>,
        /// Output form: canonical FlatPPL surface syntax, or FlatPIR
        /// S-expressions.
        #[arg(long, value_enum, default_value_t = EmitForm::Flatppl)]
        emit: EmitForm,
        /// Reduce independent likelihoods to data-only summaries.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set,
              num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        sufficient_statistics: bool,
        /// Explain likelihood reductions and fallbacks on stderr.
        #[arg(long)]
        explain_reductions: bool,
        #[command(flatten)]
        egglog: EgglogArgs,
    },
    /// Emit FlatPPL source that returns query values and their derivatives.
    #[cfg(feature = "autodiff")]
    Autodiff {
        /// FlatPPL model with declared inputs and outputs.
        #[arg(required_unless_present = "list_rules")]
        input: Option<PathBuf>,
        /// Print every derivative rule key, one tab-separated line each
        /// (catalog, operation, arity, slot; `*` matches any value), and exit.
        #[arg(long, conflicts_with_all = ["input", "wrt", "empty_wrt", "explain_rules"])]
        list_rules: bool,
        /// Print the rule keys this derivative loads to stderr, one `rule` line each.
        #[arg(long)]
        explain_rules: bool,
        /// Query input to differentiate (repeatable). Supports reals, fixed-shape arrays, records, fixed-row tables, and fixed tuples.
        #[arg(long, required_unless_present_any = ["empty_wrt", "list_rules"])]
        wrt: Vec<String>,
        /// Differentiate with an explicitly empty selection of inputs.
        #[arg(long, conflicts_with = "wrt")]
        empty_wrt: bool,
        /// Derivative transform to emit.
        #[arg(long, value_enum, default_value_t = AdMode::Gradient)]
        mode: AdMode,
        /// Permit numerical integrals in the generated source.
        #[arg(long)]
        numerical_integrals: bool,
        /// Output file. Write to stdout if omitted.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Emit textual StableHLO for a FlatPPL model.
    ///
    /// Always determinizes first (eliminate the measure layer), then prints
    /// StableHLO for the requested `--mode`. Refuses (exit 3) any construct
    /// the determiniser or emitter cannot legalize, per refuse-don't-mislower;
    /// an unrecognized `--mode` exits 2.
    #[cfg(feature = "stablehlo")]
    Stablehlo {
        /// Write a separate data-preparation StableHLO module.
        #[arg(long, requires = "data_inputs")]
        prepare_data: Option<PathBuf>,
        /// Runtime data input to summarize (repeatable).
        #[arg(long = "data-input", requires = "prepare_data")]
        data_inputs: Vec<String>,
        /// Pack same-type scalar summaries into vector inputs.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set,
              num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        pack_summaries: bool,
        /// Input FlatPPL file.
        input: PathBuf,
        /// Computation to emit: `logdensity` or `sample`.
        #[arg(long, default_value = "logdensity")]
        mode: String,
        /// Floating-point precision for emitted tensors.
        #[arg(long, default_value = "f32", value_parser = ["f32", "f64"])]
        dtype: String,
        /// Write the logdensity tensor signature and runtime checks as JSON.
        #[arg(long, value_name = "FILE")]
        metadata: Option<PathBuf>,
        /// Differentiate this input before emitting StableHLO (repeatable).
        #[cfg(feature = "autodiff")]
        #[arg(long, conflicts_with = "prepare_data")]
        ad_wrt: Vec<String>,
        /// Source derivative transform.
        #[cfg(feature = "autodiff")]
        #[arg(long, value_enum, default_value_t = AdMode::Gradient, requires = "ad_wrt")]
        ad_mode: AdMode,
        /// Lowering profile for the executing backend; the output runs on any backend.
        #[arg(long, default_value = "cpu", value_parser = ["cpu", "gpu"])]
        target: String,
        /// Restrict lowering to avoid known Enzyme limitations (not a compatibility guarantee).
        ///
        /// Use --restrict-enzyme-compatible=false for unrestricted emission.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set,
              num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        restrict_enzyme_compatible: bool,
        /// Check distribution parameters against their declared value sets at run
        /// time, reporting status 9. Constants are always checked.
        ///
        /// Use --check-parameters=false to emit no runtime parameter checks.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set,
              num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        check_parameters: bool,
        /// Reduce independent likelihoods to data-only summaries.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set,
              num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        sufficient_statistics: bool,
        /// Explain likelihood reductions and fallbacks on stderr.
        #[arg(long)]
        explain_reductions: bool,
        /// Allow adaptive numerical scalar marginals and normalizers.
        #[arg(long)]
        numerical_integrals: bool,
        /// Relative integral error tolerance (does not bound derivative error).
        #[arg(long, default_value_t = 1e-5, requires = "numerical_integrals")]
        integration_rtol: f64,
        /// Absolute integral error tolerance.
        #[arg(long, default_value_t = 0.0, requires = "numerical_integrals")]
        integration_atol: f64,
        /// Maximum adaptive quadrature intervals. Failed convergence returns NaN.
        #[arg(long, default_value_t = 128, requires = "numerical_integrals")]
        integration_max_intervals: u32,
        /// Take odesolve derivatives on Stan's coupled sensitivity steps, so
        /// gradients match Stan's gradient call; values keep the value-only steps
        /// (logdensity mode). Emits enzyme.fwddiff: the module then needs an
        /// Enzyme-JAX build whose hlo_call accepts Enzyme's dialect.
        #[arg(long)]
        ode_sensitivity_control: bool,
        /// Output file (`.mlir`); stdout if omitted.
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[command(flatten)]
        egglog: EgglogArgs,
    },
    /// Write a Stan program for one target of a FlatPPL model.
    ///
    /// The target is `--target NAME`, or the model's single posterior: a
    /// `bayesupdate`, or a `restrict` to observed fields.
    /// Refuses (exit 3) a construct with no Stan form, or one the emitter
    /// does not write yet; the message says which.
    #[cfg(feature = "stan")]
    Stan {
        /// Input FlatPPL file.
        input: PathBuf,
        /// The posterior or likelihood binding to emit.
        #[arg(long)]
        target: Option<String>,
        /// Where values that depend on parameters go: `model` block locals,
        /// or `transformed-parameters` (written to the output on every draw).
        #[arg(long, default_value = "model", value_parser = ["model", "transformed-parameters"])]
        derived: String,
        /// Opt-in reductions, repeatable or comma-separated. `sufficient`
        /// prepares data summaries for observed IID Normal factors. All are
        /// off by default.
        #[arg(long, value_enum, value_delimiter = ',')]
        reduce: Vec<ReduceFamily>,
        /// Write the Stan JSON data here (reads `load_data` sources).
        #[arg(long)]
        data: Option<PathBuf>,
        /// Write the parameter manifest (Stan name, FlatPPL field, query input) here.
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Output file (`.stan`); stdout if omitted.
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[command(flatten)]
        egglog: EgglogArgs,
    },
    /// Print a shell completion script to stdout.
    ///
    /// Covers every subcommand and flag. Install, e.g.:
    /// `flatppl completions bash > /etc/bash_completion.d/flatppl`,
    /// `flatppl completions zsh > ~/.zfunc/_flatppl`, or
    /// `flatppl completions fish > ~/.config/fish/completions/flatppl.fish`.
    Completions {
        /// Target shell.
        shell: clap_complete::Shell,
    },
    /// Format FlatPPL files in place to canonical form.
    ///
    /// With no path (or `-`), formats stdin to stdout. `--check` writes nothing
    /// and exits non-zero if any file is not already canonical.
    #[cfg(feature = "fmtlint")]
    Fmt(flatppl_cli::FmtArgs),
    /// Lint FlatPPL files: report style/hygiene/correctness issues.
    #[cfg(feature = "fmtlint")]
    Lint(flatppl_cli::LintArgs),
}

#[cfg(any(
    feature = "optimise",
    feature = "determinize",
    feature = "stablehlo",
    feature = "stan"
))]
#[derive(clap::Args)]
struct EgglogArgs {
    /// Disable an egglog rule, ruleset, optimiser pass or stage. Repeat for multiple selectors.
    /// Use `all`, `rule:<id>`, `ruleset:<id>`, `pass:<id>`, or `stage:<id>` from `flatppl egglog-rules`.
    #[arg(long, value_name = "SELECTOR")]
    disable_egglog: Vec<RuleSelector>,
}

#[cfg(any(
    feature = "optimise",
    feature = "determinize",
    feature = "stablehlo",
    feature = "stan"
))]
impl EgglogArgs {
    fn into_policy(self) -> RulePolicy {
        RulePolicy::from_selectors(self.disable_egglog)
    }
}

/// CLI mirror of [`flatppl_infer::Level`] (the library stays clap-free).
#[cfg(feature = "infer")]
#[derive(Clone, Copy, ValueEnum)]
enum InferLevel {
    Phase,
    Type,
    Valueset,
    Normalization,
    Shape,
}

#[cfg(feature = "infer")]
impl From<InferLevel> for flatppl_infer::Level {
    fn from(level: InferLevel) -> Self {
        match level {
            InferLevel::Phase => flatppl_infer::Level::Phase,
            InferLevel::Type => flatppl_infer::Level::Type,
            InferLevel::Valueset => flatppl_infer::Level::Valueset,
            InferLevel::Normalization => flatppl_infer::Level::Normalization,
            InferLevel::Shape => flatppl_infer::Level::Shape,
        }
    }
}

/// Output form for model-to-model transformations.
/// FlatPIR keeps annotations and distinguishes builtin calls from user calls.
#[cfg(any(feature = "determinize", feature = "optimise"))]
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum EmitForm {
    /// Canonical FlatPPL surface syntax (the default).
    Flatppl,
    /// FlatPIR S-expressions.
    Flatpir,
}

#[cfg(feature = "autodiff")]
#[derive(Clone, Copy, ValueEnum)]
enum AdMode {
    /// Gradient of one real scalar output.
    Gradient,
    /// Jacobian-vector product with an appended tangent for each selected input.
    Jvp,
    /// Vector-Jacobian product with an appended cotangent for each output.
    Vjp,
}

/// A reduction family for `--reduce`. It names no emitter type, so other verbs
/// can share it.
#[cfg(feature = "stan")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ReduceFamily {
    /// Shared data summaries for observed IID Normal factors.
    Sufficient,
}

/// Input format selector for `--from`.
#[cfg(feature = "convert")]
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum FromFormat {
    /// Infer the input format from the file extension: `.flatppl`, `.flatpir`,
    /// `.flatpir.json`, `.hs3.json`, `.pyhf.json`, `.formula.json`.
    Auto,
    /// Read a native HS3 JSON document (`distributions`, `likelihoods`, …).
    /// Requires the optional `hs3` build feature.
    Hs3,
    /// Read a pyhf model or workspace JSON document (top-level `channels` array).
    /// Requires the optional `hs3` build feature.
    Pyhf,
    /// Read a formula specification. Requires `formula`.
    Formula,
}

/// Bound or external form for `--observations` and `--auxiliary`.
#[cfg(feature = "convert")]
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ObservationsArg {
    /// Literal values.
    Bound,
    /// External inputs.
    External,
}

/// The pyhf-only `convert` flags.
#[cfg(feature = "convert")]
struct PyhfArgs {
    measurement: Option<String>,
    observations: ObservationsArg,
    auxiliary: ObservationsArg,
}

#[cfg(feature = "convert")]
struct ConvertInput<'a> {
    pyhf: PyhfArgs,
    data: Option<&'a Path>,
    check: bool,
    hs3_strict: bool,
}

/// Resolve `--from auto` against the input filename: `*.hs3.json` / `*.pyhf.json`
/// select the HS3 / pyhf importers (mirroring the `*.flatpir.json` convention);
/// any other name stays `Auto` (extension-inferred). An explicit `--from`
/// overrides and is returned unchanged.
#[cfg(feature = "convert")]
fn resolve_from_format(from: FromFormat, input: &Path) -> FromFormat {
    if from != FromFormat::Auto {
        return from;
    }
    let name = input.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if name.ends_with(".hs3.json") {
        FromFormat::Hs3
    } else if name.ends_with(".pyhf.json") {
        FromFormat::Pyhf
    } else if name.ends_with(".formula.json") {
        FromFormat::Formula
    } else {
        FromFormat::Auto
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        #[cfg(feature = "determinize")]
        Command::Analyze { input, data_inputs } => analyze_cmd(&input, &data_inputs),
        #[cfg(any(feature = "infer", feature = "prepare"))]
        Command::Pack { input, output } => flatppl_cli::bundle::pack(&input, &output),
        #[cfg(any(feature = "infer", feature = "prepare"))]
        Command::Unpack { input, destination } => flatppl_cli::bundle::unpack(&input, &destination),
        #[cfg(feature = "convert")]
        Command::Convert {
            input,
            output,
            check,
            hs3_strict,
            syntax,
            from,
            measurement,
            observations,
            auxiliary,
            data,
            no_header,
        } => convert(
            &input,
            output.as_deref(),
            syntax.into(),
            from,
            &ConvertInput {
                pyhf: PyhfArgs {
                    measurement,
                    observations,
                    auxiliary,
                },
                data: data.as_deref(),
                check,
                hs3_strict,
            },
            no_header,
        ),
        #[cfg(feature = "infer")]
        Command::Infer {
            input,
            output,
            level,
            no_header,
        } => infer_cmd(&input, &output, level.into(), no_header),
        #[cfg(feature = "optimise")]
        Command::Optimise {
            input,
            output,
            emit,
            egglog,
        } => optimise_cmd(&input, output.as_deref(), emit, &egglog.into_policy()),
        #[cfg(any(
            feature = "optimise",
            feature = "determinize",
            feature = "stablehlo",
            feature = "stan"
        ))]
        Command::EgglogRules => {
            println!("all");
            for ruleset in flatppl_optimise::available_rulesets() {
                println!("ruleset:{ruleset}");
            }
            for rule in flatppl_optimise::available_rules() {
                println!("rule:{}\truleset:{}", rule.name, rule.ruleset);
            }
            for pass in flatppl_optimise::available_passes() {
                println!("pass:{pass}");
            }
            for stage in flatppl_optimise::available_stages() {
                println!("stage:{stage}");
            }
            Ok(())
        }
        #[cfg(feature = "prepare")]
        Command::Prepare { files, update } => prepare_cmd(&files, update),
        #[cfg(feature = "determinize")]
        Command::Determinize {
            prepare_data,
            data_inputs,
            pack_summaries,
            input,
            output,
            keep,
            emit,
            sufficient_statistics,
            explain_reductions,
            egglog,
        } => determinize_cmd(
            &input,
            output.as_deref(),
            &keep,
            emit,
            sufficient_statistics,
            LikelihoodOutput {
                preparation: prepare_data
                    .as_deref()
                    .map(|path| (path, data_inputs.as_slice())),
                explain_reductions,
                pack_summaries,
            },
            &egglog.into_policy(),
        ),
        #[cfg(feature = "autodiff")]
        Command::Autodiff {
            input,
            list_rules,
            explain_rules,
            wrt,
            empty_wrt,
            mode,
            numerical_integrals,
            output,
        } => match input {
            _ if list_rules => list_rules_cmd(output.as_deref()),
            Some(input) => autodiff_cmd(
                &input,
                if empty_wrt { &[] } else { &wrt },
                mode,
                numerical_integrals,
                explain_rules,
                output.as_deref(),
            ),
            None => Err(Failure::Usage(
                "autodiff: an input model is required".into(),
            )),
        },
        #[cfg(feature = "stablehlo")]
        Command::Stablehlo {
            prepare_data,
            data_inputs,
            pack_summaries,
            input,
            mode,
            dtype,
            target,
            restrict_enzyme_compatible,
            check_parameters,
            sufficient_statistics,
            explain_reductions,
            numerical_integrals,
            integration_rtol,
            integration_atol,
            integration_max_intervals,
            ode_sensitivity_control,
            #[cfg(feature = "autodiff")]
            ad_wrt,
            #[cfg(feature = "autodiff")]
            ad_mode,
            output,
            metadata,
            egglog,
        } => stablehlo_cmd(
            &input,
            &mode,
            &flatppl_stablehlo::EmitOptions {
                dtype: if dtype == "f64" {
                    flatppl_stablehlo::Dtype::F64
                } else {
                    flatppl_stablehlo::Dtype::F32
                },
                restrict_enzyme_compatible,
                #[cfg(feature = "autodiff")]
                source_derivative: !ad_wrt.is_empty(),
                #[cfg(not(feature = "autodiff"))]
                source_derivative: false,
                check_parameters,
                sufficient_statistics,
                integration: numerical_integrals.then_some(flatppl_stablehlo::IntegrationOptions {
                    rtol: integration_rtol,
                    atol: integration_atol,
                    max_intervals: integration_max_intervals,
                }),
                target: if target == "gpu" {
                    flatppl_stablehlo::Target::Gpu
                } else {
                    flatppl_stablehlo::Target::Cpu
                },
                ode_sensitivity_control,
            },
            (output.as_deref(), metadata.as_deref()),
            LikelihoodOutput {
                preparation: prepare_data
                    .as_deref()
                    .map(|path| (path, data_inputs.as_slice())),
                explain_reductions,
                pack_summaries,
            },
            #[cfg(feature = "autodiff")]
            (&ad_wrt, ad_mode),
            &egglog.into_policy(),
        ),
        #[cfg(feature = "stan")]
        Command::Stan {
            input,
            target,
            derived,
            reduce,
            data,
            manifest,
            output,
            egglog,
        } => stan_cmd(
            &input,
            flatppl_stan::EmitOptions {
                target,
                derived: flatppl_stan::Placement::parse(&derived).expect("clap checks --derived"),
                reduce: flatppl_stan::Reduce {
                    sufficient: reduce.contains(&ReduceFamily::Sufficient),
                },
            },
            data.as_deref(),
            manifest.as_deref(),
            output.as_deref(),
            &egglog.into_policy(),
        ),
        Command::Completions { shell } => {
            let mut cmd = Cli::command();
            clap_complete::generate(shell, &mut cmd, "flatppl", &mut std::io::stdout());
            Ok(())
        }
        #[cfg(feature = "fmtlint")]
        Command::Fmt(a) => run_fmt(&a.files, a.check, a.syntax.into()),
        #[cfg(feature = "fmtlint")]
        Command::Lint(a) => run_lint(&a.files, &a.deny, &a.warn, &a.allow, a.deny_warnings),
    };
    report(result)
}

/// Legacy HS3 and pyhf do not import an analyses block.
#[cfg(all(feature = "hs3", feature = "convert"))]
fn note_dropped_analyses() {
    eprintln!(
        "flatppl: note: the input's `analyses` block was not imported \
             (inference configuration is out of scope for `convert`)"
    );
}

#[cfg(feature = "convert")]
fn convert(
    input: &Path,
    output: Option<&Path>,
    syntax: flatppl_syntax::Syntax,
    from_format: FromFormat,
    options: &ConvertInput<'_>,
    no_header: bool,
) -> Result<(), Failure> {
    let pyhf = &options.pyhf;
    let data = options.data;
    let resolver = CliResolver::cache_only();
    let mut in_loc = Location::Local(input.to_path_buf());
    // `--from auto` keys off the input name: `*.hs3.json` / `*.pyhf.json` select
    // the importers; an explicit `--from` overrides.
    let from_format = resolve_from_format(from_format, input);
    if (options.check || options.hs3_strict) && from_format != FromFormat::Hs3 {
        return Err(Failure::Plain(
            "`--check` and `--hs3-strict` apply to HS3 input only".into(),
        ));
    }
    if from_format != FromFormat::Pyhf
        && (pyhf.measurement.is_some()
            || pyhf.observations != ObservationsArg::Bound
            || pyhf.auxiliary != ObservationsArg::Bound)
    {
        return Err(Failure::Plain(
            "`--measurement`, `--observations` and `--auxiliary` apply to pyhf input only".into(),
        ));
    }
    if from_format != FromFormat::Formula && data.is_some() {
        return Err(Failure::Plain(
            "`--data` applies to formula input only".into(),
        ));
    }

    if options.check {
        #[cfg(feature = "hs3")]
        {
            let source = flatppl_cli::read_regular_utf8(input)
                .map_err(|e| format!("reading `{}`: {e}", flatppl_cli::terminal_path(input)))?;
            flatppl_hs3::check_hs3(&source).map_err(|e| Failure::Plain(format!("hs3: {e}")))?;
            eprintln!("HS3 check passed");
            return Ok(());
        }
        #[cfg(not(feature = "hs3"))]
        return Err(Failure::Plain("HS3 import requires the hs3 feature".into()));
    }
    let output =
        output.ok_or_else(|| Failure::Plain("conversion requires an output path".into()))?;
    let workspace = from_format == FromFormat::Hs3
        && output
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"));
    let to = if workspace {
        Format::FlatPpl
    } else {
        Format::from_path(output)?
    };
    #[cfg(feature = "hs3")]
    let mut workspace_files = None;

    #[cfg(feature = "formula")]
    let mut formula_sidecars = None;

    // Read the module: importer paths (feature-gated) or the standard
    // extension-based FlatPPL/FlatPIR path. The input is a local file — a model
    // with remote `load_module` deps is pre-fetched with `flatppl prepare`.
    #[cfg_attr(not(feature = "fmtlint"), allow(unused_mut))]
    let mut module = match from_format {
        #[cfg(feature = "formula")]
        FromFormat::Formula => {
            if to.is_document() {
                return Err(Failure::Plain(
                    "convert formula input to FlatPPL before rendering a document".into(),
                ));
            }
            let source = flatppl_cli::read_regular_utf8(input)
                .map_err(|e| format!("reading `{}`: {e}", flatppl_cli::terminal_path(input)))?;
            let mut spec = flatppl_formula::read(&source)
                .map_err(|e| Failure::Plain(format!("formula: {e}")))?;
            if let Some(path) = data {
                if spec.data.is_some() {
                    return Err(Failure::Plain(
                        "formula input cannot combine embedded `data` with `--data`".into(),
                    ));
                }
                spec.data = Some(read_formula_table(path)?);
            }
            let data = spec.data.as_ref().ok_or_else(|| {
                Failure::Plain("formula input requires embedded `data` or `--data`".into())
            })?;
            let converted = flatppl_formula::build(&spec, data)
                .map_err(|e| Failure::Plain(format!("formula: {e}")))?;
            let data_path = output.with_extension("data.json");
            let data_name = data_path
                .file_name()
                .and_then(|name| name.to_str())
                .ok_or_else(|| {
                    Failure::Plain("formula output filename must be valid UTF-8".into())
                })?;
            let (module, data) = converted
                .with_data_source(data_name)
                .map_err(|e| Failure::Plain(format!("formula data source: {e}")))?;
            formula_sidecars = Some((data, converted.recipe, converted.info));
            module
        }
        #[cfg(not(feature = "formula"))]
        FromFormat::Formula => {
            return Err(Failure::Plain(
                "formula import is not compiled in — rebuild with `--features formula`".into(),
            ));
        }
        #[cfg(feature = "hs3")]
        FromFormat::Hs3 => {
            let source = flatppl_cli::read_regular_utf8(input)
                .map_err(|e| format!("reading `{}`: {e}", flatppl_cli::terminal_path(input)))?;
            let mode = if options.hs3_strict {
                flatppl_hs3::Hs3Mode::Strict
            } else {
                flatppl_hs3::Hs3Mode::RootCompatible
            };
            let converted = if workspace {
                let (converted, files) = flatppl_hs3::read_hs3_workspace(&source, mode)
                    .map_err(|e| Failure::Plain(format!("hs3: {e}")))?;
                workspace_files = Some(files);
                converted
            } else {
                flatppl_hs3::read_hs3_with(&source, mode)
                    .map_err(|e| Failure::Plain(format!("hs3: {e}")))?
            };
            // Report one example per section for large workspaces. The checker
            // lists every affected JSON pointer, including repeated omissions.
            let mut sections = std::collections::BTreeMap::new();
            for warning in &converted.warnings {
                let section = warning.path.split('/').nth(1).unwrap_or_default();
                let (_, count) = sections.entry(section).or_insert((warning, 0));
                *count += 1;
            }
            for (section, (example, count)) in sections {
                eprintln!("flatppl: warning: {example}");
                if count > 1 {
                    eprintln!(
                        "flatppl: {count} ROOT compatibility warnings under /{section}. Use --check for the full list."
                    );
                }
            }
            if converted.legacy_analyses {
                note_dropped_analyses();
            }
            converted.module
        }
        #[cfg(feature = "hs3")]
        FromFormat::Pyhf => {
            let source = flatppl_cli::read_regular_utf8(input)
                .map_err(|e| format!("reading `{}`: {e}", flatppl_cli::terminal_path(input)))?;
            let options = flatppl_pyhf::PyhfOptions {
                measurement: pyhf.measurement.clone(),
                observations: match pyhf.observations {
                    ObservationsArg::Bound => flatppl_pyhf::Observations::Bound,
                    ObservationsArg::External => flatppl_pyhf::Observations::External,
                },
                auxiliary: match pyhf.auxiliary {
                    ObservationsArg::Bound => flatppl_pyhf::Auxiliary::Bound,
                    ObservationsArg::External => flatppl_pyhf::Auxiliary::External,
                },
            };
            let module = flatppl_pyhf::read_pyhf_with(&source, &options)
                .map_err(|e| Failure::Plain(format!("pyhf: {e}")))?;
            if flatppl_hs3::document_has_analyses(&source) {
                note_dropped_analyses();
            }
            module
        }
        // HS3/pyhf were selected (via `--from` or a `*.hs3.json` / `*.pyhf.json`
        // name) but this binary was built without the `hs3` feature.
        #[cfg(not(feature = "hs3"))]
        FromFormat::Hs3 | FromFormat::Pyhf => {
            return Err(Failure::Plain(
                "HS3/pyhf import is not compiled in — rebuild with `--features hs3`".into(),
            ));
        }
        // Extension-based FlatPPL / FlatPIR / FlatPIR-JSON. Check the extension
        // BEFORE reading the file so an unknown one is reported even if the file
        // is missing; for a bare `.json`, hint at the importers.
        FromFormat::Auto => {
            in_loc = resolver.model_location(&in_loc)?;
            let from = resolver.model_format(&in_loc).map_err(|e| {
                let mut e = match e {
                    Failure::Plain(message) => message,
                    other => return other,
                };
                if input.extension().and_then(|x| x.to_str()) == Some("json") {
                    e.push_str(
                        "; for an HS3 or pyhf JSON document pass `--from hs3` / `--from pyhf` \
                         (or name it `*.hs3.json` / `*.pyhf.json`)",
                    );
                }
                Failure::Plain(e)
            })?;
            let source = resolver.read_string(&in_loc)?;
            match flatppl_cli::read_module(from, &source) {
                Ok(module) => module,
                Err((message, line, span)) => {
                    return Err(Failure::Diagnostic {
                        path: input.to_path_buf(),
                        source,
                        message,
                        line,
                        span,
                    });
                }
            }
        }
    };

    // Mathematical documents use the typed module (index ranges, kernel inputs
    // and the notation appendix read inference), so they take the
    // `infer` front end rather than the plain printer.
    #[cfg(feature = "mathdoc")]
    if to.is_document() {
        return convert_document(&in_loc, output, to, &mut module, no_header, &resolver);
    }
    #[cfg(not(feature = "mathdoc"))]
    if to.is_document() {
        return Err(Failure::Plain(
            "Document output is not compiled in — rebuild with `--features mathdoc`".into(),
        ));
    }

    let mut text = write_module(to, &module, syntax)?;
    if !text.ends_with('\n') {
        text.push('\n');
    }
    // A leading "do not edit" banner; a format with no comment syntax
    // (`.flatpir.json`) renders nothing (`CommentStyle::None`). The targeted
    // FlatPPL version is recorded in-model as `flatppl_compat`, not here.
    if !no_header {
        text.insert_str(0, &banner(to.comment_style()));
    }
    // Surface lint findings on generated FlatPPL (advisory — the file is still
    // written). The output is already canonically formatted by the printer.
    #[cfg(feature = "fmtlint")]
    if matches!(to, Format::FlatPpl) {
        flatppl_cli::lint_generated(&mut module, output);
    }
    // Gate the text before it reaches disk (see `check_generated`).
    let imported = matches!(
        from_format,
        FromFormat::Hs3 | FromFormat::Pyhf | FromFormat::Formula
    );
    check_generated(&text, to, input, output, imported)?;
    #[cfg(feature = "hs3")]
    if let Some(mut files) = workspace_files {
        files.insert("main.flatppl".into(), text.into_bytes());
        let archive = flatppl_bundle::pack(files, flatppl_bundle::Compression::Deflated)
            .map_err(|e| Failure::Plain(format!("hs3: {e}")))?;
        return fs::write(output, archive).map_err(|e| {
            Failure::Plain(format!(
                "writing `{}`: {e}",
                flatppl_cli::terminal_path(output)
            ))
        });
    }
    #[cfg(feature = "formula")]
    if let Some((data, recipe, info)) = formula_sidecars {
        for (extension, value) in [
            ("data.json", serde_json::to_value(data)),
            ("recipe.json", serde_json::to_value(recipe)),
            ("model.json", serde_json::to_value(info)),
        ] {
            let value = value.map_err(|e| Failure::Plain(format!("formula sidecar: {e}")))?;
            let text =
                serde_json::to_string_pretty(&value).map_err(|e| Failure::Plain(e.to_string()))?;
            let path = output.with_extension(extension);
            fs::write(&path, text).map_err(|e| {
                Failure::Plain(format!(
                    "writing `{}`: {e}",
                    flatppl_cli::terminal_path(&path)
                ))
            })?;
        }
    }
    fs::write(output, text).map_err(|e| {
        Failure::Plain(format!(
            "writing `{}`: {e}",
            flatppl_cli::terminal_path(output)
        ))
    })
}

#[cfg(feature = "formula")]
fn read_formula_table(path: &Path) -> Result<flatppl_formula::Table, Failure> {
    let reading = |e| format!("reading `{}`: {e}", flatppl_cli::terminal_path(path));
    flatppl_cli::require_regular_file(path).map_err(reading)?;
    let bytes = fs::read(path).map_err(reading)?;
    let table = match path.extension().and_then(|s| s.to_str()) {
        Some("csv") => flatppl_formula::read_csv_table(bytes.as_slice()),
        Some("json") => flatppl_formula::read_json_table(
            std::str::from_utf8(&bytes).map_err(|e| format!("table JSON must be UTF-8: {e}"))?,
        ),
        #[cfg(feature = "formula-arrow")]
        Some("arrow" | "arrows" | "ipc" | "feather") => {
            flatppl_formula::Table::from_arrow_ipc(&bytes).map_err(flatppl_formula::Error::from)
        }
        #[cfg(not(feature = "formula-arrow"))]
        Some("arrow" | "arrows" | "ipc" | "feather") => {
            return Err(Failure::Plain(
                "Arrow data needs the `formula-arrow` build feature".into(),
            ));
        }
        _ => {
            return Err(Failure::Plain(
                "formula data must be .csv, .json, or Arrow IPC (.arrow, .arrows, .ipc, .feather)"
                    .into(),
            ));
        }
    };
    table.map_err(|e| {
        Failure::Plain(format!(
            "formula data `{}`: {e}",
            flatppl_cli::terminal_path(path)
        ))
    })
}

/// Assemble the cross-module bundle, infer, and write a mathematical document.
/// Inference diagnostics go to stderr and into the document; a mistyped model
/// still renders, with the typed features degraded where inference failed.
#[cfg(all(feature = "convert", feature = "mathdoc"))]
fn convert_document(
    in_loc: &Location,
    output: &Path,
    to: Format,
    module: &mut flatppl_core::Module,
    no_header: bool,
    resolver: &CliResolver,
) -> Result<(), Failure> {
    let (bundle, _data_sources) = flatppl_cli::resolve::build_bundle(module, in_loc, resolver)?;
    let diags = flatppl_infer::infer_module(module, &bundle, flatppl_infer::Level::Shape);
    for d in &diags {
        let level = match d.severity {
            flatppl_infer::Severity::Error => "error",
            flatppl_infer::Severity::Note => "note",
        };
        eprintln!(
            "{level}: {}",
            flatppl_cli::resolve::terminal_message(&d.message)
        );
    }
    // FlatPPL input: the page quotes the source as written where a row falls
    // back to source text. Other inputs have no FlatPPL text to quote.
    let source = matches!(resolver.model_format(in_loc), Ok(Format::FlatPpl))
        .then(|| resolver.read_string(in_loc).ok())
        .flatten();
    let mut rendering = flatppl_mathdoc::render_with_source(module, source.as_deref());
    flatppl_mathdoc::render::attach_inference_diagnostics(&mut rendering, module, &diags);
    let location = in_loc.display();
    let title = Path::new(&location)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    use flatppl_mathdoc::export::DocumentFormat;
    let format = match to {
        Format::Html => DocumentFormat::Html,
        Format::Markdown => DocumentFormat::Markdown,
        Format::Latex => DocumentFormat::Latex,
        Format::Typst => DocumentFormat::Typst,
        _ => unreachable!("convert_document requires a document output format"),
    };
    let mut text = format.render(module, &rendering, title);
    if !no_header {
        text.insert_str(0, &banner(to.comment_style()));
    }
    fs::write(output, text).map_err(|e| {
        Failure::Plain(format!(
            "writing `{}`: {e}",
            flatppl_cli::terminal_path(output)
        ))
    })
}

/// Refuse to write output that does not read back, and — when an import
/// GENERATED it — does not infer clean either.
///
/// `convert` used to write the file and exit 0 whatever the generated code said:
/// an HS3 document with a dangling parameter of interest left a `.flatppl` on
/// disk that `flatppl infer` rejected, after printing the error about it, so a
/// script could not tell the conversion had failed.
///
/// `imported` scopes the inference half. For an HS3 or pyhf input the CLI wrote
/// the code and owns its validity. For a FlatPPL or FlatPIR input the user wrote
/// the model, `convert` only changes its representation, and `infer` is the verb
/// that judges it — a model whose remote dependency is not cached converts fine
/// and is what `flatppl prepare` exists for. The parse-back half runs either
/// way: unreadable output is the writer's own defect.
///
/// Both halves run in EVERY build profile and every feature configuration that
/// can run `convert`, which is why the `convert` feature pulls in `infer`. A
/// validity gate that varies by build is the defect, not a mitigation of it.
#[cfg(feature = "convert")]
fn check_generated(
    text: &str,
    to: Format,
    input: &Path,
    output: &Path,
    imported: bool,
) -> Result<(), Failure> {
    let mut module = match flatppl_cli::read_module(to, text) {
        Ok(module) => module,
        Err((message, line, span)) => {
            return Err(Failure::Diagnostic {
                path: output.to_path_buf(),
                source: text.to_string(),
                message: format!("generated output is not valid: {message}"),
                line,
                span,
            });
        }
    };
    if !imported {
        return Ok(());
    }
    // Build the bundle the same way `infer` does, so the two verbs' verdicts
    // are identical. The base is the INPUT: a relative `load_module` resolves
    // against the file that wrote it, and the output may sit elsewhere. The
    // importers emit no `load_module`, so this walk resolves nothing and never
    // touches the network.
    let resolver = CliResolver::cache_only();
    let in_loc = Location::Local(input.to_path_buf());
    let (bundle, _data_sources) = flatppl_cli::resolve::build_bundle(&module, &in_loc, &resolver)?;
    let diags = flatppl_infer::infer_module(&mut module, &bundle, flatppl_infer::Level::Shape);
    let mut errors = 0u32;
    for d in &diags {
        if matches!(d.severity, flatppl_infer::Severity::Error) {
            errors += 1;
            eprintln!(
                "error: {}",
                flatppl_cli::resolve::terminal_message(&d.message)
            );
        }
    }
    if errors > 0 {
        return Err(Failure::Plain(format!(
            "the generated module has {errors} inference error(s); `{}` was not written",
            flatppl_cli::terminal_path(output)
        )));
    }
    Ok(())
}

/// `flatppl infer <in> <out.flatpir>` — run the type/phase trace, report
/// diagnostics, write annotated FlatPIR.
#[cfg(feature = "infer")]
fn infer_cmd(
    input: &Path,
    output: &Path,
    level: flatppl_infer::Level,
    no_header: bool,
) -> Result<(), Failure> {
    let resolver = CliResolver::cache_only();
    let in_loc = resolver.model_location(&Location::Local(input.to_path_buf()))?;
    let from = resolver.model_format(&in_loc)?;
    if !matches!(Format::from_path(output)?, Format::FlatPir) {
        return Err(Failure::Plain(format!(
            "`infer` writes annotated FlatPIR; `{}` must have a `.flatpir` extension \
             (FlatPPL cannot carry %meta annotations)",
            flatppl_cli::terminal_path(output)
        )));
    }
    let (mut module, _) = read_source(input, &in_loc, from, &resolver)?;
    infer_source(&mut module, input, &in_loc, &resolver, level)?;

    // `try_write`, not `write`: annotations nest as deep as an array's rank, so
    // a model well inside every source limit can render FlatPIR past the
    // reader's depth guard. Writing that file would exit 0 with output no tool
    // can read back.
    let mut text = flatppl_flatpir::try_write(&module).map_err(|e| {
        Failure::Plain(format!(
            "writing `{}`: {}",
            flatppl_cli::terminal_path(output),
            e.message
        ))
    })?;
    if !text.ends_with('\n') {
        text.push('\n');
    }
    if !no_header {
        // `infer` always writes FlatPIR (`;` comments).
        text.insert_str(0, &banner(Format::FlatPir.comment_style()));
    }
    fs::write(output, text).map_err(|e| {
        Failure::Plain(format!(
            "writing `{}`: {e}",
            flatppl_cli::terminal_path(output)
        ))
    })
}

#[cfg(feature = "optimise")]
fn optimise_cmd(
    input: &Path,
    output: Option<&Path>,
    emit: EmitForm,
    rules: &RulePolicy,
) -> Result<(), Failure> {
    let resolver = CliResolver::cache_only();
    let in_loc = resolver.model_location(&Location::Local(input.to_path_buf()))?;
    let from = resolver.model_format(&in_loc)?;
    let preserve_source = matches!(from, Format::FlatPpl) && emit == EmitForm::Flatppl;
    let source = resolver.read_string(&in_loc)?;
    let parsed = if preserve_source {
        flatppl_syntax::parse_with_assignment_spans(&source).map_err(|e| {
            (
                e.message,
                e.line as usize,
                e.span.map(|(start, end)| (start as usize, end as usize)),
            )
        })
    } else {
        flatppl_cli::read_module(from, &source).map(|module| (module, Vec::new()))
    };
    let (mut module, assignments) = match parsed {
        Ok(model) => model,
        Err(error) => return Err(source_error(input, source, error)),
    };
    let bundle = infer_source(
        &mut module,
        input,
        &in_loc,
        &resolver,
        flatppl_infer::Level::Shape,
    )?;
    let optimised = flatppl_optimise::optimise_with_bundle_and_rules(
        &module,
        None,
        flatppl_optimise::Profile::Portable,
        &bundle,
        rules,
    );
    let rendered = if preserve_source {
        match optimised.as_ref() {
            Some(rewritten) => {
                flatppl_syntax::print_assignment_rewrites(&source, &assignments, &module, rewritten)
            }
            None => source,
        }
    } else {
        let format = match emit {
            EmitForm::Flatppl => Format::FlatPpl,
            EmitForm::Flatpir => Format::FlatPir,
        };
        let mut text = write_module(
            format,
            optimised.as_ref().unwrap_or(&module),
            flatppl_syntax::Syntax::Full,
        )?;
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text
    };
    match output {
        Some(path) => fs::write(path, rendered).map_err(|e| {
            Failure::Plain(format!(
                "writing `{}`: {e}",
                flatppl_cli::terminal_path(path)
            ))
        })?,
        None => print!("{rendered}"),
    }
    Ok(())
}

/// Type a source document using its cached imports without loading data or
/// changing the source's relative paths.
#[cfg(feature = "infer")]
fn infer_source(
    module: &mut flatppl_core::Module,
    input: &Path,
    location: &Location,
    resolver: &CliResolver,
    level: flatppl_infer::Level,
) -> Result<flatppl_infer::ModuleBundle, Failure> {
    let (bundle, _) = flatppl_cli::resolve::build_bundle(module, location, resolver)?;
    let diagnostics = flatppl_infer::infer_module(module, &bundle, level);
    report_inference(input, &diagnostics)?;
    Ok(bundle)
}

#[cfg(feature = "infer")]
fn read_source(
    input: &Path,
    location: &Location,
    format: Format,
    resolver: &CliResolver,
) -> Result<(flatppl_core::Module, String), Failure> {
    let source = resolver.read_string(location)?;
    match flatppl_cli::read_module(format, &source) {
        Ok(module) => Ok((module, source)),
        Err(error) => Err(source_error(input, source, error)),
    }
}

#[cfg(feature = "infer")]
fn source_error(input: &Path, source: String, error: flatppl_cli::ReadError) -> Failure {
    let (message, line, span) = error;
    Failure::Diagnostic {
        path: input.to_path_buf(),
        source,
        message,
        line,
        span,
    }
}

#[cfg(feature = "infer")]
fn report_inference(
    input: &Path,
    diagnostics: &[flatppl_infer::Diagnostic],
) -> Result<(), Failure> {
    let mut errors = 0u32;
    for d in diagnostics {
        let label = match d.severity {
            flatppl_infer::Severity::Error => {
                errors += 1;
                "error"
            }
            flatppl_infer::Severity::Note => "note",
        };
        eprintln!(
            "{label}: {}",
            flatppl_cli::resolve::terminal_message(&d.message)
        );
    }
    if errors > 0 {
        return Err(Failure::Plain(format!(
            "inference found {errors} error(s) in `{}`",
            flatppl_cli::terminal_path(input)
        )));
    }
    Ok(())
}

/// `flatppl prepare <file>… [--update]` — fetch each model's remote dependencies
/// into the local cache so `convert`/`infer` can resolve them offline.
#[cfg(feature = "prepare")]
fn prepare_cmd(files: &[PathBuf], update: bool) -> Result<(), Failure> {
    if files.is_empty() {
        return Err(Failure::Plain(
            "no input files — usage: `flatppl prepare <model.flatppl>…`".to_string(),
        ));
    }
    let resolver = CliResolver::fetching(update);
    let locations: Vec<Location> = files.iter().map(|f| Location::Local(f.clone())).collect();
    flatppl_cli::resolve::fetch_graph(&locations, &resolver)
}

/// Parse `input` and assemble its cross-module bundle, then run the type/shape
/// trace over it — the common front end for `determinize`/`stablehlo` before
/// legalizing to FlatPDL. Mirrors `infer_cmd`'s bundle-building (same
/// cache-only resolver, same `Level::Shape`) so `load_module` refs resolve
/// identically across verbs; surfaces inference errors as a `Failure` so a
/// mistyped model refuses loudly instead of being lowered blind.
#[cfg(any(feature = "determinize", feature = "stablehlo", feature = "stan"))]
fn load_and_infer(
    input: &Path,
    resolver: &CliResolver,
) -> Result<(flatppl_core::Module, flatppl_infer::ModuleBundle, String), Failure> {
    let in_loc = resolver.model_location(&Location::Local(input.to_path_buf()))?;
    let (mut module, source) = read_source(input, &in_loc, Format::FlatPpl, resolver)?;

    // Assemble the cross-module bundle: resolve the model's transitive
    // `load_module` dependencies from the local cache (+ local files) so the
    // determiniser can graft in cross-module measure refs, same as `infer`.
    let bundle = flatppl_cli::resolve::compilation_bundle(&mut module, &in_loc, resolver)?;
    let (diags, bundle) =
        flatppl_infer::infer_module_with_inputs(&mut module, bundle, flatppl_infer::Level::Shape);
    report_inference(input, &diags)?;

    Ok((module, bundle, source))
}

#[cfg(any(feature = "determinize", feature = "stablehlo"))]
fn lower_expression_requests<'a>(
    module: &'a flatppl_core::Module,
    bundle: &flatppl_infer::ModuleBundle,
    roots: Option<&[flatppl_core::Symbol]>,
    options: &flatppl_determinizer::LoweringOptions<'_>,
    rules: &RulePolicy,
) -> Result<std::borrow::Cow<'a, flatppl_core::Module>, Failure> {
    if !flatppl_autodiff::has_graph_requests(module)
        && !bundle.modules().any(flatppl_autodiff::has_graph_requests)
    {
        return Ok(std::borrow::Cow::Borrowed(module));
    }
    let abi_roots: Vec<_> = if roots.is_none()
        && module
            .public_bindings()
            .any(|(_, b)| module.resolve(b.name) == "outputs")
    {
        module
            .public_bindings()
            .filter(|(_, b)| {
                matches!(
                    module.resolve(b.name),
                    "inputs" | "outputs" | "flatppl_compat"
                )
            })
            .map(|(_, b)| b.name)
            .collect()
    } else {
        Vec::new()
    };
    let roots = roots.or_else(|| (!abi_roots.is_empty()).then_some(abi_roots.as_slice()));
    let prepared =
        flatppl_determinizer::prepare_graph_requests(module, bundle, roots, options, rules)
            .map_err(|error| Failure::Refuse(error.reason))?;
    flatppl_autodiff::lower_graph_requests_with(&prepared, options, rules)
        .map(std::borrow::Cow::Owned)
        .map_err(|error| ad_failure(&prepared, error))
}

#[cfg(any(feature = "determinize", feature = "stablehlo"))]
fn ad_failure(module: &flatppl_core::Module, error: flatppl_autodiff::Error) -> Failure {
    let site = error
        .node
        .and_then(|node| enclosing_binding(module, node))
        .map(|name| format!(" in `{name}`"))
        .unwrap_or_default();
    Failure::Refuse(format!("autodiff: refuse{site}: {error}"))
}

/// Render a determiniser refusal so the reader can find it in their own model: the
/// construct as the source spells it, the binding it sits in, and a `file:line:col`.
///
/// Not the `NodeId`: that is an arena index into a module the reader never sees, and it
/// shifts whenever anything upstream allocates one more node. A node the determiniser
/// SYNTHESIZED carries no span and sits in no source binding, so both parts are
/// optional and the message degrades to construct plus reason.
#[cfg(any(feature = "determinize", feature = "stablehlo"))]
fn refuse_message(
    input: &Path,
    source: &str,
    module: &flatppl_core::Module,
    e: &flatppl_determinizer::RefuseError,
) -> String {
    let mut site = String::new();
    if let Some(name) = enclosing_binding(module, e.node) {
        site.push_str(&format!(" in `{name}`"));
    }
    if let Some(span) = module.span_of(e.node) {
        let (line, col) = line_col(source, span.start as usize);
        site.push_str(&format!(
            " ({}:{line}:{col})",
            flatppl_cli::terminal_path(input)
        ));
    }
    format!("determinize: refuse {}{site}: {}", e.construct, e.reason)
}

/// The name of the binding whose right-hand side subtree contains `node`, or `None` for
/// a node the determiniser synthesized (in no source binding).
#[cfg(any(feature = "determinize", feature = "stablehlo", feature = "stan"))]
fn enclosing_binding(module: &flatppl_core::Module, node: flatppl_core::NodeId) -> Option<String> {
    let mut seen = std::collections::HashSet::new();
    for (_, binding) in module.bindings() {
        let mut queue = vec![binding.rhs];
        let mut qi = 0;
        while qi < queue.len() {
            let id = queue[qi];
            qi += 1;
            if !seen.insert(id) {
                continue;
            }
            if id == node {
                return Some(module.resolve(binding.name).to_string());
            }
            module.for_each_child(id, |child| queue.push(child));
        }
    }
    None
}

/// 1-based line and column of byte `offset` in `source`, counting a column in
/// characters so a non-ASCII line still points at the right glyph.
#[cfg(any(feature = "determinize", feature = "stablehlo", feature = "stan"))]
fn line_col(source: &str, offset: usize) -> (usize, usize) {
    let offset = offset.min(source.len());
    let before = &source[..offset];
    let line = before.matches('\n').count() + 1;
    let col = before.rsplit('\n').next().unwrap_or("").chars().count() + 1;
    (line, col)
}

#[cfg(any(feature = "determinize", feature = "stablehlo"))]
struct LikelihoodOutput<'a> {
    preparation: Option<(&'a Path, &'a [String])>,
    explain_reductions: bool,
    pack_summaries: bool,
}

#[cfg(feature = "determinize")]
fn analyze_cmd(input: &Path, data_inputs: &[String]) -> Result<(), Failure> {
    let mut context = flatppl_host::Context::default();
    let module = context
        .load(&input.to_string_lossy())
        .map_err(|error| Failure::Plain(error.to_string()))?;
    let updates = module
        .posterior_updates()
        .map_err(|error| Failure::Plain(error.to_string()))?;
    let (_, report) = context
        .analyze_model(&module, data_inputs)
        .map_err(|error| Failure::Plain(error.to_string()))?;
    print!("{report}");
    for update in updates {
        println!("{update}");
    }
    Ok(())
}

#[cfg(any(feature = "determinize", feature = "stablehlo"))]
fn print_reductions(stage: &str, report: &flatppl_determinizer::ReductionReport) {
    if !report.decisions.is_empty() {
        eprintln!("Likelihood reductions ({stage}):\n{report}");
    }
}

/// Legalize a model and emit portable source or FlatPIR, with optional roots,
/// preparation output, and reduction diagnostics.
#[cfg(feature = "determinize")]
fn determinize_cmd(
    input: &Path,
    output: Option<&Path>,
    keep: &[String],
    emit: EmitForm,
    sufficient_statistics: bool,
    likelihood: LikelihoodOutput<'_>,
    rules: &RulePolicy,
) -> Result<(), Failure> {
    let LikelihoodOutput {
        preparation,
        explain_reductions,
        pack_summaries,
    } = likelihood;
    let resolver = CliResolver::cache_only();
    let (mut module, bundle, source) = load_and_infer(input, &resolver)?;
    let syms: Vec<flatppl_core::Symbol> = keep.iter().map(|name| module.intern(name)).collect();
    let roots = if syms.is_empty() {
        None
    } else {
        Some(syms.as_slice())
    };
    // Both text formats can express the standard log CDF. Subtracting
    // rounded probabilities here loses the tails before the next compiler
    // can choose its own precision.
    let lowering = flatppl_determinizer::LoweringOptions {
        retain_standard_functions: &[flatppl_core::MemberId::SpecialFunctions(
            flatppl_core::member::members::SpecialFunctions::LogNdtr,
        )],
        disable_sufficient_statistics: !sufficient_statistics || preparation.is_some(),
        // Preparation reduces the likelihood below, and the stage follows it.
        disable_lowered_stage: preparation.is_some(),
        ..Default::default()
    };
    let module = validate_checks(
        &module,
        &bundle,
        roots,
        flatppl_host::Dtype::F64,
        &resolver,
        (input, &source),
    )?;
    let module = lower_expression_requests(&module, &bundle, roots, &lowering, rules)?;
    let mut report = flatppl_determinizer::ReductionReport::default();
    let lowered = if explain_reductions && preparation.is_none() {
        flatppl_determinizer::determinize_with_options_report_and_rules(
            &module,
            &bundle,
            roots,
            &lowering,
            &mut report,
            rules,
        )
    } else {
        flatppl_determinizer::determinize_with_options_and_rules(
            &module, &bundle, roots, &lowering, rules,
        )
    };
    if explain_reductions && preparation.is_none() {
        print_reductions("lowering", &report);
    }
    let mut lowered =
        lowered.map_err(|e| Failure::Refuse(refuse_message(input, &source, &module, &e)))?;
    load_fixed_data(
        &mut lowered,
        &resolver,
        input,
        &source,
        &module,
        flatppl_host::Dtype::F64,
    )?;
    if let Some((path, data_inputs)) = preparation {
        if !sufficient_statistics {
            return Err(Failure::Usage(
                "--prepare-data requires sufficient statistics".into(),
            ));
        }
        let mut report = flatppl_determinizer::ReductionReport::default();
        let prepared = flatppl_determinizer::prepare_likelihood_with_options(
            &lowered,
            data_inputs,
            &flatppl_determinizer::PreparationOptions { pack_summaries },
            explain_reductions.then_some(&mut report),
        );
        if explain_reductions {
            print_reductions("preparation", &report);
        }
        let prepared = prepared.map_err(|e| Failure::Refuse(e.reason))?;
        let rendered = match emit {
            EmitForm::Flatppl => flatppl_syntax::print(&prepared.preparation),
            EmitForm::Flatpir => flatppl_flatpir::try_write(&prepared.preparation)
                .map_err(|e| Failure::Plain(e.message))?,
        };
        fs::write(path, rendered)
            .map_err(|e| Failure::Plain(format!("writing preparation: {e}")))?;
        let stage = flatppl_determinizer::LoweringOptions {
            disable_lowered_stage: false,
            ..lowering
        };
        lowered = flatppl_determinizer::lowered_stage(&prepared.score, &stage, rules)
            .unwrap_or(prepared.score);
    } else if sufficient_statistics {
        if explain_reductions {
            let mut report = flatppl_determinizer::ReductionReport::default();
            flatppl_determinizer::sufficient_statistics_with_report(&mut lowered, &mut report);
            print_reductions("materialized data", &report);
        } else {
            flatppl_determinizer::sufficient_statistics(&mut lowered);
        }
    }
    flatppl_determinizer::prepare_serialization(&mut lowered, roots);
    let rendered = match emit {
        EmitForm::Flatppl => flatppl_syntax::print(&lowered),
        EmitForm::Flatpir => flatppl_flatpir::try_write(&lowered)
            .map_err(|e| Failure::Plain(format!("emitting FlatPIR: {}", e.message)))?,
    };
    match output {
        Some(path) => fs::write(path, rendered).map_err(|e| {
            Failure::Plain(format!(
                "writing `{}`: {e}",
                flatppl_cli::terminal_path(path)
            ))
        })?,
        None => print!("{rendered}"),
    }
    Ok(())
}

#[cfg(feature = "autodiff")]
fn autodiff_cmd(
    input: &Path,
    wrt: &[String],
    mode: AdMode,
    numerical_integrals: bool,
    explain_rules: bool,
    output: Option<&Path>,
) -> Result<(), Failure> {
    let resolver = CliResolver::cache_only();
    let (surface, bundle, source) = load_and_infer(input, &resolver)?;
    let options = if numerical_integrals {
        flatppl_autodiff::NUMERICAL_SOURCE_OPTIONS
    } else {
        Default::default()
    };
    let surface = validate_checks(
        &surface,
        &bundle,
        None,
        flatppl_host::Dtype::F64,
        &resolver,
        (input, &source),
    )?;
    let surface =
        lower_expression_requests(&surface, &bundle, None, &options, &RulePolicy::default())?;
    let mut lowered = flatppl_autodiff::determinize_query_with_options(&surface, &bundle, &options)
        .map_err(|e| Failure::Refuse(refuse_message(input, &source, &surface, &e)))?;
    load_fixed_data(
        &mut lowered,
        &resolver,
        input,
        &source,
        &surface,
        flatppl_host::Dtype::F64,
    )?;
    if explain_rules {
        // Report the keys before the transform, so a refusal still names them.
        let wrt: Vec<_> = wrt.iter().map(String::as_str).collect();
        let mode = match mode {
            AdMode::Gradient => flatppl_autodiff::Mode::Gradient,
            AdMode::Jvp => flatppl_autodiff::Mode::Jvp,
            AdMode::Vjp => flatppl_autodiff::Mode::Vjp,
        };
        if let Ok(keys) = flatppl_autodiff::requested_rules(&lowered, &wrt, mode, &options) {
            for key in keys {
                eprintln!("rule\t{key}");
            }
        }
    }
    let mut derivative = differentiate(&lowered, wrt, mode, &options)?;
    flatppl_autodiff::prepare_source_with_options(&mut derivative, &options)
        .map_err(|error| Failure::Refuse(error.reason))?;
    let rendered = flatppl_syntax::print(&derivative);
    match output {
        Some(path) => fs::write(path, rendered).map_err(|e| {
            Failure::Plain(format!(
                "writing `{}`: {e}",
                flatppl_cli::terminal_path(path)
            ))
        })?,
        None => print!("{rendered}"),
    }
    Ok(())
}

#[cfg(feature = "autodiff")]
fn list_rules_cmd(output: Option<&Path>) -> Result<(), Failure> {
    let keys = flatppl_autodiff::rule_catalog()
        .map_err(|error| Failure::Plain(format!("autodiff: {error}")))?;
    let rendered: String = keys.iter().map(|key| format!("{key}\n")).collect();
    match output {
        Some(path) => fs::write(path, rendered).map_err(|e| {
            Failure::Plain(format!(
                "writing `{}`: {e}",
                flatppl_cli::terminal_path(path)
            ))
        }),
        None => {
            print!("{rendered}");
            Ok(())
        }
    }
}

#[cfg(feature = "autodiff")]
fn differentiate(
    module: &flatppl_core::Module,
    wrt: &[String],
    mode: AdMode,
    options: &flatppl_determinizer::LoweringOptions<'_>,
) -> Result<flatppl_core::Module, Failure> {
    let wrt: Vec<_> = wrt.iter().map(String::as_str).collect();
    let transform = match mode {
        AdMode::Gradient => flatppl_autodiff::gradient_with_options,
        AdMode::Jvp => flatppl_autodiff::jvp_with_options,
        AdMode::Vjp => flatppl_autodiff::vjp_with_options,
    };
    transform(module, &wrt, options).map_err(|error| ad_failure(module, error))
}

/// `flatppl stablehlo <in.flatppl> [--mode logdensity|sample] [-o out]` —
/// determinize a FlatPPL model to FlatPDL, then emit textual StableHLO for
/// `mode`, printing to `output`/stdout. An unrecognized `--mode` exits 2
/// (`Failure::Usage`); refuses (exit 3, via `Failure::Refuse`) any construct
/// the determiniser or emitter cannot legalize — the same exit-code
/// convention as `determinize`.
#[cfg(feature = "stablehlo")]
fn stablehlo_cmd(
    input: &Path,
    mode: &str,
    opts: &flatppl_stablehlo::EmitOptions,
    (output, metadata): (Option<&Path>, Option<&Path>),
    likelihood: LikelihoodOutput<'_>,
    #[cfg(feature = "autodiff")] ad: (&[String], AdMode),
    rules: &RulePolicy,
) -> Result<(), Failure> {
    let LikelihoodOutput {
        preparation,
        explain_reductions,
        pack_summaries,
    } = likelihood;
    let resolver = CliResolver::cache_only();
    let (module, bundle, source) = load_and_infer(input, &resolver)?;

    let mode = match mode {
        "logdensity" => flatppl_stablehlo::Mode::LogDensity,
        "sample" => flatppl_stablehlo::Mode::Sample,
        other => {
            return Err(Failure::Usage(format!(
                "stablehlo: unrecognized `--mode {other}` (expected `logdensity` or `sample`)"
            )));
        }
    };

    // The `inputs`/`outputs` compilation ABI (design doc
    // `crates/stablehlo/docs/inputs-outputs-abi.md`) is
    // REQUIRED, both modes: the last-public-binding query heuristic has been
    // removed. DCE roots on both present reserved names (so the outputs'
    // backward cone AND the declared inputs survive — an unused declared input
    // is still a stable ABI arg, not pruned); the emitter reads the ABI itself
    // off the determinized module (`modes::read_abi`). A surface model that
    // declares neither reserved binding is refused here — the compiled
    // function's arguments and results must be designated explicitly.
    let abi_syms: Vec<flatppl_core::Symbol> = ["inputs", "outputs"]
        .iter()
        .filter_map(|name| {
            module
                .public_bindings()
                .find(|(_, b)| module.resolve(b.name) == *name)
                .map(|(_, b)| b.name)
        })
        .collect();

    if abi_syms.is_empty() {
        return Err(Failure::Refuse(
            "stablehlo: no inputs/outputs ABI declared; the last-public-binding \
             query heuristic has been removed — declare `inputs = (…)` and \
             `outputs = (…)` (typically in a query module) to designate the \
             compiled function's arguments and results"
                .to_string(),
        ));
    }
    let roots = Some(abi_syms);
    #[cfg(feature = "autodiff")]
    let source_ad = !ad.0.is_empty();
    #[cfg(not(feature = "autodiff"))]
    let source_ad = false;
    if source_ad && !matches!(mode, flatppl_stablehlo::Mode::LogDensity) {
        return Err(Failure::Usage("--ad-wrt requires logdensity mode".into()));
    }

    let lowering = flatppl_determinizer::LoweringOptions {
        disable_optimizations: source_ad,
        disable_sufficient_statistics: source_ad
            || !opts.sufficient_statistics
            || preparation.is_some(),
        ..opts.lowering_options()
    };
    let module = validate_checks(
        &module,
        &bundle,
        roots.as_deref(),
        opts.dtype,
        &resolver,
        (input, &source),
    )?;
    let module = lower_expression_requests(&module, &bundle, roots.as_deref(), &lowering, rules)?;
    let mut report = flatppl_determinizer::ReductionReport::default();
    let lowered = if explain_reductions && preparation.is_none() {
        flatppl_determinizer::determinize_with_options_report_and_rules(
            &module,
            &bundle,
            roots.as_deref(),
            &lowering,
            &mut report,
            rules,
        )
    } else {
        flatppl_determinizer::determinize_with_options_and_rules(
            &module,
            &bundle,
            roots.as_deref(),
            &lowering,
            rules,
        )
    };
    if explain_reductions && preparation.is_none() {
        print_reductions("lowering", &report);
    }
    let mut lowered =
        lowered.map_err(|e| Failure::Refuse(refuse_message(input, &source, &module, &e)))?;
    load_fixed_data(&mut lowered, &resolver, input, &source, &module, opts.dtype)?;
    #[cfg(feature = "autodiff")]
    if source_ad {
        lowered = opts.prepare_source_ad(lowered, rules);
        lowered = differentiate(&lowered, ad.0, ad.1, &lowering)?;
        flatppl_determinizer::prepare_serialization(&mut lowered, None);
    }
    if let Some((path, data_inputs)) = preparation {
        if !opts.sufficient_statistics || !matches!(mode, flatppl_stablehlo::Mode::LogDensity) {
            return Err(Failure::Usage(
                "--prepare-data requires logdensity mode and sufficient statistics".into(),
            ));
        }
        let mut report = flatppl_determinizer::ReductionReport::default();
        let prepared = flatppl_determinizer::prepare_likelihood_with_options(
            &lowered,
            data_inputs,
            &flatppl_determinizer::PreparationOptions { pack_summaries },
            explain_reductions.then_some(&mut report),
        );
        if explain_reductions {
            print_reductions("preparation", &report);
        }
        let prepared = prepared.map_err(|e| Failure::Refuse(e.reason))?;
        let rendered = flatppl_stablehlo::emit_with_rules(
            &prepared.preparation,
            flatppl_stablehlo::Mode::LogDensity,
            opts,
            rules,
        )
        .map_err(|e| Failure::Refuse(e.to_string()))?;
        fs::write(path, rendered)
            .map_err(|e| Failure::Plain(format!("writing preparation: {e}")))?;
        lowered = prepared.score;
    } else if opts.sufficient_statistics {
        if explain_reductions {
            let mut report = flatppl_determinizer::ReductionReport::default();
            flatppl_determinizer::sufficient_statistics_with_report(&mut lowered, &mut report);
            print_reductions("materialized data", &report);
        } else {
            flatppl_determinizer::sufficient_statistics(&mut lowered);
        }
    }
    let rendered = if let Some(path) = metadata {
        if !matches!(mode, flatppl_stablehlo::Mode::LogDensity) || Some(path) == output {
            return Err(Failure::Usage(
                "--metadata needs a separate file and logdensity mode".into(),
            ));
        }
        let (text, signature) = flatppl_stablehlo::emit_with_signature(&lowered, opts, rules)
            .map_err(|e| Failure::Refuse(e.to_string()))?;
        let field = |f: &flatppl_stablehlo::TensorField| {
            serde_json::json!({
                "name": f.name, "dtype": f.dtype, "shape": f.shape,
                "extent_inputs": f.extent_inputs, "parameter": f.parameter,
            })
        };
        let metadata = serde_json::json!({
            "entry": signature.entry,
            "inputs": signature.inputs.iter().map(field).collect::<Vec<_>>(),
            "outputs": signature.outputs.iter().map(field).collect::<Vec<_>>(),
            "runtime_status": signature.runtime_status.map(|dtype| serde_json::json!({
                "index": signature.outputs.len(), "dtype": dtype, "shape": [], "codes": signature.runtime_codes,
            })),
        });
        fs::write(path, metadata.to_string())
            .map_err(|e| Failure::Plain(format!("writing metadata: {e}")))?;
        text
    } else {
        flatppl_stablehlo::emit_with_rules(&lowered, mode, opts, rules)
            .map_err(|e| Failure::Refuse(e.to_string()))?
    };
    match output {
        Some(path) => fs::write(path, rendered).map_err(|e| {
            Failure::Plain(format!(
                "writing `{}`: {e}",
                flatppl_cli::terminal_path(path)
            ))
        })?,
        None => print!("{rendered}"),
    }
    Ok(())
}

/// `flatppl stan <in.flatppl> [--target NAME] [--data out.json] [--manifest
/// out.json] [-o out.stan]`: emit a Stan program for one target. A refusal exits
/// 3 with the construct, its binding and its position.
#[cfg(feature = "stan")]
fn stan_cmd(
    input: &Path,
    opts: flatppl_stan::EmitOptions,
    data: Option<&Path>,
    manifest: Option<&Path>,
    output: Option<&Path>,
    rules: &RulePolicy,
) -> Result<(), Failure> {
    let resolver = CliResolver::cache_only();
    let (module, bundle, source) = load_and_infer(input, &resolver)?;
    let refuse = |e: flatppl_stan::Refusal| {
        let mut site = String::new();
        if let Some(node) = e.node {
            if let Some(name) = enclosing_binding(&module, node) {
                site.push_str(&format!(" in `{name}`"));
            }
            if let Some(span) = module.span_of(node) {
                let (line, col) = line_col(&source, span.start as usize);
                site.push_str(&format!(
                    " ({}:{line}:{col})",
                    flatppl_cli::terminal_path(input)
                ));
            }
        }
        Failure::Refuse(format!("stan: {e}{site}"))
    };
    let mut program =
        flatppl_stan::emit_with_bundle_and_rules(&module, &bundle, &opts, rules).map_err(refuse)?;
    let write = |path: &Path, text: String| {
        fs::write(path, text).map_err(|e| {
            Failure::Plain(format!(
                "writing `{}`: {e}",
                flatppl_cli::terminal_path(path)
            ))
        })
    };
    if let Some(path) = data {
        if !program.deferred_data.is_empty() {
            let mut loaded = module.clone();
            // Data completion needs only the sources the emitted target reads.
            // Keep imports and unrelated targets out of the loader's inference.
            let roots: Vec<_> = program
                .deferred_data
                .iter()
                .map(|data| loaded.intern(&data.binding))
                .collect();
            flatppl_core::graph::retain_reachable(&mut loaded, &roots);
            load_fixed_data(
                &mut loaded,
                &resolver,
                input,
                &source,
                &module,
                flatppl_host::Dtype::F64,
            )?;
            flatppl_stan::complete_data(&mut program, &loaded).map_err(refuse)?;
        }
        let json = serde_json::Value::Object(program.data.clone());
        write(
            path,
            serde_json::to_string_pretty(&json).expect("JSON") + "\n",
        )?;
    }
    if let Some(path) = manifest {
        let json = program.manifest.to_json();
        write(
            path,
            serde_json::to_string_pretty(&json).expect("JSON") + "\n",
        )?;
    }
    match output {
        Some(path) => write(path, program.code)?,
        None => print!("{}", program.code),
    }
    Ok(())
}

/// Read a `load_data` source through the resolver's cache and bundle policy.
#[cfg(any(feature = "determinize", feature = "stablehlo", feature = "stan"))]
fn read_data(resolver: &CliResolver, source: &str) -> Result<Vec<u8>, String> {
    resolver
        .read_bytes(&Location::parse(source))
        .map_err(|error| match error {
            Failure::Plain(message)
            | Failure::Refuse(message)
            | Failure::Usage(message)
            | Failure::Diagnostic { message, .. } => message,
        })
}

/// Validate the §07 assertions `roots` reach (every binding's when `None`) and
/// return the query without them. A failed or unfixed condition is an error in
/// the model, as inference reports it (exit 1); data it needs that cannot be
/// loaded is a refusal, as in [`load_fixed_data`] (exit 3).
#[cfg(any(feature = "determinize", feature = "stablehlo"))]
fn validate_checks<'m>(
    module: &'m flatppl_core::Module,
    bundle: &flatppl_infer::ModuleBundle,
    roots: Option<&[flatppl_core::Symbol]>,
    dtype: flatppl_host::Dtype,
    resolver: &CliResolver,
    (input, source): (&Path, &str),
) -> Result<std::borrow::Cow<'m, flatppl_core::Module>, Failure> {
    let name = flatppl_cli::terminal_path(input);
    flatppl_host::validate_checks(module, bundle, roots, dtype, (&name, source), |source| {
        read_data(resolver, source)
    })
    .map_err(|error| {
        let message = flatppl_cli::resolve::terminal_message(&error.message);
        if error.stage == "infer" {
            return Failure::Diagnostic {
                path: input.to_path_buf(),
                source: source.to_string(),
                message,
                line: 0,
                span: error
                    .span
                    .map(|(start, end)| (start as usize, end as usize)),
            };
        }
        let site = error.position.map_or_else(String::new, |at| {
            format!(" ({name}:{}:{})", at.line, at.column)
        });
        Failure::Refuse(format!("{}: refuse{site}: {message}", error.stage))
    })
}

/// Bake fixed `load_data` values into `module`. A refusal names the call's binding
/// and position in `input` when the call is one of `surface`'s own nodes (lowering
/// appends nodes and never renumbers them).
#[cfg(any(feature = "determinize", feature = "stablehlo", feature = "stan"))]
fn load_fixed_data(
    module: &mut flatppl_core::Module,
    resolver: &CliResolver,
    input: &Path,
    source: &str,
    surface: &flatppl_core::Module,
    dtype: flatppl_host::Dtype,
) -> Result<(), Failure> {
    use flatppl_core::Idx;
    flatppl_host::load_fixed_data_for_dtype(module, dtype, |source| read_data(resolver, source))
        .map_err(|error| {
            let mut site = String::new();
            if let Some(node) = error.node.filter(|id| id.index() < surface.node_count()) {
                if let Some(name) = enclosing_binding(surface, node) {
                    site.push_str(&format!(" in `{name}`"));
                }
                if let Some(span) = surface.span_of(node) {
                    let (line, col) = line_col(source, span.start as usize);
                    site.push_str(&format!(
                        " ({}:{line}:{col})",
                        flatppl_cli::terminal_path(input)
                    ));
                }
            }
            let message = flatppl_cli::resolve::terminal_message(&error.to_string());
            Failure::Refuse(format!("load_data: refuse{site}: {message}"))
        })
}
