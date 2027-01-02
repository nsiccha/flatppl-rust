use std::sync::Arc;

use crate::{Context, Diagnostic, LoadedModule};

/// Ordinary queries for independently prepared chunks of a likelihood.
pub struct MergeableLikelihood {
    /// Run once per nonempty chunk, using the declared data shapes.
    pub preparation: Arc<LoadedModule>,
    /// Supply two complete preparation results, left then right. The result
    /// has the same layout, so a host can use a tree or append new chunks.
    pub combine: Arc<LoadedModule>,
    /// Supply the remaining original inputs followed by the merged result.
    pub score: Arc<LoadedModule>,
    /// Order of the results and the trailing score arguments.
    pub summaries: Vec<String>,
}

impl Context {
    /// Prepare selected independent observation vectors for parallel reduction.
    /// Each selected input must be a direct observation vector for scalar iid
    /// factors. Supported reductions include Normal, LogNormal, Gamma, interior
    /// Beta, Exponential, Uniform, Poisson, Bernoulli, small fixed-trial Binomial and
    /// Geometric under the usual likelihood preparation domain checks.
    /// Unselected terms (such as a prior) are evaluated once, in the score.
    ///
    /// For uneven partitions, prepare the same query with each nonzero chunk
    /// length, varying only the vector and iid extents. Skip empty partitions.
    /// Use one precision and check runtime status at every stage. The represented
    /// likelihood is associative up to roundoff. Internal centers and scales can
    /// vary with the reduction tree. Prefer balanced trees for long streams.
    /// Counts must fit the target arithmetic. Use f64 for large counts or highly
    /// concentrated distributions where f32 loses precision in the density.
    pub fn prepare_mergeable_likelihood(
        &mut self,
        module: &LoadedModule,
        data_inputs: &[String],
    ) -> Result<MergeableLikelihood, Diagnostic> {
        let fail = |message: String| {
            Diagnostic::new(
                "prepare_mergeable_likelihood",
                module.source_name(),
                message,
            )
        };
        let (mut lowered, _) = self.analyze_model(module, data_inputs)?;
        crate::load_fixed_data(&mut lowered, |source| module.read_data(source))
            .map_err(|error| fail(error.to_string()))?;
        let (prepared, combine) =
            flatppl_determinizer::prepare_mergeable_likelihood(&lowered, data_inputs)
                .map_err(|error| fail(error.reason))?;
        Ok(MergeableLikelihood {
            preparation: self.prepared_query(module, prepared.preparation)?,
            combine: self.prepared_query(module, combine)?,
            score: self.prepared_query(module, prepared.score)?,
            summaries: prepared.summaries,
        })
    }
}
