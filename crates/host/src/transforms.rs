//! Canonical coordinates for continuous native queries.

use crate::LoadedModule;
pub(crate) use flatppl_coordinates::{nest, supported_container};
use std::sync::Arc;

/// Three query modules accompanying an unchanged constrained query.
pub struct TransformedQueries {
    /// The original output evaluated in free coordinates, optionally with a density correction.
    pub unconstrained: Arc<LoadedModule>,
    /// Map free coordinates to the declared domain.
    pub constrain: Arc<LoadedModule>,
    /// Map interior domain values to free coordinates, without clipping.
    pub unconstrain: Arc<LoadedModule>,
}
