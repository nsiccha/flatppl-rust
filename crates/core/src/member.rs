//! Identity of a spec §09 standard-module member, generated from
//! `catalogues/*.ron` by the crate build script.
//!
//! Inference resolves `alias.member` against the catalogue and records the
//! [`MemberId`] on the reference node (see `Module::member_of`). Host-supplied
//! external catalogues are not compiled in, so their members carry no id.

include!(concat!(env!("OUT_DIR"), "/members.rs"));

/// What a `(%ref <alias> <member>)` reference into a standard module resolves to.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MemberRef {
    /// A member of a compiled-in catalogue module.
    Catalogue(MemberId),
    /// A member of a host-supplied external catalogue, which has no compiled-in id.
    External,
}

impl StdModule {
    /// The module `standard_module(name, version)` names. `None` for an
    /// unknown name or a version the catalogue does not provide.
    pub fn from_names(name: &str, version: &str) -> Option<Self> {
        StdModule::ALL
            .iter()
            .copied()
            .find(|m| m.name() == name && m.version() == version)
    }
}

impl MemberId {
    /// The distribution member spelled `name`. Distribution names are unique
    /// across the modules (the build script checks it), so a bare kernel tag such
    /// as `ContinuedPoisson` names one member.
    pub fn distribution_named(name: &str) -> Option<Self> {
        MemberId::all().find(|m| m.is_distribution() && m.member() == name)
    }

    /// The member `member` of module `module` at `version`, if the catalogue has it.
    pub fn from_names(module: &str, version: &str, member: &str) -> Option<Self> {
        let module = StdModule::from_names(module, version)?;
        MemberId::all().find(|m| m.module() == module && m.member() == member)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        let mut count = 0;
        for m in MemberId::all() {
            let module = m.module();
            assert_eq!(
                MemberId::from_names(module.name(), module.version(), m.member()),
                Some(m)
            );
            assert_eq!(
                StdModule::from_names(module.name(), module.version()),
                Some(module)
            );
            count += 1;
        }
        assert_eq!(STD_MODULE_SOURCES.len(), StdModule::ALL.len());
        assert!(count > 0);
        assert_eq!(
            MemberId::from_names("special-functions", "0.1", "log_ndtr"),
            Some(MemberId::SpecialFunctions(
                members::SpecialFunctions::LogNdtr
            ))
        );
        assert_eq!(
            MemberId::from_names("special-functions", "0.2", "log_ndtr"),
            None
        );
    }
}
