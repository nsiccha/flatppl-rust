//! Generate the §09 standard-module ids from `catalogues/*.ron`.
//!
//! One `StdModule` variant per catalogue module and one `MemberId` per binding,
//! so a pass names a member by a checked id instead of a spelled string.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;

use serde::Deserialize;
use serde::de::{self, Deserializer, EnumAccess, IgnoredAny, MapAccess, VariantAccess, Visitor};

/// Module files in catalogue lookup order. `flatppl-infer` parses them in this order.
const FILES: &[&str] = &[
    "particle-physics.ron",
    "regression.ron",
    "pyhf-helpers.ron",
    "ext-linear-algebra.ron",
    "special-functions.ron",
    "polynomials.ron",
    "splines.ron",
    "distances.ron",
];

// Only the names matter here. Serde skips the signature fields.
#[derive(Deserialize)]
struct Module {
    name: String,
    version: String,
    bindings: Vec<Binding>,
}

#[derive(Deserialize)]
struct Binding {
    name: String,
    sig: SigKind,
}

/// The variant name of a binding's `sig`. The signature body is skipped.
struct SigKind(String);

impl<'de> Deserialize<'de> for SigKind {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Fields;
        impl<'de> Visitor<'de> for Fields {
            type Value = ();
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("signature fields")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<(), M::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(())
            }
        }
        struct Kind;
        impl<'de> Visitor<'de> for Kind {
            type Value = SigKind;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a signature")
            }
            fn visit_enum<A: EnumAccess<'de>>(self, data: A) -> Result<SigKind, A::Error> {
                let (Ident(name), body) = data.variant()?;
                body.struct_variant(&[], Fields)?;
                Ok(SigKind(name))
            }
        }
        d.deserialize_enum("Sig", &["Distribution", "Function", "Structural"], Kind)
    }
}

/// An enum variant name, which RON writes as a bare identifier.
struct Ident(String);

impl<'de> Deserialize<'de> for Ident {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl Visitor<'_> for V {
            type Value = Ident;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("an identifier")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Ident, E> {
                Ok(Ident(v.to_string()))
            }
        }
        d.deserialize_identifier(V)
    }
}

impl SigKind {
    fn is_distribution(&self) -> bool {
        match self.0.as_str() {
            "Distribution" => true,
            "Function" | "Structural" => false,
            other => panic!("unknown signature kind `{other}`"),
        }
    }
}

fn camel(name: &str) -> String {
    name.split(['-', '_'])
        .map(|part| {
            let mut chars = part.chars();
            chars
                .next()
                .map(|c| c.to_ascii_uppercase().to_string() + chars.as_str())
                .unwrap_or_default()
        })
        .collect()
}

fn main() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("catalogues");
    println!("cargo::rerun-if-changed=catalogues");
    let on_disk: HashSet<String> = std::fs::read_dir(&dir)
        .expect("read catalogues/")
        .map(|e| {
            e.expect("catalogues/ entry")
                .file_name()
                .into_string()
                .unwrap()
        })
        .filter(|f| f.ends_with(".ron"))
        .collect();
    let listed: HashSet<String> = FILES.iter().map(|f| f.to_string()).collect();
    assert_eq!(
        on_disk, listed,
        "build.rs FILES must list every catalogues/*.ron"
    );

    let mut modules = Vec::new();
    let mut module_names = HashSet::new();
    let mut distribution_names = HashSet::new();
    let mut module_types = HashSet::new();
    for file in FILES {
        let path = dir.join(file);
        let src = std::fs::read_to_string(&path).expect("read catalogue");
        let module: Module =
            ron::from_str(&src).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert!(
            module_names.insert(module.name.clone()),
            "two catalogues define module `{}`",
            module.name
        );
        let ty = camel(&module.name);
        assert!(
            module_types.insert(ty.clone()),
            "module type `{ty}` collides"
        );
        let mut variants = HashSet::new();
        for b in &module.bindings {
            assert!(
                !b.sig.is_distribution() || distribution_names.insert(b.name.clone()),
                "distribution member `{}` is in two modules; a bare tag would be ambiguous",
                b.name
            );
            let v = camel(&b.name);
            assert!(
                variants.insert(v.clone()),
                "`{}` member variant `{v}` collides",
                module.name
            );
        }
        modules.push((file, ty, module));
    }

    let mut out = String::new();
    out.push_str(
        "/// A spec §09 standard module at one version.\n\
         #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]\npub enum StdModule {\n",
    );
    for (_, ty, _) in &modules {
        writeln!(out, "    {ty},").unwrap();
    }
    out.push_str("}\n\nimpl StdModule {\n    /// Every module, in catalogue lookup order.\n    pub const ALL: &'static [StdModule] = &[");
    for (_, ty, _) in &modules {
        write!(out, "StdModule::{ty}, ").unwrap();
    }
    out.push_str("];\n\n    /// The module name `standard_module` spells.\n    pub const fn name(self) -> &'static str {\n        match self {\n");
    for (_, ty, m) in &modules {
        writeln!(out, "            StdModule::{ty} => {:?},", m.name).unwrap();
    }
    out.push_str("        }\n    }\n\n    /// The catalogue version of this module.\n    pub const fn version(self) -> &'static str {\n        match self {\n");
    for (_, ty, m) in &modules {
        writeln!(out, "            StdModule::{ty} => {:?},", m.version).unwrap();
    }
    out.push_str("        }\n    }\n}\n\n");

    out.push_str(
        "/// The members of each standard module, one enum per module.\npub mod members {\n",
    );
    for (_, ty, m) in &modules {
        writeln!(
            out,
            "    /// The members of `{}` version `{}`.\n    #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]\n    pub enum {ty} {{",
            m.name, m.version
        )
        .unwrap();
        for b in &m.bindings {
            writeln!(out, "        {},", camel(&b.name)).unwrap();
        }
        writeln!(
            out,
            "    }}\n\n    impl {ty} {{\n        pub const ALL: &'static [{ty}] = &["
        )
        .unwrap();
        for b in &m.bindings {
            writeln!(out, "            {ty}::{},", camel(&b.name)).unwrap();
        }
        out.push_str("        ];\n\n        pub const fn name(self) -> &'static str {\n            match self {\n");
        for b in &m.bindings {
            writeln!(
                out,
                "                {ty}::{} => {:?},",
                camel(&b.name),
                b.name
            )
            .unwrap();
        }
        out.push_str("            }\n        }\n    }\n\n");
    }
    out.push_str("}\n\n");

    out.push_str(
        "/// A spec §09 standard-module member: module, version and binding in one id.\n\
         #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]\npub enum MemberId {\n",
    );
    for (_, ty, _) in &modules {
        writeln!(out, "    {ty}(members::{ty}),").unwrap();
    }
    out.push_str("}\n\nimpl MemberId {\n    /// The module this member belongs to.\n    pub const fn module(self) -> StdModule {\n        match self {\n");
    for (_, ty, _) in &modules {
        writeln!(out, "            MemberId::{ty}(_) => StdModule::{ty},").unwrap();
    }
    out.push_str("        }\n    }\n\n    /// The binding name of this member inside its module.\n    pub const fn member(self) -> &'static str {\n        match self {\n");
    for (_, ty, _) in &modules {
        writeln!(out, "            MemberId::{ty}(m) => m.name(),").unwrap();
    }
    out.push_str("        }\n    }\n\n    /// Whether this member's catalogue row is a distribution.\n    pub const fn is_distribution(self) -> bool {\n        match self {\n");
    for (_, ty, m) in &modules {
        for b in &m.bindings {
            writeln!(
                out,
                "            MemberId::{ty}(members::{ty}::{}) => {},",
                camel(&b.name),
                b.sig.is_distribution()
            )
            .unwrap();
        }
    }
    out.push_str("        }\n    }\n\n    /// Every member, module by module in catalogue lookup order.\n    pub fn all() -> impl Iterator<Item = MemberId> {\n        std::iter::empty()");
    for (_, ty, _) in &modules {
        write!(
            out,
            "\n            .chain(members::{ty}::ALL.iter().map(|&m| MemberId::{ty}(m)))"
        )
        .unwrap();
    }
    out.push_str("\n    }\n}\n\n");

    out.push_str("/// The RON source of every standard-module catalogue, in lookup order.\npub const STD_MODULE_SOURCES: &[&str] = &[\n");
    for (file, _, _) in &modules {
        writeln!(
            out,
            "    include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/catalogues/{file}\")),"
        )
        .unwrap();
    }
    out.push_str("];\n");

    let dest = Path::new(&std::env::var("OUT_DIR").unwrap()).join("members.rs");
    std::fs::write(dest, out).expect("write members.rs");
}
