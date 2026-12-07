//! Spec §04 "Folds and scans": the accumulator has the type of `init`. A tuple state
//! is a tuple of sequences, one per item, as `broadcast` returns a tuple-returning
//! callable's results componentwise: §03 "Tuples" keeps tuples out of arrays.
use flatppl_core::{Dim, ScalarType, Type};
use flatppl_infer::{Severity, infer};

fn type_of(source: &str, name: &str) -> Type {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let errors: Vec<_> = infer(&mut module)
        .into_iter()
        .filter(|d| d.severity == Severity::Error)
        .collect();
    assert!(errors.is_empty(), "{source}: {errors:?}");
    let rhs = module
        .bindings()
        .find(|(_, b)| module.resolve(b.name) == name)
        .unwrap()
        .1
        .rhs;
    module.type_of(rhs).cloned().unwrap()
}

fn real_vector(len: u32) -> Type {
    Type::Array {
        shape: Box::new([Dim::Static(len)]),
        elem: Box::new(Type::Scalar(ScalarType::Real)),
    }
}

#[test]
fn a_tuple_state_scans_to_a_tuple_of_sequences() {
    let ty = type_of(
        "s = scan((acc, item, ctx) -> (get(acc, 1) + item * get(ctx, 1), get(acc, 2) * get(ctx, 2)), \
         (0.0, 1.0), [1.0, 2.0, 3.0], (4.0, 2.0))",
        "s",
    );
    assert_eq!(ty, Type::Tuple(Box::new([real_vector(3), real_vector(3)])));
}

#[test]
fn an_integer_tuple_item_widens_to_real() {
    let ty = type_of(
        "s = scan((acc, item) -> (get(acc, 1) + item, get(acc, 2)), (0, 1.0), [0.5, 1.5])",
        "s",
    );
    assert_eq!(ty, Type::Tuple(Box::new([real_vector(2), real_vector(2)])));
}

#[test]
fn nested_tuple_and_record_items_keep_their_structure() {
    let ty = type_of(
        "s = scan((acc, item) -> ((get(get(acc, 1), 1) + item, record(u = get(get(acc, 1), 2).u * item)), \
         get(acc, 2) + 1.0), ((0.0, record(u = 1.0)), 2.0), [1.0, 2.0])",
        "s",
    );
    let Type::Tuple(items) = ty else {
        panic!("{ty:?}")
    };
    let Type::Tuple(inner) = &items[0] else {
        panic!("{items:?}")
    };
    assert_eq!(inner[0], real_vector(2));
    assert!(
        matches!(
            &inner[1],
            Type::Table {
                nrows: Dim::Static(2),
                ..
            }
        ),
        "{inner:?}"
    );
    assert_eq!(items[1], real_vector(2));
}
