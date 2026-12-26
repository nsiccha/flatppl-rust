//! Packed literal vectors: fixed data held as one typed buffer.
//!
//! A [`Node::Packed`](crate::Node::Packed) has the value of `(vector lit_1 … lit_n)`
//! over its elements. Fixed `load_data` arrays take the packed form: an array costs
//! one node plus eight bytes per element instead of one literal node, its side-table
//! entries, and its emitted copies per element.
//!
//! A pass that reads a `vector` call of literals must read a packed vector the same
//! way: one that matches the call only misses loaded data. How the elements convert
//! is decided here ([`Packed::reals`], [`Packed::numbers`], [`Packed::select`]), and
//! so is which vectors are packed ([`Module::alloc_packed`](crate::Module::alloc_packed)).

use std::sync::Arc;

use crate::{Idx, Module, Node, NodeId, Scalar, ScalarType};

/// A nonempty rank-1 vector of literal scalars of one kind, in one shared
/// buffer. Cloning shares the buffer, so module clones stay cheap.
#[derive(Clone, Debug)]
pub enum Packed {
    Real(Arc<[f64]>),
    Int(Arc<[i64]>),
    Bool(Arc<[bool]>),
}

impl Packed {
    /// The shortest vector producers pack. A one-element `vector(x)` keeps
    /// its call spelling: passes read such singleton wrappers by their
    /// element node.
    pub const MIN_LEN: usize = 2;

    /// Pack scalars of one numeric or boolean kind. `None` for an empty list, a
    /// string, or mixed kinds: those keep the `vector` call spelling.
    pub fn from_scalars<'a>(values: impl IntoIterator<Item = &'a Scalar>) -> Option<Self> {
        let mut values = values.into_iter().peekable();
        let packed = match values.peek()? {
            Scalar::Real(_) => Self::Real(
                values
                    .map(|v| match v {
                        Scalar::Real(x) => Some(*x),
                        _ => None,
                    })
                    .collect::<Option<_>>()?,
            ),
            Scalar::Int(_) => Self::Int(
                values
                    .map(|v| match v {
                        Scalar::Int(x) => Some(*x),
                        _ => None,
                    })
                    .collect::<Option<_>>()?,
            ),
            Scalar::Bool(_) => Self::Bool(
                values
                    .map(|v| match v {
                        Scalar::Bool(x) => Some(*x),
                        _ => None,
                    })
                    .collect::<Option<_>>()?,
            ),
            Scalar::Str(_) | Scalar::BigInt(_) | Scalar::Decimal(_) => return None,
        };
        Some(packed)
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Real(v) => v.len(),
            Self::Int(v) => v.len(),
            Self::Bool(v) => v.len(),
        }
    }

    /// Always `false` for a packed vector built by [`Packed::from_scalars`].
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The element kind every entry shares.
    pub fn scalar_type(&self) -> ScalarType {
        match self {
            Self::Real(_) => ScalarType::Real,
            Self::Int(_) => ScalarType::Integer,
            Self::Bool(_) => ScalarType::Boolean,
        }
    }

    /// Element `i` (zero-based) as a literal scalar.
    pub fn get(&self, i: usize) -> Option<Scalar> {
        match self {
            Self::Real(v) => v.get(i).map(|&x| Scalar::Real(x)),
            Self::Int(v) => v.get(i).map(|&x| Scalar::Int(x)),
            Self::Bool(v) => v.get(i).map(|&x| Scalar::Bool(x)),
        }
    }

    /// Every element in order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Scalar> + '_ {
        (0..self.len()).map(|i| self.get(i).expect("index below len"))
    }

    /// Every element as a real number: integers and booleans convert. Reals share
    /// the buffer.
    pub fn reals(&self) -> Arc<[f64]> {
        match self {
            Self::Real(v) => v.clone(),
            Self::Int(v) => v.iter().map(|&n| n as f64).collect(),
            Self::Bool(v) => v.iter().map(|&b| f64::from(b)).collect(),
        }
    }

    /// [`Packed::reals`] for a reader that takes real and integer literals only:
    /// `None` for booleans.
    pub fn numbers(&self) -> Option<Arc<[f64]>> {
        (!matches!(self, Self::Bool(_))).then(|| self.reals())
    }

    /// The elements at `indices` (zero-based), in that order. `None` when an
    /// index is out of range or the selection is empty.
    pub fn select(&self, indices: impl IntoIterator<Item = usize>) -> Option<Self> {
        fn pick<T: Copy>(v: &[T], indices: impl IntoIterator<Item = usize>) -> Option<Arc<[T]>> {
            let picked = indices
                .into_iter()
                .map(|i| v.get(i).copied())
                .collect::<Option<Arc<[T]>>>()?;
            (!picked.is_empty()).then_some(picked)
        }
        Some(match self {
            Self::Real(v) => Self::Real(pick(v, indices)?),
            Self::Int(v) => Self::Int(pick(v, indices)?),
            Self::Bool(v) => Self::Bool(pick(v, indices)?),
        })
    }

    /// Do both share one buffer?
    pub fn ptr_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Real(a), Self::Real(b)) => Arc::ptr_eq(a, b),
            (Self::Int(a), Self::Int(b)) => Arc::ptr_eq(a, b),
            (Self::Bool(a), Self::Bool(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// Equal kinds and equal elements, as the `vector` call spellings would compare.
impl PartialEq for Packed {
    fn eq(&self, other: &Self) -> bool {
        if self.ptr_eq(other) {
            // A shared buffer still compares NaN entries unequal, like `Scalar`.
            return !matches!(self, Self::Real(v) if v.iter().any(|x| x.is_nan()));
        }
        match (self, other) {
            (Self::Real(a), Self::Real(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            _ => false,
        }
    }
}

impl Module {
    /// The node for element `i` (zero-based) of a `vector` call, or for a packed
    /// vector a new literal annotated as inference annotates one. For passes that
    /// rebuild an expression from a few selected elements; never call it per
    /// element of a large vector.
    pub fn vector_element(&mut self, vector: NodeId, i: usize) -> Option<NodeId> {
        match self.node(vector) {
            Node::Packed(p) => {
                let value = p.get(i)?;
                let ty = crate::Type::Scalar(p.scalar_type());
                let set = crate::ValueSet::of_literal(&value);
                let id = self.alloc(Node::Lit(value));
                self.set_type(id, ty);
                self.set_phase(id, crate::Phase::Fixed);
                self.set_valueset(id, set);
                Some(id)
            }
            Node::Call(c) if c.head == crate::CallHead::Builtin(crate::BuiltinId::Vector) => {
                c.args.get(i).copied()
            }
            _ => None,
        }
    }

    /// Every element node of a `vector` call, or of a packed vector through
    /// [`Module::vector_element`]. For short structural vectors: bin edges,
    /// coefficients, selectors.
    pub fn vector_elements(&mut self, vector: NodeId) -> Option<Vec<NodeId>> {
        match self.node(vector) {
            Node::Packed(p) => {
                let n = p.len();
                (0..n).map(|i| self.vector_element(vector, i)).collect()
            }
            Node::Call(c) if c.head == crate::CallHead::Builtin(crate::BuiltinId::Vector) => {
                Some(c.args.to_vec())
            }
            _ => None,
        }
    }

    /// Respell every `vector` call of at least [`Packed::MIN_LEN`] same-kind
    /// numeric or boolean literals as a packed vector, in place, and return
    /// how many changed. Values, types,
    /// spans and references are unchanged; the old literal children become
    /// unreachable.
    pub fn pack_literal_vectors(&mut self) -> usize {
        let mut packed = 0;
        for i in 0..self.node_count() {
            let id = NodeId::from_usize(i);
            let Node::Call(c) = self.node(id) else {
                continue;
            };
            if c.head != crate::CallHead::Builtin(crate::BuiltinId::Vector)
                || !c.named.is_empty()
                || c.inputs.is_some()
                || c.args.len() < Packed::MIN_LEN
            {
                continue;
            }
            let values = c.args.iter().map(|&a| match self.authored_node(a) {
                Node::Lit(s) => Some(s),
                _ => None,
            });
            let values: Option<Vec<&Scalar>> = values.collect();
            if let Some(p) = values.and_then(Packed::from_scalars) {
                self.respell_node(id, Node::Packed(p));
                packed += 1;
            }
        }
        packed
    }

    /// The literal vector of `values`: one packed node, or below
    /// [`Packed::MIN_LEN`] a `vector` call of literal nodes.
    pub fn alloc_packed(&mut self, values: Packed) -> NodeId {
        if values.len() >= Packed::MIN_LEN {
            return self.alloc(Node::Packed(values));
        }
        let args: Box<[NodeId]> = values.iter().map(|v| self.alloc(Node::Lit(v))).collect();
        self.alloc(Node::Call(crate::Call {
            head: crate::CallHead::Builtin(crate::BuiltinId::Vector),
            args,
            named: Box::new([]),
            inputs: None,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_needs_one_numeric_or_boolean_kind() {
        let reals = [Scalar::Real(1.5), Scalar::Real(-2.0)];
        assert_eq!(
            Packed::from_scalars(&reals),
            Some(Packed::Real(Arc::from([1.5, -2.0])))
        );
        assert!(Packed::from_scalars(&[Scalar::Real(1.0), Scalar::Int(1)]).is_none());
        assert!(Packed::from_scalars(&[Scalar::Str("a".into())]).is_none());
        assert!(Packed::from_scalars(&[]).is_none());
    }

    #[test]
    fn elements_convert_by_kind() {
        let ints = Packed::Int(Arc::from([3, 0]));
        assert_eq!(*ints.reals(), [3.0, 0.0]);
        assert_eq!(ints.numbers(), Some(ints.reals()));
        let bools = Packed::Bool(Arc::from([true, false]));
        assert_eq!(*bools.reals(), [1.0, 0.0]);
        assert_eq!(bools.numbers(), None);
    }

    #[test]
    fn both_spellings_give_their_elements() {
        let mut m = Module::default();
        let packed = m.alloc_packed(Packed::Int(Arc::from([3, 1])));
        assert!(matches!(m.node(packed), Node::Packed(_)));
        let single = m.alloc_packed(Packed::Int(Arc::from([1])));
        assert!(matches!(m.node(single), Node::Call(_)));
        for (vector, i) in [(packed, 1), (single, 0)] {
            let element = m.vector_element(vector, i).unwrap();
            assert_eq!(*m.node(element), Node::Lit(Scalar::Int(1)));
            assert_eq!(m.vector_element(vector, i + 1), None);
        }
        // Another call's argument is not an element.
        let transposed = m.alloc(Node::Call(crate::Call {
            head: crate::CallHead::Builtin(crate::BuiltinId::Transpose),
            args: Box::new([packed]),
            named: Box::new([]),
            inputs: None,
        }));
        assert_eq!(m.vector_element(transposed, 0), None);
    }

    #[test]
    fn a_shared_buffer_with_nan_is_unequal_like_its_literals() {
        let p = Packed::Real(Arc::from([f64::NAN]));
        assert_ne!(p, p.clone());
        let q = Packed::Real(Arc::from([1.0]));
        assert_eq!(q, q.clone());
        assert_eq!(q.select([0, 0]), Some(Packed::Real(Arc::from([1.0, 1.0]))));
        assert_eq!(q.select([1]), None);
    }
}
