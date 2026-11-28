//! Array shapes in owned and archived metadata.
use gnx_expr::Symbol;
use rkyv::{
    Archive, Place, Serialize,
    rancor::Fallible,
    with::{ArchiveWith, Map, SerializeWith},
};
use std::fmt::{self, Display};

/// A logical axis. Bounded symbols are scoped to an expression.
#[derive(Clone, Copy, Hash, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Dim {
    Fixed(usize),
    Bounded {
        symbol: Symbol,
        max: u32,
    },
    Dynamic,
    /// Index of the axis on which this length depends.
    Jagged(usize),
}

impl Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fixed(n) => write!(f, "{n}"),
            Self::Bounded { symbol, max } => write!(f, "{symbol}<={max}"),
            Self::Dynamic => write!(f, "?"),
            Self::Jagged(i) => write!(f, "jagged({i})"),
        }
    }
}

/// Shared access to an owned or archived shape, without decoding or allocating.
pub trait AsShape {
    fn try_dims(&self) -> Option<&[usize]>;
    #[track_caller]
    fn dims(&self) -> &[usize] {
        self.try_dims()
            .expect("dims() requires every axis to be fixed")
    }
    /// Distinct bounded symbols, ordered by first use.
    fn symbols(&self) -> &[Symbol];
    fn rank(&self) -> usize;
    /// Logical dimension at `axis`. Panics for an out-of-range axis.
    fn dim(&self, axis: usize) -> Dim;
    fn iter(&self) -> impl ExactSizeIterator<Item = Dim> + DoubleEndedIterator {
        (0..self.rank()).map(|i| self.dim(i))
    }
}

// Archive extent words in host width and byte order, independently of rkyv's
// relative pointer width. Archives of these shapes are host-layout-specific.
macro_rules! native_word {
    ($width:tt, $le:ident, $be:ident) => {
        #[cfg(all(target_pointer_width = $width, target_endian = "little"))]
        type Word = rkyv::rend::$le;
        #[cfg(all(target_pointer_width = $width, target_endian = "big"))]
        type Word = rkyv::rend::$be;
    };
}
native_word!("16", u16_le, u16_be);
native_word!("32", u32_le, u32_be);
native_word!("64", u64_le, u64_be);
struct NativeWord;
impl ArchiveWith<usize> for NativeWord {
    type Archived = Word;
    type Resolver = ();
    fn resolve_with(n: &usize, (): (), out: Place<Word>) {
        out.write(Word::from_native(*n as _));
    }
}
impl<S: Fallible + ?Sized> SerializeWith<usize, S> for NativeWord {
    fn serialize_with(_: &usize, _: &mut S) -> Result<(), S::Error> {
        Ok(())
    }
}
fn native_slice(words: &[Word]) -> &[usize] {
    const {
        assert!(
            size_of::<Word>() == size_of::<usize>() && align_of::<Word>() >= align_of::<usize>()
        );
    }
    // SAFETY: Word is a native-endian unsigned integer of the same width,
    // sufficiently aligned; all bit patterns are valid and the borrow is shared.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len()) }
}

#[derive(Clone, Hash, PartialEq, Eq, PartialOrd, Ord, Archive, Serialize)]
#[rkyv(archived = Shape, derive(PartialEq, Eq))]
pub struct ShapeBuilder(Repr);

#[derive(Clone, Hash, PartialEq, Eq, PartialOrd, Ord, Archive, Serialize)]
#[rkyv(derive(PartialEq, Eq))]
enum Repr {
    Fixed(#[rkyv(with = Map<NativeWord>)] Vec<usize>),
    Mixed {
        axes: Vec<StoredDim>,
        symbols: Vec<Symbol>,
    },
}
#[derive(Clone, Copy, Hash, PartialEq, Eq, PartialOrd, Ord, Archive, Serialize)]
#[rkyv(derive(PartialEq, Eq))]
struct SymbolIndex(u32);
#[derive(Clone, Copy, Hash, PartialEq, Eq, PartialOrd, Ord, Archive, Serialize)]
#[rkyv(derive(PartialEq, Eq))]
enum StoredDim {
    Fixed(#[rkyv(with = NativeWord)] usize),
    Bounded { symbol: SymbolIndex, max: u32 },
    Dynamic,
    Jagged(#[rkyv(with = NativeWord)] usize),
}
impl StoredDim {
    fn resolve(self, symbols: &[Symbol]) -> Dim {
        match self {
            Self::Fixed(n) => Dim::Fixed(n),
            Self::Dynamic => Dim::Dynamic,
            Self::Jagged(i) => Dim::Jagged(i),
            Self::Bounded { symbol, max } => Dim::Bounded {
                symbol: symbols[symbol.0 as usize],
                max,
            },
        }
    }
}
impl ArchivedStoredDim {
    fn native(&self) -> StoredDim {
        match self {
            Self::Fixed(n) => StoredDim::Fixed(n.to_native() as usize),
            Self::Dynamic => StoredDim::Dynamic,
            Self::Jagged(i) => StoredDim::Jagged(i.to_native() as usize),
            Self::Bounded { symbol, max } => StoredDim::Bounded {
                symbol: SymbolIndex(symbol.0.to_native()),
                max: max.to_native(),
            },
        }
    }
}
impl ShapeBuilder {
    pub fn fixed(dims: impl IntoIterator<Item = usize>) -> Self {
        Self(Repr::Fixed(dims.into_iter().collect()))
    }
}
impl FromIterator<Dim> for ShapeBuilder {
    fn from_iter<T: IntoIterator<Item = Dim>>(iter: T) -> Self {
        let mut iter = iter.into_iter();
        let mut fixed = Vec::new();
        let first = loop {
            match iter.next() {
                Some(Dim::Fixed(n)) => fixed.push(n),
                Some(d) => break d,
                None => return Self(Repr::Fixed(fixed)),
            }
        };
        let mut symbols = Vec::new();
        let axes = fixed
            .into_iter()
            .map(StoredDim::Fixed)
            .chain(std::iter::once(first).chain(iter).map(|dim| match dim {
                Dim::Fixed(n) => StoredDim::Fixed(n),
                Dim::Dynamic => StoredDim::Dynamic,
                Dim::Jagged(i) => StoredDim::Jagged(i),
                Dim::Bounded { symbol, max } => {
                    let slot = symbols
                        .iter()
                        .position(|s| *s == symbol)
                        .unwrap_or_else(|| {
                            symbols.push(symbol);
                            symbols.len() - 1
                        });
                    StoredDim::Bounded {
                        symbol: SymbolIndex(slot.try_into().expect("too many shape symbols")),
                        max,
                    }
                }
            }))
            .collect();
        Self(Repr::Mixed { axes, symbols })
    }
}
impl AsShape for ShapeBuilder {
    fn try_dims(&self) -> Option<&[usize]> {
        match &self.0 {
            Repr::Fixed(d) => Some(d),
            _ => None,
        }
    }
    fn symbols(&self) -> &[Symbol] {
        match &self.0 {
            Repr::Fixed(_) => &[],
            Repr::Mixed { symbols, .. } => symbols,
        }
    }
    fn rank(&self) -> usize {
        match &self.0 {
            Repr::Fixed(d) => d.len(),
            Repr::Mixed { axes, .. } => axes.len(),
        }
    }
    fn dim(&self, axis: usize) -> Dim {
        match &self.0 {
            Repr::Fixed(d) => Dim::Fixed(d[axis]),
            Repr::Mixed { axes, symbols } => axes[axis].resolve(symbols),
        }
    }
}
impl AsShape for Shape {
    fn try_dims(&self) -> Option<&[usize]> {
        match &self.0 {
            ArchivedRepr::Fixed(d) => Some(native_slice(d)),
            _ => None,
        }
    }
    fn symbols(&self) -> &[Symbol] {
        match &self.0 {
            ArchivedRepr::Fixed(_) => &[],
            ArchivedRepr::Mixed { symbols, .. } => symbols,
        }
    }
    fn rank(&self) -> usize {
        match &self.0 {
            ArchivedRepr::Fixed(d) => d.len(),
            ArchivedRepr::Mixed { axes, .. } => axes.len(),
        }
    }
    fn dim(&self, axis: usize) -> Dim {
        match &self.0 {
            ArchivedRepr::Fixed(d) => Dim::Fixed(d[axis].to_native() as usize),
            ArchivedRepr::Mixed { axes, symbols } => axes[axis].native().resolve(symbols),
        }
    }
}
impl Shape {
    pub fn to_builder(&self) -> ShapeBuilder {
        self.iter().collect()
    }
    pub(crate) fn remap_symbols(
        &self,
        f: &mut dyn FnMut(Symbol) -> Symbol,
    ) -> Option<ShapeBuilder> {
        let ArchivedRepr::Mixed { axes, symbols } = &self.0 else {
            return None;
        };
        if symbols.is_empty() {
            return None;
        }
        let mapped: Vec<_> = symbols.iter().copied().map(f).collect();
        Some(
            axes.iter()
                .map(|axis| axis.native().resolve(&mapped))
                .collect(),
        )
    }
}
impl PartialEq<ShapeBuilder> for Shape {
    fn eq(&self, rhs: &ShapeBuilder) -> bool {
        self.iter().eq(rhs.iter())
    }
}
impl PartialEq<Shape> for ShapeBuilder {
    fn eq(&self, rhs: &Shape) -> bool {
        rhs == self
    }
}
macro_rules! shape_fmt {
    ($ty:ty) => {
        impl Display for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "(")?;
                for (i, dim) in self.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{dim}")?;
                }
                write!(f, ")")
            }
        }
        impl fmt::Debug for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                Display::fmt(self, f)
            }
        }
    };
}
shape_fmt!(Shape);
shape_fmt!(ShapeBuilder);
impl IntoShape for &Shape {
    fn into_shape(self) -> ShapeBuilder {
        self.to_builder()
    }
}

/// A user-supplied array shape. Tuple and integer container axes are fixed;
/// an existing `ShapeBuilder` retains symbolic dimensions.
pub trait IntoShape {
    fn into_shape(self) -> ShapeBuilder;
}
impl IntoShape for ShapeBuilder {
    fn into_shape(self) -> ShapeBuilder {
        self
    }
}
impl IntoShape for &ShapeBuilder {
    fn into_shape(self) -> ShapeBuilder {
        self.clone()
    }
}
impl IntoShape for () {
    fn into_shape(self) -> ShapeBuilder {
        ShapeBuilder::fixed([])
    }
}
impl<const N: usize> IntoShape for [usize; N] {
    fn into_shape(self) -> ShapeBuilder {
        ShapeBuilder::fixed(self)
    }
}
impl<const N: usize> IntoShape for &[usize; N] {
    fn into_shape(self) -> ShapeBuilder {
        ShapeBuilder::fixed(self.iter().copied())
    }
}
impl IntoShape for &[usize] {
    fn into_shape(self) -> ShapeBuilder {
        ShapeBuilder::fixed(self.iter().copied())
    }
}
impl IntoShape for Vec<usize> {
    fn into_shape(self) -> ShapeBuilder {
        ShapeBuilder::fixed(self)
    }
}
impl IntoShape for &Vec<usize> {
    fn into_shape(self) -> ShapeBuilder {
        self.as_slice().into_shape()
    }
}
macro_rules! tuple_shape {
    (@ty $x:ident) => {usize};
    ($first:ident $(,$rest:ident)*) => {
        impl IntoShape for (tuple_shape!(@ty $first), $(tuple_shape!(@ty $rest),)*) {
            fn into_shape(self) -> ShapeBuilder {
                let ($first, $($rest,)*) = self;
                ShapeBuilder::fixed([$first, $($rest),*])
            }
        }
        tuple_shape!($($rest),*);
    };
    () => {};
}
tuple_shape!(a, b, c, d, e, f, g, h);
