use gnx_base::{Array, ArrayInfo, ArrayInfoBuilder, AsShape, DType, Dim, ShapeBuilder};
use gnx_expr::{Symbol, VarInfo};

#[test]
fn built_fixed_extents_borrow_native_words() {
    // usize::MAX also catches rkyv's default 32-bit extent truncation on 64-bit hosts.
    for dims in [&[][..], &[0, usize::MAX][..]] {
        let shape: ShapeBuilder = dims.iter().copied().map(Dim::Fixed).collect();
        assert_eq!(shape, ShapeBuilder::fixed(dims.iter().copied()));
        assert_eq!(shape.try_dims(), Some(dims));
        let array = Array::placeholder(ArrayInfoBuilder::new(shape, DType::U8));
        assert_eq!(array.try_dims(), Some(dims));
        assert!(array.shape().symbols().is_empty());
        assert!(std::ptr::eq(array.dims(), array.shape().dims()));
    }
}

#[test]
fn mixed_shapes_resolve_indices_and_merge_remapped_symbols() {
    let (s, t) = (Symbol::new(8), Symbol::new(2));
    let bounded = |symbol, max| Dim::Bounded { symbol, max };
    let axes = [
        bounded(s, 7),
        Dim::Fixed(usize::MAX),
        bounded(t, 5),
        Dim::Jagged(1),
        Dim::Dynamic,
        bounded(s, 3),
    ];
    let shape: ShapeBuilder = axes.into_iter().collect();
    assert_eq!(shape.try_dims(), None);
    assert_eq!(shape.symbols(), &[s, t]);
    let info = VarInfo::new(ArrayInfoBuilder::new(&shape, DType::I32));
    let built = ArrayInfo::from_info(&info).unwrap().shape();
    assert_eq!(built.try_dims(), None);
    assert_eq!(built.to_builder(), shape);
    assert!(built.iter().eq(axes));
    assert_eq!(info.symbols(), &[s, t]);
    let mut visited = Vec::new();
    let mapped = info.remap_symbols(|symbol| {
        visited.push(symbol);
        t
    });
    assert_eq!(visited, [s, t]);
    assert_eq!(mapped.symbols(), &[t]);
    let mapped = ArrayInfo::from_info(&mapped).unwrap().shape();
    assert!(mapped.iter().eq(axes.map(|d| match d {
        Dim::Bounded { max, .. } => bounded(t, max),
        other => other,
    })));
}

#[test]
fn array_info_displays_the_compact_dtype_before_the_shape() {
    let scalar = ArrayInfoBuilder::new(ShapeBuilder::fixed([]), DType::F32);
    assert_eq!(scalar.to_string(), "<f32>()");

    let matrix = ArrayInfoBuilder::new(ShapeBuilder::fixed([2, 3]), DType::I32);
    assert_eq!(matrix.to_string(), "<i32>(2, 3)");

    let dynamic = ArrayInfoBuilder::new(
        [Dim::Dynamic, Dim::Fixed(4)]
            .into_iter()
            .collect::<ShapeBuilder>(),
        DType::Bool,
    );
    assert_eq!(dynamic.to_string(), "<bool>(?, 4)");
}
