use gnx_base::{
    AllocationId, AllocationRef, Array, ArrayHandle, ArrayInfoBuilder, ByteOrder, DType,
    DlpackRequest, HostId, Lease, LocalAllocations, LocalArray, MemoryLocation, MemoryView,
    OwnerId, ShapeBuilder, Shard, ShardStorage, StridedLayout, TransferPolicy,
};
use gnx_expr::{ConcreteValue, Value};

#[test]
fn host_buffer_separates_storage_metadata_from_array_info() {
    let info = ArrayInfoBuilder::new(ShapeBuilder::fixed([2]), DType::F16);
    let bytes = vec![0, 60, 0, 64];
    let data = ArrayHandle::new(LocalArray::new(info.clone(), bytes.clone()).unwrap());
    let shard = data.single_shard().unwrap();
    assert_eq!(shard.location, MemoryLocation::host(HostId::local()));
    assert!(matches!(shard.storage, ShardStorage::Host(_)));
    let array = Array::from_data(data);
    assert_eq!(array.data().unwrap().info(), info);
    assert_eq!(array.data().unwrap().to_host().unwrap().bytes(), bytes);

    let data = ArrayHandle::new(LocalArray::new(info.clone(), bytes.clone()).unwrap());
    let value = Value::new(data);
    assert_eq!(ArrayInfoBuilder::from_info(&value.to_info()), Some(info));
    assert_eq!(
        value
            .downcast_into::<ArrayHandle>()
            .unwrap()
            .into_host(TransferPolicy::RequireZeroCopy)
            .unwrap()
            .into_bytes(),
        bytes
    );
}

#[test]
fn fetch_and_item_require_a_single_representable_concrete_value() {
    use futures_executor::block_on;
    let info = ArrayInfoBuilder::new([1], DType::U64);
    let n = u64::MAX - 3;
    let local = LocalArray::new(info.clone(), n.to_le_bytes().to_vec()).unwrap();
    let array = Array::from_data(ArrayHandle::new(local.clone()));
    assert_eq!(
        block_on(array.fetch()).unwrap().bytes().as_ptr(),
        local.bytes().as_ptr()
    );
    assert_eq!(block_on(array.item::<u64>()).unwrap(), n);
    assert!(block_on(array.item::<i64>()).is_err());
    assert!(block_on(array.item::<f64>()).is_err()); // would round this large integer
    let float = |v: f32| {
        LocalArray::new(
            ArrayInfoBuilder::new((), DType::F32),
            v.to_le_bytes().to_vec(),
        )
        .unwrap()
    };
    assert_eq!(
        block_on(Array::from_data(ArrayHandle::new(float(42.0))).item::<u8>()).unwrap(),
        42
    );
    assert_eq!(float(1.5).item::<f64>().unwrap(), 1.5);
    assert!(float(1.5).item::<i32>().is_err());
    assert!(float(-1.0).item::<u32>().is_err());
    assert!(block_on(Array::placeholder(info).fetch()).is_err());
    for n in [0, 2] {
        let local = LocalArray::new(ArrayInfoBuilder::new([n], DType::U8), vec![0; n]).unwrap();
        assert!(local.item::<u8>().is_err());
    }
}

#[test]
fn fetch_packs_column_shards_in_global_order() {
    let column = |index, values| Shard {
        bounds: vec![0..2, index..index + 1],
        replica: 0,
        location: MemoryLocation::host(HostId::local()),
        storage: ShardStorage::Host(
            LocalArray::new(ArrayInfoBuilder::new([2, 1], DType::U8), values).unwrap(),
        ),
    };
    let info = ArrayInfoBuilder::new([2, 2], DType::U8);
    let array = ArrayHandle::from_shards(
        info.clone(),
        vec![column(1, vec![2, 4]), column(0, vec![1, 3])],
        None,
    )
    .unwrap();
    let local = futures_executor::block_on(array.fetch()).unwrap();
    assert_eq!(local.info(), &info);
    assert_eq!(local.bytes(), [1, 2, 3, 4]);
}

#[test]
fn packed_host_buffer_rejects_invalid_storage() {
    let half = ArrayInfoBuilder::new(ShapeBuilder::fixed([2]), DType::F16);
    assert!(LocalArray::new(half, vec![0; 8]).is_err());
    let boolean = ArrayInfoBuilder::new(ShapeBuilder::fixed([1]), DType::Bool);
    assert!(LocalArray::new(boolean, vec![2]).is_err());
    let dynamic = ArrayInfoBuilder::new(
        [gnx_base::Dim::Dynamic]
            .into_iter()
            .collect::<gnx_base::ShapeBuilder>(),
        DType::U8,
    );
    assert!(LocalArray::new(dynamic, vec![]).is_err());
}

#[test]
fn host_sharing_and_dlpack_roundtrip_preserve_the_allocation() {
    let info = ArrayInfoBuilder::new(ShapeBuilder::fixed([4]), DType::U8);
    let host = LocalArray::new(info, vec![1, 2, 3, 4]).unwrap();
    let address = host.bytes().as_ptr();
    let data = ArrayHandle::new(host.clone());
    assert_eq!(
        data.clone()
            .into_host(TransferPolicy::RequireZeroCopy)
            .unwrap()
            .bytes()
            .as_ptr(),
        address
    );
    assert!(host.try_into_bytes().is_err());
    let tensor = data
        .into_dlpack()
        .ok()
        .unwrap()
        .export(DlpackRequest {
            stream: None,
            max_version: Some((1, 0)),
        })
        .unwrap();
    // SAFETY: the producer is GNX and no writer has been introduced.
    let data = unsafe { tensor.into_data(MemoryLocation::host(HostId::local()), None) }.unwrap();
    assert_eq!(data.to_host().unwrap().bytes().as_ptr(), address);
    assert_eq!(data.to_host().unwrap().bytes(), [1, 2, 3, 4]);
}

#[test]
fn negative_strides_require_explicit_packing() {
    let host = vec![1_u8, 2, 3];
    let ptr = host.as_ptr().cast_mut();
    // SAFETY: the boxed bytes are owned by the lease and never mutated.
    let info = ArrayInfoBuilder::new(ShapeBuilder::fixed([3]), DType::U8);
    let view = unsafe {
        MemoryView::new(
            info.clone(),
            ptr,
            Some(3),
            StridedLayout {
                byte_offset: 2,
                byte_strides: vec![-1],
                byte_order: ByteOrder::Little,
            },
            true,
            None,
            Lease::on_drop(move || drop(host)),
        )
    }
    .unwrap();
    let storage = ShardStorage::Local {
        view,
        allocation: None,
    };
    let location = MemoryLocation::host(HostId::local());
    assert!(
        ArrayHandle::single(
            ArrayInfoBuilder::new(ShapeBuilder::fixed([4]), DType::U8),
            location.clone(),
            storage.clone()
        )
        .is_err()
    );
    let array = ArrayHandle::single(info, location, storage).unwrap();
    assert_eq!(array.to_host().unwrap().bytes(), [3, 2, 1]);
    assert_eq!(
        array
            .into_host(TransferPolicy::RequireZeroCopy)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::Unsupported
    );
}

#[test]
fn remote_and_mixed_shards_retain_references_without_fetching() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let releases = Arc::new(AtomicUsize::new(0));
    let drop_count = releases.clone();
    let remote = AllocationRef::new(
        AllocationId {
            owner: OwnerId::fresh(),
            id: uuid::Uuid::new_v4(),
        },
        Lease::on_drop(move || {
            drop_count.fetch_add(1, Ordering::Relaxed);
        }),
    );
    let remote_id = remote.id();
    let remote_host = HostId(uuid::Uuid::new_v4());
    let info = ArrayInfoBuilder::new(ShapeBuilder::fixed([4]), DType::U8);
    let whole = ArrayHandle::from_shards(info.clone(), vec![], Some(remote.clone())).unwrap();
    assert_eq!(whole.single_allocation().unwrap().id(), remote_id);
    assert!(whole.to_host().is_err());
    let shard = Shard {
        bounds: std::iter::once(2..4).collect(),
        replica: 0,
        location: MemoryLocation::host(remote_host),
        storage: ShardStorage::Reference(remote),
    };
    assert!(ArrayHandle::from_shards(info.clone(), vec![shard.clone()], None).is_err());
    let local = Shard {
        bounds: std::iter::once(0..2).collect(),
        replica: 0,
        location: MemoryLocation::host(HostId::local()),
        storage: ShardStorage::Host(
            LocalArray::new(
                ArrayInfoBuilder::new(ShapeBuilder::fixed([2]), DType::U8),
                vec![1, 2],
            )
            .unwrap(),
        ),
    };
    let array =
        Array::from_data(ArrayHandle::from_shards(info.clone(), vec![local, shard], None).unwrap());
    assert_eq!(array.data().unwrap().array_info(), &info);
    assert!(array.data().unwrap().clone().into_dlpack().is_err());
    assert!(array.data().unwrap().to_host().is_err());
    drop(whole);
    assert_eq!(releases.load(Ordering::Relaxed), 0);
    drop(array);
    assert_eq!(releases.load(Ordering::Relaxed), 1);
}

#[test]
fn allocation_ids_are_scoped_to_one_owner_incarnation() {
    let first = LocalAllocations::new();
    let second = LocalAllocations::<usize>::new();
    let reference = first.insert(42_usize);
    assert_eq!(*first.resolve(&reference).unwrap(), 42);
    assert!(second.resolve(&reference).is_none());
    let expired = reference.id();
    drop(reference);
    assert!(
        first
            .resolve(&AllocationRef::new(expired, Lease::on_drop(|| {})))
            .is_none()
    );
}
