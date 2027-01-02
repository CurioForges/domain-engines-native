use atelier_native_backends::{
    Artifact, Backend, Control, DeviceKind, DeviceUse, Load, Prepare, Registry, iree,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    time::Instant,
};

/// Real Windows Vulkan HAL selectors, shared WDDM facts and native execution.
/// This uses the existing four-float VMFB, not a new model or benchmark.
#[test]
#[ignore = "requires Windows accelerated IREE and GGML backend builds and fixed Vulkan fixture"]
fn windows_iree_gpu_resource_facts() {
    let registry = unsafe { Registry::with_builtins() }.unwrap();
    #[cfg(feature = "audio-cpp")]
    let registry = {
        let mut registry = registry;
        if let Ok(libs) = std::env::var("ATELIER_AUDIO_CPP_GPU_LIBS") {
            let audio =
                unsafe { atelier_native_backends::audio_cpp::AudioCpp::open(Path::new(&libs)) }
                    .unwrap();
            registry.register(audio).unwrap();
        }
        registry
    };
    let backend = registry.get("iree").unwrap();
    let start = Instant::now();
    let inventory = backend.devices().unwrap();
    println!("IREE inventory {:?}: {inventory:?}", start.elapsed());
    for _ in 0..3 {
        let next = Instant::now();
        let _ = backend.devices().unwrap();
        println!("current IREE inventory refresh {:?}", next.elapsed());
    }
    let gpus: Vec<_> = inventory
        .devices
        .iter()
        .filter(|device| {
            device.driver == "vulkan"
                && device.kind == DeviceKind::Gpu
                && device.physical_id.is_some()
                && device.total_bytes.is_some()
                && device.available_bytes.is_some()
        })
        .collect();
    let expected = std::env::var("ATELIER_TEST_EXPECT_DISCRETE_GPUS")
        .ok()
        .map(|v| v.parse::<usize>().unwrap())
        .unwrap_or(1);
    assert!(gpus.len() >= expected);
    let mut ids = BTreeSet::new();
    for gpu in &gpus {
        assert_eq!(gpu.selection, DeviceUse::Execution);
        let id = gpu.physical_id.as_ref().unwrap();
        assert!(ids.insert(id.clone()), "distinct physical GPUs");
        let total = gpu.total_bytes.unwrap();
        assert!(total > 0 && gpu.available_bytes.unwrap() <= total);
        for native in registry.iter().filter(|b| b.description().id != "iree") {
            let inventory = native.devices().unwrap();
            let matches: Vec<_> = inventory
                .devices
                .iter()
                .filter(|d| d.physical_id.as_ref() == Some(id) && d.selection == DeviceUse::Offload)
                .collect();
            assert!(
                !matches.is_empty(),
                "{} lacks same physical GPU {id}",
                native.description().id
            );
            for other in matches {
                assert_eq!(other.total_bytes, Some(total));
                assert!(other.available_bytes.is_some_and(|free| free <= total));
                println!(
                    "{} matches {} {} total={} free={:?}",
                    native.description().id,
                    gpu.id.0,
                    id,
                    total,
                    other.available_bytes
                );
            }
        }
    }
    let snapshot = |backend: &dyn Backend| -> BTreeMap<String, u64> {
        ids.iter()
            .map(|id| {
                (
                    id.clone(),
                    backend
                        .process_gpu_bytes(id)
                        .expect("DXGI per-process local usage"),
                )
            })
            .collect()
    };
    let baseline = snapshot(backend);
    let module = backend
        .load(
            Load {
                artifact: Artifact::File(Path::new("target/fixtures/native-contract-vulkan.vmfb")),
                devices: &[],
                options: &(),
            },
            Control::default(),
        )
        .unwrap();
    for gpu in &gpus {
        let id = gpu.physical_id.as_ref().unwrap();
        let before = snapshot(backend);
        let mut session = module
            .prepare(Prepare {
                devices: std::slice::from_ref(&gpu.id),
                options: &iree::SessionOptions::default(),
            })
            .unwrap();
        let prepared = snapshot(backend);
        let actual = session
            .execute(
                &iree::Call {
                    export: "native_contract.double".into(),
                    inputs: vec![iree::Argument::HostBuffer(iree::HostBufferView {
                        shape: vec![4],
                        element_type: iree::FLOAT_32,
                        encoding_type: iree::DENSE_ROW_MAJOR,
                        bytes: [1.0f32, 2.0, 3.0, 4.0]
                            .into_iter()
                            .flat_map(f32::to_le_bytes)
                            .collect(),
                    })],
                },
                Control::default(),
            )
            .unwrap()
            .downcast::<Vec<iree::Value>>()
            .unwrap();
        let Some(iree::Value::Buffer(buffer)) = actual.into_iter().next() else {
            panic!("HAL result")
        };
        assert_eq!(buffer.shape(), [4]);
        let values: Vec<_> = buffer
            .read_bytes()
            .unwrap()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(values, [2.0, 4.0, 6.0, 8.0]);
        let invoked = snapshot(backend);
        drop(buffer);
        drop(session);
        let released = snapshot(backend);
        // The tiny fixture need not allocate a fixed amount. Attribute only
        // measurable process-local growth; another card must not grow because
        // the selected HAL device ran a request.
        for other in ids.iter().filter(|other| *other != id) {
            assert_eq!(before[other], prepared[other]);
            assert_eq!(before[other], invoked[other]);
            assert_eq!(before[other], released[other]);
        }
        println!(
            "SELECTED {} {} BEFORE {before:?} PREPARED {prepared:?} RUN {invoked:?} RELEASED {released:?}",
            gpu.id.0, id
        );
        assert!(
            prepared[id].max(invoked[id]) > before[id],
            "selected adapter usage grew"
        );
        assert_eq!(
            released[id], before[id],
            "selected adapter returned to the process-local baseline"
        );
    }
    drop(module);
    let final_usage = snapshot(backend);
    println!("BASELINE {baseline:?} FINAL {final_usage:?}");
    assert_eq!(final_usage, baseline);
}
