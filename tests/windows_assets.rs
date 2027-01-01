mod support;

use atelier_native_backends::{
    Artifact, Control, Device, DeviceId, DeviceKind, Error as NativeError, Event, Load,
    OffloadSplit, Prepare, Registry, Stop, StopToken,
    assets::{
        Acquire, Asset, DeviceMatch, Error, Profile, Resources, Result, ResultDelivery, Scheduler,
        Source, SplitDevice, Target, Unavailable,
    },
    iree, llama, whisper,
};
use std::{
    path::{Path, PathBuf},
    sync::Mutex,
};
use support::pcm_wav;

#[test]
#[ignore = "requires the pinned Windows backends and model assets described in README"]
fn windows_asset_contract() {
    let fixtures = Path::new("target/fixtures");
    let registry = unsafe { Registry::with_builtins() }.unwrap();
    let mut assets = Scheduler::new(unsafe { Registry::with_builtins() }.unwrap());
    let llama_backend = registry.get("llama.cpp").unwrap();
    let cpu = llama_backend
        .devices()
        .unwrap()
        .devices
        .into_iter()
        .find(|device| device.kind == DeviceKind::Cpu)
        .unwrap();
    assert!(cpu.available_bytes.unwrap() > 1024 * 1024);
    println!("native CPU available bytes: {:?}", cpu.available_bytes);
    llama_assets(&mut assets, fixtures);
    whisper_assets(&mut assets, fixtures);
    iree_assets(&mut assets, &registry, fixtures);
    if std::env::var_os("ATELIER_TEST_GPU").is_some() {
        gpu_assets(&mut assets, &registry, fixtures);
    }
}

fn file(fixtures: &Path, name: &str) -> Source {
    Source::File(fixtures.join(name))
}

fn one(device: DeviceMatch, min_available_bytes: Option<u64>) -> Target {
    Target::One {
        device,
        min_available_bytes,
    }
}

fn cpu() -> Target {
    one(DeviceMatch::Kind(DeviceKind::Cpu), Some(1024 * 1024))
}

fn llama_profile(name: &str, target: Target, kv: llama::KvType) -> Profile {
    let tensor_split = match &target {
        Target::Split { devices, .. } => vec![1.0; devices.len()],
        _ => vec![],
    };
    Profile {
        name: name.into(),
        target,
        load_options: Box::new(llama::ModelOptions {
            tensor_split,
            ..Default::default()
        }),
        prepare_options: Box::new(llama::ContextOptions {
            n_ctx: Some(128),
            n_threads: Some(2),
            type_k: Some(kv),
            type_v: Some(kv),
            ..Default::default()
        }),
    }
}

fn stories(model: &str, precision: &str, source: Source, profiles: Vec<Profile>) -> Asset {
    Asset {
        model: model.into(),
        revision: "stories260k".into(),
        weight_precision: precision.into(),
        backend: "llama.cpp",
        source,
        operations: vec!["decode", "tokenize"],
        profiles,
    }
}

fn step(
    resources: &mut Resources<'_>,
    tokens: Vec<i32>,
    delivery: ResultDelivery,
    control: Control<'_>,
) -> Result<i32> {
    let output = resources.execute(
        &llama::Input::Batch {
            encode: false,
            batch: llama::Batch {
                data: llama::BatchData::Tokens(tokens),
                positions: vec![],
                sequence_ids: vec![],
                output: vec![],
            },
            read: llama::Read::None,
            sample: Some(llama::Sampler::Greedy),
        },
        delivery,
        control,
    )?;
    let llama::Output::Batch {
        token: Some((token, _)),
        ..
    } = *output.downcast::<llama::Output>().unwrap()
    else {
        panic!("expected sampled token")
    };
    Ok(token)
}

fn llama_assets(assets: &mut Scheduler, fixtures: &Path) {
    let f32_model = || {
        stories(
            "stories/f32",
            "F32",
            file(fixtures, "stories260K.gguf"),
            vec![llama_profile("cpu", cpu(), llama::KvType::F32)],
        )
    };
    assets.register(f32_model()).unwrap();
    assets
        .register(stories(
            "stories/q4",
            "F16/Q4_0",
            file(fixtures, "stories260K-q4_0.gguf"),
            vec![llama_profile("cpu", cpu(), llama::KvType::F16)],
        ))
        .unwrap();
    assert!(matches!(
        assets.register(f32_model()),
        Err(Error::Backend(NativeError::Invalid(_)))
    ));
    assert!(matches!(
        assets.describe("stories"),
        Err(Error::UnknownModel(_))
    ));
    assert_eq!(
        assets.describe("stories/q4").unwrap().weight_precision,
        "F16/Q4_0"
    );

    let bytes = |model| {
        assets
            .ordinary(model, Acquire::default(), |resources| {
                assert_eq!(resources.placement().unwrap().0, "cpu");
                let facts = resources.facts().unwrap();
                let weight_bytes = facts.weight_bytes.unwrap();
                assert_eq!(facts.operations.len(), 2);
                assert_eq!(
                    facts
                        .operations
                        .iter()
                        .find(|op| op.name == "decode")
                        .unwrap()
                        .stop,
                    Stop::NativeCpuOnly
                );
                step(
                    resources,
                    vec![1],
                    ResultDelivery::Single,
                    Control::default(),
                )?;
                Ok(weight_bytes)
            })
            .unwrap()
    };
    let full = bytes("stories/f32");
    let quantized = bytes("stories/q4");
    assert!(quantized < full);
    println!("same model revision, distinct native weight sizes: F32 {full}, F16/Q4_0 {quantized}");

    let cancel = StopToken::default();
    let load_progress = |event: Event<'_>| {
        assert!(matches!(event, Event::LoadFraction(_)));
        cancel.request();
    };
    let cancelled = assets.ordinary(
        "stories/f32",
        Acquire {
            load_control: Control {
                stop: Some(&cancel),
                observer: Some(&load_progress),
            },
            ..Acquire::default()
        },
        |_| panic!("cancelled native load started an execution"),
    );
    assert!(matches!(
        cancelled,
        Err::<(), _>(Error::Backend(NativeError::Stopped))
    ));

    let tokens = Mutex::new(Vec::new());
    let stream = |event: Event<'_>| {
        let Event::Output(output) = event else {
            panic!("expected decode step")
        };
        let Some(llama::Output::Batch {
            token: Some((token, _)),
            ..
        }) = output.downcast_ref()
        else {
            panic!("expected a native batch")
        };
        tokens.lock().unwrap().push(*token);
    };
    let stream_control = || Control {
        observer: Some(&stream),
        stop: None,
    };
    assets
        .ordinary("stories/f32", Acquire::default(), |resources| {
            let first = step(resources, vec![1], ResultDelivery::Stream, stream_control())?;
            let second = step(
                resources,
                vec![first],
                ResultDelivery::Stream,
                stream_control(),
            )?;
            assert_eq!(*tokens.lock().unwrap(), [first, second]);
            Ok(())
        })
        .unwrap();

    let invalidation = StopToken::default();
    let mut session = assets
        .session("stories/f32", Acquire::default(), &invalidation)
        .unwrap();
    let first = step(
        &mut session,
        vec![1],
        ResultDelivery::Single,
        Control::default(),
    )
    .unwrap();
    tokens.lock().unwrap().clear();
    let second = step(
        &mut session,
        vec![first],
        ResultDelivery::Stream,
        stream_control(),
    )
    .unwrap();
    assert_eq!(*tokens.lock().unwrap(), [second]);
    assert!(session.facts().is_some());
    invalidation.request();
    assert!(matches!(
        step(
            &mut session,
            vec![second],
            ResultDelivery::Single,
            Control::default()
        ),
        Err(Error::Backend(NativeError::Stopped))
    ));
    assert!(session.facts().is_none());

    let failure = assets.ordinary("stories/f32", Acquire::default(), |resources| {
        let result = resources.execute(
            &llama::Input::ClearMemory { data: false },
            ResultDelivery::Single,
            Control::default(),
        );
        assert!(resources.placement().is_none());
        result.map(|_| ())
    });
    assert!(matches!(
        failure,
        Err(Error::Backend(NativeError::Unsupported(_)))
    ));
    assert_eq!(bytes("stories/f32"), full);
}

fn whisper_assets(assets: &mut Scheduler, fixtures: &Path) {
    let make_asset = |model: &str, target| Asset {
        model: model.into(),
        revision: "tiny.en".into(),
        weight_precision: "Q5_1".into(),
        backend: "whisper.cpp",
        source: file(fixtures, "ggml-tiny.en-q5_1.bin"),
        operations: vec!["full"],
        profiles: vec![Profile {
            name: "only".into(),
            target,
            load_options: Box::new(whisper::ModelOptions {
                flash_attn: Some(false),
            }),
            prepare_options: Box::new(()),
        }],
    };
    assets
        .register(make_asset("english/tiny-q5", cpu()))
        .unwrap();
    let input = whisper::Input {
        samples: pcm_wav(&PathBuf::from("target/upstream/whisper/samples/jfk.wav")),
        params: whisper::FullOptions {
            n_threads: Some(2),
            ..Default::default()
        },
    };
    let observed = Mutex::new(Vec::new());
    let observe = |event: Event<'_>| {
        if let Event::Output(segment) = event {
            observed.lock().unwrap().push(
                segment
                    .downcast_ref::<whisper::Segment>()
                    .unwrap()
                    .text
                    .clone(),
            );
        }
    };
    let control = || Control {
        observer: Some(&observe),
        stop: None,
    };
    assets
        .ordinary("english/tiny-q5", Acquire::default(), |resources| {
            let facts = resources
                .facts()
                .unwrap()
                .native
                .as_ref()
                .unwrap()
                .downcast_ref::<whisper::ModelFacts>()
                .unwrap();
            assert!(!facts.multilingual);
            resources.execute(&input, ResultDelivery::Single, control())?;
            assert!(observed.lock().unwrap().is_empty());
            let result = resources.execute(&input, ResultDelivery::Stream, control())?;
            let result = result.downcast::<whisper::Output>().unwrap();
            assert!(!result.segments.is_empty());
            assert_eq!(
                *observed.lock().unwrap(),
                result
                    .segments
                    .iter()
                    .map(|segment| segment.text.clone())
                    .collect::<Vec<_>>()
            );
            Ok(())
        })
        .unwrap();

    // Invalidate from another thread while a native callback holds the run open.
    let invalidation = StopToken::default();
    let mut session = assets
        .session("english/tiny-q5", Acquire::default(), &invalidation)
        .unwrap();
    let invalidate = |event: Event<'_>| {
        if matches!(event, Event::RunPercent(_)) {
            std::thread::scope(|scope| scope.spawn(|| invalidation.request()).join().unwrap());
        }
    };
    let stopped = session.execute(
        &input,
        ResultDelivery::Stream,
        Control {
            observer: Some(&invalidate),
            stop: None,
        },
    );
    assert!(matches!(stopped, Err(Error::Backend(NativeError::Stopped))));
    assert!(session.facts().is_none());
    let mut session = assets
        .session("english/tiny-q5", Acquire::default(), &StopToken::default())
        .unwrap();
    session.release();
    assert!(session.facts().is_none());

    if std::env::var_os("ATELIER_TEST_GPU").is_some() {
        assets
            .register(make_asset(
                "english/tiny-q5-gpu",
                one(DeviceMatch::Kind(DeviceKind::Gpu), None),
            ))
            .unwrap();
        assert!(
            matches!(assets.ordinary("english/tiny-q5-gpu", Acquire::default(), |_| Ok(())),
            Err(Error::NoPlacement(reasons)) if reasons.iter().any(|(_, reason)| matches!(reason, Unavailable::NativeHostFallback(_))))
        );
    }
}

fn iree_asset(model: &str, source: Source, device: DeviceId, budget: Option<u64>) -> Asset {
    Asset {
        model: model.into(),
        revision: "native-contract".into(),
        weight_precision: "compiled".into(),
        backend: "iree",
        source,
        operations: vec!["invoke"],
        profiles: vec![Profile {
            name: "hal".into(),
            target: one(DeviceMatch::Id(device), budget),
            load_options: Box::new(()),
            prepare_options: Box::new(iree::SessionOptions::default()),
        }],
    }
}

fn invoke(resources: &mut Resources<'_>, export: &str) -> Result<()> {
    let output = resources.execute(
        &iree::Call {
            export: export.into(),
            inputs: vec![iree::Argument::Scalar(iree::Scalar::I32(9))],
        },
        ResultDelivery::Single,
        Control::default(),
    )?;
    assert!(matches!(
        output.downcast::<Vec<iree::Value>>().unwrap().as_slice(),
        [iree::Value::Scalar(iree::Scalar::I32(10))]
    ));
    Ok(())
}

fn iree_assets(assets: &mut Scheduler, registry: &Registry, fixtures: &Path) {
    let inventory = registry.get("iree").unwrap().devices().unwrap();
    let host = inventory
        .devices
        .iter()
        .find(|device| device.driver == "local-sync")
        .unwrap();
    assert_eq!(host.available_bytes, None);
    let archive = std::fs::read(fixtures.join("native-contract.vmfb"))
        .unwrap()
        .into_boxed_slice();
    assets
        .register(iree_asset(
            "vm/cpu",
            Source::Bytes(archive.clone()),
            host.id.clone(),
            None,
        ))
        .unwrap();
    assets
        .register(iree_asset(
            "vm/cpu-budgeted",
            Source::Bytes(archive),
            host.id.clone(),
            Some(1),
        ))
        .unwrap();
    assert!(
        matches!(assets.ordinary("vm/cpu-budgeted", Acquire::default(), |_| Ok(())),
        Err(Error::NoPlacement(reasons)) if matches!(reasons[0].1, Unavailable::MemoryUnknown { .. }))
    );
    let mut session = assets
        .session("vm/cpu", Acquire::default(), &StopToken::default())
        .unwrap();
    let facts = session.facts().unwrap();
    assert_eq!(facts.operations[0].stop, Stop::Unsupported);
    assert!(!ResultDelivery::Stream.supported_by(&facts.operations[0]));
    let exports = facts
        .native
        .as_ref()
        .unwrap()
        .downcast_ref::<Vec<iree::Export>>()
        .unwrap();
    assert!(
        exports
            .iter()
            .any(|export| export.name == "native_contract.increment")
    );
    invoke(&mut session, "native_contract.increment").unwrap();
    assert!(matches!(
        invoke(&mut session, "native_contract.missing"),
        Err(Error::Backend(NativeError::Native { .. }))
    ));
    assert!(session.facts().is_none());
    assets
        .ordinary("vm/cpu", Acquire::default(), |resources| {
            invoke(resources, "native_contract.increment")
        })
        .unwrap();
    let stream = assets.ordinary("vm/cpu", Acquire::default(), |resources| {
        resources.execute(
            &iree::Call {
                export: "native_contract.increment".into(),
                inputs: vec![],
            },
            ResultDelivery::Stream,
            Control {
                observer: Some(&|_| panic!("IREE streamed output")),
                stop: None,
            },
        )
    });
    assert!(matches!(
        stream,
        Err(Error::Backend(NativeError::Unsupported(_)))
    ));
    let progress = assets.ordinary("vm/cpu", Acquire::default(), |resources| {
        resources.execute(
            &iree::Call {
                export: "native_contract.increment".into(),
                inputs: vec![],
            },
            ResultDelivery::Single,
            Control {
                observer: Some(&|_| panic!("IREE emitted progress")),
                stop: None,
            },
        )
    });
    assert!(matches!(
        progress,
        Err(Error::Backend(NativeError::Unsupported(_)))
    ));

    if std::env::var_os("ATELIER_TEST_GPU").is_some() {
        let vulkan = inventory
            .devices
            .iter()
            .find(|device| device.driver == "vulkan")
            .unwrap();
        println!(
            "IREE explicit HAL selection: {}, {}",
            vulkan.id.0, vulkan.name
        );
        assets
            .register(iree_asset(
                "vm/vulkan",
                file(fixtures, "native-contract-vulkan.vmfb"),
                vulkan.id.clone(),
                None,
            ))
            .unwrap();
        assets
            .ordinary("vm/vulkan", Acquire::default(), |resources| {
                assert_eq!(
                    resources.placement().unwrap().1,
                    std::slice::from_ref(&vulkan.id)
                );
                invoke(resources, "native_contract.increment")
            })
            .unwrap();
    }
}

fn cuda_devices(registry: &Registry, backend: &str) -> Vec<Device> {
    registry
        .get(backend)
        .unwrap()
        .devices()
        .unwrap()
        .devices
        .into_iter()
        .filter(|device| device.driver == "CUDA")
        .collect()
}

fn memory(registry: &Registry, id: &DeviceId) -> u64 {
    cuda_devices(registry, "llama.cpp")
        .iter()
        .find(|device| &device.id == id)
        .unwrap()
        .available_bytes
        .unwrap()
}

fn gpu_assets(assets: &mut Scheduler, registry: &Registry, fixtures: &Path) {
    let cuda = cuda_devices(registry, "llama.cpp");
    let [first, second] = cuda.as_slice() else {
        panic!("dual-CUDA acceptance requires two cards")
    };
    let before = memory(registry, &first.id);
    let whisper_backend = registry.get("whisper.cpp").unwrap();
    let whisper_cuda = cuda_devices(registry, "whisper.cpp");
    let pressure_device = whisper_cuda
        .iter()
        .find(|device| device.native_id == first.native_id)
        .unwrap();
    let pressure = whisper_backend
        .load(
            Load {
                artifact: Artifact::File(&fixtures.join("ggml-tiny.en-q5_1.bin")),
                devices: std::slice::from_ref(&pressure_device.id),
                options: &whisper::ModelOptions {
                    flash_attn: Some(false),
                },
            },
            Control::default(),
        )
        .unwrap();
    let pressure_state = pressure
        .prepare(Prepare {
            devices: &[],
            options: &(),
        })
        .unwrap();
    let held = memory(registry, &first.id);
    assert!(before > held);
    let floor = held + (before - held) / 2;
    assert!(memory(registry, &second.id) > floor);
    println!(
        "{} availability before/with native pressure: {before}/{held}, profile budget {floor}",
        first.native_id
    );
    let model_path = || file(fixtures, "stories260K.gguf");
    let gpu = || one(DeviceMatch::Id(first.id.clone()), Some(floor));
    assets
        .register(stories(
            "stories/cpu-or-gpu",
            "F32",
            model_path(),
            vec![
                llama_profile("cpu", cpu(), llama::KvType::F32),
                llama_profile("cuda", gpu(), llama::KvType::F16),
            ],
        ))
        .unwrap();
    assets
        .register(stories(
            "stories/available-cuda",
            "F32",
            model_path(),
            vec![llama_profile(
                "available",
                one(DeviceMatch::Kind(DeviceKind::Gpu), Some(floor)),
                llama::KvType::F16,
            )],
        ))
        .unwrap();
    let select = |profile| Acquire {
        profile: Some(profile),
        ..Acquire::default()
    };
    let acquire_device = |model, request| {
        assets.ordinary(model, request, |resources| {
            step(
                resources,
                vec![1],
                ResultDelivery::Single,
                Control::default(),
            )?;
            let (profile, ids) = resources.placement().unwrap();
            Ok((profile.to_owned(), ids.to_vec()))
        })
    };
    assert_eq!(
        acquire_device("stories/cpu-or-gpu", Acquire::default())
            .unwrap()
            .0,
        "cpu"
    );
    assert_eq!(
        acquire_device("stories/available-cuda", Acquire::default())
            .unwrap()
            .1,
        std::slice::from_ref(&second.id)
    );
    assert!(
        matches!(acquire_device("stories/cpu-or-gpu", select("cuda")),
        Err(Error::NoPlacement(reasons)) if matches!(reasons[0].1, Unavailable::InsufficientMemory { .. }))
    );
    drop(pressure_state);
    drop(pressure);
    let recovered = memory(registry, &first.id);
    assert!(recovered > floor);
    println!(
        "{} availability after pressure release: {recovered}",
        first.native_id
    );
    assert!(matches!(
        acquire_device("stories/cpu-or-gpu", Acquire::default()),
        Err(Error::AmbiguousPlacement)
    ));
    assert!(matches!(
        acquire_device("stories/available-cuda", Acquire::default()),
        Err(Error::AmbiguousPlacement)
    ));
    assert_eq!(
        acquire_device("stories/cpu-or-gpu", select("cuda"))
            .unwrap()
            .1,
        std::slice::from_ref(&first.id)
    );

    let ordered_parts = || {
        Source::OrderedFiles(
            (1..=3)
                .map(|index| fixtures.join(format!("stories-split-{index:05}-of-00003.gguf")))
                .collect(),
        )
    };
    let target = |mode| Target::Split {
        mode,
        devices: cuda
            .iter()
            .map(|device| SplitDevice {
                id: device.id.clone(),
                min_available_bytes: Some(16 * 1024 * 1024),
            })
            .collect(),
    };
    assets
        .register(stories(
            "stories/split",
            "F32",
            ordered_parts(),
            vec![
                llama_profile("layer", target(OffloadSplit::Layer), llama::KvType::F32),
                llama_profile("row", target(OffloadSplit::Row), llama::KvType::F16),
            ],
        ))
        .unwrap();
    for profile in ["layer", "row"] {
        assets
            .ordinary("stories/split", select(profile), |resources| {
                assert_eq!(
                    resources.placement().unwrap().1,
                    [first.id.clone(), second.id.clone()]
                );
                let ops = &resources.facts().unwrap().operations;
                assert_eq!(
                    ops.iter().find(|op| op.name == "decode").unwrap().stop,
                    Stop::Unsupported
                );
                step(
                    resources,
                    vec![1],
                    ResultDelivery::Single,
                    Control::default(),
                )?;
                Ok(())
            })
            .unwrap();
    }

    let mut bad_prepare = llama_profile("bad-context", gpu(), llama::KvType::F16);
    bad_prepare.prepare_options = Box::new(());
    assets
        .register(stories(
            "stories/bad-context",
            "F32",
            model_path(),
            vec![bad_prepare],
        ))
        .unwrap();
    let before = memory(registry, &first.id);
    let bad_result = assets.ordinary("stories/bad-context", Acquire::default(), |_| Ok(()));
    assert!(matches!(
        bad_result,
        Err(Error::Backend(NativeError::Invalid(
            "expected llama::ContextOptions"
        )))
    ));
    let released = memory(registry, &first.id);
    assert_eq!(released, before);
    println!("GPU prepare failure, available before/released: {before}/{released}");

    let before = memory(registry, &first.id);
    let held = assets
        .ordinary("stories/cpu-or-gpu", select("cuda"), |resources| {
            step(
                resources,
                vec![1],
                ResultDelivery::Single,
                Control::default(),
            )?;
            Ok(memory(registry, &first.id))
        })
        .unwrap();
    let released = memory(registry, &first.id);
    assert!(held < before && released > held);
    println!("GPU ordinary scope, available before/held/released: {before}/{held}/{released}");

    for exit in ["normal", "failure", "cancel", "invalidation"] {
        let before = memory(registry, &first.id);
        let invalidation = StopToken::default();
        let mut session = assets
            .session("stories/cpu-or-gpu", select("cuda"), &invalidation)
            .unwrap();
        let held = memory(registry, &first.id);
        assert!(held < before);
        step(
            &mut session,
            vec![1],
            ResultDelivery::Single,
            Control::default(),
        )
        .unwrap();
        match exit {
            "normal" => session.release(),
            "failure" => {
                assert!(matches!(
                    step(
                        &mut session,
                        vec![],
                        ResultDelivery::Single,
                        Control::default()
                    ),
                    Err(Error::Backend(NativeError::Invalid(_)))
                ));
            }
            "cancel" => {
                let cancellation = StopToken::default();
                cancellation.request();
                assert!(matches!(
                    step(
                        &mut session,
                        vec![1],
                        ResultDelivery::Single,
                        Control {
                            stop: Some(&cancellation),
                            observer: None
                        }
                    ),
                    Err(Error::Backend(NativeError::Stopped))
                ));
            }
            "invalidation" => {
                invalidation.request();
                session.release();
            }
            _ => unreachable!(),
        }
        assert!(session.placement().is_none());
        let released = memory(registry, &first.id);
        println!("GPU lease {exit}, available before/held/released: {before}/{held}/{released}");
        assert!(released > held);
    }
}
