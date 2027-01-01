use atelier_native_backends::{
    Artifact, Backend, Control, DeviceId, DeviceKind, Error, Event, Execution, Load, Prepare,
    Registry, StopToken, iree, llama, whisper,
};
use std::{
    any::Any,
    collections::BTreeSet,
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

#[test]
#[ignore = "requires the pinned Windows DLLs and real model fixtures described in README"]
fn windows_native_contract() {
    let registry = unsafe { Registry::with_builtins() }.unwrap();
    let ids = registry
        .iter()
        .map(|backend| backend.description().id)
        .collect::<Vec<_>>();
    assert_eq!(ids, ["iree", "llama.cpp", "whisper.cpp"]);
    for backend in registry.iter() {
        let desc = backend.description();
        assert!(!desc.operations.is_empty() && !desc.load_options.is_empty());
        let inventory = backend.devices().unwrap();
        assert!(!inventory.devices.is_empty());
        let ids: BTreeSet<_> = inventory
            .devices
            .iter()
            .map(|device| device.id.0.as_str())
            .collect();
        assert_eq!(ids.len(), inventory.devices.len());
        println!("{} {inventory:?}", desc.id);
    }
    let fixtures = Path::new("target/fixtures");
    llama_contract(registry.get("llama.cpp").unwrap(), fixtures);
    whisper_contract(registry.get("whisper.cpp").unwrap(), fixtures);
    iree_contract(registry.get("iree").unwrap(), fixtures);
    if std::env::var_os("ATELIER_TEST_GPU").is_some() {
        ggml_gpu_contract(&registry, fixtures);
    }
}

fn cpu(backend: &dyn Backend) -> DeviceId {
    backend
        .devices()
        .unwrap()
        .devices
        .into_iter()
        .find(|device| device.kind == DeviceKind::Cpu)
        .unwrap()
        .id
}

fn load_file(
    backend: &dyn Backend,
    file: &Path,
    devices: &[DeviceId],
    options: &dyn Any,
) -> Box<dyn atelier_native_backends::Loaded> {
    backend
        .load(
            Load {
                artifact: Artifact::File(file),
                devices,
                options,
            },
            Control::default(),
        )
        .unwrap()
}

fn call<T: Any>(execution: &mut dyn Execution, input: &dyn Any) -> T {
    *execution
        .execute(input, Control::default())
        .unwrap()
        .downcast::<T>()
        .unwrap()
}

fn llama_contract(backend: &dyn Backend, fixtures: &Path) {
    let model_path = fixtures.join("stories260K.gguf");
    let selected = [cpu(backend)];
    let opts = llama::ModelOptions {
        use_mmap: Some(false),
        n_gpu_layers: Some(0),
        ..Default::default()
    };
    let load = || Load {
        artifact: Artifact::File(&model_path),
        devices: &selected,
        options: &opts,
    };
    let stop = StopToken::default();
    let cancelled_at = Mutex::new(None);
    let observer = |event: Event<'_>| {
        if let Event::LoadFraction(fraction) = event {
            *cancelled_at.lock().unwrap() = Some(fraction);
            stop.request();
        }
    };
    assert!(matches!(
        backend.load(
            load(),
            Control {
                stop: Some(&stop),
                observer: Some(&observer)
            }
        ),
        Err(Error::Stopped)
    ));
    assert!(cancelled_at.lock().unwrap().is_some());

    let progress = Mutex::new(Vec::new());
    let observer = |event: Event<'_>| {
        if let Event::LoadFraction(fraction) = event {
            progress.lock().unwrap().push(fraction);
        }
    };
    let model = backend
        .load(
            load(),
            Control {
                stop: None,
                observer: Some(&observer),
            },
        )
        .unwrap();
    assert!(
        progress
            .lock()
            .unwrap()
            .iter()
            .any(|fraction| *fraction > 0.0 && *fraction <= 1.0)
    );
    assert!(model.facts().unwrap().weight_bytes.unwrap() > 0);
    assert!(
        model
            .facts()
            .unwrap()
            .operations
            .iter()
            .any(|op| op.name == "decode")
    );
    let context_opts = llama::ContextOptions {
        n_ctx: Some(512),
        n_batch: Some(512),
        n_threads: Some(2),
        n_threads_batch: Some(2),
        type_k: Some(llama::KvType::F32),
        type_v: Some(llama::KvType::F32),
        ..Default::default()
    };
    let prepare = || Prepare {
        devices: &[],
        options: &context_opts,
    };
    let mut context = model.prepare(prepare()).unwrap();
    drop(model);
    let llama::Output::Tokens(tokens) = call(
        context.as_mut(),
        &llama::Input::Tokenize {
            text: b"Once upon a time".to_vec(),
            add_special: true,
            parse_special: false,
        },
    ) else {
        panic!("expected native llama tokens")
    };
    assert!(tokens.len() > 1);
    let result: llama::Output = call(
        context.as_mut(),
        &llama_step(tokens, Some(llama::Sampler::Greedy)),
    );
    let llama::Output::Batch {
        rows,
        token: Some((token, _)),
    } = result
    else {
        panic!("expected sampled token")
    };
    assert_eq!(rows.len(), 1);
    assert!(!rows[0].is_empty());
    let piece: llama::Output = call(
        context.as_mut(),
        &llama::Input::TokenPiece {
            token,
            lstrip: 0,
            special: true,
        },
    );
    assert!(matches!(piece, llama::Output::Bytes(bytes) if !bytes.is_empty()));
    let next: llama::Output = call(
        context.as_mut(),
        &llama_step(vec![token], Some(llama::Sampler::Distribution(7))),
    );
    assert!(matches!(next, llama::Output::Batch { token: Some(_), .. }));
    let _: llama::Output = call(context.as_mut(), &llama::Input::ClearMemory { data: true });
    drop(context);

    let model = load_file(backend, &model_path, &selected, &opts);
    let mut decoding = model
        .prepare(Prepare {
            devices: &[],
            options: &llama::ContextOptions {
                n_ctx: Some(4096),
                n_batch: Some(4096),
                n_ubatch: Some(512),
                n_threads: Some(1),
                n_threads_batch: Some(1),
                ..Default::default()
            },
        })
        .unwrap();
    let cancel = StopToken::default();
    let batch = llama_step(vec![token; 4096], None);
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            barrier.wait();
            std::thread::sleep(std::time::Duration::from_millis(5));
            cancel.request();
        });
        barrier.wait();
        assert!(matches!(
            decoding.execute(
                &batch,
                Control {
                    stop: Some(&cancel),
                    observer: None
                }
            ),
            Err(Error::Stopped),
        ));
    });
    drop(decoding);
    let mut embedding_context = model
        .prepare(Prepare {
            devices: &[],
            options: &llama::ContextOptions {
                n_ctx: Some(128),
                n_threads: Some(2),
                n_threads_batch: Some(2),
                embeddings: Some(true),
                pooling: Some(llama::Pooling::None),
                ..Default::default()
            },
        })
        .unwrap();
    let embedding: llama::Output = call(
        embedding_context.as_mut(),
        &llama::Input::Batch {
            encode: false,
            batch: llama::Batch {
                data: llama::BatchData::Tokens(vec![token]),
                positions: vec![0],
                sequence_ids: vec![vec![0]],
                output: vec![1],
            },
            read: llama::Read::TokenEmbeddings(vec![0]),
            sample: None,
        },
    );
    assert!(
        matches!(embedding, llama::Output::Batch { rows, .. } if rows.len() == 1 && !rows[0].is_empty())
    );
    assert!(matches!(
        backend.load(
            Load {
                artifact: Artifact::File(Path::new("missing.gguf")),
                devices: &selected,
                options: &opts
            },
            Control::default()
        ),
        Err(Error::Native { .. }),
    ));
    println!(
        "llama.cpp: live load progress/stop, CPU decode stop, reload, F32 KV, decode/next token, native piece and embeddings, drop and error"
    );
    if std::env::var_os("ATELIER_TEST_EXTENDED").is_some() {
        let splits = [
            fixtures.join("stories-split-00001-of-00003.gguf"),
            fixtures.join("stories-split-00002-of-00003.gguf"),
            fixtures.join("stories-split-00003-of-00003.gguf"),
        ];
        let model = backend
            .load(
                Load {
                    artifact: Artifact::Files(&splits),
                    devices: &selected,
                    options: &opts,
                },
                Control::default(),
            )
            .unwrap();
        let mut context = model.prepare(prepare()).unwrap();
        let _: llama::Output = call(
            context.as_mut(),
            &llama_step(vec![token], Some(llama::Sampler::Greedy)),
        );
        println!("llama.cpp: explicit three-file GGUF load and decode");
    }
}

fn llama_step(tokens: Vec<i32>, sample: Option<llama::Sampler>) -> llama::Input {
    llama::Input::Batch {
        encode: false,
        batch: llama::Batch {
            data: llama::BatchData::Tokens(tokens),
            positions: vec![],
            sequence_ids: vec![],
            output: vec![],
        },
        read: llama::Read::Logits(vec![-1]),
        sample,
    }
}

fn whisper_contract(backend: &dyn Backend, fixtures: &Path) {
    let model_path = fixtures.join("ggml-tiny.en-q5_1.bin");
    let selected = [cpu(backend)];
    let opts = whisper::ModelOptions {
        flash_attn: Some(false),
    };
    let model = load_file(backend, &model_path, &selected, &opts);
    let facts = model
        .facts()
        .unwrap()
        .native
        .unwrap()
        .downcast::<whisper::ModelFacts>()
        .unwrap();
    assert!(!facts.multilingual);
    let mut state = model
        .prepare(Prepare {
            devices: &[],
            options: &(),
        })
        .unwrap();
    drop(model);
    let samples = pcm_wav(&PathBuf::from("target/upstream/whisper/samples/jfk.wav"));
    let input = || whisper::Input {
        samples: samples.clone(),
        params: whisper::FullOptions {
            n_threads: Some(2),
            language: Some("en".into()),
            no_context: Some(true),
            single_segment: Some(true),
            ..Default::default()
        },
    };
    let cancel = StopToken::default();
    let calls = AtomicUsize::new(0);
    let observer = |event: Event<'_>| {
        if let Event::RunPercent(_) = event {
            calls.fetch_add(1, Ordering::Relaxed);
            cancel.request();
        }
    };
    assert!(matches!(
        state.execute(
            &input(),
            Control {
                stop: Some(&cancel),
                observer: Some(&observer)
            }
        ),
        Err(Error::Stopped)
    ));
    assert!(calls.load(Ordering::Relaxed) > 0);
    drop(state);

    let bytes = std::fs::read(&model_path).unwrap();
    let model = backend
        .load(
            Load {
                artifact: Artifact::Bytes(&bytes),
                devices: &selected,
                options: &opts,
            },
            Control::default(),
        )
        .unwrap();
    drop(bytes);
    let mut state = model
        .prepare(Prepare {
            devices: &[],
            options: &(),
        })
        .unwrap();
    let progress = Mutex::new(Vec::new());
    let streamed = Mutex::new(Vec::new());
    let observer = |event: Event<'_>| match event {
        Event::RunPercent(percent) => progress.lock().unwrap().push(percent),
        Event::Output(output) => streamed.lock().unwrap().push(
            output
                .downcast_ref::<whisper::Segment>()
                .unwrap()
                .text
                .clone(),
        ),
        _ => {}
    };
    let output = state
        .execute(
            &input(),
            Control {
                stop: None,
                observer: Some(&observer),
            },
        )
        .unwrap()
        .downcast::<whisper::Output>()
        .unwrap();
    let texts: Vec<_> = output
        .segments
        .iter()
        .map(|segment| segment.text.clone())
        .collect();
    assert!(!texts.is_empty() && texts.iter().all(|text| !text.trim().is_empty()));
    assert_eq!(*streamed.lock().unwrap(), texts);
    assert!(!progress.lock().unwrap().is_empty());
    assert!(
        output
            .segments
            .iter()
            .all(|segment| segment.t1 >= segment.t0 && !segment.tokens.is_empty())
    );
    let mut translate = input();
    translate.params.translate = true;
    assert!(matches!(
        state.execute(&translate, Control::default()),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        backend.load(
            Load {
                artifact: Artifact::File(Path::new("missing-whisper.bin")),
                devices: &selected,
                options: &opts
            },
            Control::default()
        ),
        Err(Error::Native { .. }),
    ));
    drop(state);
    drop(model);
    println!(
        "whisper.cpp: file and bytes, progress/segment results, native stop, independent state, reload and error"
    );
    if std::env::var_os("ATELIER_TEST_EXTENDED").is_some() {
        let model = load_file(
            backend,
            &fixtures.join("ggml-tiny-q5_1.bin"),
            &selected,
            &opts,
        );
        let facts = model
            .facts()
            .unwrap()
            .native
            .unwrap()
            .downcast::<whisper::ModelFacts>()
            .unwrap();
        assert!(facts.multilingual);
        let mut state = model
            .prepare(Prepare {
                devices: &[],
                options: &(),
            })
            .unwrap();
        let mut detect = input();
        detect.params.language = Some("auto".into());
        detect.params.detect_language = true;
        let output: whisper::Output = call(state.as_mut(), &detect);
        assert!(output.language_id >= 0 && output.segments.is_empty());
        let mut translate = input();
        translate.params.translate = true;
        let output: whisper::Output = call(state.as_mut(), &translate);
        assert!(!output.segments.is_empty());
        println!("whisper.cpp: multilingual model native language detection and translation mode");
    }
}

fn ggml_gpu_contract(registry: &Registry, fixtures: &Path) {
    let llama = registry.get("llama.cpp").unwrap();
    let devices: Vec<_> = llama
        .devices()
        .unwrap()
        .devices
        .into_iter()
        .filter(|device| device.driver == "CUDA")
        .collect();
    assert!(!devices.is_empty());
    let selection = devices
        .iter()
        .take(2)
        .map(|device| device.id.clone())
        .collect::<Vec<_>>();
    let precision = llama::ContextOptions {
        n_ctx: Some(128),
        n_threads: Some(2),
        ..Default::default()
    };
    for mode in [llama::SplitMode::Layer, llama::SplitMode::Row] {
        let weights = if selection.len() == 2 {
            vec![1.0, 1.0]
        } else {
            Vec::new()
        };
        let model = load_file(
            llama,
            &fixtures.join("stories260K.gguf"),
            &selection,
            &llama::ModelOptions {
                n_gpu_layers: Some(99),
                split_mode: Some(mode),
                tensor_split: weights,
                use_mmap: Some(true),
                ..Default::default()
            },
        );
        let facts = model.facts().unwrap();
        let decode = facts
            .operations
            .iter()
            .find(|op| op.name == "decode")
            .unwrap();
        assert_eq!(decode.stop, atelier_native_backends::Stop::Unsupported);
        let mut context = model
            .prepare(Prepare {
                devices: &[],
                options: &precision,
            })
            .unwrap();
        drop(model);
        let result: llama::Output = call(
            context.as_mut(),
            &llama_step(vec![1], Some(llama::Sampler::Greedy)),
        );
        assert!(matches!(
            result,
            llama::Output::Batch { token: Some(_), .. }
        ));
        println!(
            "llama.cpp: CUDA {mode:?} requested for {} device(s)",
            selection.len()
        );
    }

    let whisper = registry.get("whisper.cpp").unwrap();
    let devices: Vec<_> = whisper
        .devices()
        .unwrap()
        .devices
        .into_iter()
        .filter(|device| device.driver == "CUDA")
        .collect();
    assert!(!devices.is_empty());
    let input = whisper::Input {
        samples: pcm_wav(Path::new("target/upstream/whisper/samples/jfk.wav")),
        params: whisper::FullOptions {
            n_threads: Some(2),
            language: Some("en".into()),
            ..Default::default()
        },
    };
    for selected in devices {
        let free_memory = || {
            whisper
                .devices()
                .unwrap()
                .devices
                .into_iter()
                .find(|device| device.id == selected.id)
                .unwrap()
                .available_bytes
        };
        let before = free_memory();
        let model = load_file(
            whisper,
            &fixtures.join("ggml-tiny.en-q5_1.bin"),
            std::slice::from_ref(&selected.id),
            &whisper::ModelOptions {
                flash_attn: Some(false),
            },
        );
        let mut state = model
            .prepare(Prepare {
                devices: &[],
                options: &(),
            })
            .unwrap();
        drop(model);
        let actual: whisper::Output = call(state.as_mut(), &input);
        assert!(!actual.segments.is_empty());
        let allocated = free_memory();
        drop(state);
        let released = free_memory();
        println!(
            "whisper.cpp: CUDA selector {} executed; free bytes before/active/released: {before:?}/{allocated:?}/{released:?}",
            selected.native_id,
        );
    }
}

fn iree_contract(backend: &dyn Backend, fixtures: &Path) {
    let path = fixtures.join("native-contract.vmfb");
    let module = load_file(backend, &path, &[], &());
    let facts = module.facts().unwrap();
    assert!(facts.artifact_bytes.unwrap() > 0 && facts.weight_bytes.is_none());
    let exports = facts
        .native
        .unwrap()
        .downcast::<Vec<iree::Export>>()
        .unwrap();
    assert!(
        exports
            .iter()
            .any(|export| export.name == "native_contract.double"
                && !export.calling_convention.is_empty())
    );
    let inventory = backend.devices().unwrap();
    for driver in ["local-sync", "local-task"] {
        let device = inventory
            .devices
            .iter()
            .find(|device| device.driver == driver)
            .unwrap();
        let devices = [device.id.clone()];
        iree_calls(module.as_ref(), &devices);
    }

    if std::env::var_os("ATELIER_TEST_GPU").is_some() {
        let artifact = fixtures.join("native-contract-vulkan.vmfb");
        let bytes = std::fs::read(artifact).unwrap();
        let module = backend
            .load(
                Load {
                    artifact: Artifact::Bytes(&bytes),
                    devices: &[],
                    options: &(),
                },
                Control::default(),
            )
            .unwrap();
        drop(bytes);
        let devices = inventory
            .devices
            .iter()
            .filter(|device| device.driver == "vulkan")
            .collect::<Vec<_>>();
        assert!(!devices.is_empty());
        for vulkan in devices {
            iree_calls(module.as_ref(), std::slice::from_ref(&vulkan.id));
            println!(
                "IREE: invoked Vulkan export on {} ({})",
                vulkan.name, vulkan.id.0
            );
        }
    }
    assert!(matches!(
        backend.load(
            Load {
                artifact: Artifact::Bytes(b"not a VMFB"),
                devices: &[],
                options: &()
            },
            Control::default()
        ),
        Err(Error::Native { .. })
    ));
    println!(
        "IREE: module exports, local-sync/local-task, native scalar and HAL buffer roundtrips, output lifetime, errors"
    );
}

fn iree_calls(module: &dyn atelier_native_backends::Loaded, devices: &[DeviceId]) {
    let mut session = module
        .prepare(Prepare {
            devices,
            options: &iree::SessionOptions::default(),
        })
        .unwrap();
    let result: Vec<iree::Value> = call(
        session.as_mut(),
        &iree::Call {
            export: "native_contract.increment".into(),
            inputs: vec![iree::Argument::Scalar(iree::Scalar::I32(9))],
        },
    );
    assert!(matches!(
        result.as_slice(),
        [iree::Value::Scalar(iree::Scalar::I32(10))]
    ));
    let run = |input| iree::Call {
        export: "native_contract.double".into(),
        inputs: vec![input],
    };
    let result: Vec<iree::Value> = call(
        session.as_mut(),
        &run(iree::Argument::HostBuffer(iree::HostBufferView {
            shape: vec![4],
            element_type: iree::FLOAT_32,
            encoding_type: iree::DENSE_ROW_MAJOR,
            bytes: [1.0f32, 2.0, 3.0, 4.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        })),
    );
    let Some(iree::Value::Buffer(buffer)) = result.into_iter().next() else {
        panic!("expected HAL buffer view")
    };
    assert_eq!(buffer.shape(), &[4]);
    assert_eq!(buffer.element_type(), iree::FLOAT_32);
    let result: Vec<iree::Value> = call(session.as_mut(), &run(iree::Argument::Buffer(buffer)));
    let Some(iree::Value::Buffer(buffer)) = result.into_iter().next() else {
        panic!("expected retained HAL buffer view")
    };
    let missing = iree::Call {
        export: "native_contract.missing".into(),
        inputs: vec![],
    };
    assert!(matches!(
        session.execute(&missing, Control::default()),
        Err(Error::Native { code: Some(_), .. })
    ));
    let stop = StopToken::default();
    assert!(matches!(
        session.execute(
            &missing,
            Control {
                stop: Some(&stop),
                observer: None
            }
        ),
        Err(Error::Unsupported(_))
    ));
    drop(session);
    let result = buffer.read_bytes().unwrap();
    assert_eq!(
        result,
        [4.0f32, 8.0, 12.0, 16.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
}

fn pcm_wav(path: &Path) -> Vec<f32> {
    let wav = std::fs::read(path).unwrap();
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    let mut cursor = 12;
    while cursor + 8 <= wav.len() {
        let size = u32::from_le_bytes(wav[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
        let chunk = &wav[cursor + 8..cursor + 8 + size];
        match &wav[cursor..cursor + 4] {
            b"fmt " => {
                assert_eq!(&chunk[0..4], &[1, 0, 1, 0]);
                assert_eq!(
                    u32::from_le_bytes(chunk[4..8].try_into().unwrap()),
                    whisper::SAMPLE_RATE
                );
                assert_eq!(&chunk[14..16], &[16, 0]);
            }
            b"data" => {
                return chunk
                    .chunks_exact(2)
                    .map(|sample| {
                        f32::from(i16::from_le_bytes(sample.try_into().unwrap())) / 32768.0
                    })
                    .collect();
            }
            _ => {}
        }
        cursor += 8 + size + (size % 2);
    }
    panic!("WAV data chunk missing")
}
