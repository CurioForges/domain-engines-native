use atelier_native_backends::{
    Artifact, Control, Device, DeviceId, DeviceKind, Load, OffloadSplit, Prepare, Registry,
    StopToken,
    assets::{
        Adapter, Business, Capability, Catalog, Context, Delivery, Description, Error, Observation,
        Plan, Request, Result, Route, RunError, Scheduler, Source, SpecialCapability,
        models::{LlamaPlacement, LlamaText, TextTemplate, WhisperAudio},
    },
    llama, whisper,
};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, mpsc},
    time::Duration,
};

const TEXT: Route = Route {
    business: Business::Text,
    delivery: Delivery::Single,
};
const STREAM: Route = Route {
    business: Business::Text,
    delivery: Delivery::Stream,
};
const GENERAL: Route = Route {
    business: Business::Inference,
    delivery: Delivery::Single,
};
const MIB: u64 = 1024 * 1024;

#[test]
#[ignore = "requires pinned Windows backend builds and model fixtures"]
fn windows_asset_contract() {
    cpu_assets();
    if std::env::var_os("ATELIER_TEST_GPU").is_some() {
        gpu_assets();
    }
    if std::env::var_os("ATELIER_TEST_QWEN").is_some() {
        qwen_context();
    }
}

fn builtin(catalog: Catalog) -> Scheduler {
    unsafe { Scheduler::with_builtins(catalog) }.unwrap()
}

fn file(name: &str) -> Source {
    Source::File(PathBuf::from("target/fixtures").join(name))
}

fn request(id: &str, data: Value) -> Request {
    Request {
        message_id: id.into(),
        data,
        emit: None,
        services: Default::default(),
    }
}

fn prompt(id: &str, text: &str) -> Request {
    request(id, json!({"intent":"generate","input":{"prompt":text}}))
}

fn generic(id: &str) -> Request {
    request(
        id,
        json!({"capability":"fixture-continuation","input":{"prompt":"Once upon a time"}}),
    )
}

fn text_asset(model: &str, placement: LlamaPlacement) -> LlamaText {
    LlamaText {
        description: Description {
            model: model.into(),
            revision: "stories260k".into(),
            weight_precision: "F32".into(),
            capabilities: [TEXT, STREAM]
                .into_iter()
                .map(|route| Capability {
                    route,
                    session: true,
                    intent: Some("generate"),
                    conditions: None,
                    special: None,
                })
                .collect(),
        },
        source: file("stories260K.gguf"),
        placement,
        model: llama::ModelOptions::default(),
        context: llama::ContextOptions {
            n_ctx: Some(256),
            n_batch: Some(128),
            n_threads: Some(2),
            type_k: Some(llama::KvType::F32),
            type_v: Some(llama::KvType::F32),
            ..Default::default()
        },
        max_output_tokens: 8,
        sampler: llama::Sampler::Greedy,
        template: TextTemplate::Plain,
    }
}

fn host() -> LlamaPlacement {
    LlamaPlacement::Cpu { bytes: 8 * MIB }
}

fn cpu_assets() {
    let mut catalog = Catalog::default();
    catalog.register(text_asset("stories/f32", host())).unwrap();
    let mut quantized = text_asset("stories/quantized", host());
    quantized.description.weight_precision = "F16/Q4_0".into();
    quantized.source = file("stories260K-q4_0.gguf");
    catalog.register(quantized).unwrap();

    let audio = Route {
        business: Business::Audio,
        delivery: Delivery::Single,
    };
    let audio_stream = Route {
        business: Business::Audio,
        delivery: Delivery::Stream,
    };
    catalog
        .register(WhisperAudio::tiny_en_q5_1(file("ggml-tiny.en-q5_1.bin")))
        .unwrap();
    let scheduler = builtin(catalog);
    assert_eq!(
        scheduler
            .catalog()
            .describe("stories/quantized")
            .unwrap()
            .weight_precision,
        "F16/Q4_0"
    );
    let input = "Once upon a time";
    let output = scheduler
        .ordinary(TEXT, "stories/f32", prompt("ordinary", input))
        .unwrap()
        .wait()
        .unwrap();
    let independent = scheduler
        .ordinary(TEXT, "stories/f32", prompt("independent", input))
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(output, independent);
    assert!(output["text"].as_str().is_some_and(|text| !text.is_empty()));
    scheduler
        .ordinary(TEXT, "stories/quantized", prompt("quantized", input))
        .unwrap()
        .wait()
        .unwrap();

    let received = Arc::new(Mutex::new(String::new()));
    let mut stream = prompt("stream", input);
    let copy = received.clone();
    stream.emit = Some(Arc::new(move |chunk| {
        copy.lock()
            .unwrap()
            .push_str(chunk["text"].as_str().unwrap());
        Ok(())
    }));
    let summary = scheduler
        .ordinary(STREAM, "stories/f32", stream)
        .unwrap()
        .wait()
        .unwrap();
    assert!(summary["text_chunk_count"].as_u64().unwrap() > 0);
    assert_eq!(*received.lock().unwrap(), output["text"].as_str().unwrap());

    scheduler
        .open_session(TEXT, "cpu-session", "stories/f32", prompt("open", input))
        .unwrap()
        .wait()
        .unwrap();
    let bad = scheduler
        .call_session(
            "cpu-session",
            request("bad-input", json!({"intent":"generate","input":{}})),
        )
        .unwrap()
        .wait();
    assert!(matches!(bad, Err(Error::InvalidInput(_))));
    let over_capacity = scheduler
        .call_session("cpu-session", prompt("too-long", &" hello".repeat(400)))
        .unwrap()
        .wait();
    assert!(matches!(over_capacity, Err(Error::ContextCapacity { .. })));
    scheduler
        .call_session("cpu-session", prompt("continue", " The girl"))
        .unwrap()
        .wait()
        .unwrap();
    scheduler.release_session("cpu-session");
    assert!(matches!(
        scheduler.call_session("cpu-session", prompt("closed", input)),
        Err(Error::ContextUnavailable(None))
    ));

    let (entered, witness) = mpsc::channel();
    let (unblock, gate) = mpsc::channel();
    let gate = Mutex::new(Some(gate));
    let mut opening = prompt("stream-open", input);
    opening.emit = Some(Arc::new(|_| Ok(())));
    scheduler
        .open_session(STREAM, "stream-session", "stories/f32", opening)
        .unwrap()
        .wait()
        .unwrap();
    let mut first = prompt("first-turn", " One day");
    first.emit = Some(Arc::new(move |_| {
        if let Some(gate) = gate.lock().unwrap().take() {
            entered.send(()).unwrap();
            gate.recv_timeout(Duration::from_secs(12)).unwrap();
        }
        Ok(())
    }));
    let first_job = scheduler.call_session("stream-session", first).unwrap();
    witness.recv_timeout(Duration::from_secs(12)).unwrap();
    let mut cancelled = prompt("queued-turn", " queued input");
    cancelled.emit = Some(Arc::new(|_| panic!("cancelled turn emitted")));
    let cancelled = scheduler.call_session("stream-session", cancelled).unwrap();
    assert!(scheduler.cancel_queued("queued-turn"));
    assert!(matches!(cancelled.wait(), Err(Error::QueuedCancelled)));
    assert!(!scheduler.cancel_queued("first-turn"));
    unblock.send(()).unwrap();
    first_job.wait().unwrap();
    let mut fails = prompt("mutated-turn", " Then she");
    fails.emit = Some(Arc::new(|_| Err(Error::InvalidInput("closed consumer"))));
    let failed = scheduler
        .call_session("stream-session", fails)
        .unwrap()
        .wait();
    assert!(matches!(failed, Err(Error::ContextUnavailable(Some(_)))));
    assert!(matches!(
        scheduler.call_session("stream-session", prompt("tainted", input)),
        Err(Error::ContextUnavailable(None))
    ));

    let audio_request = |id| {
        request(
            id,
            json!({
                "intent":"understand",
                "input":{"prompt":"Presidential speech", "audio":{
                    "owner":"fixture","virtual_path":"jfk.wav",
                    "access_path":"target/upstream/whisper/samples/jfk.wav","size":352078,
                    "file_type":"wav","created_at":1,"updated_at":1
                }}
            }),
        )
    };
    let result = scheduler
        .ordinary(audio, "whisper/tiny-en-q5", audio_request("speech"))
        .unwrap()
        .wait()
        .unwrap();
    assert!(!result["segments"].as_array().unwrap().is_empty());
    let segments = Arc::new(Mutex::new(vec![]));
    let copy = segments.clone();
    let mut streaming = audio_request("speech-stream");
    let progress = Arc::new(Mutex::new(Vec::new()));
    streaming.services.observe = Some(Arc::new({
        let progress = progress.clone();
        move |event| {
            if let Observation::RunPercent(percent) = event {
                progress.lock().unwrap().push(percent);
            }
        }
    }));
    streaming.emit = Some(Arc::new(move |event| {
        copy.lock().unwrap().push(event["segment"].clone());
        Ok(())
    }));
    let summary = scheduler
        .ordinary(audio_stream, "whisper/tiny-en-q5", streaming)
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(summary["segment_count"], segments.lock().unwrap().len());
    assert!(progress.lock().unwrap().iter().any(|percent| *percent > 0));
    assert_eq!(
        *segments.lock().unwrap(),
        *result["segments"].as_array().unwrap()
    );
    assert!(matches!(
        scheduler.open_session(
            audio,
            "unsupported",
            "whisper/tiny-en-q5",
            audio_request("speech-session")
        ),
        Err(Error::Unsupported(_))
    ));
    println!("CPU asset calls completed; shutting down dispatcher");
    scheduler.shutdown();
    println!("CPU dispatcher shutdown completed");
}

type Opened = Arc<Mutex<Vec<(String, Vec<DeviceId>)>>>;

struct Probe {
    asset: LlamaText,
    permit: Vec<DeviceId>,
    opened: Opened,
    generic: bool,
    deferred_bytes: u64,
}

impl Adapter for Probe {
    fn description(&self) -> &Description {
        self.asset.description()
    }
    fn backend(&self) -> &'static str {
        self.asset.backend()
    }
    fn plans(&self, devices: &[Device]) -> Vec<Plan> {
        self.asset
            .plans(devices)
            .into_iter()
            .filter(|plan| {
                plan.devices
                    .iter()
                    .all(|item| self.permit.contains(&item.device))
            })
            .map(|mut plan| {
                if self.deferred_bytes != 0 {
                    let [demand] = plan.devices.as_mut_slice() else {
                        panic!("the deferred fixture uses one device");
                    };
                    demand.bytes = demand.bytes.map(|bytes| bytes + self.deferred_bytes);
                    demand.deferred_bytes = self.deferred_bytes;
                }
                plan
            })
            .collect()
    }
    fn open(
        &self,
        backend: &dyn atelier_native_backends::Backend,
        plan: &Plan,
        route: Route,
        stop: &StopToken,
    ) -> Result<Box<dyn Context>> {
        let context = self.asset.open(backend, plan, route, stop)?;
        self.opened.lock().unwrap().push((
            self.description().model.clone(),
            plan.devices
                .iter()
                .map(|device| device.device.clone())
                .collect(),
        ));
        if self.generic {
            Ok(Box::new(Generic(context)))
        } else {
            Ok(context)
        }
    }
}

struct Generic(Box<dyn Context>);

impl Context for Generic {
    fn execute(
        &mut self,
        input: Value,
        _: Option<&atelier_native_backends::assets::Emit>,
        stop: &StopToken,
    ) -> std::result::Result<Value, RunError> {
        let result = self.0.execute(
            json!({"intent":"generate","input":input["input"]}),
            None,
            stop,
        )?;
        Ok(json!({"capability":"fixture-continuation","result":{"continuation":result["text"]}}))
    }
}

fn cuda(registry: &Registry, backend: &str) -> Vec<Device> {
    registry
        .get(backend)
        .unwrap()
        .devices()
        .unwrap()
        .devices
        .into_iter()
        .filter(|device| device.kind == DeviceKind::Gpu && device.driver == "CUDA")
        .collect()
}

fn free(registry: &Registry, id: &DeviceId) -> u64 {
    cuda(registry, "llama.cpp")
        .into_iter()
        .find(|device| device.id == *id)
        .unwrap()
        .available_bytes
        .unwrap()
}

fn gpu_assets() {
    let registry = unsafe { Registry::with_builtins() }.unwrap();
    let cuda_devices = cuda(&registry, "llama.cpp");
    let [first, second] = cuda_devices.as_slice() else {
        panic!("requires two CUDA GPUs")
    };
    let ids = vec![first.id.clone(), second.id.clone()];
    let whisper_cuda = cuda(&registry, "whisper.cpp");
    assert_ne!(first.physical_id, second.physical_id);
    for device in &cuda_devices {
        assert!(device.physical_id.is_some());
        assert!(
            whisper_cuda
                .iter()
                .any(|other| other.physical_id == device.physical_id)
        );
    }
    let whisper = registry.get("whisper.cpp").unwrap();
    let pressure_id = whisper_cuda
        .iter()
        .find(|device| device.physical_id == first.physical_id)
        .unwrap()
        .id
        .clone();
    let pressure_path = PathBuf::from("target/fixtures/ggml-tiny.en-q5_1.bin");
    let pressure_options = whisper::ModelOptions {
        flash_attn: Some(false),
    };
    let pressure = || {
        let weights = whisper
            .load(
                Load {
                    artifact: Artifact::File(&pressure_path),
                    devices: std::slice::from_ref(&pressure_id),
                    options: &pressure_options,
                },
                Control::default(),
            )
            .unwrap();
        let state = weights
            .prepare(Prepare {
                devices: &[],
                options: &(),
            })
            .unwrap();
        (weights, state)
    };
    let baseline = free(&registry, &first.id);
    let lease = pressure();
    let pressured = free(&registry, &first.id);
    assert!(baseline > pressured);
    drop(lease);
    let total = first.total_bytes.unwrap();
    let ceiling = total - total.div_ceil(5);
    let floor = pressured + (free(&registry, &first.id) - pressured) / 2;
    let demand = ceiling - (total - floor);
    let commitment = baseline - pressured;
    let opened = Opened::default();
    let mut catalog = Catalog::default();
    let register = |catalog: &mut Catalog, model, permit, bytes_per_device, split, generic| {
        let mut asset = text_asset(
            model,
            LlamaPlacement::Gpu {
                driver: "CUDA".into(),
                bytes_per_device,
                split,
            },
        );
        if generic {
            asset.description.capabilities = vec![Capability {
                route: GENERAL,
                session: true,
                intent: None,
                conditions: None,
                special: Some(SpecialCapability {
                    name: "fixture-continuation".into(),
                    input_schema: json!({"type":"object","required":["prompt"],"properties":{"prompt":{"type":"string"}}}),
                    result_schema: json!({"type":"object","required":["continuation"],"properties":{"continuation":{"type":"string"}}}),
                    chunk_schema: None,
                }),
            }];
        }
        if split.is_some() {
            asset.source = Source::OrderedFiles(
                (1..=3)
                    .map(|i| {
                        PathBuf::from(format!(
                            "target/fixtures/stories-split-{i:05}-of-00003.gguf"
                        ))
                    })
                    .collect(),
            );
            asset.model.tensor_split = vec![1.0, 1.0];
            asset.context.type_k = Some(llama::KvType::F16);
            asset.context.type_v = Some(llama::KvType::F16);
        }
        catalog
            .register(Probe {
                asset,
                permit,
                opened: opened.clone(),
                generic,
                // Exercise an unfulfilled commitment with a real native context.
                deferred_bytes: if model == "gen/deferred" {
                    commitment
                } else {
                    0
                },
            })
            .unwrap();
    };
    register(
        &mut catalog,
        "std/first",
        vec![first.id.clone()],
        vec![16 * MIB],
        None,
        false,
    );
    register(
        &mut catalog,
        "std/second",
        vec![second.id.clone()],
        vec![16 * MIB],
        None,
        false,
    );
    register(
        &mut catalog,
        "gen/first",
        vec![first.id.clone()],
        vec![16 * MIB],
        None,
        true,
    );
    register(
        &mut catalog,
        "gen/deferred",
        vec![first.id.clone()],
        vec![16 * MIB],
        None,
        true,
    );
    register(
        &mut catalog,
        "gen/auto",
        ids.clone(),
        vec![16 * MIB],
        None,
        true,
    );
    register(
        &mut catalog,
        "gen/pressure",
        vec![first.id.clone()],
        vec![demand],
        None,
        true,
    );
    register(
        &mut catalog,
        "gen/impossible",
        ids.clone(),
        vec![ceiling + 1],
        None,
        true,
    );
    register(
        &mut catalog,
        "std/beyond-general-limit",
        vec![first.id.clone()],
        vec![ceiling + 1],
        None,
        false,
    );
    register(
        &mut catalog,
        "gen/invalid-split",
        ids.clone(),
        vec![16 * MIB, ceiling + 1],
        Some(OffloadSplit::Layer),
        true,
    );
    register(
        &mut catalog,
        "std/layer",
        ids.clone(),
        vec![16 * MIB; 2],
        Some(OffloadSplit::Layer),
        false,
    );
    register(
        &mut catalog,
        "gen/row",
        ids.clone(),
        vec![16 * MIB; 2],
        Some(OffloadSplit::Row),
        true,
    );
    let held = pressure();
    assert!(free(&registry, &second.id) > free(&registry, &first.id));
    println!(
        "native GPU facts: {:?} / {:?}; first free {baseline} -> {pressured}, budget floor {floor}",
        first.physical_id, second.physical_id
    );
    let scheduler = builtin(catalog);
    let gen_hold = scheduler
        .ordinary(GENERAL, "gen/pressure", generic("external-pressure"))
        .unwrap();
    assert!(free(&registry, &first.id) < floor);
    assert!(scheduler.cancel_queued("external-pressure"));
    assert!(matches!(gen_hold.wait(), Err(Error::QueuedCancelled)));
    let fast = scheduler
        .ordinary(GENERAL, "gen/auto", generic("auto"))
        .unwrap()
        .wait()
        .unwrap();
    assert!(fast["result"]["continuation"].is_string());
    assert_eq!(
        opened.lock().unwrap().last().unwrap().1,
        std::slice::from_ref(&second.id)
    );
    for model in ["gen/impossible", "gen/invalid-split"] {
        let result = scheduler
            .ordinary(GENERAL, model, generic(model))
            .unwrap()
            .wait();
        assert!(matches!(result, Err(Error::ResourceUnavailable)));
    }
    let recover = scheduler
        .ordinary(GENERAL, "gen/pressure", generic("after-pressure"))
        .unwrap();
    std::thread::sleep(Duration::from_millis(300));
    assert!(
        !opened
            .lock()
            .unwrap()
            .iter()
            .any(|(model, _)| model == "gen/pressure")
    );
    drop(held);
    recover.wait().unwrap();
    scheduler
        .ordinary(
            TEXT,
            "std/beyond-general-limit",
            prompt("standard-physical-limit", "Once upon a time"),
        )
        .unwrap()
        .wait()
        .unwrap();

    // Occupied standard slot still admits general work on the same physical GPU.
    let before = free(&registry, &first.id);
    scheduler
        .open_session(
            TEXT,
            "standard-session",
            "std/first",
            prompt("std-open", "Once upon a time"),
        )
        .unwrap()
        .wait()
        .unwrap();
    let occupied = free(&registry, &first.id);
    assert!(occupied < before);
    scheduler
        .ordinary(GENERAL, "gen/first", generic("coexist-general"))
        .unwrap()
        .wait()
        .unwrap();

    let head = scheduler
        .ordinary(TEXT, "std/first", prompt("head", "Once upon a time"))
        .unwrap();
    let general = scheduler
        .ordinary(GENERAL, "gen/first", generic("waiting-general"))
        .unwrap();
    let standard = scheduler
        .ordinary(
            TEXT,
            "std/second",
            prompt("waiting-standard", "Once upon a time"),
        )
        .unwrap();
    assert!(scheduler.cancel_queued("head"));
    assert!(matches!(head.wait(), Err(Error::QueuedCancelled)));
    standard.wait().unwrap();
    general.wait().unwrap();
    let opened_so_far = opened.lock().unwrap();
    let tail = &opened_so_far[opened_so_far.len() - 2..];
    assert_eq!(
        (tail[0].0.as_str(), tail[1].0.as_str()),
        ("std/second", "gen/first")
    );
    drop(opened_so_far);
    assert!(!scheduler.cancel_queued("std-open"));
    scheduler.release_session("standard-session");

    let general_before = wait_free(&registry, &first.id, occupied);
    scheduler
        .open_session(GENERAL, "general-session", "gen/first", generic("gen-open"))
        .unwrap()
        .wait()
        .unwrap();
    let general_resident = free(&registry, &first.id);
    assert!(general_resident < general_before);
    scheduler
        .ordinary(
            TEXT,
            "std/first",
            prompt("coexist-standard", "Once upon a time"),
        )
        .unwrap()
        .wait()
        .unwrap();
    scheduler.release_session("general-session");
    let general_released = wait_free(&registry, &first.id, general_resident);

    scheduler
        .ordinary(TEXT, "std/layer", prompt("layer", "Once upon a time"))
        .unwrap()
        .wait()
        .unwrap();
    scheduler
        .ordinary(GENERAL, "gen/row", generic("row"))
        .unwrap()
        .wait()
        .unwrap();
    let events = opened.lock().unwrap();
    assert_eq!(events[events.len() - 2].1, ids);
    assert_eq!(events[events.len() - 1].1, ids);
    drop(events);

    gpu_commitment_admission(&scheduler, &registry, &first.id, floor, commitment);
    gpu_exit_paths(&scheduler, &registry, &first.id);
    scheduler.shutdown();
    let released = free(&registry, &first.id);
    assert!(released > general_resident);
    println!(
        "native GPU lease: ordinary baseline {before}, standard session {occupied}, general session {general_resident}, general close {general_released}, shutdown {released}"
    );
}

fn gpu_commitment_admission(
    scheduler: &Scheduler,
    registry: &Registry,
    device: &DeviceId,
    floor: u64,
    commitment: u64,
) {
    let hold = |model, id| {
        let (started, running) = mpsc::channel();
        let (resume, gate) = mpsc::channel();
        let gate = Mutex::new(gate);
        let mut request = generic(id);
        request.services.observe = Some(Arc::new(move |event| {
            if matches!(event, Observation::Allocated(_)) {
                let _ = started.send(());
                let _ = gate.lock().unwrap().recv();
            }
        }));
        let job = scheduler.ordinary(GENERAL, model, request).unwrap();
        running.recv_timeout(Duration::from_secs(10)).unwrap();
        (job, resume)
    };

    let (first, resume_first) = hold("gen/deferred", "deferred-first");
    let (second, resume_second) = hold("gen/first", "deferred-second");
    assert!(!scheduler.cancel_queued("deferred-first"));
    assert!(!scheduler.cancel_queued("deferred-second"));
    let free_with_both = free(registry, device);
    assert!(free_with_both >= floor && free_with_both.saturating_sub(commitment) < floor);

    let watch = |id| {
        let (allocated, admitted) = mpsc::channel();
        let mut request = generic(id);
        request.services.observe = Some(Arc::new(move |event| {
            if matches!(event, Observation::Allocated(_)) {
                let _ = allocated.send(());
            }
        }));
        let job = scheduler
            .ordinary(GENERAL, "gen/pressure", request)
            .unwrap();
        (job, admitted)
    };
    let (queued, admitted) = watch("deferred-queued");
    assert!(matches!(
        admitted.recv_timeout(Duration::from_millis(350)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    assert!(scheduler.cancel_queued("deferred-queued"));
    assert!(matches!(queued.wait(), Err(Error::QueuedCancelled)));

    let (after_release, admitted) = watch("deferred-after-release");
    resume_second.send(()).unwrap();
    second.wait().unwrap();
    let free_with_first = free(registry, device);
    assert!(free_with_first.saturating_sub(commitment) < floor);
    resume_first.send(()).unwrap();
    first.wait().unwrap();
    admitted.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(after_release.wait().unwrap()["result"]["continuation"].is_string());

    let mut invalid = generic("deferred-failed-run");
    invalid.data["input"]["prompt"] = Value::Null;
    let failed = scheduler
        .ordinary(GENERAL, "gen/deferred", invalid)
        .unwrap();
    assert!(matches!(failed.wait(), Err(Error::InvalidInput(_))));
    let (after_failure, admitted) = watch("deferred-after-failure");
    admitted.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(after_failure.wait().unwrap()["result"]["continuation"].is_string());
    println!(
        "native same-GPU admission: {free_with_both} bytes free with two contexts, {free_with_first} with one, {commitment} fixture commitment, {floor} qualifying free bytes for queued work"
    );
}

fn wait_free(registry: &Registry, device: &DeviceId, previous: u64) -> u64 {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        let now = free(registry, device);
        if now > previous {
            return now;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "native allocation did not release"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn pause_stream(id: &str) -> (Request, mpsc::Receiver<()>, mpsc::Sender<()>) {
    let (entered, witness) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let gate = Mutex::new(Some(gate));
    let mut request = prompt(id, "Once upon a time");
    request.emit = Some(Arc::new(move |_| {
        if let Some(gate) = gate.lock().unwrap().take() {
            entered.send(()).unwrap();
            gate.recv_timeout(Duration::from_secs(12)).unwrap();
        }
        Ok(())
    }));
    (request, witness, release)
}

fn gpu_exit_paths(scheduler: &Scheduler, registry: &Registry, device: &DeviceId) {
    let (request, entered, release) = pause_stream("active-stop");
    let job = scheduler.ordinary(STREAM, "std/first", request).unwrap();
    entered.recv_timeout(Duration::from_secs(12)).unwrap();
    let held = free(registry, device);
    // The first context still owns its GPU resources while the other executes.
    scheduler
        .ordinary(TEXT, "std/second", prompt("parallel", "Once upon a time"))
        .unwrap()
        .wait()
        .unwrap();
    assert!(!scheduler.cancel_queued("active-stop"));
    scheduler.stop_message("active-stop");
    release.send(()).unwrap();
    assert!(matches!(job.wait(), Err(Error::Stopped)));
    let after = free(registry, device);
    assert!(after > held);
    println!("ordinary stop: {held} -> {after}");

    for invalidated in [false, true] {
        let mut opening = prompt("stream-open-gpu", "Once upon a time");
        opening.emit = Some(Arc::new(|_| Ok(())));
        scheduler
            .open_session(STREAM, "gpu-exit", "std/first", opening)
            .unwrap()
            .wait()
            .unwrap();
        let held = free(registry, device);
        let result = if invalidated {
            let (request, entered, release) = pause_stream("session-active");
            let job = scheduler.call_session("gpu-exit", request).unwrap();
            entered.recv_timeout(Duration::from_secs(12)).unwrap();
            scheduler.release_session("gpu-exit");
            release.send(()).unwrap();
            job.wait()
        } else {
            let mut request = prompt("session-failure", " A girl");
            request.emit = Some(Arc::new(|_| Err(Error::InvalidInput("consumer failed"))));
            scheduler.call_session("gpu-exit", request).unwrap().wait()
        };
        assert!(if invalidated {
            matches!(result, Err(Error::Stopped))
        } else {
            matches!(result, Err(Error::ContextUnavailable(Some(_))))
        });
        let released = free(registry, device);
        assert!(released > held);
        println!(
            "session {}: {held} -> {released}",
            if invalidated {
                "invalidation"
            } else {
                "mutated failure"
            }
        );
    }
}

fn qwen_context() {
    let mut catalog = Catalog::default();
    let mut asset = text_asset("qwen/0.5b-q4", host());
    asset.description.revision = "Qwen2.5-0.5B-Instruct".into();
    asset.description.weight_precision = "Q4_K_M".into();
    asset.source = file("qwen2.5-0.5b-instruct-q4_k_m.gguf");
    asset.template = TextTemplate::ChatMl;
    asset.context.n_ctx = Some(512);
    asset.max_output_tokens = 12;
    catalog.register(asset).unwrap();
    let scheduler = builtin(catalog);
    let model = "qwen/0.5b-q4";
    let followup =
        "What is the secret word? Reply with only the secret word. If unknown, reply UNKNOWN.";
    for secret in ["mango", "violet"] {
        scheduler
            .open_session(
                TEXT,
                secret,
                model,
                prompt(
                    &format!("{secret}-open"),
                    &format!("Remember this secret word: {secret}. Reply with OK only."),
                ),
            )
            .unwrap()
            .wait()
            .unwrap();
        let answer = scheduler
            .call_session(secret, prompt(&format!("{secret}-call"), followup))
            .unwrap()
            .wait()
            .unwrap();
        let independent = scheduler
            .ordinary(TEXT, model, prompt(&format!("{secret}-ordinary"), followup))
            .unwrap()
            .wait()
            .unwrap();
        let continued = answer["text"].as_str().unwrap().trim().to_lowercase();
        let fresh = independent["text"].as_str().unwrap().trim().to_lowercase();
        println!("Qwen native continuation for {secret}: {continued:?}; independent: {fresh:?}");
        assert!(continued.contains(secret));
        assert!(!fresh.contains(secret));
        scheduler.release_session(secret);
    }
    scheduler.shutdown();
}
