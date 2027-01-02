#![cfg(feature = "audio-cpp")]

mod support;

use atelier_native_backends::{
    Artifact, Control, DeviceKind, DeviceUse, Execution, Load, Prepare, Registry,
    audio_cpp::{
        Audio, AudioCpp, Input, LoadOptions, Mode, NativeResult, SessionBackend, SessionOptions,
    },
};
use std::{path::Path, time::Instant};

fn execute<T: 'static>(session: &mut dyn Execution, input: &Input) -> T {
    *session
        .execute(input, Control::default())
        .unwrap()
        .downcast()
        .unwrap()
}

#[test]
#[ignore = "requires a pinned Windows accelerator package and the native Silero fixture"]
fn windows_audio_cpp_gpu_placement() {
    let package = std::env::var("ATELIER_AUDIO_CPP_GPU_LIBS")
        .expect("set ATELIER_AUDIO_CPP_GPU_LIBS to the official accelerator libs directory");
    let fixture = Path::new("target/upstream/audio.cpp/assets/framework/models/silero_vad");
    let samples = support::pcm_wav(Path::new("target/upstream/whisper/samples/jfk.wav"));
    let native = unsafe { AudioCpp::open(Path::new(&package)) }.unwrap();
    assert_eq!(native.version().0, "0.9.9");
    let mut request = native.request().unwrap();
    request
        .set_audio(Audio {
            samples: &samples,
            sample_rate: 16000,
            channels: 1,
        })
        .unwrap();
    let input = Input::Run(request);
    let mut registry = Registry::default();
    registry.register(native).unwrap();
    let backend = registry.get("audio.cpp").unwrap();
    let devices = backend.devices().unwrap().devices;
    let gpus: Vec<_> = devices
        .iter()
        .filter(|device| {
            matches!(device.kind, DeviceKind::Gpu | DeviceKind::IntegratedGpu)
                && device.selection == DeviceUse::Offload
        })
        .collect();
    println!("native devices {devices:?}");
    assert!(
        !gpus.is_empty(),
        "accelerator package must expose a real GPU"
    );
    let load = LoadOptions {
        family_hint: Some("silero_vad".into()),
        ..Default::default()
    };
    let options = SessionOptions {
        task: "vad".into(),
        mode: Mode::Offline,
        threads: 2,
        options: [("threshold".into(), "0.5".into())].into(),
    };
    let mut placements = std::collections::BTreeSet::new();
    for gpu in &gpus {
        assert!(gpu.total_bytes.is_some_and(|bytes| bytes > 0));
        assert!(gpu.available_bytes.is_some_and(|bytes| bytes > 0));
        let free = || {
            backend
                .devices()
                .unwrap()
                .devices
                .into_iter()
                .find(|device| device.id == gpu.id)
                .unwrap()
                .available_bytes
        };
        let before = free();
        let start = Instant::now();
        let model = backend
            .load(
                Load {
                    artifact: Artifact::Directory(fixture),
                    devices: &[],
                    options: &load,
                },
                Control::default(),
            )
            .unwrap();
        let mut session = model
            .prepare(Prepare {
                devices: std::slice::from_ref(&gpu.id),
                options: &options,
            })
            .unwrap();
        let placement = execute::<SessionBackend>(&mut *session, &Input::SessionBackend);
        assert_eq!(placement.device_name, gpu.native_id);
        assert!(placements.insert((placement.backend.clone(), placement.device)));
        let ready = start.elapsed();
        let start = Instant::now();
        let result = execute::<NativeResult>(&mut *session, &input);
        let elapsed = start.elapsed();
        let segments = result.view().segments().unwrap();
        assert!(!segments.is_empty());
        assert!(segments.iter().all(|segment| segment.start_sample >= 0
            && segment.end_sample > segment.start_sample
            && segment.end_sample <= samples.len() as i64));
        println!(
            "selected {:?} / placement {placement:?}; prepare {ready:?}; run {elapsed:?}; {} segments",
            gpu.id,
            segments.len()
        );
        let after_run = free();
        drop(result);
        drop(session);
        drop(model);
        let after_release = free();
        println!(
            "released handles for {}; native available bytes before={before:?} after_run={after_run:?} after_release={after_release:?}",
            gpu.native_id
        );
    }
    assert_eq!(placements.len(), gpus.len());
    drop(registry);
    drop(input);
    println!("all GPU selections completed and released");
}
