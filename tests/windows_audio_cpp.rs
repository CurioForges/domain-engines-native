#![cfg(feature = "audio-cpp")]

mod support;

use atelier_native_backends::{
    Artifact, Control, Delivery, DeviceKind, Error, Execution, Load, Prepare, Progress, Registry,
    Stop, StopToken,
    audio_cpp::{
        Audio, AudioCpp, Input, LoadOptions, Mode, ModelFacts, NativeResult, SessionBackend,
        SessionOptions, StreamEvent, StreamPolicy,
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
#[ignore = "requires the pinned audio.cpp Windows library and its native Silero fixture"]
fn windows_audio_cpp_contract() {
    let sdk = Path::new("target/audio-cpp-v0.9.9/libs");
    let fixture = Path::new("target/upstream/audio.cpp/assets/framework/models/silero_vad");
    let samples = support::pcm_wav(Path::new("target/upstream/whisper/samples/jfk.wav"));
    let backend = unsafe { AudioCpp::open(sdk) }.unwrap();
    let (version, abi) = backend.version();
    println!(
        "audio.cpp build {version}, ABI {abi:#08x}, {} speech samples",
        samples.len()
    );
    assert_eq!(version, "0.9.9");
    assert_eq!(abi >> 8, 7);
    let families = backend.families().unwrap();
    for family in ["htdemucs", "mossformer2", "index_tts2", "silero_vad"] {
        assert!(
            families.iter().any(|name| name == family),
            "{family} missing from upstream registry"
        );
    }
    println!(
        "native registry has {} families, including htdemucs, mossformer2, index_tts2 and silero_vad",
        families.len()
    );
    let mut request = backend.request().unwrap();
    request
        .set_audio(Audio {
            samples: &samples,
            sample_rate: 16000,
            channels: 1,
        })
        .unwrap();
    let run = Input::Run(request);

    let mut registry = unsafe { Registry::with_builtins() }.unwrap();
    registry.register(backend).unwrap();
    let backend = registry.get("audio.cpp").unwrap();
    assert_eq!(registry.iter().count(), 4);
    let inventory = backend.devices().unwrap();
    let cpu = inventory
        .devices
        .iter()
        .find(|device| device.kind == DeviceKind::Cpu)
        .unwrap();
    println!("native CPU device {cpu:?}");
    assert!(cpu.total_bytes.is_some_and(|bytes| bytes > 0));
    assert!(cpu.available_bytes.is_some_and(|bytes| bytes > 0));
    let devices = std::slice::from_ref(&cpu.id);

    let load = LoadOptions {
        family_hint: Some("silero_vad".into()),
        ..Default::default()
    };
    let invalid = backend.load(
        Load {
            artifact: Artifact::Directory(&fixture.join("missing")),
            devices: &[],
            options: &load,
        },
        Control::default(),
    );
    assert!(matches!(
        invalid,
        Err(Error::Native {
            operation: "audiocpp_model_load",
            code: Some(3),
            ..
        })
    ));
    let started = Instant::now();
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
    println!("native model loaded in {:.3?}", started.elapsed());
    let facts = model.facts().unwrap();
    assert!(facts.weight_bytes.is_none());
    let native = facts.native.unwrap().downcast::<ModelFacts>().unwrap();
    assert_eq!(native.family, "silero_vad");
    assert!(
        native
            .tasks
            .iter()
            .any(|task| task.name == "vad" && task.offline && task.streaming)
    );
    assert!(facts.operations.iter().any(|op| op.name == "run"
        && op.stop == Stop::Unsupported
        && op.progress == Progress::Unsupported));
    assert!(
        facts
            .operations
            .iter()
            .any(|op| op.name == "stream-push" && op.delivery == Delivery::CallerStepped)
    );
    println!("Silero native capabilities {native:?}");

    let mut config = SessionOptions {
        task: "vad".into(),
        mode: Mode::Offline,
        threads: 2,
        options: [("threshold".into(), "invalid".into())].into(),
    };
    let bad = model.prepare(Prepare {
        devices,
        options: &config,
    });
    assert!(matches!(
        bad,
        Err(Error::Native {
            operation: "audiocpp_session_create",
            code: Some(1),
            ..
        })
    ));
    config.options.insert("threshold".into(), "0.5".into());
    let mut offline = model
        .prepare(Prepare {
            devices,
            options: &config,
        })
        .unwrap();
    config.mode = Mode::Streaming;
    let mut stream = model
        .prepare(Prepare {
            devices,
            options: &config,
        })
        .unwrap();
    drop(model);
    drop(registry);

    let placement = execute::<SessionBackend>(&mut *offline, &Input::SessionBackend);
    assert_eq!(placement.backend, "cpu");
    assert_eq!(placement.device, 0);
    println!("native session placement {placement:?}");
    let stop = StopToken::default();
    assert!(matches!(
        offline.execute(
            &run,
            Control {
                stop: Some(&stop),
                observer: None
            }
        ),
        Err(Error::Unsupported("stop for this operation"))
    ));
    let started = Instant::now();
    assert_eq!(offline.operation(&run).unwrap(), "run");
    let result = execute::<NativeResult>(&mut *offline, &run);
    println!("native offline VAD finished in {:.3?}", started.elapsed());
    drop(offline);
    let segments = result.view().segments().unwrap();
    assert!(!segments.is_empty());
    assert!(segments.iter().all(|segment| segment.start_sample >= 0
        && segment.end_sample > segment.start_sample
        && segment.end_sample <= samples.len() as i64));
    println!("native offline segments {segments:?}");
    drop(result);

    let policy = execute::<StreamPolicy>(&mut *stream, &Input::StreamPolicy);
    let frames = usize::try_from(policy.preferred_chunk_samples).unwrap();
    assert!(frames > 0 && frames < samples.len());
    println!("native stream policy {policy:?}");
    let push = |chunk: &[f32], offset| Input::Push {
        samples: chunk.to_vec(),
        sample_rate: 16000,
        channels: 1,
        start_sample: offset,
    };
    execute::<()>(&mut *stream, &Input::Start(None));
    drop(execute::<Option<StreamEvent>>(
        &mut *stream,
        &push(&samples[..frames], 0),
    ));
    execute::<()>(&mut *stream, &Input::Reset);
    let started = Instant::now();
    execute::<()>(&mut *stream, &Input::Start(None));
    let mut events = 0;
    let mut voice_events = 0;
    // Silero requires whole frames of the size it advertises in the native policy.
    for (index, chunk) in samples.chunks_exact(frames).enumerate() {
        if let Some(event) =
            execute::<Option<StreamEvent>>(&mut *stream, &push(chunk, (index * frames) as i64))
        {
            events += 1;
            voice_events += event.voice_activity().unwrap().len();
        }
        while let Some(event) = execute::<Option<StreamEvent>>(&mut *stream, &Input::NextEvent) {
            events += 1;
            voice_events += event.voice_activity().unwrap().len();
        }
    }
    let result = execute::<NativeResult>(&mut *stream, &Input::Finish);
    assert!(events > 0 && voice_events > 0);
    let stream_segments = result.view().segments().unwrap();
    assert!(!stream_segments.is_empty());
    println!(
        "native streaming VAD finished in {:.3?}, {events} events and {voice_events} activity items, {stream_segments:?}",
        started.elapsed()
    );
    drop(result);
    drop(stream);
    drop(run);

    // A new native registry can load the real package after the prior handles have gone.
    let reopened = unsafe { AudioCpp::open(sdk) }.unwrap();
    let reloaded = atelier_native_backends::Backend::load(
        &reopened,
        Load {
            artifact: Artifact::Directory(fixture),
            devices: &[],
            options: &load,
        },
        Control::default(),
    )
    .unwrap();
    drop(reloaded);
    drop(reopened);
    println!(
        "released native request, result, event, model and session handles; package reloaded and released"
    );
}
