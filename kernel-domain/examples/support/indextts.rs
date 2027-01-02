use super::*;
const MODEL: &str = "indextts/2.5-q8_0";
const SINGLE: &str = "engines.audio-ordinary-single";
const STREAM: &str = "engines.audio-ordinary-stream";

fn input(prompt: Value, references: Vec<Value>) -> Value {
    json!({"intent":"generate","input":{"prompt":prompt,"references":references}})
}

fn inspect_artifact(artifact: &Value) -> u64 {
    let file = &artifact["file"];
    assert_eq!(file["owner"], "engines");
    assert_eq!(file["file_type"], "audio/wav");
    let bytes = fs::read(file["access_path"].as_str().unwrap()).unwrap();
    assert_eq!(file["size"], bytes.len());
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..16], b"WAVEfmt ");
    assert_eq!(&bytes[20..22], &3u16.to_le_bytes());
    let channels = u16::from_le_bytes(bytes[22..24].try_into().unwrap());
    let rate = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let frames = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
    assert!(rate > 0 && channels > 0 && frames > 0);
    assert_eq!(&bytes[48..52], b"data");
    assert_eq!(bytes.len() - 56, frames as usize * channels as usize * 4);
    assert!(bytes[56..].chunks_exact(4).any(|s| {
        let v = f32::from_le_bytes(s.try_into().unwrap());
        v.is_finite() && v != 0.0
    }));
    assert_eq!(artifact["sample_rate_hz"], rate);
    assert_eq!(artifact["channels"], channels);
    assert_eq!(
        artifact["duration_ms"],
        u64::from(frames) * 1000 / u64::from(rate)
    );
    assert_eq!(artifact["mime_type"], "audio/wav");
    artifact["duration_ms"].as_u64().unwrap()
}

fn actual_logs(scope: u64, id: &str, keyword: &str) -> Value {
    ok(abi::logger(
        scope,
        "QueryLogs",
        Some(&json!({"params":{"message_id":id,"keyword":keyword,"limit":2000}})),
    )
    .unwrap())
}

fn run_single(scope: u64, prompt: Value, refs: Vec<Value>) -> Value {
    let start = Instant::now();
    let receipt = ok(abi::request(
        scope,
        SINGLE,
        "Infer",
        Some(&json!({"params":{"model":MODEL},"data":input(prompt,refs),"timeout_ms":300000})),
        None,
    )
    .unwrap());
    let artifacts = receipt["data"]["artifacts"].as_array().unwrap();
    assert_eq!(artifacts.len(), 1);
    let duration = inspect_artifact(&artifacts[0]);
    let id = receipt["message_id"].as_str().unwrap();
    json!({"message_id":id,"audio_ms":duration,"elapsed_ms":start.elapsed().as_millis(),"artifacts":artifacts,
        "emotion":actual_logs(scope,id,"index_tts2.emotion_audio.same_as_speaker"),
        "gpu":actual_logs(scope,id,"Native GPU load checked")})
}

fn run_stream(scope: u64, refs: Vec<Value>) -> Value {
    record(|state| state.chunks.clear());
    let start = Instant::now();
    let phrase = "The afternoon is quiet. A gentle wind moves through the park. We walk along the path, listen to the birds, and enjoy the fresh air. The trees are bright in the sunshine.";
    let receipt = ok(abi::request(
        scope,
        STREAM,
        "Infer",
        Some(
            &json!({"params":{"model":MODEL},"data":input(json!(phrase),refs),"timeout_ms":300000}),
        ),
        Some(chunk),
    )
    .unwrap());
    let chunks = std::mem::take(&mut ACTIVITY.0.lock().unwrap().chunks);
    assert_eq!(receipt["data"]["artifact_count"], chunks.len());
    assert!(
        chunks.len() >= 2,
        "the configured native token budget should emit multiple segments"
    );
    let durations: Vec<_> = chunks
        .iter()
        .map(|value| {
            assert_eq!(value["kind"], "artifact");
            inspect_artifact(&value["artifact"])
        })
        .collect();
    let id = receipt["message_id"].as_str().unwrap();
    json!({"message_id":id,"artifact_count":chunks.len(),"chunks":chunks,"audio_ms":durations.iter().sum::<u64>(),"elapsed_ms":start.elapsed().as_millis(),"gpu":actual_logs(scope,id,"Native GPU load checked"),"native_segments":actual_logs(scope,id,"index_tts2.text.segment_count")})
}

fn cancel_stream(scope: u64, refs: Vec<Value>) -> Value {
    record(|state| {
        state.receipts.clear();
        state.done = None;
        state.held = false;
        state.release = false;
    });
    let body = json!({"params":{"model":MODEL},"data":input(json!("A quiet day begins. We listen to the wind and watch the clouds pass by. The walk is pleasant, and we are ready to go home."),refs),"timeout_ms":300000});
    let op = ok(abi::begin(
        scope,
        STREAM,
        "Infer",
        Some(&body),
        Some(hold_chunk),
        Some(done),
    )
    .unwrap())
    .as_u64()
    .unwrap();
    wait_for(Duration::from_secs(240), |state| state.held.then_some(()));
    let id = wait(|state| {
        state
            .receipts
            .iter()
            .find(|r| r["target"] == STREAM && r["status"] == "sent")
            .map(|r| r["message_id"].as_str().unwrap().to_owned())
    });
    assert!(!cancellation(scope, &id));
    assert_eq!(ok(abi::cancel(scope, op).unwrap()), true);
    record(|state| state.release = true);
    let terminal = wait_for(Duration::from_secs(240), |state| state.done.clone());
    assert_eq!(terminal["error"]["status"], "invocation_abandoned");
    json!({"message_id":id,"terminal":terminal})
}

pub(super) fn verify(scope: u64, speaker: &str, emotion: &str, mode: &str) -> Value {
    if mode == "profiles" {
        return ok(abi::storage(
            scope,
            "StorageQuery",
            Some(&json!({"params":{"domain":"engines","category":"gpu-initial-load-v1"}})),
        )
        .unwrap());
    }
    let directory = ok(abi::registry(
        scope,
        "QueryHandlers",
        Some(&json!({"params":{"view":"full","scope":"business","domain":"engines"}})),
    )
    .unwrap());
    let handlers = directory["handlers"].as_array().unwrap();
    assert_eq!(handlers.len(), 29);
    for handler in handlers {
        let route = &handler["target"];
        let catalog = &handler["contract"]["messages"][0]["x-atelier-engines"]["model_catalog"];
        assert_eq!(
            catalog.to_string().contains(MODEL),
            route == SINGLE || route == STREAM
        );
    }
    let speaker = publish(scope, "tts-speaker.wav", &fs::read(speaker).unwrap());
    let emotion = publish(scope, "tts-emotion.wav", &fs::read(emotion).unwrap());
    let both = vec![speaker.clone(), emotion];
    match mode {
        "single" => return run_single(scope, json!("This is a short test."), both),
        "stream" => return run_stream(scope, both),
        "cancel" => return cancel_stream(scope, both),
        _ => {}
    }
    let prompt = publish(
        scope,
        "tts-prompt.txt",
        b"Hello. This is an independent speech test.",
    );
    let first = run_single(scope, prompt, vec![speaker.clone()]);
    let second = run_single(scope, json!("This is a short test."), both.clone());
    let streaming = run_stream(scope, both.clone());
    asset_error(
        infer(
            scope,
            SINGLE,
            MODEL,
            json!({"intent":"generate","input":{"prompt":"Hello"}}),
        ),
        "condition_unsupported",
    );
    for (route, consumer) in [
        ("engines.audio-session-single", None),
        ("engines.audio-session-stream", Some(chunk as abi::Callback)),
    ] {
        asset_error(
            call(
                scope,
                route,
                "Infer",
                json!({"model":MODEL}),
                input(json!("Hello"), vec![speaker.clone()]),
                json!({"operation":"open"}),
                consumer,
            ),
            "capability_unsupported",
        );
    }
    json!({"single":first,"independent_emotion":second,"streaming":streaming,"missing_reference_rejected":true,"unsupported_session_modes":2})
}
