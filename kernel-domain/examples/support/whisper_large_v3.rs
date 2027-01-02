use super::{
    ACTIVITY, AUDIO, AUDIO_STREAM, WHISPER, abi, asset_error, cancellation, chunk, done, ok, open,
    publish, record, wait, wait_for,
};
use serde_json::{Value, json};
use std::{
    fs,
    time::{Duration, Instant},
};

const MODEL: &str = "whisper/large-v3-q5_0";
const NATIVE_WAIT: Duration = Duration::from_secs(180);

fn request(audio: &Value) -> Value {
    json!({"params":{"model":MODEL},"data":{"intent":"understand","input":{
        "audio":audio,"prompt":"Transcribe the speech verbatim in its original language."}}})
}

fn catalogue(scope: u64) -> Value {
    let result = ok(abi::registry(
        scope,
        "QueryHandlers",
        Some(&json!({
            "params":{"domain":"engines","scope":"business","view":"full"}
        })),
    )
    .unwrap());
    let rows = result["handlers"].as_array().unwrap();
    assert_eq!(rows.len(), 29);
    let targets: Vec<_> = rows
        .iter()
        .filter_map(|row| {
            let models =
                row["contract"]["messages"][0]["x-atelier-engines"]["model_catalog"].as_array()?;
            let model = models.iter().find(|model| model["model"] == MODEL)?;
            assert!(models.iter().any(|model| model["model"] == WHISPER));
            assert_eq!(model["capabilities"][0]["name"], "understand");
            assert_eq!(model["capabilities"][0]["conditions"]["language"], "auto");
            assert_eq!(
                model["capabilities"][0]["conditions"]["audio"]["sample_rate_hz"],
                16000
            );
            row["target"].as_str()
        })
        .collect();
    assert_eq!(targets.len(), 2);
    assert!(targets.contains(&AUDIO) && targets.contains(&AUDIO_STREAM));
    json!(targets)
}

fn transcribe(scope: u64, request: &Value, expected: &[&str]) -> Value {
    let start = Instant::now();
    let single = ok(abi::request(scope, AUDIO, "Infer", Some(request), None).unwrap());
    let single_ms = start.elapsed().as_millis();
    let text = single["data"]["text"].as_str().unwrap();
    assert!(
        expected
            .iter()
            .any(|phrase| text.to_lowercase().contains(phrase)),
        "{single}"
    );
    let segments = single["data"]["segments"].as_array().unwrap();
    assert!(!segments.is_empty());
    let mut last = 0;
    for segment in segments {
        let start = segment["start_ms"].as_u64().unwrap();
        let end = segment["end_ms"].as_u64().unwrap();
        assert!(
            start >= last && end > start && start % 10 == 0 && end % 10 == 0,
            "{segment}"
        );
        last = end;
    }

    let start = Instant::now();
    let stream =
        ok(abi::request(scope, AUDIO_STREAM, "Infer", Some(request), Some(chunk)).unwrap());
    let stream_ms = start.elapsed().as_millis();
    let streamed: Vec<_> = std::mem::take(&mut ACTIVITY.0.lock().unwrap().chunks)
        .into_iter()
        .map(|mut value| {
            assert_eq!(value["kind"], "transcript_segment");
            value["segment"].take()
        })
        .collect();
    assert_eq!(&streamed, segments);
    assert_eq!(
        stream["data"],
        json!({"intent":"understand","segment_count":streamed.len(),"text_chunk_count":0})
    );

    let id = stream["message_id"].as_str().unwrap();
    let progress = wait(|state| {
        state
            .logs
            .iter()
            .find(|log| {
                log["message"] == "Native inference"
                    && log["causal"]["message_id"] == id
                    && log["state"] == "running"
                    && log["frac"].is_number()
            })
            .cloned()
    });
    wait_for_terminal_progress(scope, id, "completed");
    json!({"single_ms":single_ms,"stream_ms":stream_ms,"single_id":single["message_id"],
        "stream_id":id,"text":text,"segments":segments,"progress":progress["frac"]})
}

fn wait_for_terminal_progress(scope: u64, id: &str, terminal: &str) {
    wait(|state| {
        state
            .logs
            .iter()
            .any(|log| {
                log["message"] == "Native inference"
                    && log["causal"]["message_id"] == id
                    && log["state"] == terminal
            })
            .then_some(())
    });
    let history = ok(abi::logger(
        scope,
        "QueryLogs",
        Some(&json!({"params":{"message_id":id,"limit":100}})),
    )
    .unwrap());
    let logs = history["logs"].as_array().unwrap();
    assert!(
        logs.iter()
            .any(|log| log["message"] == "Native engine resources allocated"),
        "{history}"
    );
    assert!(
        logs.iter().any(|log| log["message"] == "Native inference"
            && log["state"] == terminal
            && log["causal"]["event"] == "progress_terminal"),
        "{history}"
    );
}

fn cancel_active(scope: u64, request: &Value) -> Value {
    record(|state| {
        state.receipts.clear();
        state.done = None;
    });
    let op = ok(abi::begin(
        scope,
        AUDIO_STREAM,
        "Infer",
        Some(request),
        Some(chunk),
        Some(done),
    )
    .unwrap())
    .as_u64()
    .unwrap();
    let id = wait(|state| {
        state
            .receipts
            .iter()
            .find(|r| r["target"] == AUDIO_STREAM && r["status"] == "sent")
            .map(|r| r["message_id"].as_str().unwrap().to_owned())
    });
    let progress = wait_for(NATIVE_WAIT, |state| {
        state
            .logs
            .iter()
            .find(|log| {
                log["message"] == "Native inference"
                    && log["causal"]["message_id"] == id
                    && log["state"] == "running"
            })
            .cloned()
    });
    assert!(!cancellation(scope, &id));
    let stop = Instant::now();
    assert_eq!(ok(abi::cancel(scope, op).unwrap()), true);
    let terminal = wait(|state| state.done.clone());
    assert_eq!(
        terminal["error"]["status"], "invocation_abandoned",
        "{terminal}"
    );
    let receipt = wait(|state| {
        state
            .receipts
            .iter()
            .find(|receipt| receipt["message_id"] == id && receipt["status"] == "execution_failed")
            .cloned()
    });
    assert_eq!(
        receipt["data"]["error"], "invocation_cancelled",
        "{receipt}"
    );
    // The cancelled invocation's causal authority has ended. Match its live
    // native terminal by the progress key observed while the invocation ran.
    let key = progress["key"].as_str().unwrap();
    wait_for(NATIVE_WAIT, |state| {
        state
            .logs
            .iter()
            .any(|log| log["key"] == key && log["state"] == "cancelled")
            .then_some(())
    });
    record(|state| state.chunks.clear());
    json!({"message_id":id,"status":terminal["error"]["status"],"kernel_status":receipt["status"],
        "kernel_error":receipt["data"]["error"],"running_fraction":progress["frac"],"progress_terminal":"cancelled",
        "stop_ms":stop.elapsed().as_millis()})
}

pub(super) fn verify(scope: u64, english: &str, mandarin: &str, stop_waveform: &str) -> Value {
    let routes = catalogue(scope);
    let en = publish(scope, "issue11-en.wav", &fs::read(english).unwrap());
    let zh = publish(scope, "issue11-zh.wav", &fs::read(mandarin).unwrap());
    let stop = publish(scope, "issue11-stop.wav", &fs::read(stop_waveform).unwrap());
    let en_request = request(&en);
    let zh_request = request(&zh);
    asset_error(
        open(
            scope,
            "engines.audio-session-single",
            MODEL,
            zh_request["data"].clone(),
            None,
        ),
        "capability_unsupported",
    );
    let mandarin = transcribe(scope, &zh_request, &["创新", "創新"]);
    let stopped = cancel_active(scope, &request(&stop));
    // This request follows the native cancelled terminal and acquires the asset again.
    let english = transcribe(scope, &en_request, &["ask not"]);
    json!({"registered":29,"routes":routes,"inputs":[zh,en,stop],"mandarin":mandarin,"english":english,"stopped":stopped})
}
