//! Caller for the pinned Windows Kernel, using the public engines routes.
#[path = "support/beats.rs"]
mod beats;
#[cfg(feature = "audio-cpp")]
#[path = "support/htdemucs.rs"]
mod htdemucs;
#[cfg(feature = "audio-cpp")]
#[path = "support/indextts.rs"]
mod indextts;
#[cfg(feature = "audio-cpp")]
#[path = "support/mossformer.rs"]
mod mossformer;
#[cfg(feature = "audio-cpp")]
#[path = "support/nemotron.rs"]
mod nemotron;
#[path = "support/overlap.rs"]
mod overlap;
#[path = "support/shas.rs"]
mod shas;
#[cfg(feature = "audio-cpp")]
#[path = "support/wespeaker.rs"]
mod wespeaker;
#[path = "support/whisper_large_v3.rs"]
mod whisper_large_v3;

use atelier_native as abi;
use serde_json::{Value, json};
use std::{
    fs,
    sync::{Condvar, Mutex},
    thread,
    time::{Duration, Instant},
};

static CLIENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const QWEN: &str = "qwen/0.5b-q4";
const WHISPER: &str = "whisper/tiny-en-q5";
const TEXT: &str = "engines.text-ordinary-single";
const TEXT_STREAM: &str = "engines.text-ordinary-stream";
const SESSION: &str = "engines.text-session-single";
const SESSION_STREAM: &str = "engines.text-session-stream";
const AUDIO: &str = "engines.audio-ordinary-single";
const AUDIO_STREAM: &str = "engines.audio-ordinary-stream";
const FOLLOWUP: &str =
    "What is the secret word? Reply with only the secret word. If unknown, reply UNKNOWN.";

#[derive(Default)]
struct Activity {
    chunks: Vec<Value>,
    receipts: Vec<Value>,
    done: Option<Value>,
    #[cfg(feature = "audio-cpp")]
    separation: Option<Value>,
    events: Vec<Value>,
    logs: Vec<Value>,
    held: bool,
    release: bool,
}

static ACTIVITY: std::sync::LazyLock<(Mutex<Activity>, Condvar)> =
    std::sync::LazyLock::new(|| (Mutex::new(Activity::default()), Condvar::new()));

fn wait<T>(read: impl Fn(&Activity) -> Option<T>) -> T {
    wait_for(Duration::from_secs(12), read)
}

fn wait_for<T>(timeout: Duration, read: impl Fn(&Activity) -> Option<T>) -> T {
    let (state, wake) = &*ACTIVITY;
    let (state, _) = wake
        .wait_timeout_while(state.lock().unwrap(), timeout, |state| {
            read(state).is_none()
        })
        .unwrap();
    let result = read(&state);
    drop(state);
    result.expect("acceptance callback made no progress")
}

fn record(update: impl FnOnce(&mut Activity)) {
    update(&mut ACTIVITY.0.lock().unwrap());
    ACTIVITY.1.notify_all();
}

abi::callback!(receipt, |_, value| {
    record(|state| state.receipts.push(value));
    Ok(None)
});

abi::callback!(done, |_, value| {
    record(|state| state.done = Some(value));
    Ok(None)
});

abi::callback!(event, |_, value| {
    record(|state| state.events.push(value));
    Ok(None)
});

abi::callback!(log, |_, value: Value| {
    if value["source_domain"] == "engines" {
        record(|state| state.logs.push(value));
    }
    Ok(None)
});

abi::callback!(chunk, |_, value| {
    record(|state| state.chunks.push(value));
    Ok(None)
});

abi::callback!(hold_chunk, |_, _| {
    record(|state| state.held = true);
    wait(|state| state.release.then_some(()));
    Ok(None)
});

fn ok(mut envelope: Value) -> Value {
    assert!(envelope.get("ok").is_some(), "{envelope}");
    envelope["ok"].take()
}

fn call(
    scope: u64,
    target: &str,
    kind: &str,
    params: Value,
    data: Value,
    session: Value,
    consumer: Option<abi::Callback>,
) -> Value {
    let mut body = json!({"params":params,"data":data,"timeout_ms":15000});
    if !session.is_null() {
        body["session"] = session;
    }
    abi::request(scope, target, kind, Some(&body), consumer).unwrap()
}

fn text(prompt: Value) -> Value {
    json!({"intent":"generate","input":{"prompt":prompt}})
}

fn infer(scope: u64, target: &str, model: &str, input: Value) -> Value {
    call(
        scope,
        target,
        "Infer",
        json!({"model":model}),
        input,
        Value::Null,
        None,
    )
}

fn open(
    scope: u64,
    target: &str,
    model: &str,
    data: Value,
    consumer: Option<abi::Callback>,
) -> Value {
    call(
        scope,
        target,
        "Infer",
        json!({"model":model}),
        data,
        json!({"operation":"open"}),
        consumer,
    )
}

fn turn(scope: u64, route: &str, id: &str, data: Value, consumer: Option<abi::Callback>) -> Value {
    call(
        scope,
        route,
        "Infer",
        json!({}),
        data,
        json!({"operation":"call","session_id":id}),
        consumer,
    )
}

fn close(scope: u64, route: &str, id: &str) {
    let reply = ok(call(
        scope,
        route,
        "SessionClose",
        json!({}),
        json!({}),
        json!({"operation":"close","session_id":id}),
        None,
    ));
    assert_eq!(reply["data"]["closed"], true, "{reply}");
    wait(|state| {
        state
            .events
            .iter()
            .any(|event| event["event_type"] == "SessionDestroyed" && event["object"]["id"] == id)
            .then_some(())
    });
}

fn error(reply: Value, status: &str, reason: &str) {
    assert_eq!(reply["error"]["status"], status, "{reply}");
    assert_eq!(reply["error"]["data"]["error"], reason, "{reply}");
}

fn asset_error(reply: Value, reason: &str) {
    error(reply, "execution_failed", reason);
}

fn assert_stream_text(summary: &Value) -> String {
    let chunks = std::mem::take(&mut ACTIVITY.0.lock().unwrap().chunks);
    assert!(summary.get("text").is_none(), "{summary}");
    assert!(!chunks.is_empty());
    assert_eq!(summary["text_chunk_count"], chunks.len());
    chunks
        .iter()
        .map(|value| {
            assert_eq!(value["kind"], "text_delta");
            assert_eq!(value.as_object().unwrap().len(), 2, "{value}");
            value["text"].as_str().unwrap()
        })
        .collect()
}

fn discover(scope: u64) -> Value {
    let directory = ok(abi::registry(
        scope,
        "QueryHandlers",
        Some(&json!({
            "params":{"view":"full","scope":"business","domain":"engines"}
        })),
    )
    .unwrap());
    let handlers = directory["handlers"].as_array().unwrap();
    assert_eq!(handlers.len(), 29);
    for business in [
        "text",
        "audio",
        "image",
        "video",
        "multimodal-vector",
        "multimodal-language",
        "inference",
    ] {
        for interaction in ["ordinary", "session"] {
            for delivery in ["single", "stream"] {
                let route = format!("engines.{business}-{interaction}-{delivery}");
                let row = handlers.iter().find(|row| row["target"] == route).unwrap();
                let message = &row["contract"]["messages"][0];
                assert_eq!(message["message_type"], "Infer");
                assert_eq!(message["interaction_mode"], interaction);
                assert_eq!(message["result_mode"], delivery);
                assert_eq!(message.get("chunk_schema").is_some(), delivery == "stream");
                let models = message["x-atelier-engines"]["model_catalog"]
                    .as_array()
                    .unwrap();
                if business == "text" {
                    assert_eq!(models[0]["model"], QWEN);
                } else if business == "audio" && interaction == "ordinary" {
                    assert_eq!(models[0]["model"], WHISPER);
                    assert_eq!(
                        models[0]["capabilities"][0]["conditions"]["audio"]["sample_rate_hz"],
                        16000
                    );
                } else {
                    assert!(models.is_empty(), "{route}: {models:?}");
                }
            }
        }
    }
    assert!(
        handlers
            .iter()
            .any(|row| row["target"] == "engines.cancel-queued"
                && row["contract"]["messages"][0]["message_type"] == "CancelQueued")
    );
    json!({"registered":handlers.len()})
}

fn publish(scope: u64, name: &str, bytes: &[u8]) -> Value {
    let staging = ok(abi::new_staging_file(scope).unwrap());
    let staging = staging.as_str().unwrap();
    fs::write(staging, bytes).unwrap();
    let object = ok(abi::put_object(scope, name, staging).unwrap());
    assert_eq!(
        object["access_path"],
        format!("objects/issue5_probe/{name}")
    );
    assert_eq!(object["size"], bytes.len());
    object
}

fn recognize(scope: u64, waveform_path: &str) -> (String, String) {
    let waveform = publish(scope, "speech.wav", &fs::read(waveform_path).unwrap());
    let audio = json!({"intent":"understand","input":{"audio":waveform,"prompt":"Transcribe this English speech accurately."}});
    let single = ok(infer(scope, AUDIO, WHISPER, audio.clone()));
    let data = &single["data"];
    let transcript = data["text"].as_str().unwrap().to_owned();
    assert!(transcript.to_lowercase().contains("ask not"), "{data}");
    let stream = ok(call(
        scope,
        AUDIO_STREAM,
        "Infer",
        json!({"model":WHISPER}),
        audio.clone(),
        Value::Null,
        Some(chunk),
    ));
    let segments = std::mem::take(&mut ACTIVITY.0.lock().unwrap().chunks);
    assert_eq!(stream["data"]["segment_count"], segments.len());
    assert!(stream["data"].get("text").is_none());
    assert_eq!(
        Value::Array(
            segments
                .into_iter()
                .map(|value| {
                    assert_eq!(value["kind"], "transcript_segment");
                    assert_eq!(value.as_object().unwrap().len(), 2);
                    value["segment"].clone()
                })
                .collect()
        ),
        data["segments"]
    );
    asset_error(
        open(scope, "engines.audio-session-single", WHISPER, audio, None),
        "capability_unsupported",
    );
    (
        transcript,
        single["message_id"].as_str().unwrap().to_owned(),
    )
}

fn cancellation(scope: u64, id: &str) -> bool {
    let reply = ok(call(
        scope,
        "engines.cancel-queued",
        "CancelQueued",
        json!({"message_id":id}),
        json!({}),
        Value::Null,
        None,
    ));
    reply["data"]["cancelled"].as_bool().unwrap()
}

fn cancel_waiting(scope: u64, session_id: &str) -> (String, String) {
    record(|state| {
        state.receipts.clear();
        state.done = None;
    });
    let operation = ok(abi::begin(
        scope,
        TEXT,
        "Infer",
        Some(&json!({"params":{"model":QWEN},
        "data":text(json!("This ordinary request must wait for the standard GPU slots.")),
        "timeout_ms":15000})),
        None,
        Some(done),
    )
    .unwrap());
    let id = wait(|state| {
        state
            .receipts
            .iter()
            .find(|r| r["target"] == TEXT && r["status"] == "sent")
            .map(|r| r["message_id"].as_str().unwrap().to_owned())
    });
    assert!(!cancellation(scope, &operation.to_string()));
    let until = Instant::now() + Duration::from_secs(6);
    while !cancellation(scope, &id) {
        assert!(
            Instant::now() < until,
            "message {id} never entered the engines queue"
        );
        thread::sleep(Duration::from_millis(30));
    }
    let terminal = wait(|state| state.done.clone());
    assert_eq!(terminal["error"]["message_id"], id);
    asset_error(terminal, "queued_cancelled");
    assert!(!cancellation(scope, &id));
    let reply = ok(turn(
        scope,
        SESSION,
        session_id,
        text(json!(FOLLOWUP)),
        None,
    ));
    let answer = reply["data"]["text"].as_str().unwrap().to_owned();
    assert!(answer.to_lowercase().contains("mango"), "{reply}");
    (id, answer)
}

fn sessions(scope: u64) -> Value {
    let mut result = json!({});
    for (route, secret, stream) in [(SESSION, "mango", false), (SESSION_STREAM, "violet", true)] {
        let consumer = stream.then_some(chunk as abi::Callback);
        let response = ok(open(
            scope,
            route,
            QWEN,
            text(json!(format!(
                "Remember this secret word: {secret}. Reply with OK only."
            ))),
            consumer,
        ));
        let id = response["data"]["session_id"].as_str().unwrap();
        wait(|state| {
            state
                .events
                .iter()
                .any(|event| event["event_type"] == "SessionCreated" && event["object"]["id"] == id)
                .then_some(())
        });
        if stream {
            assert!(
                assert_stream_text(&response["data"]["result"])
                    .to_lowercase()
                    .contains("ok")
            );
        } else {
            let invalid = call(
                scope,
                route,
                "Infer",
                json!({"model":QWEN}),
                text(json!(FOLLOWUP)),
                json!({"operation":"call","session_id":id}),
                None,
            );
            asset_error(invalid, "session_binding_invalid");
            asset_error(
                turn(scope, route, id, text(json!(" word".repeat(800))), None),
                "context_capacity_exceeded",
            );
            let (cancelled, answer) = cancel_waiting(scope, id);
            result["queued_cancelled"] = json!(cancelled);
            result[secret] = json!({"session_id":id,"answer":answer});
            close(scope, route, id);
            continue;
        }
        let answer = ok(turn(scope, route, id, text(json!(FOLLOWUP)), consumer));
        let answer = assert_stream_text(&answer["data"]);
        assert!(answer.to_lowercase().contains(secret), "{route}: {answer}");
        result[secret] = json!({"session_id":id,"answer":answer});
        close(scope, route, id);
    }
    result
}

fn active_stream_cancel(scope: u64) -> Value {
    record(|state| {
        state.receipts.clear();
        state.done = None;
        state.held = false;
        state.release = false;
    });
    let op = ok(abi::begin(scope, TEXT_STREAM, "Infer", Some(&json!({"params":{"model":QWEN},
        "data":text(json!("Count aloud in English, starting at number one.")), "timeout_ms":15000
    })), Some(hold_chunk), Some(done)).unwrap()).as_u64().unwrap();
    wait(|state| state.held.then_some(()));
    let id = wait(|state| {
        state
            .receipts
            .iter()
            .find(|r| r["target"] == TEXT_STREAM && r["status"] == "sent")
            .map(|r| r["message_id"].as_str().unwrap().to_owned())
    });
    assert!(
        !cancellation(scope, &id),
        "already allocated request was cancellable as queued"
    );
    assert_eq!(ok(abi::cancel(scope, op).unwrap()), true);
    record(|state| state.release = true);
    let terminal = wait(|state| state.done.clone());
    assert_eq!(
        terminal["error"]["status"], "invocation_abandoned",
        "{terminal}"
    );
    json!(id)
}

fn verify(scope: u64, waveform_path: &str) -> Value {
    let mut result = discover(scope);
    let prompt = publish(scope, "followup.txt", FOLLOWUP.as_bytes());
    let ordinary = ok(infer(scope, TEXT, QWEN, text(prompt)));
    let answer = ordinary["data"]["text"].as_str().unwrap();
    assert!(answer.to_lowercase().contains("unknown"), "{ordinary}");
    let ordinary_stream = ok(call(
        scope,
        TEXT_STREAM,
        "Infer",
        json!({"model":QWEN}),
        text(json!(FOLLOWUP)),
        Value::Null,
        Some(chunk),
    ));
    assert_eq!(assert_stream_text(&ordinary_stream["data"]), answer);
    result["isolated_answer"] = json!(answer);
    result["sessions"] = sessions(scope);
    result["active_stream_cancelled"] = active_stream_cancel(scope);
    let next = ok(infer(scope, TEXT, QWEN, text(json!(FOLLOWUP))));
    assert_eq!(next["data"]["text"], answer);
    let (transcript, audio_id) = recognize(scope, waveform_path);
    result["transcript"] = json!(transcript);
    asset_error(
        infer(scope, TEXT, "unconfigured-model", text(json!("Hello"))),
        "model_not_found",
    );
    asset_error(
        infer(
            scope,
            "engines.inference-ordinary-single",
            QWEN,
            json!({"capability":"unbound","input":{}}),
        ),
        "capability_unsupported",
    );
    asset_error(
        infer(
            scope,
            "engines.image-ordinary-single",
            QWEN,
            json!({"intent":"generate","input":{"prompt":"A green circle"}}),
        ),
        "capability_unsupported",
    );
    let invalid = call(
        scope,
        TEXT,
        "Infer",
        json!({"model":QWEN,"device":"CUDA0"}),
        text(json!("Hello")),
        Value::Null,
        None,
    );
    assert_eq!(invalid["error"]["status"], "contract_invalid", "{invalid}");
    assert!(!cancellation(scope, "missing-message"));

    let live_progress = wait(|state| {
        state
            .logs
            .iter()
            .find(|log| {
                log["message"] == "Native inference"
                    && log["causal"]["message_id"] == audio_id
                    && log["state"] == "running"
                    && log["frac"].is_number()
            })
            .cloned()
    });
    let history = ok(abi::logger(
        scope,
        "QueryLogs",
        Some(&json!({"params":{"message_id":audio_id,"limit":100}})),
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
            && log["state"] == "completed"
            && log["causal"]["event"] == "progress_terminal"),
        "{history}"
    );
    result["native_progress"] = live_progress;
    result
}

abi::callback!(start, |scope, _| {
    ok(abi::events(scope, "SubscribeDomainEvents", None)?);
    ok(abi::logger(
        scope,
        "SubscribeLogs",
        Some(&json!({"params":{"source_domain":"engines"}})),
    )?);
    Ok(None)
});

#[cfg(feature = "audio-cpp")]
fn native_log_acceptance(scope: u64, waveform: &str, stereo: &str) -> Value {
    let _global = ok(abi::log(
        CLIENT.load(std::sync::atomic::Ordering::Relaxed),
        "warn",
        "issue30-global-client-scope-check",
        None,
    )
    .unwrap());

    let speech = publish(
        scope,
        "log-acceptance-speech.wav",
        &fs::read(waveform).unwrap(),
    );
    let separation = publish(
        scope,
        "log-acceptance-stereo.wav",
        &fs::read(stereo).unwrap(),
    );
    let speech = json!({"intent":"understand","input":{"audio":speech,"prompt":"Transcribe this English speech accurately."}});
    let separation = json!({"capability":"audio-separation","input":{"audio":separation}});
    let requests = || {
        [
            (TEXT, QWEN, text(json!("Return only the number 4."))),
            (AUDIO, WHISPER, speech.clone()),
            (
                "engines.inference-ordinary-single",
                "htdemucs/955717e8-q8_0",
                separation.clone(),
            ),
        ]
    };
    let normal: Vec<_> = requests()
        .into_iter()
        .map(|(route, model, data)| ok(infer(scope, route, model, data)))
        .collect();
    let barrier = std::sync::Barrier::new(3);
    let concurrent = thread::scope(|thread_scope| {
        // All requests use the same real parent callback, but each receives its
        // own Kernel message scope in engines. Never fabricate child IDs.
        let barrier = &barrier;
        let jobs = requests().map(|(route, model, data)| {
            thread_scope.spawn(move || {
                barrier.wait();
                ok(infer(scope, route, model, data))
            })
        });
        jobs.map(|job| job.join().unwrap())
    });
    for batch in [&normal[..], &concurrent[..]] {
        assert!(
            batch[1]["data"]["text"]
                .as_str()
                .unwrap()
                .to_lowercase()
                .contains("ask not")
        );
        let unique = batch
            .iter()
            .map(|receipt| receipt["message_id"].as_str().unwrap())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(unique.len(), 3);
    }
    json!({"normal":normal,"concurrent":concurrent})
}

abi::callback!(exercise, |scope, value: Value| {
    #[cfg(feature = "audio-cpp")]
    if value["data"]["wespeaker_manifest"].is_string() {
        return Ok(Some(abi::ok(&wespeaker::verify(scope, &value["data"]))?));
    }
    #[cfg(feature = "audio-cpp")]
    if value["data"]["nemotron_manifest"].is_string() {
        return Ok(Some(abi::ok(&nemotron::verify(scope, &value["data"]))?));
    }
    if value["data"]["shas_manifest"].is_string() {
        return Ok(Some(abi::ok(&shas::verify(scope, &value["data"]))?));
    }
    if value["data"]["overlap_manifest"].is_string() {
        return Ok(Some(abi::ok(&overlap::verify(scope, &value["data"]))?));
    }
    if value["data"]["beats_manifest"].is_string() {
        return Ok(Some(abi::ok(&beats::verify(scope, &value["data"]))?));
    }
    let waveform = value["data"]["waveform"].as_str().unwrap();
    #[cfg(feature = "audio-cpp")]
    if let Some(emotion) = value["data"]["tts_emotion_reference"].as_str() {
        let mode = value["data"]["tts_test"].as_str().unwrap_or("full");
        return Ok(Some(abi::ok(&indextts::verify(
            scope, waveform, emotion, mode,
        ))?));
    }

    #[cfg(feature = "audio-cpp")]
    if let Some(stereo) = value["data"]["mossformer_stereo"].as_str() {
        return Ok(Some(abi::ok(&mossformer::verify(
            scope,
            waveform,
            stereo,
            value["data"]["mossformer_wrong_rate"].as_str().unwrap(),
        ))?));
    }

    if value["data"]["native_log_failures"] == true {
        let speech = publish(
            scope,
            "log-failure-speech.wav",
            &fs::read(waveform).unwrap(),
        );
        let qwen = infer(scope, TEXT, QWEN, text(json!("Hello")));
        let whisper = infer(
            scope,
            AUDIO,
            WHISPER,
            json!({"intent":"understand","input":{"audio":speech,"prompt":"Transcribe."}}),
        );
        asset_error(qwen.clone(), "asset_execution_failed");
        asset_error(whisper.clone(), "asset_execution_failed");
        return Ok(Some(abi::ok(&json!({"qwen":qwen,"whisper":whisper}))?));
    }

    #[cfg(feature = "audio-cpp")]
    if let Some(stereo) = value["data"]["native_log_stereo"].as_str() {
        return Ok(Some(abi::ok(&native_log_acceptance(
            scope, waveform, stereo,
        ))?));
    }

    #[cfg(feature = "audio-cpp")]
    if let Some(mono) = value["data"]["htdemucs_mono_waveform"].as_str() {
        let mode = value["data"]["htdemucs_test"].as_str();
        return Ok(Some(abi::ok(&htdemucs::verify(
            scope, waveform, mono, mode,
        ))?));
    }
    let result = match (
        value["data"]["mandarin_waveform"].as_str(),
        value["data"]["stop_waveform"].as_str(),
    ) {
        (Some(mandarin), Some(stop)) => whisper_large_v3::verify(scope, waveform, mandarin, stop),
        _ => verify(scope, waveform),
    };
    Ok(Some(abi::ok(&result)?))
});

fn main() -> Result<(), abi::Error> {
    let handle = ok(abi::open(&json!({"abi":2,"domain":"issue5_probe"}))?)
        .as_u64()
        .unwrap();
    CLIENT.store(handle, std::sync::atomic::Ordering::Relaxed);
    ok(abi::handler(
        handle,
        &json!({"name":"verify","purpose":"Run requested real Kernel acceptance",
        "version":1,"messages":[{"message_type":"Verify","params_schema":{"const":{}},
        "data_schema":{"type":"object","required":["waveform"],"properties":{"waveform":{"type":"string"},"mandarin_waveform":{"type":"string"},"stop_waveform":{"type":"string"},"htdemucs_mono_waveform":{"type":"string"},"native_log_stereo":{"type":"string"},"native_log_failures":{"type":"boolean"},"mossformer_stereo":{"type":"string"},"mossformer_wrong_rate":{"type":"string"},"tts_emotion_reference":{"type":"string"},"tts_test":{"enum":["full","single","stream","cancel","profiles"]},"htdemucs_test":{"enum":["pressure","non_resource_error","parallel","gpu_load_observation","gpu_load_records"]}},"dependentRequired":{"mandarin_waveform":["stop_waveform"],"stop_waveform":["mandarin_waveform"]}},
        "result_schema":{"type":"object"},"example":{"params":{},"data":{"waveform":"/fixtures/jfk.wav"},"result":{}}}]}),
        Some(exercise),
    )?);
    ok(abi::on(handle, "receipt", Some(receipt))?);
    ok(abi::on(handle, "domain_event", Some(event))?);
    ok(abi::on(handle, "log", Some(log))?);
    let result = abi::run(handle, None, Some(start), None);
    ok(abi::close(handle)?);
    ok(result?);
    Ok(())
}
