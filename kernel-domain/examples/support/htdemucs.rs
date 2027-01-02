use super::*;
use std::collections::BTreeSet;

const MODEL: &str = "htdemucs/955717e8-q8_0";
const CAPABILITY: &str = "audio-separation";
const SINGLE: &str = "engines.inference-ordinary-single";

abi::callback!(separated, |_, reply| {
    record(|state| state.separation = Some(reply));
    Ok(None)
});

pub(super) fn verify(scope: u64, stereo_path: &str, mono_path: &str) -> Value {
    let directory = ok(abi::registry(
        scope,
        "QueryHandlers",
        Some(&json!({
            "params":{"scope":"business","domain":"engines","view":"full"}
        })),
    )
    .unwrap());
    let rows = directory["handlers"].as_array().unwrap();
    assert_eq!(rows.len(), 29);
    for row in rows {
        let descriptor = &row["contract"]["messages"][0];
        let contains_model = descriptor["x-atelier-engines"]["model_catalog"]
            .to_string()
            .contains(MODEL);
        assert_eq!(contains_model, row["target"] == SINGLE);
        if contains_model {
            assert!(
                descriptor["data_schema"]
                    .to_string()
                    .contains("x-atelier-c4")
            );
            assert!(
                descriptor["result_schema"]
                    .to_string()
                    .contains("x-atelier-c4")
            );
        }
    }
    let stereo_file = publish(
        scope,
        "htdemucs-stereo.wav",
        &fs::read(stereo_path).unwrap(),
    );
    let mono_file = publish(scope, "htdemucs-mono.wav", &fs::read(mono_path).unwrap());
    let stereo = json!({"capability":CAPABILITY,"input":{"audio":stereo_file}});
    let mono = json!({"capability":CAPABILITY,"input":{"audio":mono_file}});
    for (route, session, consumer) in [
        (
            "engines.inference-ordinary-stream",
            Value::Null,
            Some(chunk as abi::Callback),
        ),
        (
            "engines.inference-session-single",
            json!({"operation":"open"}),
            None,
        ),
        (
            "engines.inference-session-stream",
            json!({"operation":"open"}),
            Some(chunk as abi::Callback),
        ),
    ] {
        asset_error(
            call(
                scope,
                route,
                "Infer",
                json!({"model":MODEL}),
                stereo.clone(),
                session,
                consumer,
            ),
            "capability_unsupported",
        );
    }
    let invalid = infer(
        scope,
        SINGLE,
        MODEL,
        json!({"capability":CAPABILITY,"input":{"audio":"htdemucs-stereo.wav"}}),
    );
    assert_eq!(invalid["error"]["status"], "contract_invalid", "{invalid}");

    let started = Instant::now();
    let first = ok(abi::request(
        scope,
        SINGLE,
        "Infer",
        Some(&json!({
            "params":{"model":MODEL},"data":stereo,"timeout_ms":60000
        })),
        None,
    )
    .unwrap());
    let stereo_ms = started.elapsed().as_millis();
    let stereo_stems = inspect_outputs(&first["data"], 2);
    resource_logs(scope, first["message_id"].as_str().unwrap());

    record(|state| {
        state.receipts.clear();
        state.done = None;
        state.separation = None;
    });
    let started = Instant::now();
    let active = ok(abi::begin(
        scope,
        SINGLE,
        "Infer",
        Some(&json!({
            "params":{"model":MODEL},"data":mono,"timeout_ms":60000
        })),
        None,
        Some(separated),
    )
    .unwrap());
    let active_id = sent_ids(1).remove(0);
    let queued = ok(abi::begin(
        scope,
        SINGLE,
        "Infer",
        Some(&json!({
            "params":{"model":MODEL},"data":mono,"timeout_ms":60000
        })),
        None,
        Some(done),
    )
    .unwrap());
    let queued_id = sent_ids(2).remove(1);
    assert!(!cancellation(scope, &queued.to_string()));
    let deadline = Instant::now() + Duration::from_secs(3);
    while !cancellation(scope, &queued_id) {
        assert!(
            Instant::now() < deadline,
            "message {queued_id} could not be cancelled in the queue"
        );
        thread::sleep(Duration::from_millis(15));
    }
    let cancelled = wait(|state| state.done.clone());
    assert_eq!(cancelled["error"]["message_id"], queued_id);
    asset_error(cancelled, "queued_cancelled");
    assert!(!cancellation(scope, &queued_id));

    wait(|state| {
        state
            .logs
            .iter()
            .any(|row| {
                row["message"] == "Native engine resources allocated"
                    && row["causal"]["message_id"] == active_id
            })
            .then_some(())
    });
    assert!(!cancellation(scope, &active_id));
    let second = ok(wait_for(Duration::from_secs(60), |state| {
        state.separation.clone()
    }));
    let mono_ms = started.elapsed().as_millis();
    resource_logs(scope, &active_id);
    let mono_stems = inspect_outputs(&second["data"], 1);
    assert_ne!(first["message_id"], second["message_id"]);
    assert_ne!(
        stereo_stems[0]["file"]["access_path"],
        mono_stems[0]["file"]["access_path"]
    );
    json!({
        "registered":rows.len(), "stereo":{"message_id":first["message_id"],"elapsed_ms":stereo_ms,"stems":stereo_stems},
        "mono":{"message_id":active_id,"elapsed_ms":mono_ms,"stems":mono_stems},
        "queued_cancelled":queued_id,"active_operation":active,"active_cancellation":false
    })
}

fn sent_ids(count: usize) -> Vec<String> {
    wait(|state| {
        let ids: Vec<_> = state
            .receipts
            .iter()
            .filter(|r| r["target"] == SINGLE && r["status"] == "sent")
            .map(|r| r["message_id"].as_str().unwrap().to_owned())
            .collect();
        (ids.len() >= count).then_some(ids)
    })
}

fn resource_logs(scope: u64, id: &str) {
    let history = ok(abi::logger(
        scope,
        "QueryLogs",
        Some(&json!({"params":{"message_id":id,"limit":100}})),
    )
    .unwrap());
    let logs = history["logs"].as_array().unwrap();
    for message in [
        "Native engine resources allocated",
        "Native engine request settled",
    ] {
        assert!(
            logs.iter().any(|log| log["message"] == message),
            "{history}"
        );
    }
    assert!(
        logs.iter().all(|log| log["message"] != "Native inference"),
        "{history}"
    );
}

fn inspect_outputs(data: &Value, channels: u16) -> Vec<Value> {
    assert_eq!(data["capability"], CAPABILITY);
    let stems = data["result"]["stems"].as_array().unwrap();
    let mut names = BTreeSet::new();
    for stem in stems {
        names.insert(stem["stem"].as_str().unwrap());
        let file = &stem["file"];
        assert_eq!(file["owner"], "engines");
        assert_eq!(file["file_type"], "audio/wav");
        assert!(file["created_at"].is_u64() && file["updated_at"].is_u64());
        let path = file["access_path"].as_str().unwrap();
        assert_eq!(
            path,
            format!("objects/engines/{}", file["virtual_path"].as_str().unwrap())
        );
        let bytes = fs::read(path).unwrap();
        assert_eq!(file["size"], bytes.len());
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..16], b"WAVEfmt ");
        assert_eq!(&bytes[20..22], &3u16.to_le_bytes());
        assert_eq!(&bytes[22..24], &channels.to_le_bytes());
        assert_eq!(&bytes[24..28], &44100u32.to_le_bytes());
        assert_eq!(&bytes[48..52], b"data");
        let frames = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
        assert_eq!(
            bytes.len() - 56,
            frames as usize * usize::from(channels) * 4
        );
        assert!(bytes[56..].chunks_exact(4).any(|sample| {
            let value = f32::from_le_bytes(sample.try_into().unwrap());
            value.is_finite() && value.abs() > 0.0
        }));
        assert_eq!(stem["mime_type"], "audio/wav");
        assert_eq!(stem["channels"], channels);
        assert_eq!(stem["sample_rate_hz"], 44100);
        assert_eq!(stem["duration_ms"], frames * 1000 / 44100);
    }
    assert_eq!(stems.len(), 4);
    assert_eq!(names, BTreeSet::from(["drums", "bass", "other", "vocals"]));
    stems.clone()
}
