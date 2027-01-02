use super::*;
use std::collections::BTreeSet;

const MODEL: &str = "htdemucs/955717e8-q8_0";
const CAPABILITY: &str = "audio-separation";
const SINGLE: &str = "engines.inference-ordinary-single";
const LOAD_CHECK: &str = "Native GPU load checked ";

abi::callback!(separated, |_, reply| {
    record(|state| state.separation = Some(reply));
    Ok(None)
});

pub(super) fn verify(scope: u64, stereo_path: &str, mono_path: &str, mode: Option<&str>) -> Value {
    if mode == Some("gpu_load_records") {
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
    match mode {
        Some("gpu_load_observation") => {
            let result = ok(abi::request(
                scope,
                SINGLE,
                "Infer",
                Some(&json!({
                    "params":{"model":MODEL},"data":stereo,"timeout_ms":60000
                })),
                None,
            )
            .unwrap());
            return json!({
                "stems":inspect_outputs(&result["data"], 2),
                "checks":resource_logs(scope, result["message_id"].as_str().unwrap()),
            });
        }
        Some("pressure") => return rejected_load(scope, mono),
        Some("parallel") => return parallel(scope, stereo, mono),
        Some("non_resource_error") => {
            let result = infer(scope, SINGLE, MODEL, mono);
            asset_error(result.clone(), "asset_execution_failed");
            return result;
        }
        _ => {}
    }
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
    let first_check = resource_logs(scope, first["message_id"].as_str().unwrap());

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
    let second_check = resource_logs(scope, &active_id);
    if let (Some(first), Some(second)) = (&first_check, &second_check) {
        assert_eq!(first["admitted"], true);
        assert_eq!(second["admitted"], true);
        assert!(first["predicted_bytes"].is_null());
        if first["physical_id"] == second["physical_id"] {
            assert!(
                first["observed_bytes"]
                    .as_u64()
                    .is_some_and(|value| value > 0),
                "{first}"
            );
            assert_eq!(second["predicted_bytes"], first["observed_bytes"]);
        }
    }
    let mono_stems = inspect_outputs(&second["data"], 1);
    assert_ne!(first["message_id"], second["message_id"]);
    assert_ne!(
        stereo_stems[0]["file"]["access_path"],
        mono_stems[0]["file"]["access_path"]
    );
    json!({
        "registered":rows.len(), "stereo":{"message_id":first["message_id"],"elapsed_ms":stereo_ms,"stems":stereo_stems},
        "mono":{"message_id":active_id,"elapsed_ms":mono_ms,"stems":mono_stems},
        "queued_cancelled":queued_id,"active_operation":active,"active_cancellation":false,
        "gpu_checks":[first_check, second_check]
    })
}

fn begin_separation(scope: u64, input: Value, finished: abi::Callback) {
    ok(abi::begin(
        scope,
        SINGLE,
        "Infer",
        Some(&json!({
            "params":{"model":MODEL},"data":input,"timeout_ms":60000
        })),
        None,
        Some(finished),
    )
    .unwrap());
}

fn rejected_load(scope: u64, mono: Value) -> Value {
    record(|state| {
        state.receipts.clear();
        state.done = None;
    });
    begin_separation(scope, mono, done);
    let id = sent_ids(1).remove(0);
    let observation = wait(|state| {
        state
            .logs
            .iter()
            .find(|row| gpu_check(row).is_some() && row["causal"]["message_id"] == id)
            .cloned()
    });
    let facts = gpu_check(&observation).unwrap();
    assert_eq!(facts["admitted"], false, "{facts}");
    // Keep the pressure in place across more than one dispatcher refresh.
    thread::sleep(Duration::from_millis(650));
    let deadline = Instant::now() + Duration::from_secs(3);
    while !cancellation(scope, &id) {
        assert!(
            Instant::now() < deadline,
            "unadmitted load did not return to the queue: {observation}"
        );
        thread::sleep(Duration::from_millis(15));
    }
    let reply = wait(|state| state.done.clone());
    asset_error(reply, "queued_cancelled");
    assert!(!cancellation(scope, &id));
    let checks = resource_history(scope, &id);
    assert_eq!(
        checks.iter().filter(|row| gpu_check(row).is_some()).count(),
        1
    );
    assert!(
        checks
            .iter()
            .all(|row| row["message"] != "Native engine resources allocated")
    );
    json!({"queued_cancelled":id,"gpu_check":facts})
}

fn parallel(scope: u64, stereo: Value, mono: Value) -> Value {
    record(|state| {
        state.receipts.clear();
        state.done = None;
        state.separation = None;
    });
    begin_separation(scope, stereo, separated);
    begin_separation(scope, mono, done);
    let first = ok(wait_for(Duration::from_secs(65), |state| {
        state.separation.clone()
    }));
    let second = ok(wait_for(Duration::from_secs(65), |state| {
        state.done.clone()
    }));
    let first_id = first["message_id"].as_str().unwrap();
    let second_id = second["message_id"].as_str().unwrap();
    let order = wait(|state| {
        let rows: Vec<_> = state
            .logs
            .iter()
            .filter(|row| {
                (row["causal"]["message_id"] == first_id
                    || row["causal"]["message_id"] == second_id)
                    && matches!(
                        row["message"].as_str(),
                        Some("Native engine resources allocated" | "Native engine request settled")
                    )
            })
            .cloned()
            .collect();
        (rows.len() == 4).then_some(rows)
    });
    assert!(
        order[..2]
            .iter()
            .all(|log| log["message"] == "Native engine resources allocated"),
        "{order:?}"
    );
    let checks = [
        resource_logs(scope, first_id).unwrap(),
        resource_logs(scope, second_id).unwrap(),
    ];
    assert_eq!(checks[0]["physical_id"], checks[1]["physical_id"]);
    assert!(checks.iter().all(|check| check["admitted"] == true));
    assert!(
        checks
            .iter()
            .any(|check| check["predicted_bytes"].is_null())
    );
    json!({"gpu_checks":checks,
        "order":order,"stereo":inspect_outputs(&first["data"],2),"mono":inspect_outputs(&second["data"],1)})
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

fn resource_history(scope: u64, id: &str) -> Vec<Value> {
    let history = ok(abi::logger(
        scope,
        "QueryLogs",
        Some(&json!({"params":{"message_id":id,"limit":100}})),
    )
    .unwrap());
    history["logs"].as_array().unwrap().clone()
}

fn resource_logs(scope: u64, id: &str) -> Option<Value> {
    let logs = resource_history(scope, id);
    for message in [
        "Native engine resources allocated",
        "Native engine request settled",
    ] {
        assert!(logs.iter().any(|log| log["message"] == message), "{logs:?}");
    }
    assert!(
        logs.iter().all(|log| log["message"] != "Native inference"),
        "{logs:?}"
    );
    logs.iter().find_map(gpu_check)
}

fn gpu_check(log: &Value) -> Option<Value> {
    let payload = log["message"].as_str()?.strip_prefix(LOAD_CHECK)?;
    Some(serde_json::from_str(payload).expect("native GPU admission facts"))
}

fn inspect_outputs(data: &Value, channels: u16) -> Vec<Value> {
    inspect_separated(data, 44100, channels, &["drums", "bass", "other", "vocals"])
}

pub(super) fn inspect_separated(
    data: &Value,
    rate: u32,
    channels: u16,
    expected: &[&str],
) -> Vec<Value> {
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
        assert_eq!(&bytes[24..28], &rate.to_le_bytes());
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
        assert_eq!(stem["sample_rate_hz"], rate);
        assert_eq!(stem["duration_ms"], frames * 1000 / rate);
    }
    assert_eq!(stems.len(), expected.len());
    assert_eq!(names, expected.iter().copied().collect());
    stems.clone()
}
