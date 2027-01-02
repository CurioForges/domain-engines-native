use super::*;
const MODEL: &str = "shas/multilingual-xls-r-300m-f32";
const ROUTE: &str = "engines.inference-ordinary-single";
pub(super) fn verify(scope: u64, data: &Value) -> Value {
    let manifest: Value =
        serde_json::from_slice(&fs::read(data["shas_manifest"].as_str().unwrap()).unwrap())
            .unwrap();
    let directory = ok(abi::registry(
        scope,
        "QueryHandlers",
        Some(&json!({"params":{"view":"full","scope":"business","domain":"engines"}})),
    )
    .unwrap());
    let handlers = directory["handlers"].as_array().unwrap();
    assert_eq!(handlers.len(), 29);
    for handler in handlers {
        let catalog = &handler["contract"]["messages"][0]["x-atelier-engines"]["model_catalog"];
        assert_eq!(
            catalog.to_string().contains(MODEL),
            handler["target"] == ROUTE
        );
    }
    let input = |file| json!({"capability":"speech-segmentation","input":{"audio":file}});
    let params = json!({"model":MODEL});
    let mut results = Vec::new();
    let mut audio = None;
    for row in manifest["samples"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let file = publish(
            scope,
            &format!("{name}.wav"),
            &fs::read(row["path"].as_str().unwrap()).unwrap(),
        );
        if audio.is_none() {
            audio = Some(file.clone());
        }
        let now = Instant::now();
        let receipt = ok(abi::request(
            scope,
            ROUTE,
            "Infer",
            Some(&json!({"params":params,"data":input(file),"timeout_ms":600000})),
            None,
        )
        .unwrap());
        assert_eq!(receipt["data"]["capability"], "speech-segmentation");
        let output = &receipt["data"]["result"];
        let intervals = output["segments"].as_array().unwrap();
        let expected = row["expected"]["segments"].as_array().unwrap();
        assert_eq!(
            intervals.len(),
            expected.len(),
            "{name}: {output} expected {expected:?}"
        );
        let mut diff = 0.0f64;
        for (a, b) in intervals.iter().zip(expected) {
            for j in 0..2 {
                diff = diff.max((a[j].as_f64().unwrap() - b[j].as_f64().unwrap()).abs());
            }
        }
        assert!(
            diff < 0.000001,
            "{name} {diff}: {output} expected {expected:?}"
        );
        let id = receipt["message_id"].as_str().unwrap();
        // Logger persistence is asynchronous. Observe the event without turning
        // its propagation time into an inference performance threshold.
        let log_wait = Instant::now();
        let logs = loop {
            let logs = ok(abi::logger(
                scope,
                "QueryLogs",
                Some(&json!({"params":{"message_id":id,"limit":2000}})),
            )
            .unwrap());
            if logs["logs"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["message"] == "Native engine request settled")
            {
                break logs;
            }
            assert!(
                log_wait.elapsed() < Duration::from_secs(60),
                "settled event not observed; evidence watchdog, not infer latency"
            );
            std::thread::sleep(Duration::from_millis(25));
        };
        results.push(json!({"name":name,"message_id":id,"expected":row["expected"],"actual":output,"max_boundary_delta_sec":diff,"elapsed_ms":now.elapsed().as_millis(),"logs":logs}));
    }
    let audio = audio.unwrap();
    let bad = publish(
        scope,
        "shas-wrong-rate.wav",
        &fs::read(manifest["wrong_rate"].as_str().unwrap()).unwrap(),
    );
    asset_error(
        infer(scope, ROUTE, MODEL, input(bad)),
        "condition_unsupported",
    );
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
                params.clone(),
                input(audio.clone()),
                session,
                consumer,
            ),
            "capability_unsupported",
        );
    }
    record(|state| {
        state.receipts.clear();
        state.done = None;
    });
    let op = ok(abi::begin(
        scope,
        ROUTE,
        "Infer",
        Some(&json!({"params":params,"data":input(audio.clone()),"timeout_ms":600000})),
        None,
        Some(done),
    )
    .unwrap())
    .as_u64()
    .unwrap();
    let id = wait_for(Duration::from_secs(120), |state| {
        state
            .receipts
            .iter()
            .find(|r| r["target"] == ROUTE && r["status"] == "sent")
            .map(|r| r["message_id"].as_str().unwrap().to_owned())
    });
    assert_eq!(ok(abi::cancel(scope, op).unwrap()), true);
    let terminal = wait_for(Duration::from_secs(240), |state| state.done.clone());
    assert_eq!(terminal["error"]["status"], "invocation_abandoned");
    let recovery = infer(scope, ROUTE, MODEL, input(audio));
    assert!(recovery.get("ok").is_some(), "{recovery}");
    json!({"results":results,"unsupported_modes":3,"wrong_sample_rate_rejected":true,"cancellation":{"id":id,"terminal":terminal,"followup_succeeded":true}})
}
