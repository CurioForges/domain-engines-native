use super::*;
const MODEL: &str = "beats/iter3-plus-as2m-cpt2-f32";
const ROUTE: &str = "engines.inference-ordinary-single";
const LABELS: [&str; 5] = ["speech", "singing", "choir", "rapping", "music"];

pub(super) fn verify(scope: u64, data: &Value) -> Value {
    let profiles = || {
        ok(abi::storage(
            scope,
            "StorageQuery",
            Some(&json!({"params":{"domain":"engines","category":"gpu-initial-load-v1"}})),
        )
        .unwrap())
    };
    if data["beats_test"] == "profiles" {
        return profiles();
    }
    let manifest: Value =
        serde_json::from_slice(&fs::read(data["beats_manifest"].as_str().unwrap()).unwrap())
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
    let input = |file| json!({"capability":"singing-detection","input":{"audio":file}});
    let params = json!({"model":MODEL});
    let mut results = Vec::new();
    let mut first = None;
    for row in manifest["samples"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let audio = publish(
            scope,
            name,
            &fs::read(row["path"].as_str().unwrap()).unwrap(),
        );
        first = first.or_else(|| Some(audio.clone()));
        let now = Instant::now();
        let receipt = ok(abi::request(
            scope,
            ROUTE,
            "Infer",
            Some(&json!({"params":params,"data":input(audio),"timeout_ms":300000})),
            None,
        )
        .unwrap());
        assert_eq!(receipt["data"]["capability"], "singing-detection");
        let output = &receipt["data"]["result"];
        assert_eq!(output.as_object().unwrap().len(), LABELS.len());
        let mut max_diff = 0.0f64;
        for label in LABELS {
            let actual = output[label].as_f64().unwrap();
            let expected = row["expected"][label].as_f64().unwrap();
            assert!((0.0..=1.0).contains(&actual));
            max_diff = max_diff.max((actual - expected).abs());
        }
        assert!(max_diff < 0.0001, "{name}: {max_diff}");
        let id = receipt["message_id"].as_str().unwrap();
        let logs = ok(abi::logger(
            scope,
            "QueryLogs",
            Some(&json!({"params":{"message_id":id,"limit":2000}})),
        )
        .unwrap());
        assert!(
            logs["logs"]
                .as_array()
                .unwrap()
                .iter()
                .any(|r| r["message"] == "Native engine request settled")
        );
        results.push(json!({"name":name,"message_id":id,"expected":row["expected"],"actual":output,"max_abs_difference":max_diff,"elapsed_ms":now.elapsed().as_millis(),"logs":logs}));
    }
    let audio = first.unwrap();
    let incorrect = publish(
        scope,
        "beats-wrong-rate.wav",
        &fs::read(manifest["wrong_rate"].as_str().unwrap()).unwrap(),
    );
    asset_error(
        infer(scope, ROUTE, MODEL, input(incorrect)),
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
    // Cancel a real ordinary invocation after its receipt tells us delivery occurred.
    record(|state| {
        state.receipts.clear();
        state.done = None;
    });
    let op = ok(abi::begin(
        scope,
        ROUTE,
        "Infer",
        Some(&json!({"params":params,"data":input(audio.clone()),"timeout_ms":300000})),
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
    let cancelled = ok(abi::cancel(scope, op).unwrap());
    let terminal = wait_for(Duration::from_secs(240), |state| state.done.clone());
    assert_eq!(cancelled, true);
    assert_eq!(terminal["error"]["status"], "invocation_abandoned");
    let recovery = infer(scope, ROUTE, MODEL, input(audio));
    assert!(recovery.get("ok").is_some(), "{recovery}");
    json!({"results":results,"profiles":profiles(),"unsupported_modes":3,"wrong_sample_rate_rejected":true,
        "cancellation":{"id":id,"terminal":terminal,"followup_succeeded":true}})
}
