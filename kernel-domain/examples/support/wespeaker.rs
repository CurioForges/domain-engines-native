use super::*;
const MODEL: &str = "wespeaker/voxceleb-resnet34-lm-f32";
const ROUTE: &str = "engines.inference-ordinary-single";
fn compare(value: &Value, reference: &Value) -> Value {
    let a = value.as_array().unwrap();
    let b = reference.as_array().unwrap();
    assert_eq!(a.len(), 256);
    assert_eq!(b.len(), 256);
    let (mut norm, mut dot, mut maxdiff) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let x = x.as_f64().unwrap();
        let y = y.as_f64().unwrap();
        assert!(x.is_finite());
        norm += x * x;
        dot += x * y;
        maxdiff = maxdiff.max((x - y).abs());
    }
    assert!((norm.sqrt() - 1.0).abs() < 1e-5, "norm={norm}");
    assert!(dot > 0.9999, "reference dot={dot}, maxdiff={maxdiff}");
    json!({"norm":norm.sqrt(),"reference_dot":dot,"maxdiff":maxdiff})
}
pub(super) fn verify(scope: u64, data: &Value) -> Value {
    let manifest: Value =
        serde_json::from_slice(&fs::read(data["wespeaker_manifest"].as_str().unwrap()).unwrap())
            .unwrap();
    let rows = manifest["samples"].as_array().unwrap();
    let directory = ok(abi::registry(
        scope,
        "QueryHandlers",
        Some(&json!({"params":{"view":"full","scope":"business","domain":"engines"}})),
    )
    .unwrap());
    let handlers = directory["handlers"].as_array().unwrap();
    assert_eq!(handlers.len(), 29);
    for h in handlers {
        let catalog = &h["contract"]["messages"][0]["x-atelier-engines"]["model_catalog"];
        assert_eq!(catalog.to_string().contains(MODEL), h["target"] == ROUTE);
    }
    let files: Vec<_> = rows
        .iter()
        .map(|row| {
            publish(
                scope,
                &format!("wespeaker-{}.wav", row["name"].as_str().unwrap()),
                &fs::read(row["path"].as_str().unwrap()).unwrap(),
            )
        })
        .collect();
    let input = |audio| json!({"capability":"speaker-embedding","input":{"audio":audio}});
    let invoke = |audio| {
        ok(abi::request(
            scope,
            ROUTE,
            "Infer",
            Some(&json!({"params":{"model":MODEL},"data":input(audio),"timeout_ms":300000})),
            None,
        )
        .unwrap())
    };
    let mut singles = Vec::new();
    for (f, row) in files.iter().zip(rows) {
        let now = Instant::now();
        let receipt = invoke(f.clone());
        let elapsed = now.elapsed().as_millis();
        let embedding = &receipt["data"]["result"]["embedding"];
        let facts = compare(embedding, &row["reference"]);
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
        singles.push(json!({"name":row["name"],"embedding":embedding,"facts":facts,"elapsed_ms":elapsed,"logs":logs}));
    }
    // A single admitted native execution handles all clips in supplied order.
    // Repeat a clip in a different position to verify stable batch ordering.
    let order = [2, 0, 1, 0];
    let now = Instant::now();
    let batch = invoke(json!(order.map(|i| files[i].clone())));
    let batch_ms = now.elapsed().as_millis();
    let outputs = batch["data"]["result"]["embeddings"].as_array().unwrap();
    assert_eq!(outputs.len(), order.len());
    for (i, out) in order.into_iter().zip(outputs) {
        compare(out, &rows[i]["reference"]);
        compare(out, &singles[i]["embedding"]);
    }
    assert_eq!(outputs[1], outputs[3]);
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
                input(files[0].clone()),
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
    let op=ok(abi::begin(scope,ROUTE,"Infer",Some(&json!({"params":{"model":MODEL},"data":input(json!(vec![files[1].clone();32])),"timeout_ms":300000})),None,Some(done)).unwrap()).as_u64().unwrap();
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
    let recovery = invoke(files[0].clone());
    compare(
        &recovery["data"]["result"]["embedding"],
        &rows[0]["reference"],
    );
    let profiles = ok(abi::storage(
        scope,
        "StorageQuery",
        Some(&json!({"params":{"domain":"engines","category":"gpu-initial-load-v1"}})),
    )
    .unwrap());
    json!({"singles":singles,"batch_elapsed_ms":batch_ms,"batch_order":order,"batch_output":outputs,"profiles":profiles,"unsupported_modes":3,"cancellation":{"id":id,"terminal":terminal,"followup_succeeded":true}})
}
