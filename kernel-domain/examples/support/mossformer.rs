use super::*;
const MODEL: &str = "mossformer2/ss-16k-f32";
const ROUTE: &str = "engines.inference-ordinary-single";

pub(super) fn verify(scope: u64, mono: &str, stereo: &str, wrong_rate: &str) -> Value {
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
    for handler in handlers {
        let route = &handler["target"];
        let catalog = &handler["contract"]["messages"][0]["x-atelier-engines"]["model_catalog"];
        assert_eq!(catalog.to_string().contains(MODEL), route == ROUTE);
    }
    let audio = publish(scope, "mossformer-mono.wav", &fs::read(mono).unwrap());
    let stereo = publish(scope, "mossformer-stereo.wav", &fs::read(stereo).unwrap());
    let incorrect = publish(
        scope,
        "mossformer-wrong-rate.wav",
        &fs::read(wrong_rate).unwrap(),
    );
    let input = |file| json!({"capability":"audio-separation","input":{"audio":file}});
    let params = json!({"model":MODEL});
    let execute = |data| {
        let now = Instant::now();
        let receipt = ok(abi::request(
            scope,
            ROUTE,
            "Infer",
            Some(&json!({"params":params,"data":data,"timeout_ms":120000})),
            None,
        )
        .unwrap());
        let stems =
            htdemucs::inspect_separated(&receipt["data"], 16000, 1, &["speaker_1", "speaker_2"]);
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
        assert!(!cancellation(scope, id));
        json!({"message_id":id,"stems":stems,"elapsed_ms":now.elapsed().as_millis(),"logs":logs})
    };
    let single = execute(input(audio.clone()));
    let dual = execute(input(stereo));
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
    json!({"mono":single,"stereo":dual,"unsupported_modes":3,"wrong_sample_rate_rejected":true})
}
