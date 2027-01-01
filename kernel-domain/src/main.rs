use atelier_native_backends::{
    OffloadSplit,
    assets::{
        Business, Capability, Catalog, Delivery, Description, Route, Scheduler, Source,
        models::{LlamaPlacement, LlamaText, TextTemplate, WhisperAudio},
    },
    llama, whisper,
};
use serde::Deserialize;
use serde_json::json;
use std::{env, fs, path::PathBuf};

const MIB: u64 = 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Deployment {
    qwen: Option<Qwen>,
    whisper_tiny_en: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Qwen {
    gguf: PathBuf,
    #[serde(default)]
    cuda_cards: usize,
}

impl Deployment {
    fn catalog(self) -> Result<Catalog, atelier_native::Error> {
        let mut catalog = Catalog::default();
        if let Some(qwen) = self.qwen {
            let bytes = 1024 * MIB;
            let placement = if qwen.cuda_cards == 0 {
                LlamaPlacement::Cpu { bytes }
            } else {
                LlamaPlacement::Gpu {
                    driver: "CUDA".into(),
                    bytes_per_device: vec![bytes; qwen.cuda_cards],
                    split: (qwen.cuda_cards > 1).then_some(OffloadSplit::Layer),
                }
            };
            catalog.register(LlamaText {
                description: Description {
                    model: "qwen/0.5b-q4".into(),
                    revision: "Qwen2.5-0.5B-Instruct".into(),
                    weight_precision: "Q4_K_M".into(),
                    capabilities: [Delivery::Single, Delivery::Stream]
                        .into_iter()
                        .flat_map(|delivery| {
                            ["generate", "understand"]
                                .into_iter()
                                .map(move |intent| Capability {
                                    route: Route {
                                        business: Business::Text,
                                        delivery,
                                    },
                                    session: true,
                                    intent: Some(intent),
                                    conditions: (intent == "generate").then(
                                        || json!({"translation":"conditions.target_language"}),
                                    ),
                                    special: None,
                                })
                        })
                        .collect(),
                },
                source: Source::File(qwen.gguf),
                placement,
                model: llama::ModelOptions {
                    n_gpu_layers: (qwen.cuda_cards != 0).then_some(-1),
                    ..Default::default()
                },
                context: llama::ContextOptions {
                    n_ctx: Some(512),
                    n_batch: Some(128),
                    n_threads: Some(2),
                    ..Default::default()
                },
                max_output_tokens: 12,
                sampler: llama::Sampler::Greedy,
                template: TextTemplate::ChatMl,
            })?;
        }
        if let Some(path) = self.whisper_tiny_en {
            catalog.register(WhisperAudio {
                description: Description {
                    model: "whisper/tiny-en-q5".into(),
                    revision: "tiny.en".into(),
                    weight_precision: "Q5_1".into(),
                    capabilities: [Delivery::Single, Delivery::Stream].into_iter().map(|delivery| Capability {
                        route: Route { business: Business::Audio, delivery },
                        session: false,
                        intent: Some("understand"),
                        conditions: Some(json!({"audio":{"format":"WAV PCM16","channels":1,"sample_rate_hz":16000},"language":"en"})),
                        special: None,
                    }).collect(),
                },
                source: Source::File(path),
                host_bytes: 256 * MIB,
                model: whisper::ModelOptions { flash_attn: Some(false) },
                options: whisper::FullOptions { n_threads: Some(2), ..Default::default() },
            })?;
        }
        Ok(catalog)
    }
}

fn main() -> Result<(), atelier_native::Error> {
    let config = env::args_os()
        .nth(1)
        .ok_or("usage: atelier-engines-domain <deployment.json>")?;
    let deployment: Deployment = serde_json::from_slice(&fs::read(config)?)?;
    let catalog = deployment.catalog()?;
    // The build embeds the path to the trusted, pinned native libraries.
    let scheduler = unsafe { Scheduler::with_builtins(catalog)? };
    atelier_engines_domain::run(scheduler)
}
