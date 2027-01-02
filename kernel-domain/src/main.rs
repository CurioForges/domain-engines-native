use atelier_native_backends::{
    OffloadSplit,
    assets::{
        Business, Capability, Catalog, Delivery, Description, Route, Scheduler, Source,
        models::{LlamaPlacement, LlamaText, TextTemplate, WhisperAudio},
    },
    llama,
};
use serde::Deserialize;
use serde_json::json;
use std::{collections::BTreeMap, env, fs, path::PathBuf};

#[cfg(feature = "audio-cpp")]
use atelier_native_backends::{Registry, assets::models::AudioSeparation, audio_cpp::AudioCpp};

const MIB: u64 = 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Deployment {
    qwen: Option<Qwen>,
    whisper_tiny_en: Option<PathBuf>,
    whisper_large_v3_q5_0: Option<WhisperLargeV3>,
    #[cfg(feature = "audio-cpp")]
    htdemucs_q8_0: Option<SeparationDeployment>,
    #[cfg(feature = "audio-cpp")]
    mossformer2_ss_16k_f32: Option<SeparationDeployment>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Qwen {
    gguf: PathBuf,
    #[serde(default)]
    cuda_cards: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WhisperLargeV3 {
    bin: PathBuf,
    #[serde(default)]
    cuda: bool,
}

#[cfg(feature = "audio-cpp")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SeparationDeployment {
    gguf: PathBuf,
    libs: PathBuf,
    #[serde(default)]
    device: SeparationDevice,
}

#[cfg(feature = "audio-cpp")]
#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum SeparationDevice {
    #[default]
    Cpu,
    Cuda,
    Vulkan,
}

impl Deployment {
    fn catalog(self) -> Result<(Catalog, BTreeMap<String, String>), atelier_native::Error> {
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
                model: llama::ModelOptions::default(),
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
            catalog.register(WhisperAudio::tiny_en_q5_1(Source::File(path)))?;
        }
        if let Some(whisper) = self.whisper_large_v3_q5_0 {
            catalog.register(WhisperAudio::large_v3_q5_0(
                Source::File(whisper.bin),
                whisper.cuda,
            ))?;
        }
        #[cfg(feature = "audio-cpp")]
        let mut profiles = BTreeMap::new();
        #[cfg(not(feature = "audio-cpp"))]
        let profiles = BTreeMap::new();
        #[cfg(feature = "audio-cpp")]
        for (deployment, create) in [
            (
                self.htdemucs_q8_0,
                AudioSeparation::htdemucs_q8_0 as fn(Source) -> AudioSeparation,
            ),
            (
                self.mossformer2_ss_16k_f32,
                AudioSeparation::mossformer2_ss_16k_f32,
            ),
        ] {
            let Some(deployment) = deployment else {
                continue;
            };
            let asset = create(Source::File(deployment.gguf.clone()));
            let asset = match deployment.device {
                SeparationDevice::Cpu => asset,
                SeparationDevice::Cuda => asset.on_gpu("CUDA"),
                SeparationDevice::Vulkan => asset.on_gpu("Vulkan"),
            };
            if let Some(config) = asset.gpu_load_config() {
                let model = config["model"].as_str().expect("asset model").to_owned();
                match deployment.gpu_load_profile(config) {
                    Ok(profile) => {
                        profiles.insert(model, profile);
                    }
                    Err(error) => {
                        eprintln!("Cannot identify deployment for GPU load predictions: {error}")
                    }
                }
            }
            catalog.register(asset)?;
        }
        Ok((catalog, profiles))
    }
}

#[cfg(feature = "audio-cpp")]
impl SeparationDeployment {
    fn gpu_load_profile(&self, config: serde_json::Value) -> std::io::Result<String> {
        use sha2::{Digest, Sha256};

        fn digest(path: &std::path::Path) -> std::io::Result<String> {
            let mut hash = Sha256::new();
            std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
            Ok(format!("{:x}", hash.finalize()))
        }

        let plugin = match self.device {
            SeparationDevice::Cuda => "ggml-cuda.dll",
            SeparationDevice::Vulkan => "ggml-vulkan.dll",
            SeparationDevice::Cpu => unreachable!("GPU load configuration requires a GPU"),
        };
        let libraries = ["audiocpp.dll", "ggml.dll", "ggml-base.dll", plugin]
            .map(|library| digest(&self.libs.join(library)));
        let libraries = libraries.into_iter().collect::<std::io::Result<Vec<_>>>()?;
        let identity = json!({"config":config,"weights":digest(&self.gguf)?,"libraries":libraries});
        Ok(format!("{:x}", Sha256::digest(identity.to_string())))
    }
}

fn main() -> Result<(), atelier_native::Error> {
    let config = env::args_os()
        .nth(1)
        .ok_or("usage: atelier-engines-domain <deployment.json>")?;
    let deployment: Deployment = serde_json::from_slice(&fs::read(config)?)?;
    #[cfg(feature = "audio-cpp")]
    let audio_libs = {
        let mut libs = None;
        for model in [
            &deployment.htdemucs_q8_0,
            &deployment.mossformer2_ss_16k_f32,
        ]
        .into_iter()
        .flatten()
        {
            let directory = model.libs.canonicalize()?;
            if libs.as_ref().is_some_and(|existing| existing != &directory) {
                return Err("audio.cpp models must use the same native library bundle".into());
            }
            libs = Some(directory);
        }
        libs
    };
    atelier_engines_domain::install_native_logs()?;
    let (catalog, profiles) = deployment.catalog()?;
    #[cfg(feature = "audio-cpp")]
    if let Some(libs) = audio_libs {
        let scheduler = Scheduler::start(catalog, move |backend| unsafe {
            let mut registry = Registry::default();
            match backend {
                None => {
                    registry = Registry::with_builtins()?;
                    registry.register(AudioCpp::open(&libs)?)?;
                }
                Some("audio.cpp") => registry.register(AudioCpp::open(&libs)?)?,
                Some(id) => registry.open_builtin(id)?,
            }
            Ok(registry)
        })?;
        return atelier_engines_domain::run_with_gpu_load_profiles(scheduler, profiles);
    }
    // The build embeds the path to the trusted, pinned native libraries.
    let scheduler = unsafe { Scheduler::with_builtins(catalog)? };
    atelier_engines_domain::run_with_gpu_load_profiles(scheduler, profiles)
}
