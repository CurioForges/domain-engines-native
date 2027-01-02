//! The engines domain hosted by the Kernel's generated Rust C ABI binding.
mod contract;
mod gpu_load_storage;
mod native_logs;
pub use native_logs::install as install_native_logs;

use atelier_native as abi;
use atelier_native_backends::assets::{self, Error, Observation, Request, Scheduler, Services};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    sync::{Arc, Condvar, Mutex},
    thread,
};

static HOST: Mutex<Option<Arc<Host>>> = Mutex::new(None);

struct Host {
    scheduler: Scheduler,
    gpu_load_storage: Option<Arc<gpu_load_storage::Storage>>,
    tasks: Mutex<usize>,
    idle: Condvar,
}

struct Task(Arc<Host>);

impl Drop for Task {
    fn drop(&mut self) {
        *self.0.tasks.lock().unwrap() -= 1;
        self.0.idle.notify_all();
    }
}

impl Host {
    fn task(self: &Arc<Self>) -> Task {
        *self.tasks.lock().unwrap() += 1;
        Task(self.clone())
    }

    fn spawn(self: &Arc<Self>, work: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
        let task = self.task();
        thread::Builder::new()
            .name("engine-delivery".into())
            .spawn(move || {
                let _task = task;
                work();
            })?;
        Ok(())
    }
}

fn host() -> Result<Arc<Host>, abi::Error> {
    HOST.lock()
        .unwrap()
        .clone()
        .ok_or_else(|| "engines domain is stopped".into())
}

fn accepted(reply: Value) -> Result<Value, abi::Error> {
    match reply {
        Value::Object(mut object) if object.contains_key("ok") => Ok(object.remove("ok").unwrap()),
        error => Err(error.to_string().into()),
    }
}

/// Run a single native `engines` generation until the Kernel shuts it down.
pub fn run(scheduler: Scheduler) -> Result<(), abi::Error> {
    run_with_gpu_load_profiles(scheduler, Default::default())
}

pub fn run_with_gpu_load_profiles(
    scheduler: Scheduler,
    profiles: std::collections::BTreeMap<String, String>,
) -> Result<(), abi::Error> {
    if abi::version() >> 16 != 2 {
        return Err("Kernel client ABI major 2 is required".into());
    }
    let host = Arc::new(Host {
        scheduler,
        gpu_load_storage: (!profiles.is_empty())
            .then(|| Arc::new(gpu_load_storage::Storage(profiles))),
        tasks: Mutex::new(0),
        idle: Condvar::new(),
    });
    {
        let mut running = HOST.lock().unwrap();
        if running.is_some() {
            return Err("engines domain is already running".into());
        }
        *running = Some(host.clone());
    }
    run_client(&host)
}

fn run_client(host: &Host) -> Result<(), abi::Error> {
    let mut handle = None;
    let result = (|| {
        let client = accepted(abi::open(&json!({"abi":2,"domain":"engines"}))?)?
            .as_u64()
            .ok_or("missing native client handle")?;
        handle = Some(client);
        native_logs::set_client(client);
        for definition in contract::definitions(host.scheduler.catalog()) {
            let callback = if definition["name"] == "cancel-queued" {
                cancel
            } else {
                infer
            };
            accepted(abi::handler(client, &definition, Some(callback))?)?;
        }
        accepted(abi::on(client, "domain_event", Some(domain_event))?)?;
        accepted(abi::run(client, None, Some(start), Some(close))?)?;
        Ok(())
    })();
    HOST.lock().unwrap().take();
    host.scheduler.shutdown();
    drop(
        host.idle
            .wait_while(host.tasks.lock().unwrap(), |tasks| *tasks != 0)
            .unwrap(),
    );
    native_logs::clear_client();
    let closed = handle
        .map(|client| abi::close(client).and_then(accepted))
        .transpose();
    result.and(closed.map(|_| ()))
}

abi::callback!(start, |scope, _| {
    native_logs::start(scope);
    accepted(abi::events(scope, "SubscribeDomainEvents", None)?)?;
    let host = host()?;
    if let Some(storage) = &host.gpu_load_storage {
        match storage.read(scope) {
            Ok(predictions) => host.scheduler.restore_gpu_loads(predictions),
            Err(error) => {
                let _ = abi::log(
                    scope,
                    "warn",
                    &format!("Cannot read GPU load predictions: {error}"),
                    None,
                );
            }
        }
    }
    Ok(None)
});

abi::callback!(close, |_, _| {
    host()?.scheduler.stop();
    Ok(None)
});

// The generated client enters synchronous listeners in subscription order.
abi::callback!(domain_event, |_, event: Value| {
    let scheduler = &host()?.scheduler;
    if let Some(id) = event["object"]["id"].as_str() {
        match event["event_type"].as_str() {
            Some("SessionDestroyed") => scheduler.release_session(id),
            Some("MessageCancelled") => scheduler.stop_message(id),
            _ => {}
        }
    }
    Ok(None)
});

abi::callback!(cancel, |_, message: Value| {
    let id = message["params"]["message_id"]
        .as_str()
        .expect("validated cancellation target");
    Ok(Some(abi::ok(
        &json!({"cancelled":host()?.scheduler.cancel_queued(id)}),
    )?))
});

#[derive(Deserialize)]
struct Invocation {
    message_id: String,
    target: String,
    params: Value,
    data: Value,
    session: Option<Session>,
}

#[derive(Deserialize)]
struct Session {
    session_id: String,
    opening: bool,
}

abi::callback!(infer, |scope, value| {
    let callback = HOST
        .lock()
        .unwrap()
        .as_ref()
        .ok_or("engines domain is stopped")?
        .task();
    let host = &callback.0;
    let invocation: Invocation = serde_json::from_value(value)?;
    let (route, _, _) = contract::route(
        invocation
            .target
            .strip_prefix("engines.")
            .expect("registered target"),
    );
    let model = invocation.params["model"].as_str();
    let streaming = route.delivery == assets::Delivery::Stream;
    let id = invocation.message_id;
    let reporter = Arc::new(Reporter::new(scope, id.clone()));
    let request = Request {
        message_id: id.clone(),
        data: invocation.data,
        emit: streaming.then(|| {
            Arc::new(move |chunk| {
                accepted(abi::emit(scope, &chunk).map_err(|_| Error::Stopped)?)
                    .map_err(|_| Error::Stopped)?;
                Ok(())
            }) as Arc<assets::Emit>
        }),
        services: Services {
            observe: Some(Arc::new({
                let reporter = reporter.clone();
                move |event| reporter.observe(event)
            })),
            record_gpu_load: host.gpu_load_storage.as_ref().map(|storage| {
                let storage = storage.clone();
                Arc::new(move |key: &assets::GpuLoadKey, bytes| {
                    match storage.write(scope, key, bytes) {
                        Ok(()) => true,
                        Err(error) => {
                            let _ = abi::log(
                                scope,
                                "warn",
                                &format!("Cannot store GPU load prediction: {error}"),
                                None,
                            );
                            false
                        }
                    }
                }) as Arc<assets::RecordGpuLoad>
            }),
            stage: Some(Arc::new(move || {
                abi::new_staging_file(scope)
                    .and_then(accepted)
                    .map_err(|error| Error::OutputPublishFailed(error.to_string()))?
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| Error::OutputPublishFailed("missing C4 staging path".into()))
            })),
            publish: Some(Arc::new(move |logical, staging| {
                abi::put_object(scope, logical, staging)
                    .and_then(accepted)
                    .map_err(|error| Error::OutputPublishFailed(error.to_string()))
            })),
        },
    };
    let job = match (invocation.session.as_ref(), model) {
        (None, Some(model)) => host.scheduler.ordinary(route, model, request),
        (
            Some(Session {
                session_id,
                opening: true,
            }),
            Some(model),
        ) => host
            .scheduler
            .open_session(route, session_id, model, request),
        (
            Some(Session {
                session_id,
                opening: false,
            }),
            None,
        ) => host.scheduler.call_session(session_id, request),
        _ => {
            return Ok(Some(abi::fail(
                &json!({"error":"session_binding_invalid"}),
            )?));
        }
    };
    let job = match job {
        Ok(job) => job,
        Err(error) => return Ok(Some(business_failure(&error)?)),
    };
    let marker = abi::defer()?;
    if streaming {
        let active = host.clone();
        let watched_id = id.clone();
        if let Err(error) = host.spawn(move || {
            if abi::wait_cancelled(scope)
                .and_then(accepted)
                .is_ok_and(|details| !details.is_null())
            {
                active.scheduler.stop_message(&watched_id);
            }
        }) {
            abort_delivery(host, &id, invocation.session.as_ref());
            return Ok(Some(business_failure(&error.into())?));
        }
    }
    if let Err(error) = host.spawn(move || {
        let result = job.wait();
        reporter.finish(&result);
        let output = match result {
            Ok(value) => abi::ok(&value),
            Err(error) => business_failure(&error),
        };
        let _ = abi::finish(scope, output.ok());
    }) {
        abort_delivery(host, &id, invocation.session.as_ref());
        return Ok(Some(business_failure(&error.into())?));
    }
    Ok(Some(marker))
});

fn abort_delivery(host: &Host, id: &str, session: Option<&Session>) {
    host.scheduler.stop_message(id);
    if let Some(session) = session.filter(|session| session.opening) {
        host.scheduler.release_session(&session.session_id);
    }
}

fn business_failure(error: &Error) -> Result<abi::Owned, abi::Error> {
    let name = match error {
        Error::UnknownModel => "model_not_found",
        Error::Unsupported(_) => "capability_unsupported",
        Error::UnsupportedCondition(_) => "condition_unsupported",
        Error::InvalidInput(_) | Error::InputUnreadable(_) => "input_unreadable",
        Error::OutputPublishFailed(_) => "output_publish_failed",
        Error::ContextCapacity { .. } => "context_capacity_exceeded",
        Error::ContextUnavailable(_) => "session_context_unavailable",
        Error::ResourceUnavailable => "resource_unavailable",
        Error::QueuedCancelled => "queued_cancelled",
        Error::Stopped | Error::Closed | Error::Native(_) => "asset_execution_failed",
    };
    abi::fail(&json!({"error":name,"reason":error.to_string()}))
}

struct Reporter {
    scope: u64,
    id: String,
    fractions: Mutex<[Option<f64>; 2]>,
}

impl Reporter {
    fn new(scope: u64, id: String) -> Self {
        Self {
            scope,
            id,
            fractions: Mutex::new([None; 2]),
        }
    }

    fn observe(&self, event: Observation<'_>) {
        match event {
            Observation::NativeLog(record) => native_logs::write(self.scope, record),
            Observation::Allocated(devices) => {
                if let Some(fraction) = self.fractions.lock().unwrap()[0].take() {
                    self.log(
                        "info",
                        Self::stage(0),
                        &self.progress_fields(0, fraction, "completed"),
                    );
                }
                let devices: Vec<_> = devices.iter().map(|demand| &demand.device.0).collect();
                self.log(
                    "info",
                    "Native engine resources allocated",
                    &json!({"message_id":self.id,"devices":devices}),
                );
            }
            Observation::LoadFraction(fraction) => self.progress(0, f64::from(fraction)),
            Observation::RunPercent(percent) => self.progress(1, f64::from(percent) / 100.0),
            Observation::GpuLoadChecked {
                physical_id,
                predicted_bytes,
                observed_bytes,
                total_bytes,
                available_bytes,
                committed_bytes,
                admitted,
            } => {
                let facts = json!({
                    "physical_id":physical_id, "predicted_bytes":predicted_bytes,
                    "observed_bytes":observed_bytes, "total_bytes":total_bytes, "available_bytes":available_bytes,
                    "committed_bytes":committed_bytes, "admitted":admitted,
                });
                self.log(
                    "info",
                    &format!("Native GPU load checked {facts}"),
                    &json!({"message_id":self.id}),
                );
            }
        }
    }

    fn progress(&self, stage: usize, fraction: f64) {
        self.fractions.lock().unwrap()[stage] = Some(fraction);
        self.log(
            "info",
            Self::stage(stage),
            &self.progress_fields(stage, fraction, "running"),
        );
    }

    fn finish(&self, outcome: &assets::Result<Value>) {
        let (level, state) = match outcome {
            Ok(_) => ("info", "completed"),
            Err(Error::Stopped | Error::QueuedCancelled | Error::Closed) => ("info", "cancelled"),
            Err(_) => ("error", "failed"),
        };
        let fractions = *self.fractions.lock().unwrap();
        for (stage, fraction) in fractions.into_iter().enumerate() {
            if let Some(fraction) = fraction {
                self.log(
                    level,
                    Self::stage(stage),
                    &self.progress_fields(stage, fraction, state),
                );
            }
        }
        self.log(
            level,
            "Native engine request settled",
            &json!({"message_id":self.id,"outcome":state}),
        );
    }

    fn stage(stage: usize) -> &'static str {
        ["Native model load", "Native inference"][stage]
    }

    fn progress_fields(&self, stage: usize, fraction: f64, state: &str) -> Value {
        json!({"message_id":self.id,"ephemeral":true,"key":format!("{}:{stage}",self.id),"frac":fraction,"state":state})
    }

    fn log(&self, level: &str, message: &str, fields: &Value) {
        let _ = abi::log(self.scope, level, message, Some(fields));
    }
}
