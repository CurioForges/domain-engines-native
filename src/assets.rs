//! Module two's asset catalog and business-facing execution contract.
pub mod models;
mod scheduler;

use crate::{Artifact, Backend, Device, DeviceId, OffloadSplit, StopToken};
use serde_json::Value;
use std::{
    collections::{BTreeMap, btree_map::Entry},
    fmt,
    path::PathBuf,
    sync::Arc,
};

pub use scheduler::{GpuLoadKey, Job, Request, Scheduler};

pub type Result<T> = std::result::Result<T, Error>;
pub type Emit = dyn Fn(Value) -> Result<()> + Send + Sync;
pub type Stage = dyn Fn() -> Result<String> + Send + Sync;
pub type Publish = dyn Fn(&str, &str) -> Result<Value> + Send + Sync;
pub type Observe = dyn Fn(Observation<'_>) + Send + Sync;
pub type RecordGpuLoad = dyn Fn(&GpuLoadKey, u64) -> bool + Send + Sync;

pub enum Observation<'a> {
    Allocated(&'a [DeviceDemand]),
    GpuLoadChecked {
        physical_id: &'a str,
        predicted_bytes: Option<u64>,
        observed_bytes: Option<u64>,
        total_bytes: u64,
        available_bytes: u64,
        committed_bytes: u64,
        admitted: bool,
    },
    NativeLog(crate::native_log::Record),
    LoadFraction(f32),
    RunPercent(i32),
}

#[derive(Default)]
pub struct Services {
    pub observe: Option<Arc<Observe>>,
    /// Persist an attributable initial load observation after admission.
    pub record_gpu_load: Option<Arc<RecordGpuLoad>>,
    /// Allocate a relative C4 staging path for an output file.
    pub stage: Option<Arc<Stage>>,
    /// Publish a closed staging file under a logical C4 path.
    pub publish: Option<Arc<Publish>>,
}

impl Services {
    pub(crate) fn log_scope(&self) -> crate::native_log::Scope {
        crate::native_log::scoped(self.observe.clone().map(|observer| {
            Arc::new(move |record| observer(Observation::NativeLog(record)))
                as Arc<crate::native_log::Sink>
        }))
    }

    pub fn observe(&self, event: Observation<'_>) {
        if let Some(observe) = &self.observe {
            observe(event);
        }
    }
}

#[derive(Debug)]
pub enum Error {
    Native(crate::Error),
    UnknownModel,
    Unsupported(&'static str),
    UnsupportedCondition(&'static str),
    InvalidInput(&'static str),
    InputUnreadable(std::io::Error),
    OutputPublishFailed(String),
    ContextCapacity { required: usize, remaining: usize },
    ResourceUnavailable,
    QueuedCancelled,
    Stopped,
    ContextUnavailable(Option<Box<Error>>),
    Closed,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(error) => error.fmt(f),
            Self::UnknownModel => f.write_str("unknown model asset"),
            Self::Unsupported(reason) => write!(f, "unsupported: {reason}"),
            Self::UnsupportedCondition(reason) => {
                write!(f, "unsupported input condition: {reason}")
            }
            Self::InvalidInput(reason) => write!(f, "invalid input: {reason}"),
            Self::InputUnreadable(error) => write!(f, "cannot read business input: {error}"),
            Self::OutputPublishFailed(reason) => write!(f, "cannot publish output: {reason}"),
            Self::ContextCapacity {
                required,
                remaining,
            } => {
                write!(
                    f,
                    "native context requires {required} tokens with {remaining} remaining"
                )
            }
            Self::ResourceUnavailable => f.write_str("no compatible plan fits the device capacity"),
            Self::QueuedCancelled => f.write_str("cancelled while queued"),
            Self::Stopped => f.write_str("stopped"),
            Self::ContextUnavailable(None) => f.write_str("session context unavailable"),
            Self::ContextUnavailable(Some(reason)) => {
                write!(f, "session context unavailable: {reason}")
            }
            Self::Closed => f.write_str("scheduler closed"),
        }
    }
}

impl std::error::Error for Error {}

impl From<crate::Error> for Error {
    fn from(error: crate::Error) -> Self {
        match error {
            crate::Error::Stopped => Self::Stopped,
            other => Self::Native(other),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        crate::Error::Io(error).into()
    }
}

pub enum Source {
    File(PathBuf),
    OrderedFiles(Vec<PathBuf>),
    Bytes(Box<[u8]>),
}

impl Source {
    pub fn native(&self) -> Artifact<'_> {
        match self {
            Self::File(path) => Artifact::File(path),
            Self::OrderedFiles(paths) => Artifact::Files(paths),
            Self::Bytes(bytes) => Artifact::Bytes(bytes),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Business {
    Text,
    Audio,
    Image,
    Video,
    MultimodalVector,
    MultimodalLanguage,
    Inference,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delivery {
    Single,
    Stream,
}

/// Route identity supplied by the processor, derived from its registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Route {
    pub business: Business,
    pub delivery: Delivery,
}

pub struct Capability {
    pub route: Route,
    pub session: bool,
    /// Standard generate/understand selection where the business defines it.
    pub intent: Option<&'static str>,
    /// Public constraints or conditions of the deployed asset, when applicable.
    pub conditions: Option<Value>,
    /// Only the general inference route uses an asset-defined business schema.
    pub special: Option<SpecialCapability>,
}

pub struct SpecialCapability {
    pub name: String,
    pub input_schema: Value,
    pub result_schema: Value,
    pub chunk_schema: Option<Value>,
}

pub struct Description {
    pub model: String,
    pub revision: String,
    pub weight_precision: String,
    pub capabilities: Vec<Capability>,
}

impl Description {
    fn supports(&self, route: Route, session: bool, input: &Value) -> bool {
        self.capabilities.iter().any(|entry| {
            entry.route == route
                && (!session || entry.session)
                && entry
                    .intent
                    .is_none_or(|intent| input["intent"].as_str() == Some(intent))
                && entry.special.as_ref().is_none_or(|special| {
                    input["capability"].as_str() == Some(special.name.as_str())
                })
        })
    }
}

/// One asset-authored resource admission for the current allocation stage.
pub struct Plan {
    pub devices: Vec<DeviceDemand>,
    pub split: Option<OffloadSplit>,
}

pub struct DeviceDemand {
    pub device: DeviceId,
    /// Total known admission demand. `None` confirms actual GPU use after open.
    pub bytes: Option<u64>,
    /// Known GPU commitment after open, included in `bytes` when known.
    /// This commitment does not cap subsequent execution growth.
    pub deferred_bytes: u64,
}

impl DeviceDemand {
    pub fn eager(device: DeviceId, bytes: u64) -> Self {
        Self {
            device,
            bytes: Some(bytes),
            deferred_bytes: 0,
        }
    }

    pub fn confirm_gpu(device: DeviceId) -> Self {
        Self {
            device,
            bytes: None,
            deferred_bytes: 0,
        }
    }
}

/// Resource configuration and business/native conversion belong to the asset.
/// The scheduler runs open on the same thread that will own the native context.
/// Before returning, open must materialize the current plan's eager GPU
/// allocations. The scheduler holds declared deferred commitments on the same
/// lease. Unknown GPU demand is checked against current device facts after open
/// and before execute. Current device facts account for subsequent growth.
pub trait Adapter: Send + Sync + 'static {
    fn description(&self) -> &Description;
    fn backend(&self) -> &'static str;
    fn plans(&self, devices: &[Device]) -> Vec<Plan>;
    fn open(
        &self,
        backend: &dyn Backend,
        plan: &Plan,
        route: Route,
        stop: &StopToken,
    ) -> Result<Box<dyn Context>>;

    fn open_observed(
        &self,
        backend: &dyn Backend,
        plan: &Plan,
        route: Route,
        stop: &StopToken,
        _services: &Services,
    ) -> Result<Box<dyn Context>> {
        self.open(backend, plan, route, stop)
    }
}

pub trait Context {
    fn execute(
        &mut self,
        input: Value,
        emit: Option<&Emit>,
        stop: &StopToken,
    ) -> std::result::Result<Value, RunError>;

    fn execute_with_services(
        &mut self,
        input: Value,
        emit: Option<&Emit>,
        stop: &StopToken,
        _services: &Services,
    ) -> std::result::Result<Value, RunError> {
        self.execute(input, emit, stop)
    }
}

/// The adapter owns the native mutation boundary. A failed call can keep its
/// context only when the adapter knows the next input can safely continue.
#[derive(Debug)]
pub struct RunError {
    pub error: Error,
    pub resumable: bool,
}

impl RunError {
    pub fn unchanged(error: impl Into<Error>) -> Self {
        Self {
            error: error.into(),
            resumable: true,
        }
    }

    pub fn changed(error: impl Into<Error>) -> Self {
        Self {
            error: error.into(),
            resumable: false,
        }
    }
}

#[derive(Default)]
pub struct Catalog(BTreeMap<String, Arc<dyn Adapter>>);

impl Catalog {
    pub fn register(&mut self, adapter: impl Adapter) -> Result<()> {
        let description = adapter.description();
        if description.model.is_empty()
            || description.revision.is_empty()
            || description.weight_precision.is_empty()
            || description.capabilities.is_empty()
        {
            return Err(Error::InvalidInput("asset identity and capabilities"));
        }
        for capability in &description.capabilities {
            match (&capability.special, capability.route.business) {
                (Some(special), Business::Inference)
                    if !special.name.is_empty()
                        && capability.intent.is_none()
                        && (capability.route.delivery != Delivery::Stream
                            || special.chunk_schema.is_some()) => {}
                (None, business) if business != Business::Inference => {}
                _ => return Err(Error::InvalidInput("asset capability and business route")),
            }
        }
        match self.0.entry(description.model.clone()) {
            Entry::Vacant(slot) => {
                slot.insert(Arc::new(adapter));
                Ok(())
            }
            Entry::Occupied(_) => Err(Error::InvalidInput("model asset already registered")),
        }
    }

    pub fn describe(&self, model: &str) -> Option<&Description> {
        self.0.get(model).map(|asset| asset.description())
    }

    pub fn iter(&self) -> impl Iterator<Item = &Description> {
        self.0.values().map(|asset| asset.description())
    }
}
