//! Internal native execution contract for the model-asset scheduler.
pub mod assets;
#[cfg(feature = "audio-cpp")]
pub mod audio_cpp;
pub mod iree;
pub mod llama;
pub mod native_log;
pub mod whisper;

mod ggml;
mod windows_gpu;

use std::{
    any::Any,
    collections::BTreeMap,
    error::Error as StdError,
    fmt,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

pub type Result<T> = std::result::Result<T, Error>;
pub type NativeOutput = Box<dyn Any>;

#[derive(Debug)]
pub enum Error {
    Invalid(&'static str),
    Unsupported(&'static str),
    Stopped,
    ObserverPanicked,
    Native {
        operation: &'static str,
        code: Option<i64>,
        detail: String,
    },
    Io(std::io::Error),
}

impl Error {
    fn native(
        operation: &'static str,
        code: impl Into<Option<i64>>,
        detail: impl Into<String>,
    ) -> Self {
        Self::Native {
            operation,
            code: code.into(),
            detail: detail.into(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => write!(f, "invalid request: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported: {message}"),
            Self::Stopped => f.write_str("stopped"),
            Self::ObserverPanicked => f.write_str("execution observer panicked"),
            Self::Native {
                operation,
                code,
                detail,
            } => write!(f, "{operation} ({code:?}): {detail}"),
            Self::Io(error) => error.fmt(f),
        }
    }
}

impl StdError for Error {}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceId(pub String);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Gpu,
    IntegratedGpu,
    Accelerator,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceUse {
    Host,
    Offload,
    Execution,
    ReportedOnly,
}

#[derive(Debug)]
pub struct Device {
    /// An opaque selector for this backend's load/prepare call.
    pub id: DeviceId,
    pub native_id: String,
    pub driver: String,
    pub name: String,
    pub kind: DeviceKind,
    pub selection: DeviceUse,
    /// Native physical identity shared by adapters targeting the same device.
    pub physical_id: Option<String>,
    pub total_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
}

#[derive(Default, Debug)]
pub struct Inventory {
    pub devices: Vec<Device>,
    /// Driver discovery errors can coexist with usable devices from other drivers.
    pub unavailable: Vec<(String, Error)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    Unsupported,
    Fraction,
    Percent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Unsupported,
    Native,
    NativeCpuOnly,
    NativeStageBoundary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delivery {
    Single,
    CallerStepped,
    NativeCallback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactKind {
    File,
    Directory,
    OrderedFileParts,
    Bytes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    ModelLoad,
    Prepare,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    NativeDefaultOrOne,
    NativeDefaultOrHostOrOffloadSet,
    ExactOne,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffloadSplit {
    Layer,
    Row,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuOffload {
    Single,
    Split(OffloadSplit),
}

#[derive(Clone, Copy, Debug)]
pub struct Operation {
    pub name: &'static str,
    pub input: &'static str,
    pub output: &'static str,
    pub parameters: &'static str,
    pub progress: Progress,
    pub stop: Stop,
    pub delivery: Delivery,
}

#[derive(Debug)]
pub struct Description {
    pub id: &'static str,
    pub upstream: &'static str,
    pub artifact: &'static str,
    pub artifact_kinds: &'static [ArtifactKind],
    pub load_options: &'static str,
    pub prepare_options: &'static str,
    pub placement: &'static str,
    pub placement_stage: Placement,
    pub device_selection: Selection,
    pub stages: &'static str,
    pub precision: &'static str,
    pub sharding: &'static str,
    pub offload_splits: &'static [OffloadSplit],
    /// Whether selecting an offload device can succeed with no GPU backend.
    pub offload_may_fallback_to_host: bool,
    pub load_progress: Progress,
    pub load_stop: Stop,
    pub operations: &'static [Operation],
}

#[derive(Clone, Copy)]
pub enum Artifact<'a> {
    File(&'a Path),
    Directory(&'a Path),
    Files(&'a [PathBuf]),
    Bytes(&'a [u8]),
}

pub struct Load<'a> {
    pub artifact: Artifact<'a>,
    pub devices: &'a [DeviceId],
    pub options: &'a dyn Any,
}

pub struct Prepare<'a> {
    pub devices: &'a [DeviceId],
    pub options: &'a dyn Any,
}

#[derive(Default, Debug)]
pub struct LoadedFacts {
    pub weight_bytes: Option<u64>,
    pub artifact_bytes: Option<u64>,
    pub operations: Vec<Operation>,
    pub native: Option<Box<dyn Any>>,
}

#[derive(Default)]
struct StopSignal {
    requested: AtomicBool,
    parents: Option<[StopToken; 2]>,
}

#[derive(Clone, Default)]
pub struct StopToken(Arc<StopSignal>);

impl StopToken {
    pub fn request(&self) {
        self.0.requested.store(true, Ordering::Relaxed);
    }
    pub fn requested(&self) -> bool {
        self.0.requested.load(Ordering::Relaxed)
            || self
                .0
                .parents
                .as_ref()
                .is_some_and(|parents| parents.iter().any(Self::requested))
    }

    fn either(first: Option<&Self>, second: Option<&Self>) -> Option<Self> {
        match (first, second) {
            (Some(first), Some(second)) => Some(Self(Arc::new(StopSignal {
                requested: AtomicBool::new(false),
                parents: Some([first.clone(), second.clone()]),
            }))),
            _ => first.or(second).cloned(),
        }
    }
}

pub enum Event<'a> {
    LoadFraction(f32),
    RunPercent(i32),
    Output(&'a dyn Any),
}

#[derive(Default)]
pub struct Control<'a> {
    pub stop: Option<&'a StopToken>,
    /// Invoked inline by native callbacks. Observers may request stop.
    /// They must return before execution resumes and cannot reenter the backend.
    pub observer: Option<&'a (dyn Fn(Event<'_>) + Sync)>,
}

impl Control<'_> {
    fn stopped(&self) -> bool {
        self.stop.is_some_and(StopToken::requested)
    }

    fn before_call(&self, stop: Stop, progress: Progress, delivery: Delivery) -> Result<()> {
        if stop == Stop::Unsupported && self.stop.is_some() {
            return Err(Error::Unsupported("stop for this operation"));
        }
        if progress == Progress::Unsupported
            && delivery != Delivery::NativeCallback
            && self.observer.is_some()
        {
            return Err(Error::Unsupported("observer for this operation"));
        }
        if self.stopped() {
            return Err(Error::Stopped);
        }
        Ok(())
    }
}

struct Callback<'a> {
    control: Control<'a>,
    observed_stop: AtomicBool,
    panicked: AtomicBool,
}

impl<'a> Callback<'a> {
    fn new(control: Control<'a>) -> Self {
        Self {
            control,
            observed_stop: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
        }
    }

    fn emit(&self, event: Event<'_>) {
        if let Some(observer) = self.control.observer
            && !self.panicked.load(Ordering::Relaxed)
            && std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| observer(event))).is_err()
        {
            self.panicked.store(true, Ordering::Relaxed);
        }
    }

    fn abort(&self) -> bool {
        let stop = self.control.stopped();
        if stop {
            self.observed_stop.store(true, Ordering::Relaxed);
        }
        stop || self.panicked.load(Ordering::Relaxed)
    }

    fn finish(&self) -> Result<()> {
        if self.panicked.load(Ordering::Relaxed) {
            return Err(Error::ObserverPanicked);
        }
        if self.observed_stop.load(Ordering::Relaxed) {
            return Err(Error::Stopped);
        }
        Ok(())
    }
}

/// Backends own native handles. The registry and handles are local to their
/// creating thread by default. StopToken can be signalled from another thread.
pub trait Backend {
    fn description(&self) -> &'static Description;
    fn devices(&self) -> Result<Inventory>;
    fn load(&self, request: Load<'_>, control: Control<'_>) -> Result<Box<dyn Loaded>>;

    /// A process-local sample for attributing load demand, separate from capacity.
    fn process_gpu_bytes(&self, _physical_id: &str) -> Option<u64> {
        None
    }

    /// Apply a scheduled placement using this backend's native options.
    /// A scheduler-level stop can still be observed between stages when the
    /// native loader has no stop callback.
    fn load_selected(
        &self,
        request: Load<'_>,
        offload: Option<GpuOffload>,
        mut control: Control<'_>,
    ) -> Result<Box<dyn Loaded>> {
        if offload.is_some() {
            return Err(Error::Unsupported("scheduled accelerator offload"));
        }
        if self.description().load_stop == Stop::Unsupported {
            control.stop = None;
        }
        self.load(request, control)
    }
}

pub trait Loaded {
    fn facts(&self) -> Result<LoadedFacts>;
    fn prepare(&self, request: Prepare<'_>) -> Result<Box<dyn Execution>>;
}

pub trait Execution {
    /// Identify the operation selected by the native input discriminator.
    fn operation(&self, input: &dyn Any) -> Result<&'static str>;
    fn execute(&mut self, input: &dyn Any, control: Control<'_>) -> Result<NativeOutput>;
}

#[derive(Default)]
pub struct Registry(BTreeMap<&'static str, Box<dyn Backend>>);

impl Registry {
    /// Open the three backends built by the Windows build script.
    ///
    /// # Safety
    /// The native directories must still contain the original, trusted DLLs
    /// built from the pinned headers. Loading a DLL runs its initialization.
    pub unsafe fn with_builtins() -> Result<Self> {
        let mut registry = Self::default();
        for id in ["llama.cpp", "whisper.cpp", "iree"] {
            unsafe { registry.open_builtin(id)? };
        }
        Ok(registry)
    }

    /// Register one backend from the native build.
    ///
    /// # Safety
    /// The native build must contain the trusted DLLs used to build this crate.
    pub unsafe fn open_builtin(&mut self, id: &str) -> Result<()> {
        let root = Path::new(env!("ATELIER_NATIVE_BUILD"));
        match id {
            "llama.cpp" => self.register(unsafe { llama::Llama::open(&root.join("llama/bin")) }?),
            "whisper.cpp" => {
                self.register(unsafe { whisper::Whisper::open(&root.join("whisper/bin")) }?)
            }
            "iree" => self.register(iree::Iree::new()?),
            _ => Err(Error::Unsupported("native backend")),
        }
    }

    pub fn register(&mut self, backend: impl Backend + 'static) -> Result<()> {
        let id = backend.description().id;
        match self.0.entry(id) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(Box::new(backend));
                Ok(())
            }
            std::collections::btree_map::Entry::Occupied(_) => {
                Err(Error::Invalid("backend already registered"))
            }
        }
    }

    pub fn get(&self, id: &str) -> Option<&dyn Backend> {
        self.0.get(id).map(Box::as_ref)
    }

    pub fn iter(&self) -> impl Iterator<Item = &dyn Backend> {
        self.0.values().map(Box::as_ref)
    }
}

fn options<'a, T: 'static>(value: &'a dyn Any, message: &'static str) -> Result<&'a T> {
    value.downcast_ref().ok_or(Error::Invalid(message))
}

fn native_path(path: &Path) -> Result<std::ffi::CString> {
    let path = path
        .to_str()
        .ok_or(Error::Invalid("native path is not Unicode"))?;
    std::ffi::CString::new(path).map_err(|_| Error::Invalid("NUL in native path"))
}
