//! Model selection and thread-local native resource ownership.

use crate::{
    Artifact, ArtifactKind, Callback, Control, Delivery, Device, DeviceId, DeviceKind, DeviceUse,
    Event, Execution, GpuOffload, Load, Loaded, LoadedFacts, NativeOutput, OffloadSplit, Operation,
    Placement, Prepare, Progress, Registry, Selection, Stop, StopToken,
};
use std::{
    any::Any,
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    error::Error as StdError,
    fmt,
    path::PathBuf,
};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    Backend(crate::Error),
    UnknownModel(String),
    AmbiguousPlacement,
    NoPlacement(Vec<(String, Unavailable)>),
}

#[derive(Debug)]
pub enum Unavailable {
    DeviceMissing,
    UnsupportedDevice(DeviceId),
    NativeHostFallback(DeviceId),
    MemoryUnknown {
        device: DeviceId,
        required: u64,
    },
    InsufficientMemory {
        device: DeviceId,
        required: u64,
        available: u64,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Backend(error) => error.fmt(f),
            Self::UnknownModel(model) => write!(f, "unknown model asset {model:?}"),
            Self::AmbiguousPlacement => {
                f.write_str("multiple placements meet device and memory constraints; specify an exact asset placement")
            }
            Self::NoPlacement(reasons) => write!(f, "no feasible asset placement: {reasons:?}"),
        }
    }
}

impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Backend(error) => Some(error),
            _ => None,
        }
    }
}

impl From<crate::Error> for Error {
    fn from(error: crate::Error) -> Self {
        Self::Backend(error)
    }
}

pub enum Source {
    File(PathBuf),
    OrderedFiles(Vec<PathBuf>),
    Bytes(Box<[u8]>),
}

impl Source {
    fn native(&self) -> (ArtifactKind, Artifact<'_>) {
        match self {
            Self::File(path) => (ArtifactKind::File, Artifact::File(path)),
            Self::OrderedFiles(paths) => (ArtifactKind::OrderedFileParts, Artifact::Files(paths)),
            Self::Bytes(bytes) => (ArtifactKind::Bytes, Artifact::Bytes(bytes)),
        }
    }
}

pub enum DeviceMatch {
    Id(DeviceId),
    Kind(DeviceKind),
}

pub struct SplitDevice {
    pub id: DeviceId,
    pub min_available_bytes: Option<u64>,
}

pub enum Target {
    One {
        device: DeviceMatch,
        /// A missing budget leaves allocation feasibility to the native backend.
        min_available_bytes: Option<u64>,
    },
    Split {
        mode: OffloadSplit,
        /// Ordered as expected by the native parameter mapping.
        devices: Vec<SplitDevice>,
    },
}

pub struct Profile {
    pub name: String,
    pub target: Target,
    pub load_options: Box<dyn Any>,
    pub prepare_options: Box<dyn Any>,
}

pub struct Asset {
    /// Assigned by the asset owner and immutable within this catalog.
    pub model: String,
    pub revision: String,
    /// The artifact's declared storage precision. Native compute options live in the profile.
    pub weight_precision: String,
    pub backend: &'static str,
    pub source: Source,
    pub operations: Vec<&'static str>,
    pub profiles: Vec<Profile>,
}

/// Catalog information before native loading. An acquired model exposes the
/// actual operations and stop capabilities reported by its loaded backend.
pub struct AssetDescription<'a> {
    pub model: &'a str,
    pub revision: &'a str,
    pub weight_precision: &'a str,
    pub operations: &'a [Operation],
}

struct Registered {
    asset: Asset,
    operations: Vec<Operation>,
}

pub struct Scheduler {
    backends: Registry,
    assets: BTreeMap<String, Registered>,
}

#[derive(Default)]
pub struct Acquire<'a> {
    /// Select a profile explicitly, or consider all profiles without ranking them.
    pub profile: Option<&'a str>,
    pub load_control: Control<'a>,
}

impl Scheduler {
    pub fn new(backends: Registry) -> Self {
        Self {
            backends,
            assets: BTreeMap::new(),
        }
    }

    pub fn register(&mut self, asset: Asset) -> Result<()> {
        let backend = self
            .backends
            .get(asset.backend)
            .ok_or(crate::Error::Unsupported("model asset backend"))?;
        let description = backend.description();
        if !description
            .artifact_kinds
            .contains(&asset.source.native().0)
        {
            return Err(crate::Error::Unsupported("model asset artifact format").into());
        }
        if asset.model.is_empty()
            || asset.revision.is_empty()
            || asset.weight_precision.is_empty()
            || asset.operations.is_empty()
            || asset.profiles.is_empty()
        {
            return Err(crate::Error::Invalid(
                "asset requires identity, revision, precision, operations and placements",
            )
            .into());
        }
        let mut profiles = BTreeSet::new();
        for profile in &asset.profiles {
            if profile.name.is_empty() || !profiles.insert(&profile.name) {
                return Err(crate::Error::Invalid(
                    "asset placement names must be nonempty and unique",
                )
                .into());
            }
            if let Target::Split { mode, devices } = &profile.target {
                if description.device_selection != Selection::NativeDefaultOrHostOrOffloadSet
                    || !description.offload_splits.contains(mode)
                {
                    return Err(crate::Error::Unsupported(
                        "cross-device split for model asset backend",
                    )
                    .into());
                }
                let distinct = devices
                    .iter()
                    .map(|device| &device.id.0)
                    .collect::<BTreeSet<_>>();
                if devices.len() < 2 || distinct.len() != devices.len() {
                    return Err(
                        crate::Error::Invalid("split placement requires distinct devices").into(),
                    );
                }
            }
        }
        let operations = description
            .operations
            .iter()
            .copied()
            .filter(|op| asset.operations.contains(&op.name))
            .collect::<Vec<_>>();
        if asset
            .operations
            .iter()
            .any(|name| !operations.iter().any(|op| op.name == *name))
        {
            return Err(crate::Error::Unsupported("model asset operation").into());
        }
        match self.assets.entry(asset.model.clone()) {
            Entry::Vacant(slot) => {
                slot.insert(Registered { asset, operations });
                Ok(())
            }
            Entry::Occupied(_) => {
                Err(crate::Error::Invalid("model asset already registered").into())
            }
        }
    }

    pub fn describe(&self, model: &str) -> Result<AssetDescription<'_>> {
        let registered = self.asset(model)?;
        let asset = &registered.asset;
        Ok(AssetDescription {
            model: &asset.model,
            revision: &asset.revision,
            weight_precision: &asset.weight_precision,
            operations: &registered.operations,
        })
    }

    /// Retain resources for the duration of one ordinary execution, including
    /// any synchronous streaming steps made by the supplied function.
    pub fn ordinary<T>(
        &self,
        model: &str,
        request: Acquire<'_>,
        run: impl FnOnce(&mut Resources<'_>) -> Result<T>,
    ) -> Result<T> {
        let stop = request.load_control.stop;
        let active = self.acquire(model, request, stop)?;
        let mut resources = Resources {
            active: Some(active),
            scope_stop: stop.cloned(),
        };
        let result = run(&mut resources);
        check_stop(stop)?;
        result
    }

    /// The calling owner attaches this lease to its existing session lifecycle.
    /// Its token signals in-flight invalidation. On the owning thread, call
    /// release or drop the lease to reclaim an invalidated idle session.
    pub fn session(
        &self,
        model: &str,
        request: Acquire<'_>,
        invalidation: &StopToken,
    ) -> Result<Resources<'_>> {
        let startup_stop = StopToken::either(request.load_control.stop, Some(invalidation));
        let active = self.acquire(model, request, startup_stop.as_ref())?;
        Ok(Resources {
            active: Some(active),
            scope_stop: Some(invalidation.clone()),
        })
    }

    fn asset(&self, model: &str) -> Result<&Registered> {
        self.assets
            .get(model)
            .ok_or_else(|| Error::UnknownModel(model.to_owned()))
    }

    fn acquire(
        &self,
        model: &str,
        request: Acquire<'_>,
        stop: Option<&StopToken>,
    ) -> Result<Active<'_>> {
        check_stop(stop)?;
        let asset = self.asset(model)?;
        if let Some(name) = request.profile
            && !asset
                .asset
                .profiles
                .iter()
                .any(|profile| profile.name == name)
        {
            return Err(crate::Error::Invalid("unknown model asset placement").into());
        }
        let backend = self
            .backends
            .get(asset.asset.backend)
            .expect("registered asset backend");
        let description = backend.description();
        let inventory = backend.devices()?;
        let choice = choose(
            &asset.asset.profiles,
            request.profile,
            &inventory.devices,
            description.offload_may_fallback_to_host,
        )?;
        check_stop(stop)?;
        let (load_devices, prepare_devices) = match description.placement_stage {
            Placement::ModelLoad => (choice.devices.as_slice(), [].as_slice()),
            Placement::Prepare => ([].as_slice(), choice.devices.as_slice()),
        };
        let loaded = backend.load_selected(
            Load {
                artifact: asset.asset.source.native().1,
                devices: load_devices,
                options: choice.profile.load_options.as_ref(),
            },
            choice.offload,
            Control {
                stop,
                observer: request.load_control.observer,
            },
        );
        check_stop(stop)?;
        let loaded = loaded?;
        let mut facts = loaded.facts()?;
        facts
            .operations
            .retain(|op| asset.asset.operations.contains(&op.name));
        if facts.operations.is_empty() {
            return Err(crate::Error::Unsupported(
                "loaded artifact has no declared asset operation",
            )
            .into());
        }
        check_stop(stop)?;
        let execution = loaded.prepare(Prepare {
            devices: prepare_devices,
            options: choice.profile.prepare_options.as_ref(),
        });
        check_stop(stop)?;
        Ok(Active {
            execution: execution?,
            _loaded: loaded,
            facts,
            choice,
        })
    }
}

struct Choice<'a> {
    profile: &'a Profile,
    devices: Vec<DeviceId>,
    offload: Option<GpuOffload>,
}

fn choose<'a>(
    profiles: &'a [Profile],
    requested: Option<&str>,
    devices: &[Device],
    offload_may_fallback: bool,
) -> Result<Choice<'a>> {
    let mut selected = None;
    let mut rejected = Vec::new();
    for profile in profiles
        .iter()
        .filter(|profile| requested.is_none_or(|name| profile.name == name))
    {
        let mut consider = |result| {
            match result {
                Ok(choice) => {
                    if selected.is_some() {
                        return Err(Error::AmbiguousPlacement);
                    }
                    selected = Some(choice);
                }
                Err(reason) => rejected.push((profile.name.clone(), reason)),
            }
            Ok(())
        };
        match &profile.target {
            Target::One {
                device,
                min_available_bytes,
            } => {
                let mut candidates = devices
                    .iter()
                    .filter(|candidate| match device {
                        DeviceMatch::Id(id) => candidate.id == *id,
                        DeviceMatch::Kind(kind) => candidate.kind == *kind,
                    })
                    .peekable();
                if candidates.peek().is_none() {
                    consider(Err(Unavailable::DeviceMissing))?;
                }
                for candidate in candidates {
                    consider(
                        available(candidate, *min_available_bytes, offload_may_fallback).map(
                            |()| Choice {
                                profile,
                                devices: vec![candidate.id.clone()],
                                offload: (candidate.selection == DeviceUse::Offload)
                                    .then_some(GpuOffload::Single),
                            },
                        ),
                    )?;
                }
            }
            Target::Split {
                mode,
                devices: required,
            } => {
                let selected_devices = required
                    .iter()
                    .map(|requirement| {
                        let candidate = devices
                            .iter()
                            .find(|device| device.id == requirement.id)
                            .ok_or(Unavailable::DeviceMissing)?;
                        if candidate.selection != DeviceUse::Offload {
                            return Err(Unavailable::UnsupportedDevice(candidate.id.clone()));
                        }
                        available(
                            candidate,
                            requirement.min_available_bytes,
                            offload_may_fallback,
                        )?;
                        Ok(candidate.id.clone())
                    })
                    .collect::<std::result::Result<Vec<_>, _>>();
                consider(selected_devices.map(|devices| Choice {
                    profile,
                    devices,
                    offload: Some(GpuOffload::Split(*mode)),
                }))?;
            }
        }
    }
    selected.ok_or(Error::NoPlacement(rejected))
}

fn available(
    device: &Device,
    required: Option<u64>,
    offload_may_fallback: bool,
) -> std::result::Result<(), Unavailable> {
    if device.selection == DeviceUse::ReportedOnly {
        return Err(Unavailable::UnsupportedDevice(device.id.clone()));
    }
    if device.selection == DeviceUse::Offload && offload_may_fallback {
        return Err(Unavailable::NativeHostFallback(device.id.clone()));
    }
    if let Some(required) = required {
        let available = device
            .available_bytes
            .ok_or_else(|| Unavailable::MemoryUnknown {
                device: device.id.clone(),
                required,
            })?;
        if available < required {
            return Err(Unavailable::InsufficientMemory {
                device: device.id.clone(),
                required,
                available,
            });
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultDelivery {
    Single,
    Stream,
}

impl ResultDelivery {
    pub fn supported_by(self, operation: &Operation) -> bool {
        self == Self::Single || operation.delivery != Delivery::Single
    }
}

/// A prepared model. Its owner remains on the thread that acquired the
/// native handles. A failed or stopped call relinquishes this lease.
pub struct Resources<'a> {
    active: Option<Active<'a>>,
    scope_stop: Option<StopToken>,
}

struct Active<'a> {
    execution: Box<dyn Execution>,
    _loaded: Box<dyn Loaded>,
    facts: LoadedFacts,
    choice: Choice<'a>,
}

impl Resources<'_> {
    pub fn facts(&self) -> Option<&LoadedFacts> {
        self.active.as_ref().map(|active| &active.facts)
    }

    pub fn placement(&self) -> Option<(&str, &[DeviceId])> {
        self.active.as_ref().map(|active| {
            (
                active.choice.profile.name.as_str(),
                active.choice.devices.as_slice(),
            )
        })
    }

    /// Release our references. A native result may separately own its buffers.
    pub fn release(&mut self) {
        self.active = None;
    }

    pub fn execute(
        &mut self,
        input: &dyn Any,
        delivery: ResultDelivery,
        control: Control<'_>,
    ) -> Result<NativeOutput> {
        let stop = StopToken::either(self.scope_stop.as_ref(), control.stop);
        let result = check_stop(stop.as_ref()).and_then(|()| {
            self.active
                .as_mut()
                .ok_or(crate::Error::Invalid("model resources released"))?
                .execute(
                    input,
                    delivery,
                    Control {
                        stop: stop.as_ref(),
                        observer: control.observer,
                    },
                )
        });
        if result.is_err() {
            self.release();
        }
        result
    }
}

impl Active<'_> {
    fn execute(
        &mut self,
        input: &dyn Any,
        delivery: ResultDelivery,
        control: Control<'_>,
    ) -> Result<NativeOutput> {
        let name = self.execution.operation(input)?;
        let operation = self
            .facts
            .operations
            .iter()
            .find(|operation| operation.name == name)
            .ok_or(crate::Error::Unsupported(
                "operation for loaded model asset",
            ))?;
        if !delivery.supported_by(operation) {
            return Err(crate::Error::Unsupported("streaming for this operation").into());
        }
        if delivery == ResultDelivery::Stream && control.observer.is_none() {
            return Err(crate::Error::Invalid("streaming requires an output observer").into());
        }
        if delivery == ResultDelivery::Single
            && control.observer.is_some()
            && operation.progress == Progress::Unsupported
        {
            return Err(crate::Error::Unsupported("progress for this operation").into());
        }
        let forward = |event: Event<'_>| {
            if !control.stopped()
                && (delivery == ResultDelivery::Stream || !matches!(event, Event::Output(_)))
                && let Some(observer) = control.observer
            {
                observer(event);
            }
        };
        let native_control = Control {
            stop: if operation.stop == Stop::Unsupported {
                None
            } else {
                control.stop
            },
            observer: if operation.progress != Progress::Unsupported
                || (operation.delivery == Delivery::NativeCallback
                    && delivery == ResultDelivery::Stream)
            {
                control
                    .observer
                    .map(|_| &forward as &(dyn Fn(Event<'_>) + Sync))
            } else {
                None
            },
        };
        let output = self.execution.execute(input, native_control);
        check_stop(control.stop)?;
        let output = output?;
        if delivery == ResultDelivery::Stream && operation.delivery == Delivery::CallerStepped {
            let callback = Callback::new(Control {
                stop: control.stop,
                observer: control.observer,
            });
            callback.emit(Event::Output(output.as_ref()));
            callback.finish()?;
            check_stop(control.stop)?;
        }
        Ok(output)
    }
}

fn check_stop(stop: Option<&StopToken>) -> Result<()> {
    if stop.is_some_and(StopToken::requested) {
        Err(crate::Error::Stopped.into())
    } else {
        Ok(())
    }
}
