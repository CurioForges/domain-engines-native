use super::{
    Adapter, Business, Catalog, Context, Delivery, Emit, Error, Observation, Plan, Result, Route,
    Services,
};
use crate::{Device, DeviceKind, DeviceUse, Registry, StopToken};
use serde_json::Value;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{Arc, Condvar, Mutex, mpsc},
    thread::{self, JoinHandle},
    time::Duration,
};

type OpenRegistry = dyn Fn(Option<&str>) -> crate::Result<Registry> + Send + Sync;
const RESOURCE_REFRESH: Duration = Duration::from_millis(250);

pub struct Request {
    /// The kernel-assigned delivery ID, supplied by the processor.
    pub message_id: String,
    pub data: Value,
    pub emit: Option<Arc<Emit>>,
    pub services: Services,
}

pub struct Job(mpsc::Receiver<Result<Value>>);

impl Job {
    pub fn wait(self) -> Result<Value> {
        self.0.recv().unwrap_or(Err(Error::Closed))
    }
}

struct Call {
    request: Request,
    reply: mpsc::Sender<Result<Value>>,
    stop: StopToken,
}

impl Call {
    fn new(request: Request) -> (Self, Job) {
        let (reply, receive) = mpsc::channel();
        (
            Self {
                request,
                reply,
                stop: StopToken::default(),
            },
            Job(receive),
        )
    }

    fn finish(self, result: Result<Value>) {
        let _ = self.reply.send(result);
    }
}

struct Pending {
    call: Call,
    asset: Arc<dyn Adapter>,
    route: Route,
    session: Option<String>,
    rejected_gpu_room: BTreeMap<String, u64>,
}

struct Session {
    asset: Arc<dyn Adapter>,
    route: Route,
    ready: bool,
    stop: StopToken,
    calls: VecDeque<Call>,
}

#[derive(Default)]
struct State {
    waiting: VecDeque<Pending>,
    sessions: BTreeMap<String, Session>,
    active: BTreeMap<String, StopToken>,
    standard_gpus: BTreeSet<String>,
    /// Deferred commitments by physical GPU, separate from live device usage.
    gpu_commitments: BTreeMap<String, u64>,
    /// In-memory index of successful observations for the current asset configuration.
    gpu_loads: BTreeMap<GpuLoadKey, u64>,
    allocating: bool,
    workers: usize,
    closed: bool,
}

impl State {
    fn head(&self) -> Option<usize> {
        self.waiting
            .iter()
            .position(|item| item.route.business != Business::Inference)
            .or_else(|| (!self.waiting.is_empty()).then_some(0))
    }

    fn take_waiting(&mut self, id: &str) -> Option<Call> {
        if let Some(index) = self
            .waiting
            .iter()
            .position(|item| item.call.request.message_id == id)
        {
            let item = self.waiting.remove(index).expect("waiting message");
            if let Some(session) = item.session {
                self.sessions.remove(&session);
            }
            return Some(item.call);
        }
        self.sessions.values_mut().find_map(|item| {
            let index = item
                .calls
                .iter()
                .position(|call| call.request.message_id == id)?;
            item.calls.remove(index)
        })
    }

    fn finish_session(&mut self, id: &str, error: fn() -> Error) {
        if let Some(session) = self.sessions.remove(id) {
            session.stop.request();
            for call in session.calls {
                call.finish(Err(error()));
            }
        }
        if let Some(index) = self
            .waiting
            .iter()
            .position(|item| item.session.as_deref() == Some(id))
        {
            self.waiting
                .remove(index)
                .expect("waiting session open")
                .call
                .finish(Err(error()));
        }
    }
}

struct Core {
    state: Mutex<State>,
    notify: Condvar,
    catalog: Catalog,
    registry: Arc<OpenRegistry>,
}

pub struct Scheduler {
    core: Arc<Core>,
    dispatcher: Mutex<Option<JoinHandle<()>>>,
}

impl Scheduler {
    /// Use the verified native libraries that belong to the current build.
    ///
    /// # Safety
    /// The DLL directories must contain the trusted, pinned native build.
    pub unsafe fn with_builtins(catalog: Catalog) -> Result<Self> {
        Self::start(catalog, |backend| unsafe {
            if let Some(id) = backend {
                let mut registry = Registry::default();
                registry.open_builtin(id)?;
                Ok(registry)
            } else {
                Registry::with_builtins()
            }
        })
    }

    /// Each registry is opened and used on its owning thread.
    pub fn start(
        catalog: Catalog,
        registry: impl Fn(Option<&str>) -> crate::Result<Registry> + Send + Sync + 'static,
    ) -> Result<Self> {
        let core = Arc::new(Core {
            state: Mutex::new(State::default()),
            notify: Condvar::new(),
            catalog,
            registry: Arc::new(registry),
        });
        let server = core.clone();
        let (ready, started) = mpsc::sync_channel::<Result<()>>(0);
        let dispatcher = thread::Builder::new()
            .name("engine-dispatch".into())
            .spawn(move || match (server.registry)(None) {
                Ok(registry) => {
                    let _ = ready.send(Ok(()));
                    server.dispatch(&registry);
                }
                Err(error) => {
                    let _ = ready.send(Err(error.into()));
                }
            })?;
        started.recv().map_err(|_| Error::Closed)??;
        Ok(Self {
            core,
            dispatcher: Mutex::new(Some(dispatcher)),
        })
    }

    pub fn catalog(&self) -> &Catalog {
        &self.core.catalog
    }

    /// Supply previously recorded predictions for this catalog and loading configuration.
    pub fn restore_gpu_loads(&self, predictions: impl IntoIterator<Item = (GpuLoadKey, u64)>) {
        self.core
            .state
            .lock()
            .unwrap()
            .gpu_loads
            .extend(predictions);
    }

    pub fn ordinary(&self, route: Route, model: &str, request: Request) -> Result<Job> {
        self.enqueue(route, model, None, request)
    }

    /// The identity and lifetime come from the upstream session authority.
    pub fn open_session(
        &self,
        route: Route,
        id: &str,
        model: &str,
        request: Request,
    ) -> Result<Job> {
        self.enqueue(route, model, Some(id), request)
    }

    fn enqueue(
        &self,
        route: Route,
        model: &str,
        session: Option<&str>,
        request: Request,
    ) -> Result<Job> {
        let asset = self.core.catalog.0.get(model).ok_or(Error::UnknownModel)?;
        validate(asset.as_ref(), route, session.is_some(), &request)?;
        let mut state = self.core.state.lock().unwrap();
        if state.closed {
            return Err(Error::Closed);
        }
        if let Some(id) = session {
            if state.sessions.contains_key(id) {
                return Err(Error::InvalidInput("session resource already exists"));
            }
            state.sessions.insert(
                id.to_owned(),
                Session {
                    asset: asset.clone(),
                    route,
                    ready: false,
                    stop: StopToken::default(),
                    calls: VecDeque::new(),
                },
            );
        }
        let (call, job) = Call::new(request);
        state.waiting.push_back(Pending {
            call,
            asset: asset.clone(),
            route,
            session: session.map(str::to_owned),
            rejected_gpu_room: BTreeMap::new(),
        });
        self.core.notify.notify_all();
        Ok(job)
    }

    /// Add only the new turn to the context that belongs to this session.
    pub fn call_session(&self, id: &str, request: Request) -> Result<Job> {
        let mut state = self.core.state.lock().unwrap();
        if state.closed {
            return Err(Error::Closed);
        }
        let session = state
            .sessions
            .get_mut(id)
            .filter(|s| s.ready)
            .ok_or(Error::ContextUnavailable(None))?;
        validate(session.asset.as_ref(), session.route, true, &request)?;
        let (call, job) = Call::new(request);
        session.calls.push_back(call);
        self.core.notify.notify_all();
        Ok(job)
    }

    /// Independent business cancellation. It only removes a waiting call.
    pub fn cancel_queued(&self, message_id: &str) -> bool {
        let mut state = self.core.state.lock().unwrap();
        if let Some(call) = state.take_waiting(message_id) {
            call.finish(Err(Error::QueuedCancelled));
            self.core.notify.notify_all();
            true
        } else {
            false
        }
    }

    /// Stop due to an authoritative invocation cancellation.
    pub fn stop_message(&self, message_id: &str) {
        let mut state = self.core.state.lock().unwrap();
        if let Some(call) = state.take_waiting(message_id) {
            call.finish(Err(Error::Stopped));
            self.core.notify.notify_all();
        } else if let Some(stop) = state.active.get(message_id) {
            stop.request();
        }
    }

    /// Apply an authoritative session close or invalidation.
    pub fn release_session(&self, id: &str) {
        self.core
            .state
            .lock()
            .unwrap()
            .finish_session(id, || Error::Stopped);
        self.core.notify.notify_all();
    }

    pub fn shutdown(&self) {
        self.stop();
        if let Some(dispatcher) = self.dispatcher.lock().unwrap().take() {
            let _ = dispatcher.join();
        }
    }

    pub fn stop(&self) {
        self.core.close();
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        self.core.close();
    }
}

fn validate(asset: &dyn Adapter, route: Route, session: bool, request: &Request) -> Result<()> {
    if !asset.description().supports(route, session, &request.data) {
        return Err(Error::Unsupported(
            "asset business capability or interaction mode",
        ));
    }
    if (route.delivery == Delivery::Stream) != request.emit.is_some() {
        return Err(Error::InvalidInput(
            "output consumer does not match the route",
        ));
    }
    Ok(())
}

impl Core {
    fn close(&self) {
        let mut state = self.state.lock().unwrap();
        state.closed = true;
        for pending in std::mem::take(&mut state.waiting) {
            pending.call.finish(Err(Error::Stopped));
        }
        for session in std::mem::take(&mut state.sessions).into_values() {
            session.stop.request();
            for call in session.calls {
                call.finish(Err(Error::Stopped));
            }
        }
        for stop in state.active.values() {
            stop.request();
        }
        self.notify.notify_all();
    }

    fn dispatch(self: Arc<Self>, registry: &Registry) {
        let mut state = self.state.lock().unwrap();
        loop {
            if state.closed {
                if state.workers == 0 {
                    return;
                }
                state = self.notify.wait(state).unwrap();
                continue;
            }
            let Some(index) = state.head().filter(|_| !state.allocating) else {
                state = self.notify.wait(state).unwrap();
                continue;
            };
            let head = &state.waiting[index];
            let id = head.call.request.message_id.clone();
            let asset = head.asset.clone();
            let standard = head.route.business != Business::Inference;
            drop(state);
            let candidates = registry
                .get(asset.backend())
                .ok_or(Error::Unsupported("asset backend"))
                .and_then(|backend| backend.devices().map_err(Error::from))
                .map(|inventory| (asset.plans(&inventory.devices), inventory.devices));
            state = self.state.lock().unwrap();
            let Some(index) = state
                .head()
                .filter(|index| state.waiting[*index].call.request.message_id == id)
            else {
                continue;
            };
            let head = &state.waiting[index];
            let choice = candidates.and_then(|(plans, devices)| {
                choose(
                    plans,
                    &devices,
                    standard,
                    &state,
                    asset.description().model.as_str(),
                    &head.rejected_gpu_room,
                )
            });
            let choice = match choice {
                Ok(Some(choice)) => choice,
                Ok(None) => {
                    // External users can free memory without notifying this process.
                    state = self.notify.wait_timeout(state, RESOURCE_REFRESH).unwrap().0;
                    continue;
                }
                Err(error) => {
                    let pending = state.waiting.remove(index).expect("queue head");
                    if let Some(id) = pending.session {
                        state.sessions.remove(&id);
                    }
                    pending.call.finish(Err(error));
                    continue;
                }
            };
            let pending = state.waiting.remove(index).expect("queue head");
            let invalidation = pending
                .session
                .as_ref()
                .map(|id| state.sessions[id].stop.clone());
            state.allocating = true;
            let isolated = state.workers == 0;
            state.workers += 1;
            state.standard_gpus.extend(choice.slots.iter().cloned());
            state.active.insert(id.clone(), pending.call.stop.clone());
            let worker = self.clone();
            let session_id = pending.session.clone();
            let slots = choice.slots.clone();
            // A recoverable spawn failure must settle the removed head.
            let spawn_reply = pending.call.reply.clone();
            let spawned = thread::Builder::new()
                .name("engine-execution".into())
                .spawn(move || {
                    worker.run(pending, choice, invalidation, isolated);
                });
            if let Err(error) = spawned {
                state.allocating = false;
                state.workers -= 1;
                state.active.remove(&id);
                for slot in slots {
                    state.standard_gpus.remove(&slot);
                }
                if let Some(session) = session_id {
                    state.finish_session(&session, || Error::ContextUnavailable(None));
                }
                let _ = spawn_reply.send(Err(error.into()));
            }
        }
    }

    fn run(
        self: Arc<Self>,
        mut pending: Pending,
        mut choice: Choice,
        invalidation: Option<StopToken>,
        isolated: bool,
    ) {
        let mut log_scope = pending.call.request.services.log_scope();
        let session = pending.session.clone();
        let mut lease = Lease {
            owner: &self,
            allocated: false,
            slots: std::mem::take(&mut choice.slots),
            commitments: std::mem::take(&mut choice.commitments),
            session: session.as_deref(),
            active: Some(pending.call.request.message_id.clone()),
        };
        let stop = StopToken::either(Some(&pending.call.stop), invalidation.as_ref())
            .expect("message stop");
        let mut context = match self.prepare(&mut pending, &choice, &stop, isolated, &mut lease) {
            Ok(Some(context)) => context,
            Ok(None) => {
                lease.requeue(pending, &stop);
                return;
            }
            Err(error) => {
                drop(lease);
                pending.call.finish(Err(error));
                return;
            }
        };
        lease.allocation_finished();
        let mut call = pending.call;
        call.request
            .services
            .observe(Observation::Allocated(&choice.plan.devices));
        let (result, reusable) = run_context(context.as_mut(), &mut call, &stop);
        let Some(session) = session.as_deref().filter(|_| result.is_ok() && reusable) else {
            drop(context);
            drop(lease);
            call.finish(result);
            return;
        };
        lease.clear_message();
        let mut state = self.state.lock().unwrap();
        let Some(record) = state.sessions.get_mut(session) else {
            drop(state);
            drop(context);
            drop(lease);
            call.finish(Err(Error::Stopped));
            return;
        };
        record.ready = true;
        drop(state);
        drop(log_scope);
        call.finish(result);
        while let Some(mut call) = self.next_turn(session) {
            log_scope = call.request.services.log_scope();
            lease.active = Some(call.request.message_id.clone());
            let stop =
                StopToken::either(Some(&call.stop), invalidation.as_ref()).expect("session stop");
            let (result, reusable) = run_context(context.as_mut(), &mut call, &stop);
            if !reusable {
                drop(context);
                drop(lease);
                let result = result.map_err(|error| match error {
                    Error::Stopped => Error::Stopped,
                    other => Error::ContextUnavailable(Some(Box::new(other))),
                });
                call.finish(result);
                return;
            }
            lease.clear_message();
            drop(log_scope);
            call.finish(result);
        }
    }

    fn prepare(
        &self,
        pending: &mut Pending,
        choice: &Choice,
        stop: &StopToken,
        isolated: bool,
        lease: &mut Lease<'_>,
    ) -> Result<Option<Box<dyn Context>>> {
        check_stop(stop)?;
        let adapter = pending.asset.as_ref();
        let registry = (self.registry)(Some(adapter.backend()))?;
        let backend = registry
            .get(adapter.backend())
            .ok_or(Error::Unsupported("asset backend"))?;
        let before: Vec<_> = choice
            .trials
            .iter()
            .map(|gpu| backend.process_gpu_bytes(&gpu.key.physical_id))
            .collect();
        let services = &pending.call.request.services;
        let context =
            match adapter.open_observed(backend, &choice.plan, pending.route, stop, services) {
                Err(Error::ResourceUnavailable) if !choice.trials.is_empty() => {
                    for trial in &choice.trials {
                        pending
                            .rejected_gpu_room
                            .insert(trial.key.physical_id.clone(), trial.room);
                    }
                    return Ok(None);
                }
                result => result?,
            };
        check_stop(stop)?;
        if choice.trials.is_empty() {
            return Ok(Some(context));
        }

        let local_growth: Vec<_> = choice
            .trials
            .iter()
            .zip(before)
            .map(|(trial, before)| {
                backend
                    .process_gpu_bytes(&trial.key.physical_id)?
                    .checked_sub(before?)
                    .filter(|&bytes| bytes != 0)
            })
            .collect();
        let sample = || -> Result<Vec<_>> {
            let inventory = backend.devices()?;
            choice
                .trials
                .iter()
                .map(|trial| trial.live_memory(&inventory.devices))
                .collect()
        };
        let mut memory = sample()?;
        if choice
            .trials
            .iter()
            .zip(&local_growth)
            .zip(&memory)
            .any(|((trial, &growth), &(_, free))| trial.unreflected(growth, free) != 0)
        {
            // A completed native load can precede the dedicated usage update in PDH.
            thread::sleep(RESOURCE_REFRESH);
            check_stop(stop)?;
            memory = sample()?;
        }
        let mut checks = Vec::new();
        let mut admitted = true;
        for ((trial, growth), (total, free)) in choice.trials.iter().zip(local_growth).zip(memory) {
            let id = &trial.key.physical_id;
            let committed = self
                .state
                .lock()
                .unwrap()
                .gpu_commitments
                .get(id)
                .copied()
                .unwrap_or(0);
            let occupied = total.saturating_sub(free);
            // Vulkan can allocate local memory before those bytes become resident
            // in the whole-card WDDM counter. Cover the measured outstanding
            // difference with the existing lease commitment, including across the
            // next serialized allocation. WDDM remains the usage authority.
            let outstanding = trial.unreflected(growth, free);
            let effective_commitment = committed
                .saturating_add(trial.deferred)
                .saturating_add(outstanding);
            if occupied.saturating_add(effective_commitment)
                > gpu_limit(total, pending.route.business != Business::Inference)
            {
                pending.rejected_gpu_room.insert(id.clone(), trial.room);
                admitted = false;
            } else if outstanding != 0 {
                lease.commitments.push((id.clone(), outstanding));
            }
            let observed = growth.filter(|_| isolated);
            checks.push((trial, total, free, effective_commitment, observed));
        }
        check_stop(stop)?;
        for (trial, total, free, committed, observed) in checks {
            if admitted
                && let Some(bytes) = observed.filter(|bytes| Some(*bytes) != trial.predicted)
                && services
                    .record_gpu_load
                    .as_ref()
                    .is_none_or(|record| record(&trial.key, bytes))
            {
                self.state
                    .lock()
                    .unwrap()
                    .gpu_loads
                    .insert(trial.key.clone(), bytes);
            }
            services.observe(Observation::GpuLoadChecked {
                physical_id: &trial.key.physical_id,
                predicted_bytes: trial.predicted,
                observed_bytes: observed,
                total_bytes: total,
                available_bytes: free,
                committed_bytes: committed,
                admitted,
            });
        }
        Ok(admitted.then_some(context))
    }

    fn next_turn(&self, id: &str) -> Option<Call> {
        let mut state = self.state.lock().unwrap();
        loop {
            let session = state.sessions.get_mut(id)?;
            if let Some(call) = session.calls.pop_front() {
                state
                    .active
                    .insert(call.request.message_id.clone(), call.stop.clone());
                return Some(call);
            }
            state = self.notify.wait(state).unwrap();
        }
    }
}

struct Lease<'a> {
    owner: &'a Core,
    allocated: bool,
    slots: Vec<String>,
    commitments: Vec<(String, u64)>,
    session: Option<&'a str>,
    active: Option<String>,
}

impl Lease<'_> {
    fn requeue(&mut self, pending: Pending, stop: &StopToken) {
        let mut state = self.owner.state.lock().unwrap();
        if state.closed || stop.requested() {
            pending.call.finish(Err(Error::Stopped));
        } else {
            self.session = None;
            // The trial was the head of its priority class when selected.
            state.waiting.push_front(pending);
        }
    }

    fn allocation_finished(&mut self) {
        let mut state = self.owner.state.lock().unwrap();
        for (gpu, bytes) in &self.commitments {
            *state.gpu_commitments.entry(gpu.clone()).or_default() += bytes;
        }
        self.allocated = true;
        state.allocating = false;
        self.owner.notify.notify_all();
    }

    fn clear_message(&mut self) {
        if let Some(id) = self.active.take() {
            self.owner.state.lock().unwrap().active.remove(&id);
        }
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        let mut state = self.owner.state.lock().unwrap();
        if self.allocated {
            // WDDM cannot identify which lease has fulfilled its commitment.
            // Keep the full commitment until the native context has gone.
            for (gpu, bytes) in &self.commitments {
                let total = state
                    .gpu_commitments
                    .get_mut(gpu)
                    .expect("admitted GPU commitment");
                *total -= bytes;
                if *total == 0 {
                    state.gpu_commitments.remove(gpu);
                }
            }
        } else {
            state.allocating = false;
        }
        for slot in &self.slots {
            state.standard_gpus.remove(slot);
        }
        if let Some(id) = self.active.take() {
            state.active.remove(&id);
        }
        if let Some(id) = self.session {
            state.finish_session(id, || Error::ContextUnavailable(None));
        }
        state.workers -= 1;
        self.owner.notify.notify_all();
    }
}

fn run_context(
    context: &mut dyn Context,
    call: &mut Call,
    stop: &StopToken,
) -> (Result<Value>, bool) {
    if let Err(error) = check_stop(stop) {
        return (Err(error), true);
    }
    match context.execute_with_services(
        std::mem::take(&mut call.request.data),
        call.request.emit.as_deref(),
        stop,
        &call.request.services,
    ) {
        Ok(_) if stop.requested() => (Err(Error::Stopped), false),
        Ok(value) => (Ok(value), true),
        Err(error) => (Err(error.error), error.resumable),
    }
}

pub(super) fn check_stop(stop: &StopToken) -> Result<()> {
    if stop.requested() {
        Err(Error::Stopped)
    } else {
        Ok(())
    }
}

struct Choice {
    plan: Plan,
    slots: Vec<String>,
    commitments: Vec<(String, u64)>,
    trials: Vec<GpuTrial>,
}

#[derive(Clone, Ord, PartialOrd, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GpuLoadKey {
    model: String,
    physical_id: String,
    device_name: String,
    driver: String,
    total_bytes: u64,
}

impl GpuLoadKey {
    pub fn model(&self) -> &str {
        &self.model
    }
}

struct GpuTrial {
    key: GpuLoadKey,
    predicted: Option<u64>,
    free_before: u64,
    room: u64,
    deferred: u64,
}

impl GpuTrial {
    fn live_memory(&self, devices: &[Device]) -> Result<(u64, u64)> {
        devices
            .iter()
            .find_map(|device| {
                (device.physical_id.as_ref() == Some(&self.key.physical_id)
                    && device.driver == self.key.driver)
                    .then_some(())?;
                Some((device.total_bytes?, device.available_bytes?))
            })
            .ok_or(Error::Unsupported("GPU memory facts after native load"))
    }

    fn unreflected(&self, growth: Option<u64>, free: u64) -> u64 {
        growth
            .unwrap_or(0)
            .saturating_sub(self.free_before.saturating_sub(free))
    }
}

fn gpu_limit(total: u64, standard: bool) -> u64 {
    if standard {
        total
    } else {
        total - total.div_ceil(5)
    }
}

fn choose(
    plans: Vec<Plan>,
    devices: &[Device],
    standard: bool,
    state: &State,
    model: &str,
    rejected: &BTreeMap<String, u64>,
) -> Result<Option<Choice>> {
    let mut waiting = false;
    let mut best = None;
    let mut best_rank = Vec::new();
    for plan in plans {
        let mut fit = true;
        let mut gpus = BTreeSet::new();
        let mut commitments = Vec::new();
        let mut trials = Vec::new();
        let mut rank = Vec::new();
        let mut allowed = !plan.devices.is_empty();
        for demand in &plan.devices {
            let Some(device) = devices.iter().find(|device| device.id == demand.device) else {
                allowed = false;
                break;
            };
            if device.selection == DeviceUse::ReportedOnly
                || demand
                    .bytes
                    .is_some_and(|bytes| demand.deferred_bytes > bytes)
            {
                allowed = false;
                break;
            }
            let gpu = matches!(device.kind, DeviceKind::Gpu | DeviceKind::IntegratedGpu);
            if gpu {
                let (Some(id), Some(total), Some(free)) = (
                    &device.physical_id,
                    device.total_bytes,
                    device.available_bytes,
                ) else {
                    allowed = false;
                    break;
                };
                let limit = gpu_limit(total, standard);
                if !gpus.insert(id.clone())
                    || demand
                        .bytes
                        .is_some_and(|bytes| bytes == 0 || bytes > limit)
                    || demand.deferred_bytes > limit
                {
                    allowed = false;
                    break;
                }
                let occupied = total.saturating_sub(free);
                let committed = state.gpu_commitments.get(id).copied().unwrap_or(0);
                let room = limit.saturating_sub(occupied).saturating_sub(committed);
                fit &= !standard || !state.standard_gpus.contains(id);
                if let Some(bytes) = demand.bytes {
                    fit &= bytes <= room;
                } else {
                    let key = GpuLoadKey {
                        model: model.into(),
                        physical_id: id.clone(),
                        device_name: device.name.clone(),
                        driver: device.driver.clone(),
                        total_bytes: total,
                    };
                    let predicted = state.gpu_loads.get(&key).copied();
                    fit &= room > demand.deferred_bytes
                        && predicted.unwrap_or(0).saturating_add(demand.deferred_bytes) <= room
                        && rejected.get(id).is_none_or(|&failed_at| room > failed_at);
                    trials.push(GpuTrial {
                        key,
                        predicted,
                        free_before: free,
                        room,
                        deferred: demand.deferred_bytes,
                    });
                }
                rank.push((free.saturating_sub(committed), Reverse(id.clone())));
                if demand.deferred_bytes != 0 {
                    commitments.push((id.clone(), demand.deferred_bytes));
                }
            } else if device.kind == DeviceKind::Cpu && demand.deferred_bytes == 0 {
                let Some(bytes) = demand.bytes else {
                    allowed = false;
                    break;
                };
                if bytes != 0 {
                    let (Some(total), Some(free)) = (device.total_bytes, device.available_bytes)
                    else {
                        allowed = false;
                        break;
                    };
                    allowed &= bytes <= total;
                    fit &= bytes <= free;
                }
            } else {
                allowed = false;
                break;
            }
        }
        if !allowed {
            continue;
        }
        if !fit {
            waiting = true;
            continue;
        }
        let choice = Choice {
            plan,
            commitments,
            trials,
            slots: if standard {
                gpus.into_iter().collect()
            } else {
                vec![]
            },
        };
        if standard {
            return Ok(Some(choice));
        }
        rank.sort_unstable_by(|a, b| b.cmp(a));
        if best.is_none() || rank > best_rank {
            best_rank = rank;
            best = Some(choice);
        }
    }
    if best.is_some() || waiting {
        Ok(best)
    } else {
        Err(Error::ResourceUnavailable)
    }
}

#[cfg(test)]
mod tests;
