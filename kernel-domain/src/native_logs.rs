//! Connect native backend logging to the existing official Kernel log entry.
use atelier_native as abi;
use atelier_native_backends::native_log::{self, Record};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct State {
    client: Option<u64>,
    started: bool,
    pending: Vec<Record>,
}
static GLOBAL: Mutex<State> = Mutex::new(State {
    client: None,
    started: false,
    pending: Vec::new(),
});

pub fn install() -> Result<(), abi::Error> {
    native_log::install_global(Arc::new(|record| {
        let mut state = GLOBAL.lock().unwrap();
        if !state.started {
            state.pending.push(record);
        } else if let Some(client) = state.client {
            // Keep the client valid until this global write has returned.
            // Task-scoped writes do not take this lock.
            write(client, record);
        }
    }))
    .map_err(|_| "native log sink already installed".into())
}

pub fn set_client(client: u64) {
    GLOBAL.lock().unwrap().client = Some(client);
}

pub fn start(scope: u64) {
    let pending = {
        let mut state = GLOBAL.lock().unwrap();
        state.started = true;
        std::mem::take(&mut state.pending)
    };
    for record in pending {
        write(scope, record);
    }
}

pub fn clear_client() {
    let mut state = GLOBAL.lock().unwrap();
    state.client = None;
    state.pending.clear();
}

pub fn write(scope: u64, record: Record) {
    let _ = abi::log(
        scope,
        record.level.kernel_label(),
        &format!(
            "[{} {}] {}",
            record.backend, record.native_level, record.message
        ),
        None,
    );
}
