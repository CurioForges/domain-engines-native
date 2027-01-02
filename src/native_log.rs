//! Process-wide native callbacks; attribution is restricted to the actual calling thread.
use std::{
    cell::RefCell,
    collections::BTreeMap,
    ffi::{CStr, c_char},
    marker::PhantomData,
    rc::Rc,
    sync::{Arc, OnceLock},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Level {
    Debug,
    Warning,
    Error,
    Unspecified,
}

impl Level {
    pub fn kernel_label(self) -> &'static str {
        match self {
            Self::Debug | Self::Unspecified => "debug",
            Self::Warning => "warn",
            Self::Error => "error",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Record {
    pub backend: &'static str,
    pub level: Level,
    pub native_level: &'static str,
    pub message: String,
}

pub type Sink = dyn Fn(Record) + Send + Sync;
static GLOBAL: OnceLock<Arc<Sink>> = OnceLock::new();

/// Install once before opening the native libraries. The sink must not reenter them.
pub fn install_global(sink: Arc<Sink>) -> Result<(), Arc<Sink>> {
    GLOBAL.set(sink)
}

#[derive(Default)]
struct ThreadLog {
    sink: Option<Arc<Sink>>,
    // CONT is a continuation, not a new severity. Never share its predecessor
    // across native libraries, threads, or invocation boundaries.
    previous: BTreeMap<&'static str, i32>,
}
thread_local! {
    static CURRENT: RefCell<ThreadLog> = RefCell::new(ThreadLog::default());
}

pub(crate) struct Scope {
    previous: Option<ThreadLog>,
    _thread: PhantomData<Rc<()>>,
}

pub(crate) fn scoped(sink: Option<Arc<Sink>>) -> Scope {
    let previous = CURRENT.with(|current| {
        current.replace(ThreadLog {
            sink,
            previous: BTreeMap::new(),
        })
    });
    Scope {
        previous: Some(previous),
        _thread: PhantomData,
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        CURRENT.with(|current| {
            current.replace(self.previous.take().expect("active log scope"));
        });
    }
}

// All three pinned native headers define identical enum discriminants.
fn receive(backend: &'static str, raw: i32, message: &str) {
    let (level, sink) = CURRENT.with(|current| {
        let mut current = current.borrow_mut();
        let effective = if raw == 5 {
            current.previous.get(backend).copied().unwrap_or(0)
        } else {
            current.previous.insert(backend, raw);
            raw
        };
        (effective, current.sink.clone())
    });
    let level = match level {
        1 => Level::Debug,
        2 => return, // INFO and its continuations must never reach a sink.
        3 => Level::Warning,
        4 => Level::Error,
        _ => Level::Unspecified,
    };
    let native_level = match raw {
        1 => "debug",
        3 => "warn",
        4 => "error",
        5 => "cont",
        _ => "none",
    };
    let record = Record {
        backend,
        level,
        native_level,
        message: message.to_owned(),
    };
    if let Some(sink) = sink.as_ref().or_else(|| GLOBAL.get()) {
        sink(record);
    } else {
        // Standalone backend clients have no Kernel session. In the domain,
        // the global sink is installed before initialization, so no duplicate.
        eprint!("{message}");
    }
}

/// The native callback owns the C string only until it returns.
pub(crate) unsafe fn callback(backend: &'static str, raw: i32, text: *const c_char) {
    if text.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let text = unsafe { CStr::from_ptr(text) }.to_string_lossy();
        receive(backend, raw, &text);
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn foreign_thread_uses_independent_sink() {
        let independent = Arc::new(Mutex::new(Vec::new()));
        let global = independent.clone();
        assert!(install_global(Arc::new(move |r| global.lock().unwrap().push(r))).is_ok());
        let scoped_records = Arc::new(Mutex::new(Vec::new()));
        let local = scoped_records.clone();
        let guard = scoped(Some(Arc::new(move |r| local.lock().unwrap().push(r))));
        receive("llama.cpp", 3, "call thread");
        std::thread::spawn(|| {
            receive("llama.cpp", 2, "foreign info");
            receive("llama.cpp", 4, "foreign error");
        })
        .join()
        .unwrap();
        drop(guard);
        assert_eq!(scoped_records.lock().unwrap()[0].message, "call thread");
        let independent = independent.lock().unwrap();
        assert_eq!(independent.len(), 1);
        assert_eq!(independent[0].message, "foreign error");
        assert_eq!(independent[0].level, Level::Error);
    }

    #[test]
    fn level_filter_and_scope_isolation() {
        let deliver = |label| {
            let records = Arc::new(Mutex::new(Vec::new()));
            let sink = records.clone();
            let scope = scoped(Some(Arc::new(move |r| sink.lock().unwrap().push(r))));
            receive("llama.cpp", 2, "native info");
            receive("llama.cpp", 5, ".");
            receive("llama.cpp", 3, label);
            receive("llama.cpp", 5, " continuation");
            receive("whisper.cpp", 5, "other backend");
            receive("audio.cpp", 1, "trace");
            receive("audio.cpp", 4, "failure");
            drop(scope);
            let records = records.lock().unwrap();
            assert_eq!(records.len(), 5);
            assert_eq!(records[0].message, label);
            assert_eq!(records[0].level, Level::Warning);
            assert_eq!(records[1].level, Level::Warning);
            assert_eq!(records[2].level, Level::Unspecified);
            assert_eq!(records[3].level, Level::Debug);
            assert_eq!(records[4].level, Level::Error);
        };
        std::thread::scope(|s| {
            s.spawn(|| deliver("first"));
            s.spawn(|| deliver("second"));
        });
    }
}
