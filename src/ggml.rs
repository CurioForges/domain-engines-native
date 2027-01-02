use crate::{Device, DeviceId, DeviceKind, DeviceUse, Error, Inventory, Result};
use libloading::Library;
use libloading::os::windows::{
    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, Library as WindowsLibrary,
};
use std::{
    ffi::{CStr, c_char, c_void},
    mem::MaybeUninit,
    path::Path,
};

#[allow(non_camel_case_types, non_upper_case_globals, dead_code)]
mod raw {
    include!(concat!(env!("OUT_DIR"), "/ggml-device.rs"));
}

pub(crate) type RawDevice = *mut c_void;

pub(crate) fn open_dll(directory: &Path, name: &str) -> Result<Library> {
    let path = directory.join(name).canonicalize()?;
    // All callers use a pinned native build directory. The flags give Windows
    // the absolute directory of this DLL when it resolves that DLL's imports.
    unsafe {
        WindowsLibrary::load_with_flags(
            &path,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        )
    }
    .map(Library::from)
    .map_err(|err| Error::native("LoadLibraryExW", None, format!("{}: {err}", path.display())))
}

pub(crate) struct Ggml {
    registries: Library,
    base: Library,
}

impl Ggml {
    pub fn open(directory: &Path, engine: &str) -> Result<Self> {
        Self::open_with_stem(directory, &format!("atelier-{engine}-ggml"))
    }

    pub(crate) fn open_with_stem(directory: &Path, stem: &str) -> Result<Self> {
        Ok(Self {
            registries: open_dll(directory, &format!("{stem}.dll"))?,
            base: open_dll(directory, &format!("{stem}-base.dll"))?,
        })
    }

    #[cfg(feature = "audio-cpp")]
    pub(crate) fn registry_device(&self, id: &DeviceId) -> Result<(String, i32)> {
        let (device, _) = select_device(&self.raw_devices()?, id)?;
        let owner = symbol::<unsafe extern "C" fn(RawDevice) -> *mut c_void>(
            &self.base,
            b"ggml_backend_dev_backend_reg\0",
        )?;
        let name = symbol::<unsafe extern "C" fn(*mut c_void) -> *const c_char>(
            &self.base,
            b"ggml_backend_reg_name\0",
        )?;
        let count = symbol::<unsafe extern "C" fn(*mut c_void) -> usize>(
            &self.base,
            b"ggml_backend_reg_dev_count\0",
        )?;
        let get = symbol::<unsafe extern "C" fn(*mut c_void, usize) -> RawDevice>(
            &self.base,
            b"ggml_backend_reg_dev_get\0",
        )?;
        let owner = unsafe { owner(device) };
        let index = (0..unsafe { count(owner) })
            .find(|&index| unsafe { get(owner, index) } == device)
            .and_then(|index| i32::try_from(index).ok())
            .ok_or(Error::Invalid("GGML registry device ordinal"))?;
        Ok((unsafe { native_string(name(owner)) }, index))
    }

    pub fn devices(&self, windows: &crate::windows_gpu::Facts) -> Result<Inventory> {
        let properties = symbol::<unsafe extern "C" fn(RawDevice, *mut raw::ggml_backend_dev_props)>(
            &self.base,
            b"ggml_backend_dev_get_props\0",
        )?;
        let registry = symbol::<unsafe extern "C" fn(RawDevice) -> *mut c_void>(
            &self.base,
            b"ggml_backend_dev_backend_reg\0",
        )?;
        let registry_name = symbol::<unsafe extern "C" fn(*mut c_void) -> *const c_char>(
            &self.base,
            b"ggml_backend_reg_name\0",
        )?;
        let mut devices: Vec<_> = self
            .raw_devices()?
            .into_iter()
            .enumerate()
            .map(|(index, (raw, kind))| {
                // Pointers belong to the live GGML registry; strings are copied.
                let (native_id, name, driver, physical_id, free, total) = unsafe {
                    // Zero the extra trailing capability flag for the older DLL.
                    let mut info = MaybeUninit::<raw::ggml_backend_dev_props>::zeroed();
                    properties(raw, info.as_mut_ptr());
                    let info = info.assume_init();
                    (
                        native_string(info.name),
                        native_string(info.description),
                        native_string(registry_name(registry(raw))),
                        (!info.device_id.is_null()).then(|| native_string(info.device_id)),
                        info.memory_free,
                        info.memory_total,
                    )
                };
                let selection = match kind {
                    DeviceKind::Cpu => DeviceUse::Host,
                    DeviceKind::Gpu | DeviceKind::IntegratedGpu => DeviceUse::Offload,
                    _ => DeviceUse::ReportedOnly,
                };
                // GPU capacity/usage originates only from Windows WDDM below.
                let native_memory =
                    !matches!(kind, DeviceKind::Gpu | DeviceKind::IntegratedGpu) && total != 0;
                Device {
                    id: DeviceId(index.to_string()),
                    native_id,
                    name,
                    driver,
                    kind,
                    selection,
                    physical_id,
                    total_bytes: native_memory.then_some(total as u64),
                    available_bytes: native_memory.then_some(free as u64),
                }
            })
            .collect();
        let mut unavailable = vec![];
        if devices
            .iter()
            .any(|device| matches!(device.kind, DeviceKind::Gpu | DeviceKind::IntegratedGpu))
        {
            let facts = match windows.snapshot() {
                Ok(facts) => facts,
                Err(error) => {
                    unavailable.push(("Windows WDDM".into(), error));
                    Default::default()
                }
            };
            for device in &mut devices {
                if !matches!(device.kind, DeviceKind::Gpu | DeviceKind::IntegratedGpu) {
                    continue;
                }
                let memory = device
                    .physical_id
                    .as_deref()
                    .and_then(crate::windows_gpu::PciAddress::parse)
                    .and_then(|pci| facts.get(&pci));
                if let Some(memory) = memory {
                    device.total_bytes = Some(memory.total);
                    device.available_bytes = Some(memory.available);
                } else {
                    device.selection = DeviceUse::ReportedOnly;
                    device.total_bytes = None;
                    device.available_bytes = None;
                    unavailable.push((
                        device.native_id.clone(),
                        Error::Unsupported("Windows dedicated GPU memory facts unavailable"),
                    ));
                }
            }
        }
        Ok(Inventory {
            devices,
            unavailable,
        })
    }

    pub fn require_row_split(&self, ids: &[DeviceId], explicit_weights: bool) -> Result<()> {
        let devices = self.raw_devices()?;
        let selected = ids
            .iter()
            .map(|id| select_device(&devices, id).map(|(device, _)| device))
            .collect::<Result<Vec<_>>>()?;
        let registry = symbol::<unsafe extern "C" fn(RawDevice) -> *mut c_void>(
            &self.base,
            b"ggml_backend_dev_backend_reg\0",
        )?;
        let proc_address = symbol::<unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void>(
            &self.base,
            b"ggml_backend_reg_get_proc_address\0",
        )?;
        let count = symbol::<unsafe extern "C" fn(*mut c_void) -> usize>(
            &self.base,
            b"ggml_backend_reg_dev_count\0",
        )?;
        let get = symbol::<unsafe extern "C" fn(*mut c_void, usize) -> RawDevice>(
            &self.base,
            b"ggml_backend_reg_dev_get\0",
        )?;
        // llama.cpp indexes the same weights by the selected device order,
        // while the split buffer indexes by native registry ordinal. A prefix
        // with explicit weights is safe because the tail is padded with zeros.
        let first = selected
            .first()
            .ok_or(Error::Invalid("row split device set"))?;
        let registry = unsafe { registry(*first) };
        let supported = unsafe {
            let native_count = count(registry);
            !proc_address(registry, c"ggml_backend_split_buffer_type".as_ptr()).is_null()
                && native_count >= selected.len()
                && (native_count == selected.len() || explicit_weights)
                && selected
                    .iter()
                    .enumerate()
                    .all(|(index, &device)| get(registry, index) == device)
        };
        if supported {
            Ok(())
        } else {
            Err(Error::Unsupported(
                "row split requires a native split buffer and registry order; a prefix requires explicit weights",
            ))
        }
    }

    pub fn raw_devices(&self) -> Result<Vec<(RawDevice, DeviceKind)>> {
        let count = symbol::<unsafe extern "C" fn() -> usize>(
            &self.registries,
            b"ggml_backend_dev_count\0",
        )?;
        let get = symbol::<unsafe extern "C" fn(usize) -> RawDevice>(
            &self.registries,
            b"ggml_backend_dev_get\0",
        )?;
        let kind = symbol::<unsafe extern "C" fn(RawDevice) -> u32>(
            &self.base,
            b"ggml_backend_dev_type\0",
        )?;
        // Enumeration does not register or unload any backends.
        Ok(unsafe {
            (0..count())
                .map(|index| {
                    let device = get(index);
                    let kind = match kind(device) {
                        0 => DeviceKind::Cpu,
                        1 => DeviceKind::Gpu,
                        2 => DeviceKind::IntegratedGpu,
                        3 => DeviceKind::Accelerator,
                        _ => DeviceKind::Unknown,
                    };
                    (device, kind)
                })
                .collect()
        })
    }
}

pub(crate) fn select_device(
    devices: &[(RawDevice, DeviceKind)],
    id: &DeviceId,
) -> Result<(RawDevice, DeviceKind)> {
    id.0.parse::<usize>()
        .ok()
        .and_then(|index| devices.get(index))
        .copied()
        .ok_or(Error::Invalid("GGML device selector"))
}

fn symbol<T: Copy>(library: &Library, name: &[u8]) -> Result<T> {
    // Each call site specifies the signature from the pinned GGML C headers.
    unsafe { library.get::<T>(name) }
        .map(|symbol| *symbol)
        .map_err(|error| Error::native("GetProcAddress", None, error.to_string()))
}

pub(crate) unsafe fn native_string(pointer: *const c_char) -> String {
    if pointer.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}
