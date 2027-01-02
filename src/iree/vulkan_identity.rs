//! Match IREE's UUID-based Vulkan HAL selectors to native Windows adapters.
//!
//! Vulkan supplies identity and type only. Dedicated memory is always read
//! by the shared DXGI/PDH provider, never by a second Vulkan budget counter.
use crate::{
    Device, DeviceKind, Error, Result,
    windows_gpu::{Facts, PciAddress},
};
use ash::{Entry, Instance, vk};
use std::collections::BTreeMap;

pub(super) struct Probe {
    instance: Instance,
    // The instance's function table borrows the loaded Vulkan loader DLL.
    _entry: Entry,
}

impl Drop for Probe {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) };
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Identity {
    kind: DeviceKind,
    luid: Option<[u8; 8]>,
    pci: Option<PciAddress>,
}

fn vk_error(operation: &'static str, error: vk::Result) -> Error {
    Error::native(operation, i64::from(error.as_raw()), format!("{error:?}"))
}

impl Probe {
    fn new() -> Result<Self> {
        let entry = unsafe { Entry::load() }
            .map_err(|error| Error::native("load Vulkan loader", None, error.to_string()))?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        let create = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = unsafe { entry.create_instance(&create, None) }
            .map_err(|error| vk_error("vkCreateInstance", error))?;
        Ok(Self {
            instance,
            _entry: entry,
        })
    }

    fn identities(&self) -> Result<BTreeMap<String, Option<Identity>>> {
        let devices = unsafe { self.instance.enumerate_physical_devices() }
            .map_err(|error| vk_error("vkEnumeratePhysicalDevices", error))?;
        let mut identities = BTreeMap::new();
        for device in devices {
            let mut identity = vk::PhysicalDeviceIDProperties::default();
            let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut identity);
            unsafe {
                self.instance
                    .get_physical_device_properties2(device, &mut props)
            };
            let kind = match props.properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => DeviceKind::Gpu,
                vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceKind::IntegratedGpu,
                vk::PhysicalDeviceType::CPU => DeviceKind::Cpu,
                _ => DeviceKind::Unknown,
            };
            // Vulkan guarantees a valid deviceLUID only when deviceLUIDValid is true.
            // The WDDM provider independently refuses ambiguous linked adapters.
            let pci = (matches!(kind, DeviceKind::Gpu | DeviceKind::IntegratedGpu)
                && identity.device_luid_valid == vk::TRUE
                && identity.device_node_mask == 1)
                .then(|| PciAddress::from_luid(identity.device_luid))
                .flatten();
            let uuid = uuid_text(identity.device_uuid);
            let native = Identity {
                kind,
                luid: (identity.device_luid_valid == vk::TRUE).then_some(identity.device_luid),
                pci,
            };
            // Multiple ICD entries can expose the exact same physical UUID/LUID.
            // Deduplicate identical identity facts; reject only a true conflict.
            insert_identity(&mut identities, uuid, native);
        }
        Ok(identities)
    }
}

fn insert_identity(
    identities: &mut BTreeMap<String, Option<Identity>>,
    uuid: String,
    native: Identity,
) {
    identities
        .entry(uuid)
        .and_modify(|slot| {
            if *slot != Some(native) {
                *slot = None;
            }
        })
        .or_insert(Some(native));
}

// Exact textual representation used by IREE's vulkan_driver.cc.
fn uuid_text(bytes: [u8; 16]) -> String {
    let mut text = String::with_capacity(36);
    use std::fmt::Write;
    for (index, byte) in bytes.iter().enumerate() {
        if matches!(index, 4 | 6 | 8 | 10) {
            text.push('-');
        }
        write!(&mut text, "{byte:02x}").expect("writing to String cannot fail");
    }
    text
}

pub(super) fn enrich(
    probe: &mut Option<Probe>,
    windows: &Facts,
    devices: &mut [Device],
) -> Result<()> {
    if probe.is_none() {
        *probe = Some(Probe::new()?);
    }
    let identities = probe.as_ref().expect("initialized probe").identities()?;
    let memory = windows.snapshot()?;
    for device in devices {
        let Some(Some(identity)) = identities.get(&device.native_id) else {
            continue;
        };
        device.kind = identity.kind;
        if let Some(pci) = identity.pci {
            device.physical_id = Some(pci.physical_id());
            if let Some(fact) = memory.get(&pci) {
                device.total_bytes = Some(fact.total);
                device.available_bytes = Some(fact.available);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identical_icd_entries_deduplicate_but_conflict_remains_unknown() {
        let mut records = BTreeMap::new();
        let a = Identity {
            kind: DeviceKind::Gpu,
            luid: Some([1; 8]),
            pci: PciAddress::parse("0000:01:00.0"),
        };
        let b = Identity {
            kind: DeviceKind::Gpu,
            luid: Some([2; 8]),
            pci: PciAddress::parse("0000:06:00.0"),
        };
        insert_identity(&mut records, "a".into(), a);
        insert_identity(&mut records, "a".into(), a);
        assert!(records["a"] == Some(a));
        insert_identity(&mut records, "a".into(), b);
        insert_identity(&mut records, "a".into(), a);
        assert!(records["a"].is_none());
        insert_identity(&mut records, "b".into(), b);
        assert!(records["b"] == Some(b));
    }

    #[test]
    fn uuid_is_iree_selector_not_windows_guid_byte_order() {
        assert_eq!(
            uuid_text([
                0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
                0xee, 0xff
            ]),
            "00112233-4455-6677-8899-aabbccddeeff"
        );
    }
}
