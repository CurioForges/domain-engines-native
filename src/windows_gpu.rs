//! Windows is the authority for dedicated GPU memory, independent of the
//! inference API. The backend-owned query retains only native handles/identity;
//! every snapshot reads current system-wide dedicated usage.
use crate::{Error, Result};
use std::{cell::RefCell, collections::BTreeMap, mem::size_of};
use windows::{
    Wdk::Graphics::Direct3D::{
        D3DKMT_ADAPTERADDRESS, D3DKMT_CLOSEADAPTER, D3DKMT_OPENADAPTERFROMLUID,
        D3DKMT_PHYSICAL_ADAPTER_COUNT, D3DKMT_QUERYADAPTERINFO, D3DKMTCloseAdapter,
        D3DKMTOpenAdapterFromLuid, D3DKMTQueryAdapterInfo, KMTQAITYPE_ADAPTERADDRESS,
        KMTQAITYPE_PHYSICALADAPTERCOUNT,
    },
    Win32::{
        Foundation::LUID,
        Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ERROR_NOT_FOUND, IDXGIAdapter1, IDXGIFactory1},
        System::Performance::{
            PDH_CSTATUS_NEW_DATA, PDH_CSTATUS_VALID_DATA, PDH_FMT_COUNTERVALUE, PDH_FMT_LARGE,
            PDH_HCOUNTER, PDH_HQUERY, PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData,
            PdhGetFormattedCounterValue, PdhOpenQueryW,
        },
    },
    core::PCWSTR,
};
use windows::{
    Win32::Graphics::Dxgi::{
        DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3,
    },
    core::Interface,
};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct PciAddress(u8, u8, u8);

impl PciAddress {
    /// Vulkan's Windows deviceLUID is the native eight-byte LUID, not a
    /// Vulkan enumeration index or an adapter name.
    pub(crate) fn from_luid(bytes: [u8; 8]) -> Option<Self> {
        address(LUID {
            LowPart: u32::from_le_bytes(bytes[..4].try_into().ok()?),
            HighPart: i32::from_le_bytes(bytes[4..].try_into().ok()?),
        })
    }

    pub(crate) fn physical_id(self) -> String {
        format!("0000:{:02x}:{:02x}.{:x}", self.0, self.1, self.2)
    }

    pub(crate) fn parse(value: &str) -> Option<Self> {
        let (segment, rest) = value.split_once(':')?;
        // WDDM's adapter address has no PCI segment field. Do not guess a
        // cross-segment identity where the native facts cannot prove it.
        if u16::from_str_radix(segment, 16).ok()? != 0 {
            return None;
        }
        let (bus, rest) = rest.split_once(':')?;
        let (device, function) = rest.split_once('.')?;
        Some(Self(
            u8::from_str_radix(bus, 16).ok()?,
            u8::from_str_radix(device, 16).ok()?,
            u8::from_str_radix(function, 16).ok()?,
        ))
    }
}

pub(crate) struct Memory {
    pub total: u64,
    pub available: u64,
}

fn native_error(operation: &'static str, code: u32) -> Error {
    Error::native(
        operation,
        i64::from(code),
        format!("Windows status 0x{code:08x}"),
    )
}

fn pdh(operation: &'static str, status: u32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(native_error(operation, status))
    }
}

fn dxgi(operation: &'static str, error: windows::core::Error) -> Error {
    Error::native(operation, i64::from(error.code().0), error.to_string())
}

fn address(luid: LUID) -> Option<PciAddress> {
    let mut open = D3DKMT_OPENADAPTERFROMLUID {
        AdapterLuid: luid,
        ..Default::default()
    };
    if unsafe { D3DKMTOpenAdapterFromLuid(&mut open) }.0 < 0 {
        return None;
    }
    let mut address = D3DKMT_ADAPTERADDRESS::default();
    let mut query = D3DKMT_QUERYADAPTERINFO {
        hAdapter: open.hAdapter,
        Type: KMTQAITYPE_ADAPTERADDRESS,
        pPrivateDriverData: (&mut address as *mut D3DKMT_ADAPTERADDRESS).cast(),
        PrivateDriverDataSize: size_of::<D3DKMT_ADAPTERADDRESS>() as u32,
    };
    let status = unsafe { D3DKMTQueryAdapterInfo(&mut query) };
    // A logical linked adapter may span several physical nodes. Its aggregate
    // DXGI capacity cannot be paired with a single phys_0 counter.
    let mut count = D3DKMT_PHYSICAL_ADAPTER_COUNT::default();
    let mut count_query = D3DKMT_QUERYADAPTERINFO {
        hAdapter: open.hAdapter,
        Type: KMTQAITYPE_PHYSICALADAPTERCOUNT,
        pPrivateDriverData: (&mut count as *mut D3DKMT_PHYSICAL_ADAPTER_COUNT).cast(),
        PrivateDriverDataSize: size_of::<D3DKMT_PHYSICAL_ADAPTER_COUNT>() as u32,
    };
    let count_status = unsafe { D3DKMTQueryAdapterInfo(&mut count_query) };
    // The WDDM adapter handle is not retained by the inventory.
    unsafe {
        let _ = D3DKMTCloseAdapter(&D3DKMT_CLOSEADAPTER {
            hAdapter: open.hAdapter,
        });
    };
    if status.0 < 0 || count_status.0 < 0 || count.Count != 1 {
        return None;
    }
    Some(PciAddress(
        u8::try_from(address.BusNumber).ok()?,
        u8::try_from(address.DeviceNumber).ok()?,
        u8::try_from(address.FunctionNumber).ok()?,
    ))
}

struct AdapterCounter {
    adapter: IDXGIAdapter1,
    counter: PDH_HCOUNTER,
}

struct Query {
    handle: PDH_HQUERY,
    // None represents an ambiguous PCI address; do not select one arbitrarily.
    adapters: BTreeMap<PciAddress, Option<AdapterCounter>>,
}

impl Drop for Query {
    fn drop(&mut self) {
        unsafe { PdhCloseQuery(self.handle) };
    }
}

impl Query {
    fn open() -> Result<Self> {
        let factory: IDXGIFactory1 =
            unsafe { CreateDXGIFactory1() }.map_err(|e| dxgi("CreateDXGIFactory1", e))?;
        let mut handle = PDH_HQUERY::default();
        pdh("PdhOpenQueryW", unsafe {
            PdhOpenQueryW(PCWSTR::null(), 0, &mut handle)
        })?;
        let mut query = Self {
            handle,
            adapters: BTreeMap::new(),
        };
        for index in 0.. {
            let adapter = match unsafe { factory.EnumAdapters1(index) } {
                Ok(adapter) => adapter,
                Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
                Err(e) => return Err(dxgi("IDXGIFactory1::EnumAdapters1", e)),
            };
            let desc =
                unsafe { adapter.GetDesc1() }.map_err(|e| dxgi("IDXGIAdapter1::GetDesc1", e))?;
            let Some(pci) = address(desc.AdapterLuid) else {
                continue;
            };
            if let std::collections::btree_map::Entry::Occupied(mut entry) =
                query.adapters.entry(pci)
            {
                entry.insert(None);
                continue;
            }
            let mut counter = PDH_HCOUNTER::default();
            let name: Vec<u16> = format!(
                r"\GPU Adapter Memory(luid_0x{:08x}_0x{:08x}_phys_0)\Dedicated Usage",
                desc.AdapterLuid.HighPart as u32, desc.AdapterLuid.LowPart,
            )
            .encode_utf16()
            .chain([0])
            .collect();
            // A counter can be missing on an individual adapter. Preserve the
            // other adapters; this one has no schedulable memory fact.
            let status = unsafe {
                PdhAddEnglishCounterW(query.handle, PCWSTR(name.as_ptr()), 0, &mut counter)
            };
            query.adapters.insert(
                pci,
                (status == 0).then_some(AdapterCounter { adapter, counter }),
            );
        }
        Ok(query)
    }

    fn snapshot(&self) -> Result<BTreeMap<PciAddress, Memory>> {
        pdh("PdhCollectQueryData", unsafe {
            PdhCollectQueryData(self.handle)
        })?;
        let mut facts = BTreeMap::new();
        for (&pci, entry) in &self.adapters {
            let Some(entry) = entry else { continue };
            let Ok(desc) = (unsafe { entry.adapter.GetDesc1() }) else {
                continue;
            };
            let total = desc.DedicatedVideoMemory as u64;
            let mut value = PDH_FMT_COUNTERVALUE::default();
            let status = unsafe {
                PdhGetFormattedCounterValue(entry.counter, PDH_FMT_LARGE, None, &mut value)
            };
            if total == 0
                || status != 0
                || !matches!(value.CStatus, PDH_CSTATUS_VALID_DATA | PDH_CSTATUS_NEW_DATA)
            {
                continue;
            }
            let Ok(used) = u64::try_from(unsafe { value.Anonymous.largeValue }) else {
                continue;
            };
            facts.insert(
                pci,
                Memory {
                    total,
                    available: total.saturating_sub(used),
                },
            );
        }
        Ok(facts)
    }
}

/// The backend owns the reusable native query and drops it in normal Rust
/// scope, before its worker thread exits. No process-wide lock or TLS cleanup.
#[derive(Default)]
pub(crate) struct Facts(RefCell<Option<Query>>);

impl Facts {
    pub(crate) fn process_bytes(&self, physical_id: &str) -> Option<u64> {
        let pci = PciAddress::parse(physical_id)?;
        let mut query = self.0.borrow_mut();
        if query.is_none() {
            *query = Some(Query::open().ok()?);
        }
        let entry = query.as_ref()?.adapters.get(&pci)?.as_ref()?;
        let adapter: IDXGIAdapter3 = entry.adapter.cast().ok()?;
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }
            .ok()?;
        Some(info.CurrentUsage)
    }

    pub(crate) fn snapshot(&self) -> Result<BTreeMap<PciAddress, Memory>> {
        let mut query = self.0.borrow_mut();
        if query.is_none() {
            *query = Some(Query::open()?);
        }
        let result = query.as_ref().unwrap().snapshot();
        if result.is_err() {
            *query = None;
        }
        result
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires actual Windows GPU performance counters"]
    fn native_query_thread_exit() {
        std::thread::spawn(|| {
            let query = Facts::default();
            let facts = query.snapshot().unwrap();
            drop(query);
            assert!(!facts.is_empty());
            println!("snapshot completed; exiting worker");
        })
        .join()
        .unwrap();
        println!("worker exited");
    }

    #[test]
    fn pci_identity_is_exact() {
        assert_eq!(PciAddress::parse("0000:01:00.0"), Some(PciAddress(1, 0, 0)));
        assert_eq!(PciAddress::parse("0000:06:00.0"), Some(PciAddress(6, 0, 0)));
        assert_eq!(PciAddress::parse("0001:01:00.0"), None);
        assert_eq!(PciAddress::parse("not-a-pci-address"), None);
    }
}
