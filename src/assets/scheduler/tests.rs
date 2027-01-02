use super::*;
use crate::{DeviceId, assets::DeviceDemand};

const FIRST: &str = "0000:01:00.0";
const SECOND: &str = "0000:06:00.0";

fn gpu(native_id: &str, driver: &str, pci: &str, free: u64) -> Device {
    Device {
        id: DeviceId(native_id.into()),
        native_id: native_id.into(),
        driver: driver.into(),
        name: "test device".into(),
        kind: DeviceKind::Gpu,
        selection: DeviceUse::Offload,
        physical_id: Some(pci.into()),
        total_bytes: Some(1000),
        available_bytes: Some(free),
    }
}

fn plan(device: &Device, bytes: u64, deferred_bytes: u64) -> Plan {
    Plan {
        devices: vec![DeviceDemand {
            device: device.id.clone(),
            bytes,
            deferred_bytes,
        }],
        split: None,
    }
}

#[test]
fn commitments_are_shared_by_physical_gpu() {
    let cuda = gpu("CUDA0", "CUDA", FIRST, 900);
    let vulkan = gpu("Vulkan2", "Vulkan", FIRST, 900);
    let second = gpu("CUDA1", "CUDA", SECOND, 780);
    let live = [cuda, vulkan, second];
    let mut state = State {
        gpu_commitments: [(FIRST.into(), 200)].into(),
        ..State::default()
    };

    // With 100 occupied and 200 committed, general tasks have 500 bytes left.
    assert!(
        choose(vec![plan(&live[1], 500, 100)], &live, false, &state)
            .unwrap()
            .is_some()
    );
    assert!(
        choose(vec![plan(&live[1], 501, 0)], &live, false, &state)
            .unwrap()
            .is_none()
    );
    assert!(
        choose(vec![plan(&live[0], 700, 0)], &live, true, &state)
            .unwrap()
            .is_some()
    );
    assert!(
        choose(vec![plan(&live[0], 701, 0)], &live, true, &state)
            .unwrap()
            .is_none()
    );
    let choice = choose(
        vec![plan(&live[0], 10, 0), plan(&live[2], 10, 0)],
        &live,
        false,
        &state,
    )
    .unwrap()
    .unwrap();
    assert_eq!(choice.plan.devices[0].device, live[2].id);

    state.standard_gpus.insert(FIRST.into());
    assert!(
        choose(vec![plan(&live[1], 10, 0)], &live, true, &state)
            .unwrap()
            .is_none()
    );
    assert!(
        choose(vec![plan(&live[1], 10, 0)], &live, false, &state)
            .unwrap()
            .is_some()
    );
    assert!(matches!(
        choose(vec![plan(&live[0], 10, 11)], &live, false, &state),
        Err(Error::ResourceUnavailable)
    ));

    let running = StopToken::default();
    state.active.insert("existing".into(), running.clone());
    let grown = gpu("Vulkan2", "Vulkan", FIRST, 170);
    assert!(
        choose(vec![plan(&grown, 1, 0)], &[grown], false, &state)
            .unwrap()
            .is_none()
    );
    assert!(!running.requested());
}

#[test]
fn commitments_follow_allocation_and_lease_release() {
    let owner = Core {
        state: Mutex::new(State {
            workers: 3,
            allocating: true,
            ..State::default()
        }),
        notify: Condvar::new(),
        catalog: Catalog::default(),
        registry: Arc::new(|_| unreachable!()),
    };
    let lease = |bytes| Lease {
        owner: &owner,
        allocated: false,
        slots: vec![],
        commitments: vec![(FIRST.into(), bytes)],
        session: None,
        active: None,
    };
    let balance = || {
        owner
            .state
            .lock()
            .unwrap()
            .gpu_commitments
            .get(FIRST)
            .copied()
    };
    let mut first = lease(200);
    assert_eq!(balance(), None);
    first.allocation_finished();
    assert!(!owner.state.lock().unwrap().allocating);
    assert_eq!(balance(), Some(200));

    let mut second = lease(100);
    second.allocation_finished();
    drop(lease(400)); // An open that failed before handing off to execution.
    assert_eq!(balance(), Some(300));
    drop(first);
    assert_eq!(balance(), Some(100));
    drop(second);
    assert_eq!(balance(), None);
    assert_eq!(owner.state.lock().unwrap().workers, 0);
}
