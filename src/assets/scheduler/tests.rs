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
            bytes: Some(bytes),
            deferred_bytes,
        }],
        split: None,
    }
}

fn choose(
    plans: Vec<Plan>,
    devices: &[Device],
    standard: bool,
    state: &State,
) -> Result<Option<Choice>> {
    super::choose(plans, devices, standard, state, "fixture", &BTreeMap::new())
}

#[test]
fn unknown_load_uses_cache_and_retries_only_after_room_improves() {
    let mut device = gpu("CUDA0", "CUDA", FIRST, 700);
    let plan = || Plan {
        devices: vec![DeviceDemand::confirm_gpu(DeviceId("CUDA0".into()))],
        split: None,
    };
    let mut state = State::default();
    let attempt = |state: &State, gpu: &Device, rejected: &BTreeMap<String, u64>| {
        super::choose(
            vec![plan()],
            std::slice::from_ref(gpu),
            false,
            state,
            "fixture",
            rejected,
        )
        .unwrap()
    };
    let empty = BTreeMap::new();
    let first = attempt(&state, &device, &empty).unwrap();
    assert_eq!(first.trials[0].predicted, None);
    assert_eq!(first.trials[0].unreflected(Some(600), 650), 550);
    assert_eq!(first.trials[0].unreflected(Some(600), 100), 0);
    assert_eq!(first.trials[0].unreflected(Some(400), 650), 350);
    let rejected = [(FIRST.into(), first.trials[0].room)].into();
    assert!(attempt(&state, &device, &rejected).is_none());
    device.available_bytes = Some(701);
    assert!(attempt(&state, &device, &rejected).is_some());

    state.gpu_loads.insert(first.trials[0].key.clone(), 520);
    assert!(attempt(&state, &device, &empty).is_none());
    device.available_bytes = Some(730);
    let next = attempt(&state, &device, &empty).unwrap();
    assert_eq!(next.trials[0].predicted, Some(520));

    let other_model = super::choose(
        vec![plan()],
        std::slice::from_ref(&device),
        false,
        &state,
        "other model",
        &empty,
    )
    .unwrap()
    .unwrap();
    assert_eq!(other_model.trials[0].predicted, None);
    device.physical_id = Some(SECOND.into());
    assert_eq!(
        attempt(&state, &device, &empty).unwrap().trials[0].predicted,
        None
    );
    device.physical_id = Some(FIRST.into());

    device.driver = "Vulkan".into();
    assert_eq!(
        attempt(&state, &device, &empty).unwrap().trials[0].predicted,
        None
    );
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

#[test]
fn serial_admission_reserves_unreflected_native_load() {
    let owner = Core {
        state: Mutex::new(State {
            workers: 1,
            allocating: true,
            ..State::default()
        }),
        notify: Condvar::new(),
        catalog: Catalog::default(),
        registry: Arc::new(|_| unreachable!()),
    };
    let demand = || Plan {
        devices: vec![DeviceDemand::confirm_gpu(DeviceId("CUDA0".into()))],
        split: None,
    };
    let empty = BTreeMap::new();
    let first = super::choose(
        vec![demand()],
        &[gpu("CUDA0", "CUDA", FIRST, 700)],
        false,
        &owner.state.lock().unwrap(),
        "fixture",
        &empty,
    )
    .unwrap()
    .unwrap();
    // Before: 300 occupied. Native load grows 300; only 50 visible.
    let outstanding = first.trials[0].unreflected(Some(300), 650);
    assert_eq!(outstanding, 250);
    assert!(1000 - 650 + outstanding <= gpu_limit(1000, false));
    assert_eq!(first.trials[0].unreflected(Some(300), 400), 0);
    let mut lease = Lease {
        owner: &owner,
        allocated: false,
        slots: first.slots,
        commitments: vec![(FIRST.into(), outstanding)],
        session: None,
        active: None,
    };
    lease.allocation_finished();
    let state = owner.state.lock().unwrap();
    assert_eq!(state.gpu_commitments[FIRST], 250);
    assert!(!state.allocating);
    // Next WDDM sample still free=650; known 250 is too large (room=200).
    assert!(
        super::choose(
            vec![plan(&gpu("CUDA0", "CUDA", FIRST, 650), 250, 0)],
            &[gpu("CUDA0", "CUDA", FIRST, 650)],
            false,
            &state,
            "known",
            &empty
        )
        .unwrap()
        .is_none()
    );
    let second = super::choose(
        vec![demand()],
        &[gpu("CUDA0", "CUDA", FIRST, 650)],
        false,
        &state,
        "other",
        &empty,
    )
    .unwrap()
    .unwrap();
    let second_outstanding = second.trials[0].unreflected(Some(250), 600);
    assert_eq!(second_outstanding, 200);
    assert!(
        1000 - 600 + state.gpu_commitments[FIRST] + second_outstanding > gpu_limit(1000, false)
    );
    drop(state);
    drop(lease);
    assert!(owner.state.lock().unwrap().gpu_commitments.is_empty());
}
