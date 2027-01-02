//! IREE VMFB modules, HAL devices, runtime sessions and native VM/HAL values.
mod vulkan_identity;
use crate::{
    Artifact, ArtifactKind, Backend, Control, Delivery, Description, Device, DeviceId, DeviceKind,
    DeviceUse, Error, Execution, Inventory, Load, Loaded, LoadedFacts, NativeOutput, Operation,
    Placement, Prepare, Progress, Result, Selection, Stop, options,
};
use std::{
    any::Any,
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    mem::MaybeUninit,
    ptr,
    rc::Rc,
};

#[allow(
    non_camel_case_types,
    non_upper_case_globals,
    non_snake_case,
    dead_code,
    clippy::ptr_offset_with_cast,
    clippy::unnecessary_cast
)]
mod raw {
    include!(concat!(env!("OUT_DIR"), "/iree.rs"));
}

const OPERATIONS: &[Operation] = &[Operation {
    name: "invoke",
    input: "Call { export: module.function, inputs: native VM scalars or HAL buffer views }",
    output: "Vec<Value> (native VM scalars and retained HAL buffer views)",
    parameters: "VM calling convention and shapes/types come from the VMFB export",
    progress: Progress::Unsupported,
    stop: Stop::Unsupported,
    delivery: Delivery::Single,
}];

static DESCRIPTION: Description = Description {
    id: "iree",
    upstream: "v3.11.0",
    artifact: "IREE VMFB FlatBuffer archive, file or bytes",
    artifact_kinds: &[ArtifactKind::File, ArtifactKind::Bytes],
    load_options: "()",
    prepare_options: "SessionOptions { context_flags }, plus one exact HAL device URI",
    placement: "HAL driver name and native device path from live enumeration; one device per runtime session.",
    placement_stage: Placement::Prepare,
    device_selection: Selection::ExactOne,
    stages: "VM bytecode module and archive are loaded first; prepare creates a HAL device and a runtime session and appends the module.",
    precision: "Executable precision and input/output types are compiled into the VMFB. No runtime weight or precision override.",
    sharding: "No runtime weight sharding or multi-device session in this adapter.",
    offload_splits: &[],
    offload_may_fallback_to_host: false,
    load_progress: Progress::Unsupported,
    load_stop: Stop::Unsupported,
    operations: OPERATIONS,
};

pub struct Iree(Rc<Instance>);

impl Iree {
    pub fn new() -> Result<Self> {
        let mut options = MaybeUninit::uninit();
        let mut pointer = ptr::null_mut();
        unsafe {
            raw::iree_runtime_instance_options_initialize(options.as_mut_ptr());
            raw::iree_runtime_instance_options_use_all_available_drivers(options.as_mut_ptr());
            status(
                "iree_runtime_instance_create",
                raw::iree_runtime_instance_create(options.as_ptr(), allocator(), &mut pointer),
            )?;
        }
        Ok(Self(Rc::new(Instance {
            pointer,
            drivers: RefCell::new(BTreeMap::new()),
            vulkan_identity: RefCell::new(None),
            windows: crate::windows_gpu::Facts::default(),
        })))
    }
}

struct Instance {
    pointer: *mut raw::iree_runtime_instance_t,
    // IREE recommends reusing driver handles when creating multiple devices.
    drivers: RefCell<BTreeMap<String, Rc<Driver>>>,
    vulkan_identity: RefCell<Option<vulkan_identity::Probe>>,
    windows: crate::windows_gpu::Facts,
}

impl Instance {
    fn registry(&self) -> *mut raw::iree_hal_driver_registry_t {
        unsafe { raw::iree_runtime_instance_driver_registry(self.pointer) }
    }

    fn driver(&self, name: &str) -> Result<Rc<Driver>> {
        if let Some(driver) = self.drivers.borrow().get(name) {
            return Ok(driver.clone());
        }
        let mut pointer = ptr::null_mut();
        status("iree_hal_driver_registry_try_create", unsafe {
            raw::iree_hal_driver_registry_try_create(
                self.registry(),
                string_view(name),
                allocator(),
                &mut pointer,
            )
        })?;
        let driver = Rc::new(Driver(pointer));
        self.drivers
            .borrow_mut()
            .insert(name.to_owned(), driver.clone());
        Ok(driver)
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        unsafe { raw::iree_runtime_instance_release(self.pointer) };
    }
}

struct Driver(*mut raw::iree_hal_driver_t);
impl Drop for Driver {
    fn drop(&mut self) {
        unsafe { raw::iree_hal_driver_release(self.0) };
    }
}

struct HalDevice(*mut raw::iree_hal_device_t);
impl Drop for HalDevice {
    fn drop(&mut self) {
        unsafe { raw::iree_hal_device_release(self.0) };
    }
}

impl Backend for Iree {
    fn description(&self) -> &'static Description {
        &DESCRIPTION
    }

    fn devices(&self) -> Result<Inventory> {
        let mut inventory = Inventory::default();
        let mut count = 0;
        let mut infos = ptr::null_mut();
        status("iree_hal_driver_registry_enumerate", unsafe {
            raw::iree_hal_driver_registry_enumerate(
                self.0.registry(),
                allocator(),
                &mut count,
                &mut infos,
            )
        })?;
        let drivers = NativeArray {
            pointer: infos,
            count,
        };
        for info in drivers.as_slice() {
            let name = unsafe { copy_string(info.driver_name) };
            match self.discover(&name) {
                Ok(mut devices) => {
                    if name == "vulkan"
                        && let Err(error) = vulkan_identity::enrich(
                            &mut self.0.vulkan_identity.borrow_mut(),
                            &self.0.windows,
                            &mut devices,
                        )
                    {
                        inventory
                            .unavailable
                            .push(("vulkan-resource-facts".into(), error));
                    }
                    inventory.devices.extend(devices);
                }
                Err(error) => inventory.unavailable.push((name, error)),
            }
        }
        Ok(inventory)
    }

    fn process_gpu_bytes(&self, physical_id: &str) -> Option<u64> {
        self.0.windows.process_bytes(physical_id)
    }

    fn load(&self, request: Load<'_>, control: Control<'_>) -> Result<Box<dyn Loaded>> {
        options::<()>(request.options, "expected () for VMFB module load")?;
        control.before_call(
            DESCRIPTION.load_stop,
            DESCRIPTION.load_progress,
            Delivery::Single,
        )?;
        if !request.devices.is_empty() {
            return Err(Error::Unsupported("IREE HAL device is selected at prepare"));
        }
        let archive = match request.artifact {
            Artifact::File(path) => std::fs::read(path)?.into_boxed_slice(),
            Artifact::Bytes(bytes) => Box::from(bytes),
            _ => {
                return Err(Error::Unsupported(
                    "IREE requires one VMFB file or byte buffer",
                ));
            }
        };
        let mut pointer = ptr::null_mut();
        status("iree_vm_bytecode_module_create", unsafe {
            raw::iree_vm_bytecode_module_create(
                raw::iree_runtime_instance_vm_instance(self.0.pointer),
                raw::iree_vm_bytecode_module_flags_e_IREE_VM_BYTECODE_MODULE_FLAG_NONE,
                byte_span(&archive),
                raw::iree_allocator_t {
                    self_: ptr::null_mut(),
                    ctl: None,
                },
                allocator(),
                &mut pointer,
            )
        })?;
        let module = Rc::new(Module {
            pointer,
            instance: self.0.clone(),
            archive,
        });
        Ok(Box::new(module))
    }
}

impl Iree {
    fn discover(&self, name: &str) -> Result<Vec<Device>> {
        let driver = self.0.driver(name)?;
        let mut count = 0;
        let mut infos = ptr::null_mut();
        status("iree_hal_driver_query_available_devices", unsafe {
            raw::iree_hal_driver_query_available_devices(
                driver.0,
                allocator(),
                &mut count,
                &mut infos,
            )
        })?;
        let devices = NativeArray {
            pointer: infos,
            count,
        };
        let mut paths = BTreeSet::new();
        Ok(devices
            .as_slice()
            .iter()
            .filter_map(|info| {
                let path = unsafe { copy_string(info.path) };
                // Multiple Vulkan ICDs can report the same selectable URI.
                if !paths.insert(path.clone()) {
                    return None;
                }
                let kind = match name {
                    "local-sync" | "local-task" => DeviceKind::Cpu,
                    // HAL drivers enumerate paths and names without a device-class
                    // field. Vulkan can also expose software CPU implementations.
                    _ => DeviceKind::Unknown,
                };
                Some(Device {
                    id: DeviceId(format!("{name}://{path}")),
                    native_id: path,
                    driver: name.to_owned(),
                    name: unsafe { copy_string(info.name) },
                    kind,
                    selection: DeviceUse::Execution,
                    physical_id: None,
                    total_bytes: None,
                    available_bytes: None,
                })
            })
            .collect())
    }
}

struct Module {
    pointer: *mut raw::iree_vm_module_t,
    instance: Rc<Instance>,
    archive: Box<[u8]>,
}
impl Drop for Module {
    fn drop(&mut self) {
        // The native module borrows the archive until this release completes.
        unsafe { raw::iree_vm_module_release(self.pointer) };
    }
}

#[derive(Clone, Debug)]
pub struct Export {
    pub name: String,
    pub calling_convention: String,
}

#[derive(Default)]
pub struct SessionOptions {
    pub context_flags: Option<u32>,
}

impl Loaded for Rc<Module> {
    fn facts(&self) -> Result<LoadedFacts> {
        let module = unsafe { copy_string(raw::iree_vm_module_name(self.pointer)) };
        let signature = unsafe { raw::iree_vm_module_signature(self.pointer) };
        let exports = (0..signature.export_function_count)
            .map(|ordinal| unsafe {
                let mut function = MaybeUninit::uninit();
                // An ordinal inside export_function_count is defined by this module.
                status(
                    "iree_vm_module_lookup_function_by_ordinal",
                    raw::iree_vm_module_lookup_function_by_ordinal(
                        self.pointer,
                        raw::iree_vm_function_linkage_e_IREE_VM_FUNCTION_LINKAGE_EXPORT,
                        ordinal,
                        function.as_mut_ptr(),
                    ),
                )?;
                let function = function.assume_init();
                let name = copy_string(raw::iree_vm_function_name(&function));
                let convention =
                    copy_string(raw::iree_vm_function_signature(&function).calling_convention);
                Ok(Export {
                    name: format!("{module}.{name}"),
                    calling_convention: convention,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(LoadedFacts {
            artifact_bytes: Some(self.archive.len() as u64),
            operations: OPERATIONS.to_vec(),
            native: Some(Box::new(exports)),
            ..LoadedFacts::default()
        })
    }

    fn prepare(&self, request: Prepare<'_>) -> Result<Box<dyn Execution>> {
        let opts = options::<SessionOptions>(request.options, "expected iree::SessionOptions")?;
        let [selector] = request.devices else {
            return Err(Error::Unsupported(
                "IREE requires one explicit HAL device URI",
            ));
        };
        let (name, _) = selector
            .0
            .split_once("://")
            .ok_or(Error::Invalid("IREE HAL device URI"))?;
        let driver = self.instance.driver(name)?;
        let mut device = ptr::null_mut();
        status("iree_hal_driver_create_device_by_uri", unsafe {
            raw::iree_hal_driver_create_device_by_uri(
                driver.0,
                string_view(&selector.0),
                allocator(),
                &mut device,
            )
        })?;
        let device = HalDevice(device);
        let mut parameters = MaybeUninit::uninit();
        unsafe { raw::iree_runtime_session_options_initialize(parameters.as_mut_ptr()) };
        let mut parameters = unsafe { parameters.assume_init() };
        parameters.context_flags = opts.context_flags.unwrap_or(parameters.context_flags);
        let mut pointer = ptr::null_mut();
        status("iree_runtime_session_create_with_device", unsafe {
            raw::iree_runtime_session_create_with_device(
                self.instance.pointer,
                &parameters,
                device.0,
                allocator(),
                &mut pointer,
            )
        })?;
        let session = Rc::new(Session {
            pointer,
            _module: self.clone(),
            _driver: driver,
        });
        status("iree_runtime_session_append_module", unsafe {
            raw::iree_runtime_session_append_module(session.pointer, self.pointer)
        })?;
        Ok(Box::new(Context(session)))
    }
}

struct Session {
    pointer: *mut raw::iree_runtime_session_t,
    _module: Rc<Module>,
    _driver: Rc<Driver>,
}
impl Drop for Session {
    fn drop(&mut self) {
        unsafe { raw::iree_runtime_session_release(self.pointer) };
    }
}

struct Context(Rc<Session>);

#[derive(Clone, Copy, Debug)]
pub enum Scalar {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
}

// These values are the IREE HAL element and encoding codes. They are not
// shared with either GGML backend.
pub const FLOAT_32: u32 = raw::iree_hal_element_types_t_IREE_HAL_ELEMENT_TYPE_FLOAT_32 as u32;
pub const FLOAT_16: u32 = raw::iree_hal_element_types_t_IREE_HAL_ELEMENT_TYPE_FLOAT_16 as u32;
pub const DENSE_ROW_MAJOR: u32 =
    raw::iree_hal_encoding_types_t_IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR as u32;

pub struct HostBufferView {
    pub shape: Vec<raw::iree_hal_dim_t>,
    pub element_type: u32,
    pub encoding_type: u32,
    pub bytes: Vec<u8>,
}

pub enum Argument {
    Scalar(Scalar),
    HostBuffer(HostBufferView),
    Buffer(BufferView),
}
pub struct Call {
    pub export: String,
    pub inputs: Vec<Argument>,
}
pub enum Value {
    Scalar(Scalar),
    Buffer(BufferView),
}

/// A retained iree_hal_buffer_view_t and the session that keeps its device alive.
pub struct BufferView {
    pointer: *mut raw::iree_hal_buffer_view_t,
    session: Rc<Session>,
}
impl Drop for BufferView {
    fn drop(&mut self) {
        unsafe { raw::iree_hal_buffer_view_release(self.pointer) };
    }
}

impl BufferView {
    pub fn shape(&self) -> &[raw::iree_hal_dim_t] {
        unsafe {
            let rank = raw::iree_hal_buffer_view_shape_rank(self.pointer);
            if rank == 0 {
                return &[];
            }
            std::slice::from_raw_parts(raw::iree_hal_buffer_view_shape_dims(self.pointer), rank)
        }
    }

    pub fn element_type(&self) -> u32 {
        unsafe { raw::iree_hal_buffer_view_element_type(self.pointer) }
    }
    pub fn encoding_type(&self) -> u32 {
        unsafe { raw::iree_hal_buffer_view_encoding_type(self.pointer) }
    }

    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        let length = unsafe { raw::iree_hal_buffer_view_byte_length(self.pointer) };
        let mut bytes = vec![0; length as usize];
        if length != 0 {
            status("iree_hal_device_transfer_d2h", unsafe {
                raw::iree_hal_device_transfer_d2h(
                    raw::iree_runtime_session_device(self.session.pointer),
                    raw::iree_hal_buffer_view_buffer(self.pointer),
                    0,
                    bytes.as_mut_ptr().cast(),
                    length,
                    0,
                    raw::iree_timeout_t {
                        type_: raw::iree_timeout_type_e_IREE_TIMEOUT_ABSOLUTE,
                        nanos: i64::MAX,
                    },
                )
            })?;
        }
        Ok(bytes)
    }
}

struct Invocation(raw::iree_runtime_call_t);
impl Drop for Invocation {
    fn drop(&mut self) {
        unsafe { raw::iree_runtime_call_deinitialize(&mut self.0) };
    }
}

impl Execution for Context {
    fn operation(&self, input: &dyn Any) -> Result<&'static str> {
        options::<Call>(input, "expected iree::Call")?;
        Ok("invoke")
    }

    fn execute(&mut self, input: &dyn Any, control: Control<'_>) -> Result<NativeOutput> {
        control.before_call(Stop::Unsupported, Progress::Unsupported, Delivery::Single)?;
        let call = options::<Call>(input, "expected iree::Call")?;
        let mut invocation = MaybeUninit::uninit();
        status("iree_runtime_call_initialize_by_name", unsafe {
            raw::iree_runtime_call_initialize_by_name(
                self.0.pointer,
                string_view(&call.export),
                invocation.as_mut_ptr(),
            )
        })?;
        let mut invocation = Invocation(unsafe { invocation.assume_init() });
        let inputs = unsafe { raw::iree_runtime_call_inputs(&invocation.0) };
        status("iree_vm_list_resize", unsafe {
            raw::iree_vm_list_resize(inputs, call.inputs.len())
        })?;
        for (index, argument) in call.inputs.iter().enumerate() {
            match argument {
                Argument::Scalar(scalar) => status("iree_vm_list_set_value", unsafe {
                    raw::iree_vm_list_set_value(inputs, index, &scalar.native())
                })?,
                Argument::HostBuffer(buffer) => {
                    let view = self.upload(buffer)?;
                    Self::set_buffer(inputs, index, &view)?;
                }
                Argument::Buffer(view) => {
                    let device = unsafe { raw::iree_runtime_session_device(self.0.pointer) };
                    let source = unsafe { raw::iree_runtime_session_device(view.session.pointer) };
                    if device != source {
                        return Err(Error::Unsupported(
                            "IREE buffer belongs to another HAL device instance",
                        ));
                    }
                    Self::set_buffer(inputs, index, view)?;
                }
            }
        }
        status("iree_runtime_call_invoke", unsafe {
            raw::iree_runtime_call_invoke(&mut invocation.0, 0)
        })?;
        let outputs = unsafe { raw::iree_runtime_call_outputs(&invocation.0) };
        let values = (0..unsafe { raw::iree_vm_list_size(outputs) })
            .map(|index| self.output(outputs, index))
            .collect::<Result<Vec<_>>>()?;
        Ok(Box::new(values))
    }
}

impl Context {
    fn set_buffer(list: *mut raw::iree_vm_list_t, index: usize, view: &BufferView) -> Result<()> {
        status("iree_vm_list_set_buffer_view_retain", unsafe {
            raw::iree_vm_list_set_buffer_view_retain(list, index, view.pointer)
        })
    }

    fn upload(&self, view: &HostBufferView) -> Result<BufferView> {
        let mut pointer = ptr::null_mut();
        status("iree_hal_buffer_view_allocate_buffer_copy", unsafe {
            raw::iree_hal_buffer_view_allocate_buffer_copy(
                raw::iree_runtime_session_device(self.0.pointer),
                raw::iree_runtime_session_device_allocator(self.0.pointer),
                view.shape.len(),
                view.shape.as_ptr(),
                view.element_type,
                view.encoding_type,
                raw::iree_hal_buffer_params_t {
                    usage: raw::iree_hal_buffer_usage_bits_t_IREE_HAL_BUFFER_USAGE_DEFAULT as u32,
                    access: 0,
                    type_: raw::iree_hal_memory_type_bits_t_IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL
                        as u32,
                    queue_affinity: 0,
                    min_alignment: 0,
                },
                byte_span(&view.bytes),
                &mut pointer,
            )
        })?;
        Ok(BufferView {
            pointer,
            session: self.0.clone(),
        })
    }

    fn output(&self, list: *mut raw::iree_vm_list_t, index: usize) -> Result<Value> {
        let mut variant = MaybeUninit::uninit();
        status("iree_vm_list_get_variant_assign", unsafe {
            raw::iree_vm_list_get_variant_assign(list, index, variant.as_mut_ptr())
        })?;
        let variant = unsafe { variant.assume_init() };
        if variant.type_.value_type_bits() != 0 {
            return Ok(Value::Scalar(Scalar::from_variant(variant)?));
        }
        let pointer = unsafe { raw::iree_vm_list_get_buffer_view_retain(list, index) };
        if pointer.is_null() {
            return Err(Error::Unsupported(
                "IREE result ref is not a HAL buffer view",
            ));
        }
        Ok(Value::Buffer(BufferView {
            pointer,
            session: self.0.clone(),
        }))
    }
}

impl Scalar {
    fn native(self) -> raw::iree_vm_value_t {
        use raw::*;
        let (type_, value) = match self {
            Self::I8(value) => (
                iree_vm_value_type_e_IREE_VM_VALUE_TYPE_I8,
                iree_vm_value_t__bindgen_ty_1 { i8_: value },
            ),
            Self::I16(value) => (
                iree_vm_value_type_e_IREE_VM_VALUE_TYPE_I16,
                iree_vm_value_t__bindgen_ty_1 { i16_: value },
            ),
            Self::I32(value) => (
                iree_vm_value_type_e_IREE_VM_VALUE_TYPE_I32,
                iree_vm_value_t__bindgen_ty_1 { i32_: value },
            ),
            Self::I64(value) => (
                iree_vm_value_type_e_IREE_VM_VALUE_TYPE_I64,
                iree_vm_value_t__bindgen_ty_1 { i64_: value },
            ),
            Self::F32(value) => (
                iree_vm_value_type_e_IREE_VM_VALUE_TYPE_F32,
                iree_vm_value_t__bindgen_ty_1 { f32_: value },
            ),
            Self::F64(value) => (
                iree_vm_value_type_e_IREE_VM_VALUE_TYPE_F64,
                iree_vm_value_t__bindgen_ty_1 { f64_: value },
            ),
        };
        raw::iree_vm_value_t {
            type_,
            __bindgen_anon_1: value,
        }
    }

    #[allow(non_upper_case_globals)]
    fn from_variant(value: raw::iree_vm_variant_t) -> Result<Self> {
        use raw::*;
        let data = value.__bindgen_anon_1;
        // Read only the union member identified by IREE's primitive tag.
        Ok(unsafe {
            match value.type_.value_type_bits() as i32 {
                iree_vm_value_type_e_IREE_VM_VALUE_TYPE_I8 => Self::I8(data.i8_),
                iree_vm_value_type_e_IREE_VM_VALUE_TYPE_I16 => Self::I16(data.i16_),
                iree_vm_value_type_e_IREE_VM_VALUE_TYPE_I32 => Self::I32(data.i32_),
                iree_vm_value_type_e_IREE_VM_VALUE_TYPE_I64 => Self::I64(data.i64_),
                iree_vm_value_type_e_IREE_VM_VALUE_TYPE_F32 => Self::F32(data.f32_),
                iree_vm_value_type_e_IREE_VM_VALUE_TYPE_F64 => Self::F64(data.f64_),
                _ => return Err(Error::Unsupported("IREE primitive result type")),
            }
        })
    }
}

struct NativeArray<T> {
    pointer: *mut T,
    count: usize,
}
impl<T> NativeArray<T> {
    fn as_slice(&self) -> &[T] {
        if self.count == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.pointer, self.count) }
    }
}
impl<T> Drop for NativeArray<T> {
    fn drop(&mut self) {
        unsafe { raw::iree_allocator_free(allocator(), self.pointer.cast()) };
    }
}

fn allocator() -> raw::iree_allocator_t {
    raw::iree_allocator_t {
        self_: ptr::null_mut(),
        ctl: Some(raw::iree_allocator_libc_ctl),
    }
}

fn byte_span(bytes: &[u8]) -> raw::iree_const_byte_span_t {
    raw::iree_const_byte_span_t {
        data: bytes.as_ptr(),
        data_length: bytes.len(),
    }
}

fn string_view(string: &str) -> raw::iree_string_view_t {
    raw::iree_string_view_t {
        data: string.as_ptr().cast(),
        size: string.len(),
    }
}

unsafe fn copy_string(string: raw::iree_string_view_t) -> String {
    if string.size == 0 {
        return String::new();
    }
    String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(string.data.cast(), string.size) })
        .into_owned()
}

fn status(operation: &'static str, status: raw::iree_status_t) -> Result<()> {
    if status.is_null() {
        return Ok(());
    }
    let code = (status as usize & 0x1f) as i64;
    let mut length = 0;
    unsafe { raw::iree_status_format(status, 0, ptr::null_mut(), &mut length) };
    let mut detail = vec![0; length + 1];
    let formatted = unsafe {
        let formatted = raw::iree_status_format(
            status,
            detail.len(),
            detail.as_mut_ptr().cast(),
            &mut length,
        );
        raw::iree_status_free(status);
        formatted
    };
    if formatted {
        detail.truncate(length);
    } else {
        detail.clear();
    }
    Err(Error::native(
        operation,
        code,
        String::from_utf8_lossy(&detail),
    ))
}
