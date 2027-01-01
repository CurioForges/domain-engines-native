"""IREE VM module, optional external weights, and HAL device ownership."""

import iree.runtime as runtime

from .contract import (
    Cancellation, Capability, Control, Description, Device, DeviceInventory, DeviceKind,
    LoadMethod, ModelSource, NativeParameter, Resources, Unit, Unsupported, check_parameters,
)


_LOAD_PARAMETERS = {
    "device": NativeParameter("HAL device URI", "'local-task'"),
    "parameters": NativeParameter("mapping of IREE scope to parameter file", "{}"),
}


class IreeBackend:
    def describe(self, source: ModelSource) -> Description:
        instance = runtime.VmInstance()
        module = runtime.VmModule.mmap(instance, str(source.path))
        return Description(
            {
                name: Unit(
                    input="Positional arguments in an IREE function's native ABI.",
                    output="Native binding result, including DeviceArray when returned.",
                    capability=Capability.NATIVE_FUNCTION,
                    reflection=module.lookup_function(name).reflection,
                )
                for name in module.function_names
            },
            _LOAD_PARAMETERS,
            Resources(
                "IREE VMFB",
                frozenset({LoadMethod.MEMORY_MAP, LoadMethod.EXTERNAL_WEIGHTS, LoadMethod.DEVICE_SELECTION}),
                "Closing drops invokers and their VM context. Returned arrays can retain their native buffers.",
                Cancellation.BETWEEN_STAGES,
            ),
        )

    def devices(self) -> DeviceInventory:
        devices = []
        unavailable = {}
        for driver in runtime.query_available_drivers():
            try:
                available = runtime.get_driver(driver).query_available_devices()
            except (ValueError, RuntimeError) as exc:
                unavailable[driver] = str(exc)
                continue
            kind = DeviceKind.UNKNOWN
            if driver in ("local-sync", "local-task"):
                kind = DeviceKind.CPU
            elif driver in ("cuda", "hip", "metal"):
                kind = DeviceKind.GPU
            devices.extend(
                Device(f"{driver}://{info['path']}" if info["path"] else driver, info["name"],
                       kind, driver, native_index=info["device_id"])
                for info in available
            )
        return DeviceInventory(tuple(devices), unavailable)

    def load(self, source: ModelSource, control: Control):
        control.check()
        check_parameters(source.parameters, _LOAD_PARAMETERS)
        device = runtime.get_device(source.parameters.get("device", "local-task"), cache=False)
        instance = runtime.VmInstance()
        modules = [runtime.create_hal_module(instance, device)]
        providers = []
        for scope, path in source.parameters.get("parameters", {}).items():
            control.check()
            index = runtime.ParameterIndex()
            index.load(str(path))
            providers.append(index.create_provider(scope=scope))
        control.check()
        module = runtime.VmModule.mmap(instance, str(source.path))
        names = source.select_units(module.function_names)
        if providers:
            modules.append(runtime.create_io_parameters_module(instance, *providers))
        modules.append(module)
        # Own the VM context directly so a BoundModule/SystemContext reference
        # cycle cannot keep the model's file mapping alive until cyclic GC.
        context = runtime.VmContext(instance=instance, modules=modules)
        functions = {
            name: runtime.FunctionInvoker(context, device, module.lookup_function(name))
            for name in names
        }
        return control.finish_loading(_IreeLoaded(functions))


class _IreeLoaded:
    def __init__(self, functions):
        self.functions = functions

    def execute(self, unit, inputs, params, control):
        control.check()
        if unit not in self.functions:
            raise Unsupported(f"IREE resource does not export {unit}")
        result = self.functions[unit](*inputs)
        control.check()
        return result

    def close(self):
        self.functions.clear()
