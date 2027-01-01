"""IREE VM module, optional external weights, and HAL device ownership."""

import iree.runtime as runtime

from ..processors import Operation, Processor
from .contract import Asset, Control, Description, Unit


_INVOKE = Unit(
    input="positional tuple accepted by the exported IREE function",
    output="native IREE binding result (including DeviceArray when returned)",
    operations=frozenset({Operation(Processor.INFERENCE, "infer")}),
)


class IreeBackend:
    def describe(self, asset: Asset) -> Description:
        return Description(
            {function: _INVOKE for function in asset.bindings.values()},
            {"device": "HAL device URI", "parameters": "mapping of IREE scope to parameter file"},
            ("explicit HAL device", "memory-mapped VM module and external parameters"),
        )

    def devices(self) -> dict:
        devices = {}
        for driver in runtime.query_available_drivers():
            try:
                devices[driver] = runtime.get_driver(driver).query_available_devices()
            except (ValueError, RuntimeError) as exc:
                devices[driver] = str(exc)
        return devices

    def load(self, asset: Asset, control: Control):
        device = runtime.get_device(asset.load_params.get("device", "local-task"), cache=False)
        instance = runtime.VmInstance()
        modules = [runtime.create_hal_module(instance, device)]
        providers = []
        for scope, path in asset.load_params.get("parameters", {}).items():
            index = runtime.ParameterIndex()
            index.load(str(path))
            providers.append(index.create_provider(scope=scope))
        control.check()
        module = runtime.VmModule.mmap(instance, str(asset.path))
        if providers:
            modules.append(runtime.create_io_parameters_module(instance, *providers))
        modules.append(module)
        # Own the VM context directly so a BoundModule/SystemContext reference
        # cycle cannot keep the model's file mapping alive until cyclic GC.
        context = runtime.VmContext(instance=instance, modules=modules)
        functions = {}
        for name in asset.bindings.values():
            function = module.lookup_function(name)
            if function is None:
                raise ValueError(f"IREE module {asset.path} does not export {name}")
            functions[name] = runtime.FunctionInvoker(context, device, function)
        return _IreeLoaded(functions)


class _IreeLoaded:
    def __init__(self, functions):
        self.functions = functions

    def execute(self, unit, inputs, params, control):
        return self.functions[unit](*inputs)

    def close(self):
        self.functions.clear()
