"""Contract implemented by each independently registered backend."""

from dataclasses import dataclass, field
from enum import StrEnum
from inspect import Parameter, signature
from pathlib import Path
from threading import Event
from types import MappingProxyType
from typing import Callable, Iterable, Mapping, Protocol


class Unsupported(ValueError):
    pass


class Cancelled(RuntimeError):
    pass


class ResultMode(StrEnum):
    SINGLE = "single"
    STREAM = "stream"


class Capability(StrEnum):
    TEXT_COMPLETION = "text_completion"
    TEXT_EMBEDDING = "text_embedding"
    SPEECH_TRANSCRIPTION = "speech_transcription"
    NATIVE_FUNCTION = "native_function"


class Cancellation(StrEnum):
    AFTER_CALL = "after_call"
    BETWEEN_STAGES = "between_stages"
    BETWEEN_TOKENS = "between_tokens"
    NATIVE_CALLBACK = "native_callback"


class LoadMethod(StrEnum):
    NATIVE_FILE = "native_file"
    MEMORY_MAP = "memory_map"
    DEVICE_SELECTION = "device_selection"
    LAYER_OFFLOAD = "layer_offload"
    MULTI_DEVICE_SPLIT = "multi_device_split"
    EXTERNAL_WEIGHTS = "external_weights"
    KV_CACHE_PRECISION = "kv_cache_precision"


class DeviceKind(StrEnum):
    CPU = "cpu"
    GPU = "gpu"
    ACCELERATOR = "accelerator"
    MULTI_DEVICE = "multi_device"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ModelSource:
    path: Path
    parameters: Mapping[str, object] = field(default_factory=dict)
    units: tuple[str, ...] | None = None

    def select_units(self, available: Iterable[str]) -> tuple[str, ...]:
        names = tuple(available)
        if self.units is None:
            return names
        unknown = set(self.units).difference(names)
        if unknown:
            raise Unsupported(f"Unavailable native units: {', '.join(sorted(unknown))}")
        return self.units


@dataclass(frozen=True)
class NativeParameter:
    annotation: str
    default: str | None = None
    note: str = ""


@dataclass(frozen=True)
class Device:
    identifier: str
    name: str
    kind: DeviceKind
    driver: str
    native_index: int | None = None
    free_bytes: int | None = None
    total_bytes: int | None = None
    native_details: str = ""


@dataclass(frozen=True)
class DeviceInventory:
    devices: tuple[Device, ...]
    unavailable_drivers: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "unavailable_drivers", MappingProxyType(dict(self.unavailable_drivers)))


@dataclass(frozen=True)
class Resources:
    format: str
    loading: frozenset[LoadMethod]
    release: str
    load_cancellation: Cancellation = Cancellation.AFTER_CALL
    load_progress: tuple[str, ...] = ()


@dataclass(frozen=True)
class Unit:
    """One native operation. Parameter names retain their upstream spelling."""

    input: str
    output: str
    capability: Capability
    parameters: Mapping[str, NativeParameter] = field(default_factory=dict)
    result_modes: frozenset[ResultMode] = frozenset({ResultMode.SINGLE})
    reusable: bool = True
    progress: Mapping[ResultMode, tuple[str, ...]] = field(default_factory=dict)
    cancellation: Cancellation = Cancellation.AFTER_CALL
    cancellation_note: str = ""
    reflection: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))
        object.__setattr__(self, "progress", MappingProxyType(dict(self.progress)))
        object.__setattr__(self, "reflection", MappingProxyType(dict(self.reflection)))

    def check_call(self, params: Mapping[str, object], mode: ResultMode) -> None:
        if mode not in self.result_modes:
            raise Unsupported(f"{self.capability} does not support {mode} results")
        check_parameters(params, self.parameters)


@dataclass(frozen=True)
class Description:
    units: Mapping[str, Unit]
    load_parameters: Mapping[str, NativeParameter]
    resources: Resources

    def __post_init__(self):
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "load_parameters", MappingProxyType(dict(self.load_parameters)))


@dataclass(frozen=True)
class Progress:
    unit: str
    completed: int
    total: int | None = None


@dataclass(frozen=True)
class Control:
    cancellation: Event
    invalidation: Event
    emit: Callable[[object], None] | None = None
    progress: Callable[[Progress], None] | None = None

    def stopped(self) -> bool:
        return self.cancellation.is_set() or self.invalidation.is_set()

    def check(self) -> None:
        if self.stopped():
            raise Cancelled("Inference stopped")

    def report(self, progress: Progress) -> None:
        self.check()
        if self.progress is not None:
            self.progress(progress)

    def publish(self, item: object) -> None:
        self.check()
        self.emit(item)

    def finish_loading(self, loaded: "Loaded") -> "Loaded":
        if self.stopped():
            loaded.close()
            self.check()
        return loaded


class Loaded(Protocol):
    """Native resource handle. The caller preflights the invocation with Unit.check_call."""

    def execute(
        self, unit: str, inputs: object, params: Mapping[str, object], control: Control
    ) -> object: ...

    def close(self) -> None: ...


class Backend(Protocol):
    def describe(self, source: ModelSource) -> Description: ...

    def devices(self) -> DeviceInventory: ...

    def load(self, source: ModelSource, control: Control) -> Loaded: ...


def check_parameters(params: Mapping[str, object], allowed: Mapping[str, NativeParameter]) -> None:
    unknown = params.keys() - allowed.keys()
    if unknown:
        raise Unsupported(f"Unsupported parameters: {', '.join(sorted(unknown))}")


def keyword_parameters(callable_, *excluded: str) -> dict[str, NativeParameter]:
    return {
        name: NativeParameter(
            getattr(param.annotation, "__name__", str(param.annotation)),
            None if param.default is Parameter.empty else repr(param.default),
        )
        for name, param in signature(callable_).parameters.items()
        if name not in excluded
        and param.kind in (Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
    }
