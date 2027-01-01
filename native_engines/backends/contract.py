"""Contract implemented by each independently registered backend."""

from dataclasses import dataclass, field
from inspect import Parameter, signature
from pathlib import Path
from threading import Event
from types import MappingProxyType
from typing import Callable, Mapping, Protocol

from ..processors import Operation, ResultMode


class Unsupported(ValueError):
    pass


class Cancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class Asset:
    model: str
    backend: str
    path: Path
    bindings: Mapping[Operation, str]
    load_params: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Unit:
    """One native operation. Parameter names retain their upstream spelling."""

    input: str
    output: str
    operations: frozenset[Operation]
    parameters: Mapping[str, str] = field(default_factory=dict)
    result_modes: frozenset[ResultMode] = frozenset({ResultMode.SINGLE})
    session: bool = True
    progress: str | None = None
    stop: str = "after native call"

    def __post_init__(self):
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))


@dataclass(frozen=True)
class Description:
    units: Mapping[str, Unit]
    load_parameters: Mapping[str, str]
    placement: tuple[str, ...] = ()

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


class Loaded(Protocol):
    def execute(
        self, unit: str, inputs: object, params: Mapping[str, object], control: Control
    ) -> object: ...

    def close(self) -> None: ...


class Backend(Protocol):
    def describe(self, asset: Asset) -> Description: ...

    def devices(self) -> object: ...

    def load(self, asset: Asset, control: Control) -> Loaded: ...


def keyword_parameters(callable_, *excluded: str) -> dict[str, str]:
    return {
        name: getattr(param.annotation, "__name__", str(param.annotation))
        for name, param in signature(callable_).parameters.items()
        if name not in excluded
        and param.kind in (Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
    }
