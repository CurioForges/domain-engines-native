"""Asset bindings, message-scoped loads and session-owned native resources."""

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event, Lock
from types import MappingProxyType
from typing import Callable, Iterable, Mapping

from .backends.contract import (
    Backend, Control, Description, DeviceInventory, Loaded, ModelSource, Progress, Unsupported,
)
from .processors import Operation, Processor, Request, ResultMode, supports_native_capability


@dataclass(frozen=True)
class Asset:
    model: str
    backend: str
    path: Path
    bindings: Mapping[Operation, str]
    load_params: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class _BoundAsset:
    definition: Asset
    backend: Backend
    source: ModelSource
    description: Description


class Session:
    """Resource lease bound by the caller to an externally owned session."""

    def __init__(self, asset: _BoundAsset, loaded: Loaded, invalidated: Event):
        self._asset = asset
        self._loaded = loaded
        self._invalidated = invalidated
        self._state = Lock()
        self._execution = Lock()
        self._busy = False

    def close(self) -> None:
        """Signal active work and release the lease once native use ends."""
        with self._state:
            self._invalidated.set()
            self._release_if_idle()

    def _release_if_idle(self) -> None:
        if not self._busy and self._loaded is not None:
            loaded, self._loaded = self._loaded, None
            loaded.close()

    @contextmanager
    def _use(self, control: Control):
        with self._execution:
            with self._state:
                control.check()
                self._busy = True
            completed = False
            try:
                yield self._loaded
                completed = True
            finally:
                with self._state:
                    self._busy = False
                    if self._invalidated.is_set():
                        self._release_if_idle()
                    if completed:
                        control.check()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


class Engine:
    def __init__(self, backends: Mapping[str, Backend], assets: Iterable[Asset]):
        self._assets: dict[str, _BoundAsset] = {}
        for asset in assets:
            if asset.model in self._assets:
                raise ValueError(f"Duplicate model asset: {asset.model}")
            backend = backends[asset.backend]
            asset = replace(
                asset,
                bindings=MappingProxyType(dict(asset.bindings)),
                load_params=MappingProxyType(dict(asset.load_params)),
            )
            source = ModelSource(asset.path, asset.load_params, tuple(dict.fromkeys(asset.bindings.values())))
            description = backend.describe(source)
            for operation, unit in asset.bindings.items():
                native_unit = description.units.get(unit)
                if native_unit is None or not supports_native_capability(operation, native_unit.capability):
                    raise Unsupported(f"{asset.model} cannot bind {operation} to {unit}")
            self._assets[asset.model] = _BoundAsset(asset, backend, source, description)

    def describe(self, model: str) -> tuple[Asset, Description]:
        bound = self._assets[model]
        return bound.definition, bound.description

    def devices(self, model: str) -> DeviceInventory:
        return self._assets[model].backend.devices()

    def open_session(self, model: str, *, cancellation: Event | None = None) -> Session:
        asset = self._assets[model]
        if not any(asset.description.units[unit].reusable for unit in asset.definition.bindings.values()):
            raise Unsupported(f"{model} does not support session resources")
        invalidated = Event()
        control = Control(cancellation or Event(), invalidated)
        loaded = asset.backend.load(asset.source, control)
        return Session(asset, loaded, invalidated)

    def execute(
        self,
        processor: Processor,
        request: Request,
        *,
        result_mode: ResultMode = ResultMode.SINGLE,
        session: Session | None = None,
        emit: Callable[[object], None] | None = None,
        progress: Callable[[Progress], None] | None = None,
        cancellation: Event | None = None,
    ) -> object:
        asset = self._assets[request.model]
        operation = Operation(processor, request.action)
        unit = asset.definition.bindings.get(operation)
        if unit is None:
            raise Unsupported(f"{request.model} does not support {processor}/{request.action}")
        capability = asset.description.units[unit]
        capability.check_call(request.model_params, result_mode)
        if (result_mode == ResultMode.STREAM) != (emit is not None):
            raise ValueError("A result consumer is required exactly for streaming")
        if session is not None and (not capability.reusable or session._asset is not asset):
            raise Unsupported("The operation requires a session bound to this model asset")
        control = Control(
            cancellation or Event(), session._invalidated if session else Event(), emit, progress
        )
        if session is not None:
            with session._use(control) as loaded:
                return loaded.execute(unit, request.inputs, request.model_params, control)
        loaded = asset.backend.load(asset.source, control)
        try:
            return loaded.execute(unit, request.inputs, request.model_params, control)
        finally:
            loaded.close()
