"""Asset bindings, message-scoped loads and session-owned native resources."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Event, Lock
from types import MappingProxyType
from typing import Callable, Iterable, Mapping

from .backends.contract import Asset, Backend, Control, Description, Loaded, Progress, Unsupported
from .processors import OPERATIONS, Operation, Processor, Request, ResultMode


@dataclass(frozen=True)
class _BoundAsset:
    definition: Asset
    backend: Backend
    description: Description


def _check_parameters(params: Mapping, allowed: Mapping) -> None:
    unknown = params.keys() - allowed.keys()
    if unknown:
        raise Unsupported(f"Unsupported parameters: {', '.join(sorted(unknown))}")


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
            description = backend.describe(asset)
            _check_parameters(asset.load_params, description.load_parameters)
            for operation, unit in asset.bindings.items():
                capability = description.units.get(unit)
                if operation not in OPERATIONS or capability is None or operation not in capability.operations:
                    raise Unsupported(f"{asset.model} cannot bind {operation} to {unit}")
            self._assets[asset.model] = _BoundAsset(asset, backend, description)

    def describe(self, model: str) -> tuple[Asset, Description]:
        bound = self._assets[model]
        return bound.definition, bound.description

    def devices(self, model: str) -> object:
        return self._assets[model].backend.devices()

    def open_session(self, model: str, *, cancellation: Event | None = None) -> Session:
        asset = self._assets[model]
        if not any(asset.description.units[unit].session for unit in asset.definition.bindings.values()):
            raise Unsupported(f"{model} does not support session resources")
        invalidated = Event()
        control = Control(cancellation or Event(), invalidated)
        loaded = self._load(asset, control)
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
        if result_mode not in capability.result_modes:
            raise Unsupported(f"{unit} does not support {result_mode} results")
        if (result_mode == ResultMode.STREAM) != (emit is not None):
            raise ValueError("A result consumer is required exactly for streaming")
        if session is not None and (not capability.session or session._asset is not asset):
            raise Unsupported("The operation requires a session bound to this model asset")
        _check_parameters(request.model_params, capability.parameters)
        control = Control(
            cancellation or Event(), session._invalidated if session else Event(), emit, progress
        )
        if session is not None:
            with session._use(control) as loaded:
                return loaded.execute(unit, request.inputs, request.model_params, control)
        loaded = self._load(asset, control)
        try:
            result = loaded.execute(unit, request.inputs, request.model_params, control)
            control.check()
            return result
        finally:
            loaded.close()

    @staticmethod
    def _load(asset: _BoundAsset, control: Control) -> Loaded:
        control.check()
        loaded = asset.backend.load(asset.definition, control)
        if control.stopped():
            loaded.close()
            control.check()
        return loaded
