"""Fixed business entry points and the local request shape for this phase."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Mapping, TypedDict

from .backends.contract import Capability, ResultMode


class Processor(StrEnum):
    TEXT = "text"
    AUDIO = "audio"
    IMAGE = "image"
    VIDEO = "video"
    MULTIMODAL_VECTOR = "multimodal_vector"
    MULTIMODAL_LANGUAGE = "multimodal_language"
    INFERENCE = "inference"


class FileObject(TypedDict):
    owner: str
    virtual_path: str
    access_path: str
    size: int
    file_type: str
    created_at: int
    updated_at: int


@dataclass(frozen=True)
class Request:
    model: str
    action: str
    inputs: object
    model_params: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Operation:
    processor: Processor
    action: str


OPERATIONS = tuple(
    Operation(processor, action)
    for processor, actions in (
        (Processor.TEXT, ("generate", "understand")),
        (Processor.AUDIO, ("generate", "understand")),
        (Processor.IMAGE, ("generate", "understand")),
        (Processor.VIDEO, ("generate", "understand")),
        (Processor.MULTIMODAL_VECTOR, ("embed",)),
        (Processor.MULTIMODAL_LANGUAGE, ("interact",)),
        (Processor.INFERENCE, ("infer",)),
    )
    for action in actions
)

# Existing standard bindings. Any native capability can use the generic entry point.
_STANDARD_CAPABILITIES = {
    Operation(Processor.TEXT, "generate"): Capability.TEXT_COMPLETION,
    Operation(Processor.TEXT, "understand"): Capability.TEXT_COMPLETION,
    Operation(Processor.AUDIO, "understand"): Capability.SPEECH_TRANSCRIPTION,
    Operation(Processor.MULTIMODAL_VECTOR, "embed"): Capability.TEXT_EMBEDDING,
}


def supports_native_capability(operation: Operation, capability: Capability) -> bool:
    return operation in OPERATIONS and (
        operation.processor == Processor.INFERENCE or _STANDARD_CAPABILITIES.get(operation) == capability
    )
