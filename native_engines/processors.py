"""Fixed business entry points and the local request shape for this phase."""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Mapping, TypedDict


class Processor(StrEnum):
    TEXT = "text"
    AUDIO = "audio"
    IMAGE = "image"
    VIDEO = "video"
    MULTIMODAL_VECTOR = "multimodal_vector"
    MULTIMODAL_LANGUAGE = "multimodal_language"
    INFERENCE = "inference"


class ResultMode(StrEnum):
    SINGLE = "single"
    STREAM = "stream"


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


def media_path(file_object: FileObject) -> Path:
    """Use the access path supplied by C4. The caller retains the file metadata."""
    return Path(file_object["access_path"])
