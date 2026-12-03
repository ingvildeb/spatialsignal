"""Explicit identity allocation for newly created logical datasets.

Readers, constructors and serializers deliberately do not call this module.
"""

from copy import deepcopy
from dataclasses import replace
from typing import Sequence
from uuid import uuid4

from .metadata import (
    ArtifactReference, DataRepresentation, DatasetMetadata,
    ProcessingProvenance, SpaceDefinition,
)


def new_artifact_id() -> str:
    return str(uuid4())


def input_references(**datasets: DatasetMetadata | None) -> list[ArtifactReference]:
    """Reference only identities actually declared by the immediate inputs."""
    return [
        ArtifactReference(role, metadata.artifact_id, metadata.schema_name)
        for role, metadata in datasets.items()
        if metadata is not None and metadata.artifact_id is not None
    ]


def new_dataset_metadata(
    *,
    space: SpaceDefinition,
    representation: DataRepresentation,
    processing: ProcessingProvenance | None = None,
    inputs: Sequence[ArtifactReference] = (),
    artifact_id: str | None = None,
) -> DatasetMetadata:
    """Create one new artifact, without mutating or inheriting source metadata.

    An explicit ID is used only when assembling additional members/views of
    the same logical artifact, e.g. a previously computed deduplication result.
    """
    if processing is not None:
        processing = replace(deepcopy(processing), inputs=deepcopy(list(inputs)) or None)
    elif inputs:
        raise ValueError("processing is required when recording input references")
    return DatasetMetadata(
        schema_name="spatialsignal.dataset_metadata", schema_version="0.2.0",
        space=deepcopy(space), representation=deepcopy(representation),
        processing=processing,
        artifact_id=new_artifact_id() if artifact_id is None else artifact_id,
    )
