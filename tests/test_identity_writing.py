"""Identity is allocated for logical results, never for reads or exports."""

from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest
import tifffile

from spatialsignal.io import (
    save_colocalization_outputs, save_deduplication_outputs,
    save_instance_region_quantification_outputs, save_pointcloud_dataset,
    save_voxel_map_outputs,
)
from spatialsignal.models import (
    ArtifactReference, DataRepresentation, DatasetMetadata, PointCloudDataset,
    ProcessingProvenance, SpaceDefinition, input_references, new_dataset_metadata,
)
from spatialsignal.pointcloud import (
    build_pointcloud_from_masks, collapse_colocalized_object_components,
    deduplicate_across_planes, filter_detections_by_area,
    map_detection_matches_to_objects, match_colocalized_detections,
)
from spatialsignal.quantification import quantify_objects_by_region, remap_pointcloud_dataset_to_space
from spatialsignal.integration import LabelVolume
from spatialsignal.voxelization import count_map_to_density_map, voxelize_to_space


@pytest.fixture
def detections():
    space = SpaceDefinition("native", "las", ["x", "y", "z"], "zero_based",
                            "voxel", [8, 8, 2], [1., 1., 5.])
    metadata = new_dataset_metadata(
        space=space, representation=DataRepresentation("point_cloud", "point_centroids"),
        processing=ProcessingProvenance("extract", inputs=[ArtifactReference("obsolete", "ancestor")]),
    )
    return PointCloudDataset("S1", pd.DataFrame({
        "detection_id": [1, 2], "seg_num": [1, 1], "x": [2, 2],
        "y": [2, 2], "z": [0, 1], "area_px": [4, 12],
    }), metadata)


def refs(metadata):
    return {ref.role: ref.artifact_id for ref in (metadata.processing.inputs or ())}


def test_factory_is_explicit_and_isolates_metadata(detections):
    source = detections.metadata
    before = deepcopy(source.to_dict())
    derived = new_dataset_metadata(
        space=source.space, representation=source.representation,
        processing=source.processing, inputs=input_references(source_points=source),
    )
    assert derived.artifact_id != source.artifact_id
    assert derived.schema_version == "0.2.0"
    assert refs(derived) == {"source_points": source.artifact_id}
    derived.space.shape[0] = 99
    derived.processing.inputs[0].artifact_id = "changed"
    assert source.to_dict() == before


@pytest.mark.parametrize("schema", ["0.1.0", "0.2.0"])
def test_read_save_and_generic_construction_do_not_adopt_identity(tmp_path, detections, schema):
    detections.metadata = DatasetMetadata(
        "spatialsignal.dataset_metadata", schema, detections.space,
        detections.metadata.representation,
    )
    paths = save_pointcloud_dataset(detections, tmp_path / "points.parquet", tmp_path / "space.json")
    before = paths.metadata_path.read_bytes()
    loaded = PointCloudDataset.from_files(paths.table_path, paths.metadata_path, subject_name="S1")
    loaded.validate()
    assert loaded.metadata.artifact_id is None
    assert loaded.metadata.schema_version == schema
    loaded.metadata.to_json(paths.metadata_path)
    assert paths.metadata_path.read_bytes() == before


def test_extraction_gets_fresh_identity_per_computation(tmp_path):
    masks = tmp_path / "masks"
    masks.mkdir()
    image = np.zeros((8, 8), dtype=np.uint16)
    image[2:4, 2:4] = 1
    tifffile.imwrite(masks / "masks_0000.tif", image)
    kwargs = dict(mask_dir=masks, out_dir=tmp_path / "out", subject_name="S1",
                  space_name="native", orientation="las", resolution_um=[1., 1., 5.],
                  indexing="zero_based", max_workers=1)
    first = build_pointcloud_from_masks(**kwargs)
    sidecar = kwargs["out_dir"] / "S1_pointcloud_space.json"
    first_id = DatasetMetadata.from_json(sidecar).artifact_id
    second = build_pointcloud_from_masks(**kwargs)
    assert first_id and DatasetMetadata.from_json(sidecar).artifact_id != first_id
    pd.testing.assert_frame_equal(first, second)


def test_filtering_allocates_independent_results_without_inherited_inputs(detections):
    before = deepcopy(detections.metadata.to_dict())
    result = filter_detections_by_area(detections, maximum_area_um2=8.)
    assert len({detections.metadata.artifact_id, result.accepted.metadata.artifact_id,
                result.rejected.metadata.artifact_id}) == 3
    for output in (result.accepted, result.rejected):
        assert refs(output.metadata) == {"source_pointcloud": detections.metadata.artifact_id}
    assert detections.metadata.to_dict() == before


def test_dedup_result_keeps_one_id_across_writes_and_auxiliary_formats(tmp_path, detections):
    result = deduplicate_across_planes(detections.points, detections.space, max_plane_offset=1, max_xy_distance_um=2.)
    first = save_deduplication_outputs(detections, result, tmp_path / "a", write_edge_table=False)
    second = save_deduplication_outputs(detections, result, tmp_path / "b", write_edge_table=True)
    for path in (first.objects_json, second.objects_json):
        metadata = DatasetMetadata.from_json(path)
        assert metadata.artifact_id == result.artifact_id != detections.metadata.artifact_id
        assert refs(metadata) == {"source_pointcloud": detections.metadata.artifact_id}
    recomputed = deduplicate_across_planes(detections.points, detections.space, max_plane_offset=1, max_xy_distance_um=2.)
    assert recomputed.artifact_id != result.artifact_id
    pd.testing.assert_frame_equal(recomputed.objects, result.objects)


def test_no_identity_input_is_accepted_without_fabricated_references(tmp_path, detections):
    detections.metadata.artifact_id = None
    result = deduplicate_across_planes(detections.points, detections.space, max_plane_offset=1, max_xy_distance_um=2.)
    paths = save_deduplication_outputs(detections, result, tmp_path)
    metadata = DatasetMetadata.from_json(paths.objects_json)
    assert metadata.artifact_id
    assert not metadata.processing.inputs
    assert detections.metadata.artifact_id is None


def test_remap_count_density_and_exports_preserve_logical_boundaries(tmp_path, detections):
    remapped = remap_pointcloud_dataset_to_space(detections, detections.space)
    assert refs(remapped.metadata) == {"source_points": detections.metadata.artifact_id}
    counts = voxelize_to_space(remapped, remapped.space)
    assert refs(counts.metadata) == {"source_points": remapped.metadata.artifact_id}
    density = count_map_to_density_map(counts)
    assert refs(density.metadata) == {"source_count_map": counts.metadata.artifact_id}
    assert len({d.metadata.artifact_id for d in (detections, remapped, counts, density)}) == 4
    for folder, formats in (("a", ("npy", "nifti")), ("b", ("nifti",))):
        paths = save_voxel_map_outputs(counts, tmp_path / folder, name_suffix="count_map", formats=formats)
        assert DatasetMetadata.from_json(paths.metadata_path).artifact_id == counts.metadata.artifact_id
    # Composite operations can describe their original consumed datasets explicitly.
    composite = voxelize_to_space(remapped, remapped.space,
                                  inputs=input_references(source_objects=detections.metadata))
    assert refs(composite.metadata) == {"source_objects": detections.metadata.artifact_id}
    assert int(composite.data.sum()) == 2


def test_region_result_keeps_identity_and_original_source_on_repeat_save(tmp_path, detections):
    objects = PointCloudDataset("S1", detections.points.rename(columns={"detection_id": "object_id"}),
                               new_dataset_metadata(space=detections.space,
                                   representation=DataRepresentation("point_cloud", "cleaned_objects")))
    annotation = LabelVolume(tmp_path / "labels.nii.gz", np.full((8, 8, 2), 8), objects.space)
    result = quantify_objects_by_region(objects, annotation, region_id_space="allen", generate_qc=False)
    for folder in ("a", "b"):
        paths = save_instance_region_quantification_outputs(
            result.assigned_objects, result.region_summary, result.remapped_objects.metadata,
            tmp_path / folder, source_name="S1_objects.parquet", write_qc=False,
            assigned_metadata=result.assigned_metadata,
        )
        metadata = DatasetMetadata.from_json(paths.assigned_objects_json)
        assert metadata.artifact_id == result.assigned_metadata.artifact_id != objects.metadata.artifact_id
        assert refs(metadata) == {"source_objects": objects.metadata.artifact_id}
    assert refs(result.assigned_metadata) == {"source_objects": objects.metadata.artifact_id}


def test_colocalization_population_and_evidence_share_one_identity(tmp_path, detections):
    other = deepcopy(detections)
    other.metadata = new_dataset_metadata(space=other.space, representation=other.metadata.representation)
    evidence = match_colocalized_detections(detections, other, max_xy_distance_um=1.)
    membership = pd.DataFrame({"detection_id": [1, 2], "object_id": [10, 10]})
    relationships = map_detection_matches_to_objects(evidence.matches, membership, membership)
    objects = []
    for source in (detections, other):
        objects.append(PointCloudDataset("S1", pd.DataFrame({"object_id": [10], "x": [2], "y": [2], "z": [0]}),
            new_dataset_metadata(space=source.space, representation=DataRepresentation("point_cloud", "cleaned_objects"))))
    population = collapse_colocalized_object_components(
        *objects, relationships.relationships, population_id="a_b", channel_a="A", channel_b="B", evidence=evidence,
    )
    for folder in ("a", "b"):
        paths = save_colocalization_outputs(detections, other, evidence, tmp_path / folder,
            channel_a_name="A", channel_b_name="B", max_xy_distance_um=1.,
            object_relationships=relationships, population=population, write_qc=False)
        metadata = json.loads(paths.metadata_path.read_text())
        assert metadata["schema_version"] == "0.2.0"
        assert metadata["artifact_id"] == population.metadata.artifact_id
        assert {ref["role"]: ref["artifact_id"] for ref in metadata["processing"]["inputs"]} == refs(population.metadata)
        assert all(ref["artifact_id"] != metadata["artifact_id"] for ref in metadata["processing"]["inputs"])
    other.metadata.artifact_id = "different-input"
    with pytest.raises(ValueError, match="conflicting"):
        save_colocalization_outputs(detections, other, evidence, tmp_path / "bad",
            channel_a_name="A", channel_b_name="B", max_xy_distance_um=1.,
            object_relationships=relationships, population=population, write_qc=False)
    assert not list((tmp_path / "bad").glob("*.parquet"))


def test_standalone_colocalization_evidence_does_not_invent_a_second_identity(tmp_path, detections):
    detections.metadata.artifact_id = None
    evidence = match_colocalized_detections(detections, detections, max_xy_distance_um=0.)
    paths = save_colocalization_outputs(detections, detections, evidence, tmp_path,
        channel_a_name="A", channel_b_name="B", max_xy_distance_um=0., write_qc=False)
    metadata = json.loads(paths.metadata_path.read_text())
    assert "artifact_id" not in metadata
    assert "inputs" not in metadata["processing"]


def test_matching_evidence_cannot_be_relabelled_with_a_different_input(tmp_path, detections):
    evidence = match_colocalized_detections(detections, detections, max_xy_distance_um=0.)
    detections.metadata.artifact_id = "changed-after-matching"
    with pytest.raises(ValueError, match="conflicting"):
        save_colocalization_outputs(detections, detections, evidence, tmp_path,
            channel_a_name="A", channel_b_name="B", max_xy_distance_um=0., write_qc=False)
    assert not list(tmp_path.glob("*.parquet"))


def test_fraction_map_has_identity_without_inventing_segmentation_identity(tmp_path, detections):
    from spatialsignal.voxelization import voxelize_signal_masks_to_fraction_map
    path = tmp_path / "mask.tif"
    tifffile.imwrite(path, np.ones((8, 8), dtype=np.uint8))
    result = voxelize_signal_masks_to_fraction_map([path, path], detections.space, detections.space, subject_name="S1")
    assert result.metadata.artifact_id
    assert result.metadata.schema_version == "0.2.0"
    assert not result.metadata.processing.inputs
