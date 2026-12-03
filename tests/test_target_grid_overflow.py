"""Valid native points outside a sampled destination must remain accountable."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spatialsignal.integration import LabelVolume
from spatialsignal.models import DataRepresentation, DatasetMetadata, PointCloudDataset, SpaceDefinition
from spatialsignal.quantification import quantify_objects_by_region, remap_pointcloud_dataset_to_space
from spatialsignal.voxelization import voxelize_to_space


def objects_and_annotation():
    native = SpaceDefinition("native", "las", ["x", "y", "z"], "zero_based", "voxel", [3, 1, 1], [10., 10., 10.])
    target = SpaceDefinition("annotation", "las", ["x", "y", "z"], "zero_based", "voxel", [2, 1, 1], [10., 10., 10.])
    objects = PointCloudDataset("S1", pd.DataFrame({
        "object_id": [1, 2], "x": [0, 2], "y": [0, 0], "z": [0, 0],
    }), DatasetMetadata("spatialsignal.dataset_metadata", "0.1.0", native,
                       DataRepresentation("point_cloud", "cleaned_objects")))
    annotation = LabelVolume(Path("labels.nii.gz"), np.full((2, 1, 1), 8, dtype=np.uint16), target)
    return objects, annotation


def test_quantification_preserves_all_objects_and_reports_target_overflow():
    objects, annotation = objects_and_annotation()
    result = quantify_objects_by_region(objects, annotation, region_id_space="allen", generate_qc=False)
    assert list(result.assigned_objects.object_id) == [1, 2]
    assert list(result.assigned_objects.assignment_status) == ["assigned", "out_of_bounds"]
    summary = result.region_summary.set_index("region_id")
    assert summary.loc[8, "bilateral_object_count"] == 1
    assert summary.loc[-1, "bilateral_object_count"] == 1
    assert np.isnan(summary.loc[-1, "bilateral_object_density_per_mm3"])


def test_explicit_remapping_and_voxelization_keep_native_validation_strict():
    objects, annotation = objects_and_annotation()
    with pytest.raises(ValueError, match="bound"):
        remap_pointcloud_dataset_to_space(objects, annotation.space)
    remapped = remap_pointcloud_dataset_to_space(objects, annotation.space, allow_out_of_bounds=True)
    with pytest.raises(ValueError, match="bound"):
        voxelize_to_space(remapped, annotation.space)
    count_map = voxelize_to_space(remapped, annotation.space, allow_out_of_bounds=True)
    assert count_map.data.sum() == 1
    assert count_map.metadata.processing.summary["dropped_points"] == 1
    objects.points.loc[0, "x"] = 99
    with pytest.raises(ValueError, match="bound"):
        remap_pointcloud_dataset_to_space(objects, annotation.space, allow_out_of_bounds=True)


@pytest.mark.parametrize("coordinate", [float("nan"), float("inf")])
def test_permitting_target_overflow_does_not_permit_nonfinite_coordinates(coordinate):
    objects, annotation = objects_and_annotation()
    objects.points["x"] = [coordinate, 2.]
    with pytest.raises(ValueError, match="finite"):
        objects.validate_spatial_points(allow_out_of_bounds=True)


def test_remapping_rejects_nonfinite_subvoxel_coordinates():
    objects, annotation = objects_and_annotation()
    objects.points["x_float"] = [float("nan"), 2.]
    objects.points["y_float"] = [0., 0.]
    objects.points["z_float"] = [0., 0.]
    with pytest.raises(ValueError, match="non-finite"):
        remap_pointcloud_dataset_to_space(objects, annotation.space, allow_out_of_bounds=True)


def test_count_map_preserves_standard_reference_transform_accounting():
    from spatialsignal.models import ProcessingProvenance
    objects, _ = objects_and_annotation()
    objects.metadata.processing = ProcessingProvenance(
        stage="transform_pointcloud_to_reference_space",
        summary={"input_points": 3, "out_of_bounds_points": 1, "non_finite_points": 0},
    )
    voxel_map = voxelize_to_space(objects, objects.space)
    assert voxel_map.metadata.processing.summary["reference_input_objects"] == 3
    assert voxel_map.metadata.processing.summary["reference_out_of_bounds_objects"] == 1
    assert voxel_map.metadata.processing.summary["kept_points"] == 2


def test_raw_assignment_writer_does_not_inherit_source_artifact_identity(tmp_path):
    from spatialsignal.io import save_instance_region_quantification_outputs
    objects, annotation = objects_and_annotation()
    objects.metadata.artifact_id = "source-objects"
    result = quantify_objects_by_region(objects, annotation, region_id_space="allen", generate_qc=False)
    paths = save_instance_region_quantification_outputs(
        result.assigned_objects, result.region_summary, result.remapped_objects.metadata,
        tmp_path, source_name="S1_objects.parquet", write_qc=False,
    )
    assert DatasetMetadata.from_json(paths.assigned_objects_json).artifact_id not in {None, "source-objects"}
    assert objects.metadata.artifact_id == "source-objects"
