"""Empty slices must not change numeric types or compress the stack's z axis."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from spatialsignal.models import DataRepresentation, DatasetMetadata, PointCloudDataset, SpaceDefinition
from spatialsignal.pointcloud import (
    POINTCLOUD_COLUMNS,
    build_pointcloud_from_masks,
    extract_centroids_from_mask,
    extract_centroids_from_mask_stack,
)


def _write_stack(root: Path, occupied: tuple[bool, ...]) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, has_object in enumerate(occupied):
        mask = np.zeros((8, 8), dtype=np.uint16)
        if has_object:
            mask[2:4, 2:4] = index + 1
        path = root / f"masks_{index:03d}.tif"
        tifffile.imwrite(path, mask)
        paths.append(path)
    return paths


def _assert_numeric_schema(points: pd.DataFrame) -> None:
    assert list(points.columns) == POINTCLOUD_COLUMNS
    integers = {"detection_id", "seg_num", "x", "y", "z", "area_px"}
    for column in POINTCLOUD_COLUMNS:
        assert points[column].dtype == np.dtype("int64" if column in integers else "float64"), column


def _validate(points: pd.DataFrame, indexing: str) -> None:
    metadata = DatasetMetadata(
        "spatialsignal.dataset_metadata", "0.1.0",
        SpaceDefinition("native", "las", ["x", "y", "z"], indexing, "voxel", [8, 8, 16], [1.8, 1.8, 20.0]),
        DataRepresentation("point_cloud", "point_centroids"),
    )
    PointCloudDataset("test", points, metadata).validate()


def test_empty_slice_has_same_dtypes_as_nonempty_slice(tmp_path):
    paths = _write_stack(tmp_path, (False, True))
    empty = extract_centroids_from_mask(paths[0], slice_index=0)
    nonempty = extract_centroids_from_mask(paths[1], slice_index=1)
    assert empty.empty
    _assert_numeric_schema(empty)
    pd.testing.assert_series_equal(empty.dtypes, nonempty.dtypes)


@pytest.mark.parametrize("max_workers", [1, 2], ids=["serial", "parallel"])
@pytest.mark.parametrize("indexing", ["zero_based", "one_based"])
@pytest.mark.parametrize("occupied", [
    (False, True, True),
    (True, False, True),
    (True, True, False),
    (False, False, False),
], ids=["empty_start", "empty_middle", "empty_end", "all_empty"])
def test_empty_slices_preserve_numeric_schema_and_slice_positions(tmp_path, max_workers, indexing, occupied):
    paths = _write_stack(tmp_path, occupied)
    points = extract_centroids_from_mask_stack(paths, max_workers=max_workers, indexing=indexing)
    _assert_numeric_schema(points)
    offset = 1 if indexing == "one_based" else 0
    assert points.z.tolist() == [i + offset for i, present in enumerate(occupied) if present]
    assert points.detection_id.tolist() == list(range(1, sum(occupied) + 1))
    assert points.seg_num.tolist() == [i + 1 for i, present in enumerate(occupied) if present]
    assert points.x.tolist() == [3 + offset] * sum(occupied)
    assert points.y.tolist() == [3 + offset] * sum(occupied)
    assert points.x_float.tolist() == [2.5 + offset] * sum(occupied)
    assert points.y_float.tolist() == [2.5 + offset] * sum(occupied)
    _validate(points, indexing)
    # Values, ordering, and all morphology fields agree between both paths.
    if max_workers == 2:
        serial = extract_centroids_from_mask_stack(paths, max_workers=1, indexing=indexing)
        pd.testing.assert_frame_equal(points, serial)


@pytest.mark.parametrize("max_workers", [1, 2], ids=["serial", "parallel"])
def test_empty_slices_preserve_explicit_slice_start(tmp_path, max_workers):
    paths = _write_stack(tmp_path, (False, True, False, True, False))
    points = extract_centroids_from_mask_stack(paths, slice_start=5, max_workers=max_workers)
    _assert_numeric_schema(points)
    assert points.z.tolist() == [6, 8]
    _validate(points, "zero_based")


@pytest.mark.parametrize("max_workers", [1, 2], ids=["serial", "parallel"])
def test_empty_stack_has_numeric_schema(max_workers):
    points = extract_centroids_from_mask_stack([], max_workers=max_workers)
    assert points.empty
    _assert_numeric_schema(points)
    _validate(points, "zero_based")


@pytest.mark.parametrize("occupied", [(False, True, False), (False, False)], ids=["mixed", "all_empty"])
def test_exported_pointcloud_preserves_numeric_schema(tmp_path, occupied):
    mask_dir, out_dir = tmp_path / "masks", tmp_path / "out"
    _write_stack(mask_dir, occupied)
    points = build_pointcloud_from_masks(
        mask_dir, out_dir, subject_name="empty_test", space_name="native", orientation="las",
        resolution_um=[1.8, 1.8, 20.0], max_workers=1,
    )
    _assert_numeric_schema(points)
    loaded = PointCloudDataset.from_files(
        out_dir / "empty_test_pointcloud.parquet", out_dir / "empty_test_pointcloud_space.json",
    )
    _assert_numeric_schema(loaded.points)
    loaded.validate()
    pd.testing.assert_frame_equal(loaded.points, points)
