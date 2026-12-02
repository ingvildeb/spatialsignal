"""Centroid extraction for Cellpose mask images."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.measure import regionprops_table

from spatialsignal.io.masks import assign_slices
from spatialsignal.pointcloud._indexing import (
    coordinate_offset,
    resolve_slice_start,
    validate_indexing,
)
from spatialsignal.utils.images import read_2d_mask


POINTCLOUD_REQUIRED_COLUMNS = ["detection_id", "seg_num", "x", "y", "z"]
POINTCLOUD_OPTIONAL_COLUMNS = [
    "area_px",
    "major_axis_length_px",
    "minor_axis_length_px",
    "eccentricity",
    "x_float",
    "y_float",
]
POINTCLOUD_COLUMNS = POINTCLOUD_REQUIRED_COLUMNS + POINTCLOUD_OPTIONAL_COLUMNS


def _empty_pointcloud() -> pd.DataFrame:
    """Match nonempty extraction types so empty slices concatenate safely."""
    return pd.DataFrame(
        {
            column: pd.Series(
                dtype=np.int64
                if column in POINTCLOUD_REQUIRED_COLUMNS or column == "area_px"
                else np.float64
            )
            for column in POINTCLOUD_COLUMNS
        },
        columns=POINTCLOUD_COLUMNS,
    )


def matlab_round(value: float) -> int:
    """Round positive values the way MATLAB does for centroid coordinates.

    For positive values, MATLAB rounds halves away from zero, while Python's
    built-in ``round`` uses bankers rounding. Image coordinates here are
    non-negative, so ``floor(value + 0.5)`` matches the legacy behavior.
    """

    return int(np.floor(value + 0.5))


def extract_centroids_from_mask(
    mask_path: Path,
    slice_index: int,
    *,
    indexing: str = "zero_based",
) -> pd.DataFrame:
    """Extract one centroid per labeled object from a 2D mask image.

    Parameters
    ----------
    mask_path:
        Path to a single 2D label image written by Cellpose.
    slice_index:
        Sequential slice number assigned to the image in stack order.
    indexing:
        Coordinate indexing convention for exported ``x`` and ``y`` values.
        The canonical package default is ``zero_based``.
    """

    indexing = validate_indexing(indexing)

    mask = read_2d_mask(mask_path)
    props = regionprops_table(
        mask,
        properties=(
            "label",
            "centroid",
            "area",
            "major_axis_length",
            "minor_axis_length",
            "eccentricity",
        ),
    )
    if len(props["label"]) == 0:
        return _empty_pointcloud()

    offset = coordinate_offset(indexing)
    x_float = np.asarray(props["centroid-1"], dtype=np.float64)
    y_float = np.asarray(props["centroid-0"], dtype=np.float64)
    pointcloud = pd.DataFrame(
        {
            "detection_id": np.arange(1, len(x_float) + 1, dtype=np.int64),
            "seg_num": np.asarray(props["label"], dtype=np.int64),
            "x": np.floor(x_float + 0.5).astype(np.int64) + offset,
            "y": np.floor(y_float + 0.5).astype(np.int64) + offset,
            "z": np.full(len(x_float), int(slice_index), dtype=np.int64),
            "area_px": np.asarray(props["area"], dtype=np.int64),
            "major_axis_length_px": np.asarray(
                props["major_axis_length"], dtype=np.float64
            ),
            "minor_axis_length_px": np.asarray(
                props["minor_axis_length"], dtype=np.float64
            ),
            "eccentricity": np.asarray(props["eccentricity"], dtype=np.float64),
            "x_float": x_float + offset,
            "y_float": y_float + offset,
        },
        columns=POINTCLOUD_COLUMNS,
    )
    return pointcloud


def _extract_centroids_task(task: tuple[Path, int, str]) -> tuple[int, pd.DataFrame]:
    """Helper for parallel centroid extraction."""

    mask_path, slice_index, indexing = task
    pointcloud = extract_centroids_from_mask(
        mask_path,
        slice_index,
        indexing=indexing,
    )
    return slice_index, pointcloud


def extract_centroids_from_mask_stack(
    mask_files: list[Path],
    *,
    indexing: str = "zero_based",
    slice_start: int | None = None,
    max_workers: int | None = 1,
    show_progress: bool = False,
    progress_interval: int = 25,
) -> pd.DataFrame:
    """Extract centroids from a naturally ordered mask stack."""

    indexing = validate_indexing(indexing)
    resolved_slice_start = resolve_slice_start(indexing, slice_start)
    assigned_masks = assign_slices(mask_files, slice_start=resolved_slice_start)
    tasks = [(mask_path, slice_index, indexing) for slice_index, mask_path in assigned_masks]

    if max_workers in (None, 0):
        max_workers = 1
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    if progress_interval < 1:
        raise ValueError(f"progress_interval must be >= 1, got {progress_interval}")

    total_tasks = len(tasks)

    def maybe_print_progress(completed: int) -> None:
        if not show_progress:
            return
        if completed % progress_interval == 0 or completed == total_tasks:
            print(f"Processed {completed}/{total_tasks} mask slices")

    if max_workers == 1:
        pointcloud_tables_by_slice: dict[int, pd.DataFrame] = {}
        for completed, task in enumerate(tasks, start=1):
            slice_index, pointcloud = _extract_centroids_task(task)
            pointcloud_tables_by_slice[slice_index] = pointcloud
            maybe_print_progress(completed)
    else:
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(_extract_centroids_task, task) for task in tasks]
                pointcloud_tables_by_slice = {}
                for completed, future in enumerate(as_completed(futures), start=1):
                    slice_index, pointcloud = future.result()
                    pointcloud_tables_by_slice[slice_index] = pointcloud
                    maybe_print_progress(completed)
        except BrokenProcessPool as exc:
            raise RuntimeError(
                "Parallel centroid extraction failed because a worker process exited unexpectedly. "
                "On Windows this commonly happens when running from an interactive cell or from a "
                "script without an `if __name__ == '__main__':` guard. Retry with `max_workers=1`, "
                "or run the workflow from a guarded script."
            ) from exc

    pointcloud_tables = [
        pointcloud_tables_by_slice[slice_index] for slice_index, _ in assigned_masks
    ]

    if not pointcloud_tables:
        return _empty_pointcloud()

    pointcloud = pd.concat(pointcloud_tables, ignore_index=True)
    pointcloud["detection_id"] = np.arange(1, len(pointcloud) + 1, dtype=np.int64)
    return pointcloud[POINTCLOUD_COLUMNS]
