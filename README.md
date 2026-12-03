# spatialsignal

[![CI](https://github.com/ingvildeb/spatialsignal/actions/workflows/ci.yml/badge.svg)](https://github.com/ingvildeb/spatialsignal/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: GPL v3](https://img.shields.io/badge/license-GPL--3.0--only-blue.svg)](LICENSE)

`spatialsignal` is a Python package for turning instance and semantic
segmentations from light-sheet fluorescence microscopy into explicit,
analysis-ready spatial datasets. It builds point clouds, resolves repeated
detections across planes, creates subject-space voxel maps, and quantifies
segmented objects or signal by atlas region.

The package keeps coordinate conventions, grid geometry, data meaning, and
processing provenance alongside every canonical output. This makes spatial
tables and arrays safer to exchange between segmentation, registration, and
analysis workflows.

> [!NOTE]
> `spatialsignal` is early-stage, pre-1.0 software. The main data models and
> workflows are in place, but APIs may evolve as validation expands.

## Workflow at a glance

```mermaid
flowchart LR
    A[Labeled instance masks] --> B[Centroid point cloud]
    B --> C[Optional calibrated detection QC]
    C --> D[Cross-plane deduplication]
    D --> E[Subject-space count map]
    D --> F[Atlas-region summaries]
    G[Binary semantic masks] --> H[Subject-space fraction map]
    H --> I[Atlas-region summaries]
```

Current capabilities include:

- centroid extraction from labeled 2D instance-mask stacks;
- immutable calibrated morphology filtering with reason-coded accepted and
  rejected populations;
- dense signal-support extraction from binary semantic masks;
- cross-plane deduplication with auditable membership and edge tables;
- exact-plane, one-to-one colocalization between centroid point clouds;
- materialization of related cross-channel objects as unique colocalized events;
- count, density, and fractional-occupancy maps in subject space;
- registration-aware point transformation and unmodulated reference-grid count maps;
- atlas-region assignment and bilateral or hemisphere-aware summaries;
- area and eccentricity summaries for 2D instance detections;
- optional atlas hierarchy rollups through
  [`atlaslevels`](https://github.com/ingvildeb/atlaslevels);
- Parquet tables, NIfTI or NumPy maps, JSON metadata sidecars, and visual QC.

### Target-grid boundary handling (v0.2.2)

Regional quantification retains valid native objects that land outside a
slightly smaller annotation grid and reports them as `out_of_bounds`, rather
than treating them as invalid native detections. Explicit remapping and
centroid voxelization can use `allow_out_of_bounds=True` for this target-grid
accounting. Native input validation and the public default remain strict;
nonfinite coordinates are never permitted. Voxelization reports rejected
target points through its standard kept/dropped counts and never clips them
onto an image edge. The reference transformer also permits finite overflow
when mapping native objects onto the fixed registration sampling grid before
applying the registration transforms.
Reference count maps preserve the reference transform's original-input,
out-of-grid, and nonfinite counts in their standard `processing.summary`,
alongside voxelization's kept/dropped counts. Workflow callers do not need to
invent separate accounting sidecars or modify the map's scientific metadata.
Version 0.3.0 creates fresh IDs for new logical results
and records optional references to identified inputs. It never inherits a
source's ID, adopts historical data on read/save, or requires upstream IDs.
Repeated exports of an identified result preserve its ID. The optional
[metadata contract](docs/metadata_v0.2_contract.md) and
[identity lifecycle](docs/metadata_identity_writing_plan.md) describe the APIs
and compatibility rules. Existing datasets require no metadata migration.

## Installation

Version 0.3.0 includes the v0.2.3 fix for stacks containing empty mask slices.
Empty slices retain the canonical numeric table types without changing later
slice coordinates. All-empty stacks are supported; coordinate validation remains
strict. Existing completed datasets do not need regeneration.

`spatialsignal` requires Python 3.10 or newer. Install the tagged release
directly from GitHub:

```bash
python -m pip install "spatialsignal @ git+https://github.com/ingvildeb/spatialsignal.git@v0.3.0"
```

Install the registration extra when transforming point clouds with AtlasSpace:

```bash
python -m pip install "spatialsignal[registration] @ git+https://github.com/ingvildeb/spatialsignal.git@v0.3.0"
```

For local development:

```bash
git clone https://github.com/ingvildeb/spatialsignal.git
cd spatialsignal
python -m pip install -e ".[dev]"
```

## Quick start

The repository includes a self-contained example that generates a tiny mask
stack, extracts four detections, merges them into two objects, and writes a
subject-space count map:

```bash
python examples/quickstart.py --out-dir quickstart-output
```

The example creates:

```text
quickstart-output/
  masks/
  results/
    example_subject_pointcloud.parquet
    example_subject_pointcloud_space.json
    example_subject_objects.parquet
    example_subject_objects_space.json
    example_subject_object_membership.parquet
    example_subject_count_map.npy
    example_subject_count_map.nii.gz
    example_subject_count_map_space.json
```

Each computational table or map is paired with a JSON sidecar describing its
space, representation, and processing history.

## Instance-segmentation example

Each nonzero label in each input mask becomes one centroid detection:

```python
from pathlib import Path

from spatialsignal.pointcloud import build_pointcloud_from_masks

build_pointcloud_from_masks(
    mask_dir=Path("masks/subject_001"),
    out_dir=Path("outputs"),
    subject_name="subject_001",
    space_name="subject_001_native",
    orientation="las",
    resolution_um=[1.8, 1.8, 20.0],
    indexing="zero_based",
    max_workers=1,
)
```

Load the table and its sidecar together, then merge plausible detections from
adjacent planes:

```python
from spatialsignal.io import save_deduplication_outputs, save_pointcloud_dataset
from spatialsignal.models import PointCloudDataset
from spatialsignal.pointcloud import (
    DetectionFilterCondition,
    deduplicate_across_planes,
    filter_detections_by_morphology,
)

dataset = PointCloudDataset.from_files(
    table_path=Path("outputs/subject_001_pointcloud.parquet"),
    json_path=Path("outputs/subject_001_pointcloud_space.json"),
)
dataset.validate()

filtered = filter_detections_by_morphology(
    dataset,
    hard_area_threshold_um2=1200.0,
    conditional_area_threshold_um2=800.0,
    conditions=[
        DetectionFilterCondition(
            feature="eccentricity",
            operator=">=",
            threshold=0.965,
        )
    ],
    source_name="subject_001_pointcloud.parquet",
)

# Persist either population only when it is useful as a standalone dataset.
save_pointcloud_dataset(
    filtered.rejected,
    Path("outputs/subject_001_rejected.parquet"),
    Path("outputs/subject_001_rejected_space.json"),
)

result = deduplicate_across_planes(
    filtered.accepted.points,
    filtered.accepted.space,
    max_plane_offset=1,
    max_xy_distance_um=3.0,
    max_n_planes=2,
)
save_deduplication_outputs(
    filtered.accepted,
    result,
    Path("outputs"),
    parameters={"detection_morphology_filter": filtered.summary},
)
```

Omit both `conditional_area_threshold_um2` and `conditions` for a hard-area-only
rule. Conditions are never enabled implicitly. When several are supplied,
`condition_combination="any"` rejects when any condition matches, while
`"all"` requires every condition to match. The hard threshold always applies
independently.

Use `max_workers=1` in notebooks and other interactive sessions. On Windows,
calls with `max_workers > 1` must run under `if __name__ == "__main__":`.

## Atlas-aware quantification

`spatialsignal` assigns cleaned objects or semantic signal to an annotation
volume already transformed into subject space. It does not perform
registration itself.

```python
from pathlib import Path

from spatialsignal.integration import (
    load_atlasspace_registration_folder,
    load_label_volume,
)
from spatialsignal.models import PointCloudDataset
from spatialsignal.quantification import quantify_objects_by_region

objects = PointCloudDataset.from_files(
    table_path=Path("outputs/subject_001_objects.parquet"),
    json_path=Path("outputs/subject_001_objects_space.json"),
)
registration = load_atlasspace_registration_folder("subject_001_registration")
annotation = load_label_volume(registration.transformed_segmentations["labels"])
hemispheres = load_label_volume(
    registration.transformed_segmentations["hemispheres"],
    space_name=annotation.space.space_name,
)

result = quantify_objects_by_region(
    objects,
    annotation,
    hemisphere=hemispheres,
    ontology_preset="allen_ccfv3",
    region_id_space="allen",
    output_csv=Path("outputs/subject_001_region_summary.csv"),
)
```

The annotation supplies region identities; an optional hemisphere volume adds
left, right, and bilateral measurements. Hemisphere IDs follow the BrainGlobe
convention: `1 = left` and `2 = right`.

The registration-folder loader consumes the public manifest contract produced
by [`atlasspace`](https://github.com/ingvildeb/atlasspace). Direct NIfTI loading
also works when no registration folder is available.

## Spatial data contract

Coordinates and in-memory arrays use `x, y, z` axis order. A
`SpaceDefinition` records:

- anatomical orientation, such as `las`;
- axis labels and zero- or one-based indexing;
- grid shape and voxel resolution in microns;
- a human-readable space name.

`DatasetMetadata` adds the representation type and processing provenance.
Canonical JSON sidecars are part of the dataset rather than optional notes.
Point tables should not be interpreted without their matching sidecars.

Subject-space outputs are the quantitative source of truth. Reference-space
maps may be derived for visualization and cross-subject comparison, while
regional quantification samples an atlas annotation transformed into each
subject's space.

See [Coordinate systems](docs/coordinate_systems.md) for the complete axis,
indexing, remapping, and NIfTI conventions.

## Outputs

| Representation | Primary format | Meaning |
| --- | --- | --- |
| Raw detections | Parquet + JSON | One centroid per labeled 2D instance |
| Cleaned objects | Parquet + JSON | Cross-plane detections merged into objects |
| Signal points | Parquet + JSON | Foreground voxels from semantic masks |
| Count or density map | NIfTI/NumPy + JSON | Instance-derived values on an analysis grid |
| Fraction map | NIfTI/NumPy + JSON | Semantic occupancy on an analysis grid |
| Region summary | CSV | Atlas-enriched regional measurements |

Large computational tables use Parquet to preserve data types and support
efficient reads. Compact regional summaries remain CSV for straightforward
inspection.

## Examples and documentation

Runnable examples under `examples/` cover:

- point-cloud and signal-point construction;
- cross-plane deduplication and its pairwise QC;
- point-cloud colocalization;
- point and semantic-mask voxelization;
- atlas-region quantification;
- config scaffolding and legacy-output validation.

Detailed guides:

- [Workflows](docs/workflow.md): supported pipelines and package boundaries
- [Coordinate systems](docs/coordinate_systems.md): spatial and map conventions
- [Legacy MATLAB relationship](docs/legacy_matlab_relationship.md): optional compatibility notes
- [Roadmap](docs/roadmap.md): completed work and planned research lanes
- [Contributing](CONTRIBUTING.md): development setup and pull-request guidance

## Ecosystem scope

`spatialsignal` is designed to interoperate with focused packages in the LSFM
analysis ecosystem:

- `atlasspace` owns registration, transforms, and registration outputs;
- `atlaslevels` owns atlas ontologies, hierarchy definitions, and ID mapping;
- `spatialsignal` owns segmentation-derived point datasets, voxel maps, and
  subject-space quantification.

Keeping these responsibilities separate prevents project-specific
orchestration from becoming part of the reusable spatial API.

## Development

Install the development dependencies and run the test suite:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m build
```

See [CONTRIBUTING.md](CONTRIBUTING.md) before proposing a substantial change.

## Citation

If you use `spatialsignal` in research, cite the software using the metadata in
[`CITATION.cff`](CITATION.cff). Citation metadata can be expanded with a DOI
after the first archived release.

## License

`spatialsignal` is distributed under the
[GNU General Public License v3.0](LICENSE) (`GPL-3.0-only`).
