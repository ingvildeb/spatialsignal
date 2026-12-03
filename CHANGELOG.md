# Changelog

## [0.3.0] - 2026-12-03

- Explicit identity allocation for newly created dataset results, with fresh
  schema-0.2 metadata and optional direct-input references. Derived operations
  do not inherit source identities or ancestry; readers and generic serializers
  remain non-mutating and no-lineage datasets remain supported.
- Deduplication results, region-assignment metadata, and voxel maps preserve one
  identity across repeated exports. Colocalized populations and their required
  evidence share one identity; the auxiliary evidence schema becomes 0.2.0 with
  optional identity/input fields. No existing data are migrated automatically.
- Scientific calculations and atomic regional CSV/table formats are unchanged.

## [0.2.3] - 2026-12-02

### Fixed

- Centroid extraction returns explicitly typed empty tables. Combining empty
  and nonempty mask slices no longer changes numeric coordinates or labels to
  object dtype, which could fail subsequent point-cloud validation.
- Empty stacks and stacks containing only empty masks retain the same numeric
  column schema. Slice positions and nonempty extraction values are unchanged;
  numeric/coordinate validation remains strict.
- Regression tests cover serial/parallel extraction, empty slices at the
  beginning/middle/end, zero-/one-based indexing, explicit slice starts, and
  Parquet round trips for mixed and entirely empty masks.

### Compatibility

- Nonempty detection values, slice numbering, deduplication rules, and metadata
  schemas are unchanged. Compatible completed outputs need no regeneration;
  failed unpublished extractions can be rerun after installing this fix.

## [0.2.2] - 2026-12-01

### Fixed

- Regional assignment retains valid native objects that remap outside the
  annotation grid and reports them as out of bounds rather than rejecting the
  entire dataset. Native coordinate validation remains strict.
- Remapping and centroid voxelization expose explicit, opt-in
  `allow_out_of_bounds` handling. Nonfinite coordinates remain invalid, and
  out-of-grid objects are never clipped onto the image boundary.
- Reference transformation permits finite overflow on the intermediate fixed
  registration grid before applying the point transforms.
- Reference count-map summaries preserve the original transform input,
  out-of-grid, and nonfinite counts alongside voxelization accounting.
- New region-assignment metadata does not inherit the source `artifact_id`.
  Automatic identity generation and mandatory lineage remain out of scope.

### Compatibility

- The atomic regional CSV format, in-grid background inclusion, one-object
  count weights, and unmodulated map semantics are unchanged. Compatible
  existing reports/maps need no regeneration or metadata migration.

## [0.2.1] - 2026-11-13

### Added

- Optional stable `artifact_id` values on SpatialSignal dataset metadata.
- Optional typed `processing.inputs` references for SpatialSignal or external
  upstream artifacts.
- A v0.2 metadata contract and read-only audit of existing project sidecars.

### Compatibility

- Schema-v0.1 sidecars and schema-v0.2 sidecars without formal lineage remain
  readable without mutation or migration.
- Existing dataset writers continue to emit their established no-lineage
  metadata unless a caller explicitly supplies v0.2 identity and input
  references. Automatic ID generation is intentionally deferred.
- Corrected `spatialsignal.__version__` to match the released package version.

## [0.2.0] - 2026-11-03

### Added

- Hemisphere-aware atlas-region quantification.
- Registration-aware point transformation and reference-space voxelization.
- Calibrated morphology filtering for instance detections.
- Materialization of matched cross-channel object components as unique
  colocalized populations with explicit provenance.

### Changed

- Cross-plane deduplication semantics and validation were tightened for routine
  project workflows.
- The registration extra now uses the tagged `atlasspace v0.2.3` release.

