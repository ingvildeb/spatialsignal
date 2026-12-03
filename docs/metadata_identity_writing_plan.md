# Dataset identity writing

Status: implemented for SpatialSignal v0.3.0. Release prepared 2026-12-03.

The [metadata v0.2 contract](metadata_v0.2_contract.md) defines optional
`artifact_id` and `processing.inputs`. Released versions through v0.2.3 read
and round-trip these fields. Version 0.3.0 adds explicit identity creation
for new logical results; it does not adopt or migrate existing datasets.

## Ownership and scope

SpatialSignal owns dataset identity creation and preservation, metadata
serialization, and generic direct-input references. The consuming
`lsfm_data_processing` workflow owns reuse decisions, output policies,
downstream archiving, and interruption recovery.

Identity is not a prerequisite for running existing datasets. Registration
and segmentation producer identities remain a separate follow-up.

## 1. Prevent inherited identities

Several derived operations copy source metadata with `dataclasses.replace`.
That also copies `artifact_id`, so an identified point cloud could incorrectly
give its identity to its derived objects.

Deduplication, morphology filtering, colocalization populations, coordinate
remapping, reference transformation, regional assignment, and voxel/density
maps create fresh metadata through `new_dataset_metadata`. A different logical
output never inherits its source's ID or processing inputs. The source metadata
is not modified.

## 2. Create identities at the logical dataset boundary

- A newly produced dataset gets a fresh ID; recomputing it gets a different
  ID, even when the output path and scientific settings are unchanged.
- Copying, moving, renaming, or serializing the same dataset preserves its ID.
- A table, its sidecar, and its required auxiliary tables form one artifact
  set with one ID.
- Writing multiple formats of the same dataset must not generate a different
  ID for each file.
- Loading metadata, validating it, or calling `to_dict`/`to_json` must not
  silently assign an ID or migrate an existing sidecar.

`new_dataset_metadata` is the explicit creation boundary. Constructors,
readers, validators, and generic serializers do not allocate IDs. A computed
`DeduplicationResult` owns its ID before writing; optional membership/edge
exports share that identity. `RegionQuantificationResult.assigned_metadata`
owns the region-assignment identity. Pass it as `assigned_metadata` to the
regional writer to preserve identity on repeated saves. A table-only caller
without result metadata first assembles a new logical artifact in that writer;
each such call creates a new ID. Generic `save_pointcloud_dataset` and
`save_voxel_map_outputs` only serialize the supplied dataset.

New identity-writing outputs use metadata schema `0.2.0`. Schema versions and
package release versions are separate.

## 3. Record optional direct inputs

For identified upstream datasets, record the appropriate stage-specific
`processing.inputs` references. For example, deduplicated objects may reference
their identified `source_pointcloud`.

Missing upstream IDs remain supported. Do not invent identities from paths,
timestamps, file sizes, or checksums. External inputs such as
`segmentation_set` and `registration` can be referenced when their own
metadata contracts expose stable IDs; developing those contracts is deferred.

References describe the actual immediate inputs of each result. Derived
operations must not accidentally retain their source's processing inputs
instead of describing their own operation.

Colocalization has **one identity for the materialized population and its
required evidence**. `*_objects_space.json` is canonical. The auxiliary
`spatialsignal.colocalization` sidecar uses schema `0.2.0` and may repeat that
same ID; it is not an independently identified input to the population.
Call `collapse_colocalized_object_components(..., evidence=matches)` to retain
the consumed detection references, then
`save_colocalization_outputs(..., population=population)` to associate evidence
with that result. Matching alone remains supported: standalone evidence may
have references without an ID, and never invents a separate evidence identity.
Repeated population computation, including with different collapse parameters,
gets a new population ID even if matching evidence is reused.

## 4. Preserve existing data

Reading and using schema-v0.1 sidecars, or v0.2 sidecars without IDs, remains
supported. New identity writing must not make historical lineage mandatory.
Metadata migration is explicit and separate; no existing datasets need
recomputation solely to gain IDs.

The inherited-ID issue requires an upstream artifact that already has an ID.
The [2026-11-13 cross-project audit](metadata_v0.2_existing_artifact_audit.md)
found none. A further read-only check on 2026-12-01 found no IDs or input
references in 359 canonical Glia sidecars across 216 frozen-inventory subject
roots. There is no evidence of affected artifacts in those checked datasets;
this does not establish coverage of every dataset or storage location.

## Acceptance tests before adoption

1. An identified source produces derived objects with an absent or different
   ID; the source metadata remains unchanged.
2. Extraction and other newly materialized outputs get fresh IDs;
   recomputation at the same path gets a new ID.
3. Repeated serialization and multiple output formats preserve one dataset ID.
4. Membership/edge tables belong to the object artifact's identity.
5. Identified inputs produce correct direct references; unidentified inputs
   remain accepted without fabricated references.
6. All metadata-copying operations follow the same identity rules.
7. Existing sidecars load and round-trip without automatic IDs, version
   changes, or on-disk writes.
8. Existing scientific outputs remain unchanged by metadata-only behavior.

The built-package tests cover these rules and the shared consumer's optional
validation (467 tests and 6 subtests across SpatialSignal, shared workflows,
and focused Glia tests). Operator-installed candidates passed read-only reuse
plans for IEB0099 ALDH and EH0038 Sytox in both workflows 01 and 03. No fresh
production apply was forced because the available ALDH cohort was already
complete; new-output identity and restart behavior were tested synthetically.
Inspect the next genuinely new brain as a follow-up, not a release blocker.

Deploy with the matching `lsfm_data_processing v0.8.0` release after both tags
are published. Existing data need no migration or recomputation. Producer-side
registration/segmentation IDs and historical adoption remain separate work.
