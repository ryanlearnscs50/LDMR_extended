# UniDet3D portability assessment

Source inspected 2026-10-13: [filaPro/unidet3d at
940a730a09711b0bf266fd972504da29a83b91f6](https://github.com/filaPro/unidet3d/tree/940a730a09711b0bf266fd972504da29a83b91f6).
Initial assessment was source-only. A tested adapter foundation now exists at
`adapters/ldmr_unidet3d/` (see its README). The isolated host now passes actual
pipeline, finite-gradient, prediction and CLI construction checks for all three
modes; short real-data two- and five-stage sequences pass for all three modes. See
[validation scope and remaining gates](unidet3d_validation.md).
The deliverable remains one maintained LDMR codebase. The inspected checkout is
a reference, not another maintained fork.

## Feasibility

Scene replay is structurally feasible through a dataset adapter and incremental
stage controller. Object replay needs a richer crop representation and a new
pipeline transform. Copying the current LDMR insertion transform unchanged is
insufficient for the inspected ScanNet training path.

This assessment is an inference from the following pinned source contracts:

| Contract | Evidence | Port requirement |
|---|---|---|
| MMEngine runner and current registries | `tools/train.py`, `unidet3d/scannet_dataset.py` | New dataset/transform registration and stage orchestration; do not import LDMR's vendored `mmdet3d` into this runtime |
| Superpoint feature pooling | `unidet3d/unidet3d.py:130` and `:332` | Keep point rows and `sp_pts_mask` aligned and superpoint IDs valid |
| Instance-derived boxes on ScanNet | `unidet3d/unidet3d.py:313`; `bbox_by_mask=[True]` in ScanNet config | Preserve instance membership or explicitly change/test the target-generation contract |
| Semantic/instance-to-superpoint targets | `PointDetClassMappingScanNet` in `unidet3d/transforms_3d.py:148` | Remap inserted instance/superpoint IDs and regenerate targets consistently |
| Shared class vocabulary | `unidet3d/encoder.py:151` builds sorted unique class names plus `no_obj`, then per-dataset indices | Persist an explicit incremental class map; do not reuse TR3D head-expansion assumptions |
| Dataset-specific box orientation | `angles` and box construction in encoder/detector | Record frame, yaw convention, origin, and dataset identity for every bank entry |
| Joint-dataset wrapper | `unidet3d/concat_dataset.py` and joint config | Include dataset identity in scene/object keys to avoid ID collisions |

## Dependencies and source notices

The pinned README says MMDetection3D v1.1.0, while its Dockerfile installs
MMDetection3D **1.4.0**, MMEngine **0.9.0**, mmdet **3.3.0**, and PyTorch
**2.1.2 / CUDA 12.1**, with pinned source builds of MMCV/MinkowskiEngine and
additional spconv/torch-scatter dependencies. This discrepancy must be resolved
by building and testing a pinned environment when the port begins; neither
README nor Dockerfile alone proves runtime compatibility.

LDMR currently uses PyTorch 1.12.1/CUDA 11.3 and the older MMCV/mmdet stack.
Use separate environments for host runtimes even when adapter code lives in one
maintained repository. Do not upgrade the working LDMR environment in place.

Both inspected root LICENSE files identify Attribution-NonCommercial 4.0
International. Preserve source attribution and existing notices if code is
adapted. No UniDet3D implementation has been copied into LDMR in this chunk.
Pinned sources: [Dockerfile](https://github.com/filaPro/unidet3d/blob/940a730a09711b0bf266fd972504da29a83b91f6/Dockerfile),
[LICENSE](https://github.com/filaPro/unidet3d/blob/940a730a09711b0bf266fd972504da29a83b91f6/LICENSE).

## Dataset and stage mapping

The inspected single-dataset config uses ScanNet's 18 detection classes. LDMR's
current ScanNet setup uses 35 classes and a different metadata/mapping contract;
its stages and IDs cannot be transferred directly. SUN RGB-D is not one of the
six dataset configurations described by the UniDet3D README. A SUN RGB-D port
would require its own dataset/preprocessing adapter.

The adapter preserves the original LDMR ScanNet-35 protocol,
including its frequency order and 3/5/10-stage definitions. The initial target
is the existing five-stage split. Record the raw
semantic IDs, dataset detection IDs, incremental IDs, and model output indices.
Do not simply rebuild the encoder vocabulary at every stage: its alphabetical
union can move existing class indices, and the `no_obj` channel must remain
correct. The adapter implements and tests name-based classifier expansion, including
the no-object row. Stage transitions reset optimizer state; exact mid-training
resume is not claimed.

For scene memory, save dataset ID, scene ID, save stage, annotation visibility,
point/mask paths, alignment transform, and class-map identity. Apply stage
filtering before targets are formed, preserving point/mask length invariants and
explicit handling of unlabeled old objects. Scene replay must not restore future
class GT through an unfiltered instance or semantic mask.

For object memory, current LDMR crops contain XYZ/features and box metadata but
not the aligned instance/semantic/superpoint payload required by UniDet3D's
ScanNet pipeline. Box crops may include background or other instances. Labeling
every cropped point as the object would silently change supervision. Extract
the required point-level membership, define background handling, and store a
versioned extended crop record before implementing paste.

Paste after source/destination alignment and compatible semantic mapping, before
instance/superpoint target generation, elastic augmentation, and input packing.
Assign disjoint instance and superpoint IDs, compact IDs where required, extend
all per-point arrays, and recompute targets after any filtering/sampling. Test
elevated objects, overlapping boxes, non-object points, empty crops, and both
axis-aligned and yaw-aware box conventions.

## Adapter boundaries and remaining validation gates

LDMR's existing host integration remains in place. A separate UniDet3D adapter
namespace now lives in the same maintained repo, with explicit host imports
so the two versions of `mmdet3d` do not collide. Extract framework-independent
bank/selection logic only where this creates a tested boundary; the current
scene bank is not yet a standalone host-neutral package.

1. Build a pinned host environment and run the upstream single-dataset path.
2. Implement stage visibility/class mapping and a no-replay incremental control.
3. Wire scene replay; verify filtering, target consistency, and persistence.
4. Extend object schema and implement aligned point/mask insertion.
5. Adapt learning-dynamics measurements/review weighting to the host outputs.
6. Run small end-to-end stage-transition and save/restore checks, followed by
   goal-directed matched evaluations when useful for codebase correctness.

Report seen/old/new class AP, stage-average/final AP, forgetting, realized replay
counts, active/retained payload bytes, I/O, peak RAM/VRAM, and runtime with the
dataset/protocol/seed/source revision. Match pseudo supervision and learning
schedule, and declare the memory budget unit. These are planned evaluation
requirements; this assessment supplies no UniDet3D memory-method accuracy claim.

## Continuation status — 2026-10-13

Random scene/object/no-memory adapters have passed actual host pipeline,
finite-gradient, prediction and CLI checks, plus two- and five-stage real-data
integration sequences. Classifier row transfers and all saved model/optimizer
tensors in those sequences were audited. A standalone checkpoint evaluator is
also verified. See the [adapter guide](../adapters/ldmr_unidet3d/README.md) and
[validation report](unidet3d_validation.md) for exact scope and evidence.

The readable prepared dataset has raw NYU40 point labels but zero-based NYU40
box labels; all 1,513 metadata records were checked against exported boxes.
Original raw ScanNet PLY/JSON files exist but sampled files deny read access.
No shared dataset was modified. The isolated native runtime is installed and
working. Genuine groups from readable meshes support the completed integration
checks; official preprocessed groups offer a full-data path after exact row
verification. Full pseudo-label/LD/reviewing integration, exact interrupted-run
resume and matched full-data accuracy remain separate deliverables.
