# Codebase validation and benchmark interpretation

The project goal is a reliable reusable codebase for TR3D and UniDet3D, with
fine-tuning, pseudo supervision and LDMR across class and dataset increments.
Accuracy tables are regression evidence for that codebase. A completed training
run is useful even when its accuracy is weak: a gap must remain visible while
its cause is investigated.

## Comparisons that answer different questions

| Check | Required comparison | What it supports |
| --- | --- | --- |
| Released-weight evaluation | Original checkpoint, exact labels/split and evaluator protocol | Loading, mapping and evaluation compatibility |
| Component parity | Identical weights/inputs through original and adapted components | Local computational and algorithm agreement |
| Training reproduction | Fresh training with matched data, method, exposure, initialization policy and final evaluation | End-to-end training behavior |
| New incremental task | Adapted method against a matched fine-tuning/pseudo/replay baseline on the same sequence | Behavior of the extension |

Native joint training and incremental training have different data availability.
Joint accuracy is an upper bound, not a direct parity target for a sequential
method. ScanNet18 dataset increments and ScanNet35 class increments also have
different label sets. A cross-backbone accuracy difference alone is not a test
for an implementation bug.

## Historical Week 6 evidence

The [Week 6 validation report](https://github.com/ryanlearnscs50/sunrgbd-exploration/blob/39c88df834f73e5d51404cc80409ac59bcac4366/12_reusable_memory_codebase/validation/week6/README.md) records the completed benchmarks. Only completed full training
populates our training cells. Released-weight checks have their own table;
intermediate and tiny-subset diagnostic AP stays outside the benchmark.

Fresh TR3D+LDMR SUN40 five-stage training, seed200, has final AP25 23.9048 and
AP50 14.1081. Published AP25 is25.10; the observed gap is-1.1952points. The
released weights evaluated locally give25.0267/14.6882. This fresh run therefore
is accepted by the user as sufficient accuracy agreement for this reproduction.
Keep the measured values visible; investigating this gap is not a current
priority. This acceptance applies to this result, not a universal tolerance for
all future experiments.

Independent parity evidence includes original LDMR scene selections and review
weights, native UniDet3D evaluation-logit equality under identical weights,
actual stage-initialization equality, native annotation/geometry exports, and
positive old-only pseudo-target loss gradients. Six-stage fine-tuning and pseudo
diagnostics exercise real transitions and save finite model/optimizer states.
These checks cover specific contracts; they do not establish full accuracy or
prove the codebase contains no errors.

## Archived Week 6 reliability work (October 2026)

This list records the open items at the Week 6 checkpoint. The December 3 standalone checks cover class and dataset replay, native training and evaluation, and the complete regression suite. [Current verification and limits](researcher_handoff.md#standalone-verification)


1. Collect the running full recipes without changing their frozen sources.
   Compare final results under the same splits, class visibility and thresholds.
2. Treat the accepted SUN five-stage result as a completed reproduction check.
   Prioritize remaining task coverage; investigate accuracy differences when
   they exceed the agreed tolerance or other evidence indicates a regression.
3. Accept actual saved epoch-zero checkpoints and detector LD measurements,
   then wire and validate online dataset LDMR replay/reviewing/bank transfers.
4. Complete TR3D dataset pseudo supervision and missing class protocols. New
   methods must retain their original detector, loss and algorithm contracts.
5. Add matched original-runtime controls where the original repositories support
   the same setting. For new experiments, record explicit transfer choices and matched
   sequential baselines instead of implying published parity.

The renderer verifies admitted percentages against their local evaluation
reports, rejects diagnostics and incompatible final scopes, and records a hash
for each cell's evidence. This protects table provenance; successful admission
does not replace training, checkpoint or method-parity audits.
