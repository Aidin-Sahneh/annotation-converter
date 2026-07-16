# Annotation Format Converter

A config-driven, object-oriented Python tool that converts object-detection
annotation datasets between formats (COCO ⟷ YOLO out of the box) through a
single, strictly-validated intermediate representation.

Built for the "Data Annotation Formats" assignment (Robotics & Computer
Vision, K.N. Toosi University) — Part II: a config-driven converter
pipeline, demonstrated end to end on a 100-annotation COCO sample.

## Why it's built this way

Nothing about a specific dataset or format pair is hardcoded. A YAML config
file supplies every path, format name, and class-mapping rule; the pipeline
resolves the requested reader/writer from a registry at run time. Adding a
new format later means writing one new reader/writer class — no existing
code changes, and no `N × M` pairwise conversion functions to maintain.

```
                 ┌───────────┐        ┌────────────────────┐        ┌───────────┐
 config.yaml ──► │  Reader   │ ─────► │ IntermediateDataset │ ─────► │  Writer   │ ──► output files
                 │ (COCO/... )│        │ (normalized cx,cy,  │        │ (YOLO/...) │
                 └───────────┘        │  w,h + class_id)    │        └───────────┘
                                       └────────────────────┘
```

Every reader shares the same class-mapping resolution and skip-vs-raise
error policy (implemented once, in `AnnotationReader`), so every format
enforces the assignment's three required exception-handling rules
identically:

| Required case | Where it's handled |
|---|---|
| Image without a corresponding label (or vice versa) | `MissingImageError` — orphan COCO annotations, images missing their file, YOLO images missing a `.txt` |
| Coordinates outside the image bounds | `OutOfBoundsAnnotationError` — clamped and kept if partially out of bounds, dropped if entirely out of bounds |
| Undefined/invalid class | `UndefinedClassError` — any class not present in `config.class_mapping` once that mapping is set |

## Project layout

```
annotation_converter/       the package
  intermediate.py             IR dataclasses: NormalizedBBox, Annotation, ImageRecord, IntermediateDataset
  config.py                   Config dataclass + YAML loader/validator
  exceptions.py                error hierarchy
  report.py                   ConversionReport / SkipRecord bookkeeping
  registry.py                  format-name -> reader/writer class registry
  converter.py                 Converter: wires config -> reader -> writer
  cli.py, __main__.py          `python -m annotation_converter --config ...`
  readers/{base,coco,yolo}.py
  writers/{base,coco,yolo}.py
configs/config.example.yaml  sample pipeline configuration (COCO -> YOLO)
sample_data/coco/            deterministic 100-annotation demo dataset
scripts/
  generate_sample_dataset.py   regenerates sample_data/ from scratch
  demo_convert.py              standalone, framework-free conversion + verification script
tests/                        pytest suite (45 tests)
```

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.8+. No other setup needed — the package works directly
from a clone (readers/writers register themselves on import).

## Quick start

Run the demo script. It converts the checked-in 100-annotation COCO sample
to YOLO, prints a full conversion report, and verifies every count and one
hand-computed coordinate:

```bash
python scripts/demo_convert.py
```

Or drive it through the CLI directly:

```bash
python -m annotation_converter --config configs/config.example.yaml -v
```

Both read `configs/config.example.yaml`, which points at
`sample_data/coco/instances_sample.json` and writes YOLO labels to
`output/yolo_labels/`.

## The sample dataset

`sample_data/coco/instances_sample.json` has exactly 100 annotations across
25 images, deliberately engineered (see
`scripts/generate_sample_dataset.py`) so that a single run exercises every
required exception path:

| Case | Count | Outcome |
|---|---:|---|
| Fully valid annotations | 81 | converted normally |
| Partially out-of-bounds boxes | 3 | clamped to the image, kept |
| Annotations on an image with no backing file | 4 | dropped with the image (`missing_image_file`) |
| Annotations referencing a nonexistent `image_id` | 2 | dropped (`orphan_annotation`) |
| Fully out-of-bounds boxes | 2 | dropped (`out_of_bounds`) |
| `"traffic_light"` annotations (omitted from the demo's `class_mapping`) | 8 | dropped (`undefined_class`) |
| **Total** | **100** | **84 converted, 16 skipped** |

Regenerate it at any time with `python scripts/generate_sample_dataset.py`
(deterministic — the output is identical every run).

## Configuration reference

See the commented example at `configs/config.example.yaml`. Required
fields: `images_dir`, `input_labels_path`, `input_format`, `output_format`,
`output_dir`. Optional: `class_mapping` (a `{source: target_or_null}` table
that filters, merges, and renames classes — and, once set, becomes the
authoritative list of valid source classes) and `on_error` (`"skip"`,
default, or `"raise"`).

All paths are resolved relative to the config file's own directory, so a
config keeps working regardless of the current working directory it's
invoked from — including after `git clone`-ing this repo onto Kaggle.

## Extending with a new format

1. Add `annotation_converter/readers/dota.py` (or wherever) with a class
   extending `AnnotationReader`, implementing `read() -> IntermediateDataset`.
2. Decorate it `@register_reader("dota")`.
3. Import that module once, anywhere with import-time side effects (see how
   `annotation_converter/__init__.py` imports the built-in readers/writers).
4. Point `input_format: dota` at it from a config file. Done — no other
   code changes.

The same applies to writers (`AnnotationWriter`, `write(dataset) -> None`,
`@register_writer(...)`).

## Tests

```bash
python -m pytest tests/ -v
```

45 tests covering the IR's own validation, config loading/validation, every
COCO-reader exception path individually, the YOLO writer's output format,
a YOLO-reader round trip, and an end-to-end regression test against the
shipped sample dataset. All pass on Python 3.8 and 3.12.

## Running on Kaggle

```bash
git clone <this-repo-url>
cd <repo>/"Python (Implementation)"   # or wherever this folder lands
pip install -r requirements.txt
python scripts/demo_convert.py
python -m pytest tests/ -v
```

No GPU, network access, or extra setup required — the sample dataset and
config are checked into the repo.
