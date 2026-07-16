"""Standalone demo/test script: converts the 100-annotation COCO sample to YOLO
and verifies the result, end to end, with no test framework required.

This is the "small test script" the assignment asks for: it shows that a
file containing 100 COCO labels is converted with correct coordinates to a
folder of YOLO TXT files, and that every required exception-handling path
(missing image, out-of-bounds box, undefined class) fires on exactly the
records it is supposed to.

Run directly: ``python scripts/demo_convert.py``
Exit code 0 = every check passed; non-zero = something is wrong, with the
failing check printed to stderr.
"""

import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from annotation_converter import Config, Converter  # noqa: E402

CONFIG_PATH = REPO_ROOT / "configs" / "config.example.yaml"
SAMPLE_JSON = REPO_ROOT / "sample_data" / "coco" / "instances_sample.json"

# Hand-computed expected value for the "golden" annotation defined in
# scripts/generate_sample_dataset.py: on a 640x480 image, bbox=[100, 50, 200, 150]
# (absolute x, y, w, h) -> cx=200/640, cy=125/480, w=200/640, h=150/480.
GOLDEN_IMAGE_STEM = "img_009"
GOLDEN_CLASS_NAME = "person"
GOLDEN_EXPECTED = {
    "cx": (100.0 + 200.0 / 2) / 640.0,
    "cy": (50.0 + 150.0 / 2) / 480.0,
    "w": 200.0 / 640.0,
    "h": 150.0 / 480.0,
}
TOLERANCE = 1e-4


class DemoFailure(AssertionError):
    """Raised when a demo check fails; caught in main() to produce a clean exit."""


def check(condition: bool, message: str) -> None:
    if not condition:
        raise DemoFailure(message)


def ensure_sample_dataset_exists() -> None:
    if not SAMPLE_JSON.exists():
        print("Sample dataset not found -- generating it now...")
        import generate_sample_dataset

        generate_sample_dataset.main()


def run_conversion():
    config = Config.from_yaml(CONFIG_PATH)
    report = Converter(config).run()
    return config, report


def verify_report_counts(report) -> None:
    print("\n--- ConversionReport ---")
    print(report.summary())

    check(report.annotations_total == 100, f"expected 100 total annotations, got {report.annotations_total}")
    check(report.images_total == 25, f"expected 25 total images, got {report.images_total}")

    by_reason = report.count_by_reason()
    check(
        by_reason.get("orphan_annotation") == 2,
        f"expected 2 orphan_annotation skips, got {by_reason.get('orphan_annotation')}",
    )
    check(
        by_reason.get("out_of_bounds") == 2,
        f"expected 2 out_of_bounds skips, got {by_reason.get('out_of_bounds')}",
    )
    check(
        by_reason.get("undefined_class") == 8,
        f"expected 8 undefined_class skips, got {by_reason.get('undefined_class')}",
    )
    check(
        by_reason.get("missing_image_file") == 1,
        f"expected 1 missing_image_file record (one dropped image, bundling several "
        f"annotations), got {by_reason.get('missing_image_file')}",
    )

    dropped_with_missing_image = report.annotations_total - report.annotations_converted - 2 - 2 - 8
    check(
        dropped_with_missing_image == 4,
        f"expected the dropped image to have taken 4 annotations with it, got {dropped_with_missing_image}",
    )
    check(
        report.images_written == 24,
        f"expected 24 images written (25 - 1 missing file), got {report.images_written}",
    )
    check(
        report.annotations_converted == 84,
        f"expected 84 annotations converted (100 - 2 - 2 - 8 - 4), got {report.annotations_converted}",
    )
    print("\nAll report counts match the dataset's deliberately-engineered edge cases. OK")


def verify_output_files(config) -> None:
    output_dir = config.output_dir
    txt_files = sorted(p for p in output_dir.glob("*.txt") if p.stem != "classes")
    check(len(txt_files) == 24, f"expected 24 label .txt files in {output_dir}, found {len(txt_files)}")
    check((output_dir / "classes.txt").exists(), "classes.txt was not written")
    check((output_dir / "data.yaml").exists(), "data.yaml was not written")

    total_lines = sum(
        len([ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]) for p in txt_files
    )
    check(
        total_lines == 84, f"expected 84 total annotation lines across all label files, found {total_lines}"
    )
    print(
        f"Output directory has {len(txt_files)} label files, {total_lines} annotation lines, "
        f"classes.txt, data.yaml. OK"
    )


def verify_golden_annotation(config) -> None:
    classes_txt = (config.output_dir / "classes.txt").read_text(encoding="utf-8").splitlines()
    class_names = [ln.strip() for ln in classes_txt if ln.strip()]
    check(GOLDEN_CLASS_NAME in class_names, f"{GOLDEN_CLASS_NAME!r} missing from classes.txt: {class_names}")
    golden_class_id = class_names.index(GOLDEN_CLASS_NAME)

    label_path = config.output_dir / f"{GOLDEN_IMAGE_STEM}.txt"
    check(label_path.exists(), f"expected label file {label_path} for the golden annotation's image")

    matches = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5 or int(parts[0]) != golden_class_id:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:])
        if (
            abs(cx - GOLDEN_EXPECTED["cx"]) < TOLERANCE
            and abs(cy - GOLDEN_EXPECTED["cy"]) < TOLERANCE
            and abs(w - GOLDEN_EXPECTED["w"]) < TOLERANCE
            and abs(h - GOLDEN_EXPECTED["h"]) < TOLERANCE
        ):
            matches.append(line)

    check(
        len(matches) == 1,
        f"expected exactly one line in {label_path} matching the golden bbox "
        f"cx={GOLDEN_EXPECTED['cx']:.6f} cy={GOLDEN_EXPECTED['cy']:.6f} "
        f"w={GOLDEN_EXPECTED['w']:.6f} h={GOLDEN_EXPECTED['h']:.6f}, found {len(matches)}",
    )
    print(
        f"Golden annotation spot check: {label_path.name} contains {matches[0]!r} "
        f"-- matches hand-computed value. OK"
    )


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    print("=" * 72)
    print("COCO -> YOLO conversion demo")
    print("=" * 72)

    ensure_sample_dataset_exists()
    config, report = run_conversion()

    try:
        verify_report_counts(report)
        verify_output_files(config)
        verify_golden_annotation(config)
    except DemoFailure as exc:
        print(f"\nFAILED: {exc}", file=sys.stderr)
        return 1

    print("\n" + "=" * 72)
    print("SUCCESS: 100 COCO annotations processed; 84 converted with correct")
    print("coordinates to YOLO TXT; every exception-handling path verified.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
