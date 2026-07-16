"""End-to-end regression test: the shipped sample dataset + example config
must keep converting to exactly the counts documented in
scripts/generate_sample_dataset.py and scripts/demo_convert.py.

If this test's expected numbers ever need to change, the sample dataset (or
its generator) changed too -- update both together.
"""

from pathlib import Path

import pytest

from annotation_converter.config import Config
from annotation_converter.converter import Converter

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "config.example.yaml"
SAMPLE_JSON = REPO_ROOT / "sample_data" / "coco" / "instances_sample.json"

pytestmark = pytest.mark.skipif(
    not SAMPLE_JSON.exists(),
    reason="sample dataset not generated; run scripts/generate_sample_dataset.py first",
)


def test_sample_dataset_converts_with_expected_counts():
    config = Config.from_yaml(CONFIG_PATH)
    report = Converter(config).run()

    assert report.annotations_total == 100
    assert report.images_total == 25
    assert report.images_written == 24
    assert report.annotations_converted == 84

    assert report.count_by_reason() == {
        "orphan_annotation": 2,
        "out_of_bounds": 2,
        "undefined_class": 8,
        "missing_image_file": 1,
    }


def test_sample_dataset_output_files_match_the_report():
    config = Config.from_yaml(CONFIG_PATH)
    report = Converter(config).run()

    txt_files = [p for p in config.output_dir.glob("*.txt") if p.stem != "classes"]
    assert len(txt_files) == report.images_written

    total_lines = sum(
        len([ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]) for p in txt_files
    )
    assert total_lines == report.annotations_converted

    assert (config.output_dir / "classes.txt").exists()
    assert (config.output_dir / "data.yaml").exists()


def test_golden_annotation_has_correct_coordinates():
    config = Config.from_yaml(CONFIG_PATH)
    Converter(config).run()

    classes_txt = (config.output_dir / "classes.txt").read_text(encoding="utf-8").splitlines()
    class_names = [ln.strip() for ln in classes_txt if ln.strip()]
    person_id = class_names.index("person")

    # bbox=[100, 50, 200, 150] on a 640x480 image (see scripts/generate_sample_dataset.py)
    expected = {"cx": 200 / 640, "cy": 125 / 480, "w": 200 / 640, "h": 150 / 480}

    lines = (config.output_dir / "img_009.txt").read_text(encoding="utf-8").splitlines()
    matches = []
    for line in lines:
        parts = line.split()
        if int(parts[0]) != person_id:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:])
        actual = {"cx": cx, "cy": cy, "w": w, "h": h}
        if all(abs(actual[k] - v) < 1e-4 for k, v in expected.items()):
            matches.append(line)

    assert len(matches) == 1, (
        f"expected exactly one golden-bbox match in img_009.txt, found {matches} in {lines}"
    )
