import json
from pathlib import Path
import sys
from types import ModuleType

import pytest
import torch
from torch import nn

from . import detect_delta_run as runner


def polygon_label(count=1):
    rows = []
    for index in range(count):
        x = .05 + .02 * index
        rows.append(f"0 {x:.4f} 0.1000 {x + .1000:.4f} 0.1000 {x + .1000:.4f} 0.2000 {x:.4f} 0.2000")
    return "\n".join(rows) + "\n"


def make_source(root: Path, train=8, valid=4):
    for split, count in (("train", train), ("valid", valid)):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for index in range(count):
            name = f"{index:05d}"
            (root / split / "images" / f"{name}.jpg").write_bytes(b"not decoded by subset preparation")
            (root / split / "labels" / f"{name}.txt").write_text(polygon_label(index % 3 + 1))
    return root


def test_cli_and_variant_order():
    parser = runner.build_parser()
    args = parser.parse_args([
        "--seed", "7", "--device", "cpu", "--train-count", "8", "--val-count", "4",
        "--imgsz", "128", "--steps", "2", "--batch", "2", "--workers", "0",
        "--variants", "base", "fixed2", "--out", "/tmp/detect-delta-test",
    ])
    assert args.device == torch.device("cpu")
    assert args.variants == ["base", "fixed2"]
    assert runner.VARIANTS == (
        "base", "single", "fixed2", "stale2", "hybrid2", "read2", "scatter2", "untied2", "moe2", "p4scatter2")
    assert runner.parse_device("cuda:0") == torch.device("cuda:0")
    assert runner.parse_device("0") == torch.device("cuda:0")
    with pytest.raises(Exception):
        runner.parse_device("tpu")


def test_interventions_are_relevant_and_named():
    assert runner.interventions_for("base") == ()
    assert runner.interventions_for("single") == ()
    assert runner.interventions_for("fixed2") == ("one-pass",)
    assert runner.interventions_for("stale2") == ("fixed-address",)
    assert runner.interventions_for("hybrid2") == ("fixed-address", "no-state", "one-pass")
    assert runner.interventions_for("read2") == ("no-state",)
    assert "no-write" in runner.interventions_for("scatter2")
    assert runner.interventions_for("untied2") == ("fixed-address",)
    assert runner.interventions_for("moe2") == (
        "shuffle", "off0", "off1", "off2", "off3", "off4", "off5", "off6", "off7")
    allowed = {"fixed-address", "no-write", "no-state", "shuffle", "one-pass", "bypass", *(f"off{i}" for i in range(8))}
    assert all(set(runner.interventions_for(name)) <= allowed for name in runner.VARIANTS)


def test_selected_view_is_deterministic_and_keeps_polygon_labels(tmp_path):
    source = make_source(tmp_path / "source", train=20, valid=7)
    first = runner.prepare_selected(source, tmp_path / "first", 5, 3, 11)
    second = runner.prepare_selected(source, tmp_path / "second", 5, 3, 11)
    assert [row["source_image"] for row in first["manifest"]["train"]] == [
        row["source_image"] for row in second["manifest"]["train"]]
    assert [row["source_image"] for row in first["manifest"]["valid"]] == [
        row["source_image"] for row in second["manifest"]["valid"]]
    assert len(first["train"]) == 5 and len(first["valid"]) == 3
    assert all(row["polygons"] >= 1 and row["boxes"] == 0 for row in first["manifest"]["train"])
    yaml = runner.yaml.safe_load(first["yaml"].read_text())
    assert yaml["task"] == "detect" and yaml["names"] == ["nail"]
    assert Path(first["view"] / yaml["train"]).is_file()
    assert Path(first["view"] / yaml["val"]).is_file()
    for image in first["train"]:
        label = first["view"] / "labels" / "train" / f"{image.stem}.txt"
        rows = [row.split() for row in label.read_text().splitlines() if row]
        assert rows and all(row[0] == "0" and len(row) >= 7 for row in rows)
    other = runner.prepare_selected(source, tmp_path / "other", 5, 3, 12)
    assert [row["source_image"] for row in first["manifest"]["train"]] != [
        row["source_image"] for row in other["manifest"]["train"]]


def test_label_audit_rejects_bad_class(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("1 0.1 0.1 0.2 0.1 0.2 0.2\n")
    with pytest.raises(ValueError, match="class 0"):
        runner.audit_label(path)


def test_fingerprint_and_adapter_names_are_limited_to_new_parameters():
    base = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
    common = set(base.state_dict())
    base_sha = runner.fingerprint(base, common)
    attached = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
    attached.load_state_dict(base.state_dict())
    attached.add_module("delta", nn.Linear(4, 2))
    assert runner.fingerprint(attached, common) == base_sha
    assert runner.adapter_parameter_names(attached, runner.parameter_names(base)) == [
        "delta.bias", "delta.weight"]


def test_intervention_attribute_and_probe_state():
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.intervention = "none"
            self.disable_write = False
            self.last_gate = torch.tensor([.25, .75])
            self.last_load = {"expert": torch.tensor([1., 2.])}

        def set_intervention(self, mode):
            self.intervention = mode

    model = nn.Sequential(Head())
    assert runner.set_intervention(model, "no-write")
    head = model[0]
    assert head.intervention == "no-write" and head.disable_write
    state = runner.probe_state(model)
    assert state["Head[0]"]["last_gate"]["mean"] == pytest.approx(.5)
    assert runner.compact_state(torch.tensor([]))["empty"]


def test_resolve_attach_uses_optional_sister_module(monkeypatch):
    fake = ModuleType("vision_refine.detect_delta")
    fake.attach = lambda model, variant: model
    monkeypatch.setitem(sys.modules, "vision_refine.detect_delta", fake)
    assert runner.resolve_attach() is fake.attach


def test_summary_reports_box_metrics_and_probe_deltas(tmp_path):
    metric = {"metrics/mAP50(B)": .2, "metrics/mAP75(B)": .1, "metrics/mAP50-95(B)": .08,
              "metrics/recall(B)": .3}
    run = {"base": {
        "steps": 2, "common_sha256": "abc", "parameters": 100, "train_seconds": 1.5,
        "validation_seconds": .5, "max_adapter_update": 0., "max_backbone_update": .01,
        "curve": [{"step": 2, **metric}],
    }}
    probes = {
        "variant": "base", "status": "no applicable causal mode", "modes": [], "rows": {},
    }
    args = type("Args", (), {"out": tmp_path})()
    runner.summary(args, run, probes)
    text = (tmp_path / "SUMMARY.md").read_text()
    assert "Box AP50" in text and "AP50-95" in text and "Recall" in text
    assert "base" in text and "abc" in text and "no applicable causal mode" in text
    runner.write_json(tmp_path / "row.json", {"value": 1})
    assert json.loads((tmp_path / "row.json").read_text()) == {"value": 1}
