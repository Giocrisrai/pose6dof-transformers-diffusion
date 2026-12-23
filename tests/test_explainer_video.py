"""El video explicativo sale de `video/recordings/`: aquí se comprueba que esas
grabaciones estén completas y que lo que el video afirma coincida con ellas."""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
import random
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PHASES = ["approach", "descend", "grasp_close + attach", "lift", "deposit",
          "release + detach + velocity reset", "home_return"]


@pytest.mark.parametrize("name", ["objects", "bracket"])
def test_recording_is_complete_and_the_pick_is_valid(name):
    with gzip.open(REPO / f"video/recordings/{name}.json.gz", "rt") as file:
        rec = json.load(file)
    assert len(rec["poses"]) == len(rec["times"]) == 870
    assert [label for _, label in rec["phases"]] == PHASES
    assert {len(p) for p in rec["poses"]} == {7 * len(rec["bodies"])}
    assert any(b["name"] == rec["target"] and b["parts"] for b in rec["bodies"])
    assert rec["result"]["grasp_proximity_cm"] < 5
    assert rec["result"]["deposit_error_cm"] < 30

    # La pieza termina donde dice el resultado: se mide en la propia grabación.
    k = 7 * next(i for i, b in enumerate(rec["bodies"]) if b["name"] == rec["target"])
    x, y = rec["poses"][-1][k:k + 2]
    assert math.hypot(x + 0.30, y + 0.30) * 100 == pytest.approx(rec["result"]["deposit_error_cm"], abs=0.1)


def test_chunks_are_written_in_order(tmp_path):
    spec = importlib.util.spec_from_file_location("montar", REPO / "video/montar.py")
    montar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(montar)
    video = montar.Video(tmp_path / "v.h264")
    order = list(range(50))
    random.Random(1).shuffle(order)
    for n in order:
        assert not video.hecho.is_set()
        video.poner(n, 50, bytes([n]))
    assert video.hecho.is_set()
    assert (tmp_path / "v.h264").read_bytes() == bytes(range(50))
