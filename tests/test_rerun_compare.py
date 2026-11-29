"""Tests for the re-run comparison (issue #38)."""

import json
import os
import sys

import pytest

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.experiments import rerun_compare as rc  # noqa: E402
from src.experiments.rerun_claims import CLAIMS  # noqa: E402


def test_walk_prefers_dict_keys_and_takes_key_path():
    obj = {"a": {"4": {"x": 1.5}}, "b": [10, {"c.d": 2}]}
    assert rc.walk(obj, "a.4.x") == 1.5
    assert rc.walk(obj, "b.0") == 10.0
    assert rc.walk(obj, "ignored", key_path=["b", 1, "c.d"]) == 2.0
    with pytest.raises(rc.Unreadable):
        rc.walk(obj, "a.5")


def test_check_claim_value_relation_and_run_states(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "exp999.log").write_text("error: 4.2%\nerror: 4.4%\nother 1.0\n")
    monkeypatch.setattr(rc, "RERUN", str(tmp_path))
    ok = {"exit": 0}

    value = dict(exp="999", kind="value", source="log", pattern=r"error: ([\d.]+)%",
                 recorded=4.3, tol=0.2)
    assert rc.check_claim(value, ok)[0] == "holds"          # last match, 4.4
    assert rc.check_claim(dict(value, tol=0.05), ok)[0] == "changed"

    rel = dict(exp="999", kind="relation", op="<",
               left=dict(source="log", pattern=r"other ([\d.]+)"),
               right=dict(source="log", pattern=r"error: ([\d.]+)%"))
    assert rc.check_claim(rel, ok)[0] == "holds"
    assert rc.check_claim(dict(rel, op=">"), ok)[0] == "changed"

    missing = dict(value, pattern=r"nope ([\d.]+)")
    assert rc.check_claim(missing, ok)[0] == "broken"
    assert rc.check_claim(value, {"exit": 1})[0] == "broken"
    assert rc.check_claim(value, {"exit": 1, "cant_run": "torch"})[0] == "can't run"
    assert rc.check_claim(value, None)[0] == "broken"


def test_claim_table_is_well_formed():
    scripts = rc.experiment_scripts()
    assert set(scripts) <= {c["exp"] for c in CLAIMS}, "every experiment needs a claim"
    for c in CLAIMS:
        assert c["exp"] in scripts, c
        kind = c.get("kind", "value")
        assert kind in ("value", "relation", "runs"), c
        specs = [c["left"], c["right"]] if kind == "relation" else ([c] if kind == "value" else [])
        for s in specs:
            assert "const" in s or s["source"] in ("json", "log"), c
            if s.get("source") == "log":
                assert "pattern" in s, c
            if s.get("source") == "json":
                assert "key" in s or "key_path" in s, c
        if kind == "relation":
            assert c["op"] in rc.OPS, c
        if kind == "value":
            assert "tol" in c, c
            if c["source"] == "log":
                assert "recorded" in c, c


def test_json_claims_resolve_in_recorded_summaries():
    for c in CLAIMS:
        specs = [c["left"], c["right"]] if c.get("kind") == "relation" else [c]
        for s in specs:
            if s.get("source") == "json":
                rc.read_value(c["exp"], s, recorded=True)
