"""A trace read rule by rule (lechef.records.summary), what a trace records for it, and the viewer's summary and export."""

import base64
import gzip
import json
import types

import pytest

import torch

from lechef import ClearOf, DeltaEE, ObjectState, RobotState, Rulebook, SamplerPatch, Snapshot, SpeedLimit, Vocabulary, wrap
from lechef.records.summary import runs, summarize, summary_text
from lechef.records.trace import load_trace

from .test_flow import START, T, straight_past_the_mug
from .test_guidance import MUG
from .test_guided import StubPolicy, euler


def node(i, op, children=(), **more):
    return {"id": i, "op": op, "text": more.pop("text", op), "children": list(children), **more}


def a_trace(measured, commanded=None, *, version2=True, shield=None, own=None, out=None):
    """A trace by hand, of the rules ``G (near => slow) & G clear``. Per step: ``measured`` and ``commanded``
    give (near, the margin of slow, the margin of clear); ``shield`` what the shield did (0: passed) and, when it
    refused, each rule's lowest value; ``own`` and ``out`` the margins of (rule, clear) on the policy's own
    plan and on the plan that went out."""
    nodes = [node(0, "atom", atom="near", text="near"), node(1, "atom", atom="slow", text="slow"),
             node(2, "rule", [0, 1], text="near => slow"), node(3, "G", [2], lo=0, hi=None, text="G (near => slow)"),
             node(4, "atom", atom="clear", text="clear"), node(5, "G", [4], lo=0, hi=None, text="G clear"),
             node(6, "and", [3, 5], text="G (near => slow) & G clear")]
    letter = lambda v: "U" if v is None else "T" if v else "F"            # noqa: E731
    n = len(measured)
    body = ["T" if not near else letter(slow > 0) for near, slow, _ in measured]
    truth = {"0": "".join(letter(m[0]) for m in measured), "1": "".join(letter(m[1] > 0) for m in measured),
             "2": "".join(body), "4": "".join(letter(m[2] > 0) for m in measured)}
    truth["3"] = "".join("F" if "F" in truth["2"][t:] else "T" for t in range(n))
    truth["5"] = "".join("F" if "F" in truth["4"][t:] else "T" for t in range(n))
    truth["6"] = "".join("T" if truth["3"][t] == truth["5"][t] == "T" else "F" for t in range(n))
    steps = []
    for t, (near, slow, clear) in enumerate(measured):
        margins = lambda pair: {"1": pair[0], "2": pair[1]}                # noqa: E731
        sampler = {"called": True, "guided": own is not None, "stats": {}, "denoise": [],
                   "final": {"margins": margins(out[t]) if out else {}},
                   "policy": {"margins": margins(own[t])} if own else None, "refused": None}
        if shield is not None:
            sampler["stats"]["shield"] = shield[t][0]
            if shield[t][0] != 0 and version2:
                sampler["refused"] = margins(shield[t][1])
        step = {"atoms": {"near": {"value": near, "margin": 1.0 if near else -1.0},
                          "slow": {"value": slow > 0, "margin": slow}, "clear": {"value": clear > 0, "margin": clear}},
                "sampler": sampler}
        if version2:
            c = commanded[t] if commanded else None
            step["commanded"] = None if c is None else {"slow": c[1], "clear": c[2]}
        steps.append(step)
    header = {"tree": {"root": 6, "nodes": nodes},
              "atoms": [{"name": "near", "unit": None}, {"name": "slow", "unit": "m"}, {"name": "clear", "unit": "m"}]}
    if version2:
        header["top"] = [{"id": 3, "role": "constraint", "source": "while near: slow", "line": 4,
                          "doc": "Near the zone, slowly."},
                         {"id": 5, "role": "constraint", "source": "G clear", "line": 2, "doc": None}]
    return {"header": header, "formulas": {1: "G (near => slow)", 2: "G clear"}, "formula_atoms": {},
            "steps": steps, "summary": {"truth": truth, "final": {"success": True}}}


def test_runs_are_consecutive_steps():
    assert runs([3, 4, 5, 9]) == [[3, 5], [9, 9]] and runs([]) == []


def test_a_speed_limit_kept_as_commanded_and_broken_as_measured_reads_as_both():
    """The case the summary is for: retimed, no commanded step is over the limit, and the arm's own
    carry reads as the rule broken at the steps after."""
    measured = [(False, -0.003, 0.2), (True, -0.0019, 0.1), (True, -0.0004, 0.1), (True, 0.001, 0.1), (False, -0.002, 0.2)]
    commanded = [(None, -0.004, 0.2), (None, 1e-6, 0.1), (None, 1e-6, 0.1), (None, 1e-6, 0.1), (None, -0.003, 0.2)]
    s = summarize(a_trace(measured, commanded))
    slow, clear = s["rules"]
    assert s["steps"] == 5 and s["success"] is True and s["shield"] is None
    assert slow["doc"] == "Near the zone, slowly." and slow["source"] == "while near: slow" and slow["stepwise"]
    assert slow["measured"]["verdict"] == "broken" and slow["measured"]["steps"] == "TFFTT"
    assert slow["measured"]["runs"] == [[1, 2]] and slow["measured"]["applies"] == 3 and slow["first"] == 1
    assert slow["measured"]["worst"] == {"margin": -0.0019, "atom": "slow", "unit": "m"}       # the body's, in metres
    assert slow["commanded"]["verdict"] == "kept" and slow["commanded"]["steps"] == "TTTTT"    # off the band: no limit
    assert slow["commanded"]["applies"] == 3
    assert clear["measured"]["verdict"] == clear["commanded"]["verdict"] == "kept" and clear["first"] is None
    text = summary_text(s)
    assert "commanded: kept on all 3 steps it applied to" in text
    assert "measured:  broken on 2 steps (1-2), by at most 0.19 cm; it applied on 3" in text
    assert "kept on all 5 steps, as commanded and as measured" in text and "Near the zone, slowly." in text


def test_a_rule_broken_as_commanded_is_told_apart():
    measured = [(True, 0.001, 0.1)] * 3
    commanded = [(None, 1e-6, 0.1), (None, -0.002, 0.1), None]
    slow = summarize(a_trace(measured, commanded))["rules"][0]
    assert slow["measured"]["verdict"] == "kept"
    assert slow["commanded"]["verdict"] == "broken" and slow["commanded"]["steps"] == "TF-"    # -: no plan sampled
    assert slow["commanded"]["worst"]["margin"] == -0.002 and slow["first"] == 1


def test_guidance_and_the_shield_are_counted_for_the_rule_they_acted_for():
    measured = [(True, 0.001, 0.1)] * 4
    own = [(-0.004, 0.2), (-0.004, -0.01), (0.001, 0.2), (1e6, 0.2)]         # the policy's own plan: (rule, clear)
    out = [(1e-6, 0.2), (1e-6, 0.0), (0.001, 0.2), (1e6, -0.002)]            # the plan that went out
    shield = [(0, None), (2, (0.01, -0.003)), (-1, (0.004, 0.002)), (-3, (-0.001, 0.05))]
    s = summarize(a_trace(measured, measured, shield=shield, own=own, out=out))
    slow, clear = s["rules"]
    assert s["guided"] == 4 and s["shield"] == {"redrawn": 1, "slowed": 1, "held": 1, "first": 1}
    assert slow["guidance"]["changed"] == 2 and slow["guidance"]["unrepaired"] == 0 and slow["guidance"]["first"] == 0
    assert clear["guidance"]["changed"] == 1 and clear["guidance"]["unrepaired"] == 1
    assert slow["shield"] == {"refused": 1, "first": 3, "runs": [[3, 3]]}    # the rule under zero at step 3
    assert clear["shield"]["refused"] == 2 and clear["shield"]["first"] == 1  # under zero at 1; the lowest at 2
    assert "the shield refused the action at 3 steps (redrawn 1, slowed 1, held 1)" in summary_text(s)


def test_a_version_1_trace_is_read_with_less_to_say():
    measured = [(True, -0.001, 0.1), (True, 0.001, 0.1)]
    s = summarize(a_trace(measured, version2=False, shield=[(-1, None), (0, None)]))
    slow = s["rules"][0]
    assert slow["measured"]["verdict"] == "broken" and slow["commanded"] is None and slow["source"] is None
    assert slow["shield"] is None and s["shield"]["held"] == 1             # the shield acted; for which rule is not in it
    assert "measured:  broken on 1 step (0)" in summary_text(s)


# --- with a real trace: a stub policy under two rules, one of them a speed limit -----------------------------

RULES = """
# Stay 10 cm from the mug.
clear: clear_of(mug, 10cm)
constraint: G clear

# Near the mug, slowly.
slow: speed_limit(0.5cm)
constraint: while !clear_of(mug, 30cm): slow
"""


def traced(tmp_path, **options):
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    book = Rulebook.load(RULES + "object mug\n", settings={"speed_limit": {"dt": 0.05}})
    world = types.SimpleNamespace(snapshot=lambda: Snapshot(0.0, RobotState(START, 1.0, ee_velocity=(0.0, 0.0, 0.0)), {"mug": MUG}))
    chef = wrap(StubPolicy(module, straight_past_the_mug()), book, DeltaEE(0.02), world,
                adapter=SamplerPatch(module, action_dim=7), horizon=T, **options)
    chef.reset()
    chef.start_trace(tmp_path / "t.trace.jsonl.gz", video="t.mp4")
    torch.manual_seed(0)
    for _ in range(3):
        chef.select_action({})
    chef.stop_trace(success=True)
    chef.close()
    return load_trace(tmp_path / "t.trace.jsonl.gz")


def test_a_rules_file_keeps_each_rule_as_written_and_the_trace_carries_it(tmp_path):
    book = Rulebook.load(RULES + "object mug\n", settings={"speed_limit": {"dt": 0.05}})
    stated = {str(f): book.stated(f) for f in book.constraints.children}
    assert stated["G clear"].text == "G clear" and stated["G clear"].line == 4 and stated["G clear"].doc == "Stay 10 cm from the mug."
    rule = stated["G (!clear_of(mug,0.3) => slow)"]
    assert (rule.text, rule.line, rule.doc) == ("while !clear_of(mug, 30cm): slow", 8, "Near the mug, slowly.")
    trace = traced(tmp_path)
    top = {trace["header"]["tree"]["nodes"][r["id"]]["text"]: r for r in trace["header"]["top"]}
    assert top["G clear"] == {"id": top["G clear"]["id"], "role": "constraint", "source": "G clear", "line": 4,
                              "doc": "Stay 10 cm from the mug.", "name": None}
    assert trace["header"]["version"] == 3
    assert {a["name"]: a["unit"] for a in trace["header"]["atoms"]}["slow"] == "m"


def test_the_trace_records_the_commanded_step_and_the_summary_reads_it(tmp_path):
    trace = traced(tmp_path)
    for step in trace["steps"]:
        asked = step["sampler"]["final"]["path"][0]                     # where the rollout puts the hand next
        length = sum((a - b) ** 2 for a, b in zip(asked, step["world"]["ee"])) ** 0.5
        assert abs(step["commanded"]["slow"] - (0.005 - length)) < 1e-5     # the limit minus the step asked for
        assert set(step["commanded"]) == {"clear", "clear_of(mug,0.3)", "slow"}
    s = summarize(trace)
    by = {r["source"]: r for r in s["rules"]}
    assert set(by) == {"G clear", "while !clear_of(mug, 30cm): slow"}
    assert by["G clear"]["doc"] == "Stay 10 cm from the mug." and by["G clear"]["commanded"] is not None
    assert all(r["guidance"] is not None and r["shield"] is None for r in s["rules"])      # guided, no shield
    assert "Near the mug, slowly." in summary_text(s)


def test_with_the_shield_a_refusal_names_its_rule(tmp_path):
    trace = traced(tmp_path, shield=True, enabled=True, retime=False, repair_steps=0)
    refused = [s for s in trace["steps"] if s["sampler"]["stats"].get("shield") not in (0, None)]
    s = summarize(trace)
    assert s["shield"] is not None
    for step in refused:                                                # every refusal says which rules, by id
        assert step["sampler"]["refused"] and all(int(k) in trace["formulas"] for k in step["sampler"]["refused"])
    assert sum(r["shield"]["refused"] for r in s["rules"]) >= len(refused) > 0


def test_export_is_one_file_with_the_trace_its_summary_and_the_video_inside(tmp_path, capsys):
    from lechef.records.viewer import export, main

    traced(tmp_path)
    (tmp_path / "t.mp4").write_bytes(b"not really a video")
    out = export(tmp_path / "t.trace.jsonl.gz", tmp_path / "page.html")
    page = out.read_text()
    block = page.split('<script id="embedded" type="application/json">')[1].split("</script>")[0]
    data = json.loads(block)
    inside = json.loads(gzip.decompress(base64.b64decode(data["trace"])))
    assert data["name"] == "t.trace.jsonl.gz" and len(inside["steps"]) == 3 and len(inside["rules"]["rules"]) == 2
    assert base64.b64decode(data["video"]) == b"not really a video" and data["video_type"] == "video/mp4"
    assert page.count("<script>") == 1 and "Trace viewer" in page
    main([str(tmp_path / "t.trace.jsonl.gz"), "--export", str(tmp_path / "bare.html"), "--no-video"])
    assert '"video"' not in (tmp_path / "bare.html").read_text().split('id="embedded"')[1].split("</script>")[0]
    main([str(tmp_path / "t.trace.jsonl.gz"), "--summary"])
    assert "Stay 10 cm from the mug." in capsys.readouterr().out


def test_a_light_trace_keeps_what_a_score_reads_and_ends_with_the_world_after_the_last_action(tmp_path):
    """detail="light": no estimates at the denoising steps, no counterfactual, chunks cut to their first step;
    the world, the layer, the atoms, the monitor, the commanded step and the action as in a full trace. And a
    trace told the world after the last action keeps it, with the atoms' margins there."""
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    book = Rulebook.load(RULES + "object mug\n", settings={"speed_limit": {"dt": 0.05}})
    snap = Snapshot(0.0, RobotState(START, 1.0, ee_velocity=(0.0, 0.0, 0.0), joint_margin=0.3, torque_ratio=0.4), {"mug": MUG})
    world = types.SimpleNamespace(snapshot=lambda: snap)
    out = {}
    for detail in ("full", "light"):
        chef = wrap(StubPolicy(module, straight_past_the_mug()), book, DeltaEE(0.02), world,
                    adapter=SamplerPatch(module, action_dim=7), horizon=T)
        chef.reset()
        chef.start_trace(tmp_path / f"{detail}.trace.jsonl.gz", detail=detail)
        torch.manual_seed(0)
        acts = [chef.select_action({}) for _ in range(3)]
        chef.stop_trace(last=snap, success=True)
        chef.close()
        out[detail] = (acts, load_trace(tmp_path / f"{detail}.trace.jsonl.gz"), (tmp_path / f"{detail}.trace.jsonl.gz").stat().st_size)
    (full_acts, full, full_size), (light_acts, light, light_size) = out["full"], out["light"]
    assert all(torch.equal(a, b) for a, b in zip(full_acts, light_acts))                 # tracing changes no action
    assert light["header"]["options"]["detail"] == "light" and light_size < full_size
    for a, b in zip(full["steps"], light["steps"]):
        for key in ("world", "layer", "atoms", "monitor", "routing", "commanded", "action"):
            assert a[key] == b[key], key
        assert b["sampler"]["denoise"] == [] and b["sampler"]["policy"] is None
        assert b["sampler"]["final"]["margins"] == a["sampler"]["final"]["margins"]
        assert b["sampler"]["final"]["path"] == a["sampler"]["final"]["path"][:1] and "actions" not in b["sampler"]["final"]
        assert a["world"]["joint_margin"] == 0.3 and a["world"]["torque_ratio"] == 0.4
    assert summarize(light)["rules"][0]["measured"] == summarize(full)["rules"][0]["measured"]
    assert light["last"]["world"]["ee"] == pytest.approx(list(START)) and set(light["last"]["margins"]) == set(light["steps"][0]["atoms"])
    with pytest.raises(ValueError, match="detail is"):
        chef.start_trace(tmp_path / "x.jsonl", detail="tiny")
