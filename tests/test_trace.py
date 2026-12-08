"""The trace: what every layer computed at each control step, written without changing an action."""

import gzip
import json
import types

import pytest
import torch

from lechef import (
    ClearOf, DeltaEE, ObjectState, RobotState, SamplerPatch, Snapshot, Vocabulary, wrap,
)
from lechef.task.layer import TaskLayer, parse_bddl
from lechef.language.semantics import evaluate3
from lechef.records.trace import load_trace, spec_tree

from .test_ec import BOWL, PLATE, SPATIAL
from .test_flow import START, T, straight_past_the_mug
from .test_guidance import MUG
from .test_guided import StubPolicy, euler

pytestmark = pytest.mark.filterwarnings("ignore::lechef.enforcement.linter.UnguidedClause")   # F on(...) is monitored only

RULES = "G clear_of_mug & F on(akita_black_bowl_1, plate_1)"


def setup(enabled=True):
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    policy = StubPolicy(module, straight_past_the_mug())
    problem = parse_bddl(SPATIAL)
    vocab = Vocabulary([ClearOf("clear_of_mug", "mug", distance=0.10)],
                       templates=problem.domain.templates(), objects=problem.domain.objects())
    snap = Snapshot(0.0, RobotState(START, 1.0),
                    {"mug": MUG, BOWL: ObjectState(BOWL, (0.3, 0.3, 0.92), extent=(0.04, 0.04, 0.025)),
                     PLATE: ObjectState(PLATE, (0.1, 0.2, 0.90), extent=(0.08, 0.08, 0.01))})
    guided = wrap(policy, RULES, vocab, DeltaEE(0.02), layer=TaskLayer(problem),
                  adapter=SamplerPatch(module, action_dim=7), horizon=T, enabled=enabled)
    return guided, snap


def actions(guided, snap, n=3, trace=None):
    guided.reset()
    if trace is not None:
        guided.start_trace(trace, task="stub", episode=0)
    torch.manual_seed(0)
    out = [guided.select_action({}, snapshot=snap) for _ in range(n)]
    if trace is not None:
        guided.tracer.note(env_action=[1.0, 2.0])
        guided.stop_trace(success=False)
    return out


@pytest.mark.parametrize("enabled", [True, False])
def test_tracing_changes_no_action(tmp_path, enabled):
    guided, snap = setup(enabled)
    plain = actions(guided, snap)
    traced = actions(guided, snap, trace=tmp_path / "t.jsonl")
    assert all(torch.equal(a, b) for a, b in zip(plain, traced))
    guided.close()


def test_the_trace_has_every_layer_at_every_step(tmp_path):
    guided, snap = setup()
    actions(guided, snap, n=3, trace=tmp_path / "t.jsonl.gz")
    with gzip.open(tmp_path / "t.jsonl.gz", "rt") as f:
        kinds = [json.loads(line)["kind"] for line in f]
    assert kinds[0] == "header" and kinds[-1] == "summary" and kinds.count("step") == 3

    tr = load_trace(tmp_path / "t.jsonl.gz")
    h, steps = tr["header"], tr["steps"]
    assert h["meta"] == {"task": "stub", "episode": 0}
    assert {a["name"] for a in h["atoms"]} == {"clear_of_mug", "on(akita_black_bowl_1,plate_1)"}
    assert h["layer"]["goal"] == [["on(akita_black_bowl_1,plate_1)", True]]

    s = steps[0]
    assert s["t"] == 0 and s["world"]["ee"] == pytest.approx(list(START))
    assert s["layer"]["pending"].startswith("pick") and s["layer"]["fluents"]["handempty"] is True
    assert s["atoms"]["on(akita_black_bowl_1,plate_1)"]["value"] is False
    assert tr["formulas"][s["monitor"]["before"]] == h["rules"]
    routed = {tr["formulas"][c["formula"]]: c for c in s["routing"]}
    assert routed["G clear_of_mug"]["guidance"] is True
    assert routed["F on(akita_black_bowl_1,plate_1)"]["goals"]

    sampler = s["sampler"]
    assert sampler["called"] and sampler["guided"] and sampler["num_steps"] == 10
    assert len(sampler["denoise"]) == 10 and sampler["denoise"][0]["t"] == 1.0
    clause = str(next(c["formula"] for c in s["routing"] if c["guidance"]))
    assert sampler["policy"]["margins"][clause] < 0 <= sampler["final"]["margins"][clause] + 1e-6
    assert len(sampler["final"]["path"]) == T and len(sampler["final"]["actions"]) == T
    assert steps[-1]["notes"] == {"env_action": [1.0, 2.0]}
    assert tr["summary"]["final"] == {"success": False}


def test_the_summary_is_the_truth_of_every_node_with_the_future_known(tmp_path):
    guided, snap = setup()
    actions(guided, snap, n=4, trace=tmp_path / "t.jsonl")
    tr = load_trace(tmp_path / "t.jsonl")
    tree, formulas = spec_tree(guided.spec)
    obs = [{n: a["value"] for n, a in s["atoms"].items()} for s in tr["steps"]]
    letter = {"TRUE": "T", "FALSE": "F", "UNKNOWN": "U"}
    for node, f in zip(tree["nodes"], formulas):
        expected = "".join(letter[evaluate3(f, obs, t).name] for t in range(len(obs)))
        assert tr["summary"]["truth"][str(node["id"])] == expected


def test_a_plain_arm_is_traced_with_its_chunks_scored_but_not_guided(tmp_path):
    guided, snap = setup(enabled=False)
    actions(guided, snap, n=2, trace=tmp_path / "t.jsonl")
    s = load_trace(tmp_path / "t.jsonl")["steps"][0]["sampler"]
    assert s["called"] and not s["guided"] and s["denoise"] == [] and s["policy"] is None
    assert min(s["final"]["margins"].values()) < 0          # the plain path goes past the mug


def test_shared_subformulas_are_one_node():
    vocab = Vocabulary([ClearOf("a", "mug", distance=0.1)])
    tree, formulas = spec_tree(vocab.parse("G a & F a"))
    assert [n["op"] for n in tree["nodes"]].count("atom") == 1
    assert len(formulas) == len(tree["nodes"]) == 4


def test_a_rule_is_a_node_of_its_own_and_a_while_rule_is_traced(tmp_path):
    """`while c: b` is `G (c => b)`: the tree names the rule node, and a whole trace is written and summed up
    (tracing any file with a `while` once crashed, the node missing from the tree's table of operators)."""
    vocab = Vocabulary([ClearOf("a", "mug", distance=0.1), ClearOf("b", "mug", distance=0.2)])
    tree, _ = spec_tree(vocab.parse("while !b: a"))
    assert [n["op"] for n in tree["nodes"]].count("rule") == 1
    module = types.SimpleNamespace(euler_integrate=euler, __name__="stub_modeling")
    guided = wrap(StubPolicy(module, straight_past_the_mug()), "while !b: a", vocab, DeltaEE(0.02),
                  adapter=SamplerPatch(module, action_dim=7), horizon=T)
    snap = Snapshot(0.0, RobotState(START, 1.0), {"mug": MUG})
    actions(guided, snap, n=2, trace=tmp_path / "t.jsonl")
    guided.close()
    trace = load_trace(tmp_path / "t.jsonl")
    rule = next(n for n in trace["header"]["tree"]["nodes"] if n["op"] == "rule")
    assert len(trace["summary"]["truth"][str(rule["id"])]) == 2


def test_the_viewer_serves_the_page_the_trace_and_a_video_by_ranges(tmp_path):
    import threading
    import urllib.error
    import urllib.request

    from lechef.records.viewer import serve

    guided, snap = setup()
    video = tmp_path / "ep.mp4"
    video.write_bytes(bytes(range(256)) * 4)
    guided.reset()
    guided.start_trace(tmp_path / "a.trace.jsonl.gz", video="ep.mp4")
    torch.manual_seed(0)
    guided.select_action({}, snapshot=snap)
    guided.stop_trace()
    server = serve(tmp_path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"Trace viewer" in urllib.request.urlopen(base + "/").read()
        assert json.loads(urllib.request.urlopen(base + "/api/traces").read()) == \
            [{"name": "a.trace.jsonl.gz", "video": True}]
        tr = json.loads(urllib.request.urlopen(base + "/api/trace?name=a.trace.jsonl.gz").read())
        assert len(tr["steps"]) == 1 and tr["summary"]["steps"] == 1
        req = urllib.request.Request(base + "/video?name=a.trace.jsonl.gz", headers={"Range": "bytes=10-19"})
        with urllib.request.urlopen(req) as r:
            assert r.status == 206 and r.read() == bytes(range(10, 20))
            assert r.headers["Content-Range"] == "bytes 10-19/1024"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/api/trace?name=../../etc/passwd")
    finally:
        server.shutdown()
        server.server_close()
        guided.close()
