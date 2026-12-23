"""The transfer method in the loop: strict vocabulary, the worst case spelled out, feedback on every
member with failure locations and the attempt history, and the final pick among every round's lists with repair."""
import json
import logging
import shutil
import subprocess

import pytest

import core.prompts
import run_symbolic
import transfer
from config import load_config
from core.domain import Requirement, load_domain
from core.failures import lost_sets
from core.pick import choose, repair
from core.planner import SymbolicPlanner
from core.training import training_sets
from core.verifier import PolicyVerifier
from fakes import TINY_GRID, FakeBackend, ScriptedBackend, answer

needs_prism = pytest.mark.skipif(not shutil.which("prism"), reason="PRISM not on PATH")

# Row 0 is the tiny grid; row 1 puts a static obstacle right of the start, where "true -> right" stalls.
ROWS = [TINY_GRID.splitlines()[1], '4,"{1: (0, 3), 2: (3, 3)}","[(0, 1)]","[(2, 1), (2, 2)]",6']
RIGHT = answer(("true", "right"))
CLOSER = answer(("closer & !early & !obstacle", "any"), ("true", "right"))    # passes both rows
PORT = ["rules.extended=true", "rules.general=true", "rules.strict=true", "rules.any_order=none",
        "prompt.worst_case=true", "planner.feedback=failures", "planner.retry=never", "llm.seed=1"]


@pytest.fixture
def grids(tmp_path):
    path = tmp_path / "grids.csv"
    path.write_text(TINY_GRID.splitlines()[0] + "\n" + "\n".join(ROWS) + "\n", encoding="utf-8")
    return path


def solve(grids, answers, rounds, *overrides):
    domain = load_domain("gridworld", ["obs_idx"])
    cfg = load_config(overrides=[*PORT, f"planner.max_rounds={rounds}", *overrides])
    llm = ScriptedBackend(answers)
    target, = training_sets(domain.load_instances(str(grids)), [[0, 1]])
    return SymbolicPlanner(domain, llm, cfg).solve(target, logging.getLogger("test_port")), llm


@needs_prism
def test_strict_rejects_coordinates_and_the_prompt_leaves_them_out(grids):
    result, llm = solve(grids, [answer(("x = 0 & y < N", "right")), RIGHT], 1)
    first = llm.prompts[0]
    assert "- `x` (" not in first and "- `N`" not in first and "- `g1` (boolean)" in first
    assert "The agent's coordinates (`x`, `y`)" in first and "**The worst case decides.**" in first
    assert "the obstacle's phase changes every step" in first
    errors = result["iterations"][0]["invalid_answers"]
    assert errors == ["rule 1 (x = 0 & y < N -> right): uses N, x, y, which conditions may not name"]
    plain, _ = solve(grids, [RIGHT], 1, "rules.strict=false", "prompt.worst_case=false")
    assert "- `x` (" in plain["iterations"][0]["prompt"] and "worst case decides" not in plain["iterations"][0]["prompt"]


@needs_prism
def test_failures_feedback_reports_every_member_with_locations_and_history(grids):
    """`true -> right` passes the tiny grid and enters goal 2 early on row 1: the revise prompt reports both
    members, where the worst-case run of each failing requirement is lost with the rule and what each action risks
    there, and from the third round on the earlier attempts."""
    result, llm = solve(grids, [RIGHT, RIGHT, RIGHT], 3)
    assert [it["mode"] for it in result["iterations"]] == ["initial", "revise", "revise"]
    second, third = llm.prompts[1], llm.prompts[2]
    assert "## Its exact worst-case results on each instance" in second
    assert "### Instance 1: every requirement holds (smallest margin +0.080)." in second
    assert "### Instance 2: FAILS seq_1_before_2, complete_sequence\n- `seq_1_before_2` = 0.559 (needs >= 0.8)." in second
    assert ("of runs fail from here: x=2 & y=3 & g1=false & g2=false & obs_idx=1; decided by rule 1 `true -> right`; "
            "allowed right; the worst case takes right.") in second
    assert "down: [hazard, risky, early] risk: loses seq_1_before_2, complete_sequence 0.70" in second
    assert "* the same state as above: x=2 & y=3" in second and "## Your attempts so far" not in second
    assert ("## Your attempts so far\n\n- attempt 1: every requirement holds on 1 of 2 instances, total shortfall "
            "0.483\n- attempt 2: every requirement holds on 1 of 2 instances, total shortfall 0.483") in third


@needs_prism
def test_history_does_not_count_a_goal_entered_in_turn_as_lost(grids):
    """The sequence formulas over goal cells are checked from every state anew, so goal 2's cell reads lost for
    `seq_1_before_2` even after goal 1 (the feedback then calls entering it in turn a failure); with
    `feedback.history` the goal flags show it met there. Entered early, it stays lost."""
    domain = load_domain("gridworld", ["obs_idx"])
    inst = domain.load_instances(str(grids))[1]
    verifier = PolicyVerifier(domain, inst, load_config(overrides=PORT))
    names = [v.name for v in verifier.spec.variables]
    plain, index = lost_sets(verifier)
    history, _ = lost_sets(verifier, lambda r: domain.met(inst, r))

    def at_goal2(g1):
        states = [(dict(zip(names, st)), i) for st, i in index.items()]
        return [i for s, i in states if (s["x"], s["y"]) == (3, 3) and s["g1"] == g1]
    for req in ("seq_1_before_2", "complete_sequence"):
        assert plain[req][at_goal2(True)].all() and not history[req][at_goal2(True)].any()
        assert plain[req][at_goal2(False)].all() and history[req][at_goal2(False)].all()
    assert domain.met(inst, next(r for r in verifier.spec.requirements if r.name == "goal1")) is None


@needs_prism
def test_words_and_compact_describe_states_risks_and_grids_plainly(grids):
    """`feedback.words`: failure states by the agent's and the obstacle's cells, risks by what is lost; `prompt.compact`:
    the gridworld rules once and one line per grid."""
    _, llm = solve(grids, [RIGHT, RIGHT], 2, "feedback.history=true", "feedback.words=true", "prompt.compact=true")
    first, second = llm.prompts
    assert first.count("Every instance is a gridworld with these rules:") == 1 and "Static obstacles at" not in first
    assert ("A 4x4 grid. Goals in order: goal 1 at (0,3), goal 2 at (3,3). Patrol cycle: obs_idx 0 = (2,1), obs_idx 1 = "
            "(2,2), then 0 again.") in first
    assert ("0.177 of runs fail from here: agent at (2,3), g1=false, g2=false, obs_idx=1 (obstacle at (2, 2), next at "
            "(2, 1))") in second
    assert "down: [hazard, risky, early] risk: enters a later goal early 0.70; collision 0.15" in second
    assert "loses seq_1_before_2" not in second


ALL_FEATURES = "[wall, hazard, risky, toward, closer, patrol, early, obstacle]"


@needs_prism
@pytest.mark.parametrize("strict", ["true", "false"])
def test_with_every_feature_hidden_no_prompt_mentions_features(grids, strict):
    """`rules.hidden_features` with every feature (port_*_history_novocab*): the prompts name what conditions can still
    use and say nothing of features, in the instructions or in what each action does at a failure."""
    options = [f"rules.hidden_features={ALL_FEATURES}", f"rules.strict={strict}", "prompt.generality=true",
               "prompt.examples=false", "feedback.history=true", "feedback.words=true", "prompt.compact=true"]
    result, llm = solve(grids, [RIGHT, RIGHT], 2, *options)
    assert [it["mode"] for it in result["iterations"]] == ["initial", "revise"]
    for prompt in llm.prompts:
        assert "feature" not in prompt.lower()
        assert "Write `obs_idx = 1 + 1` for phase 2." in prompt
        assert ("use only the state variables above, and do not single out an instance or a place in it.\n" in prompt
                ) == (strict == "true")
        assert ("use the named constants, and do not single out" in prompt and "- `x` (" in prompt) == (strict == "false")
        assert ("they must work from the goal flags and the obstacle's phase alone" in prompt) == (strict == "true")
    assert "down: risk: enters a later goal early 0.70; collision 0.15" in llm.prompts[1]
    assert "right: no immediate risk" in llm.prompts[1] or "up: no immediate risk" in llm.prompts[1]


@needs_prism
def test_retry_always_resamples_the_initial_prompt_with_failures_feedback(grids):
    """`planner.retry: always` (port_*_resample, the control for the feedback): every round sends the initial prompt
    again, without the failure report, the attempt history or the current list."""
    result, llm = solve(grids, [RIGHT, RIGHT, RIGHT], 3, "planner.retry=always")
    assert [it["mode"] for it in result["iterations"]] == ["initial"] * 3
    assert llm.prompts[0] == llm.prompts[1] == llm.prompts[2]
    assert "## Your attempts so far" not in llm.prompts[2] and "exact worst-case results" not in llm.prompts[2]


@needs_prism
def test_prompt_caches_go_by_instance_not_by_object_id(tmp_path, monkeypatch):
    """A later chain's member can get the id() of a finished chain's freed member, so the prompts' per-member caches
    (feature values, lost sets, strategies, demonstrations) go by instance: with every object's id() the same, the
    revise prompt that reports both failing grids (4x4 and 5x5; keyed by id() it raised IndexError) is unchanged."""
    grids = tmp_path / "sizes.csv"
    grids.write_text(TINY_GRID + '5,"{1: (0, 4), 2: (4, 4)}","[(1, 1)]","[(2, 2), (2, 3)]",10\n', encoding="utf-8")
    down = answer(("true", "down"))                        # fails both
    _, llm = solve(grids, [down, down], 2)
    monkeypatch.setattr(core.prompts, "id", lambda obj: 0, raising=False)
    _, same = solve(grids, [down, down], 2)
    assert "### Instance 1: FAILS" in llm.prompts[1] and "### Instance 2: FAILS" in llm.prompts[1]
    assert same.prompts[1] == llm.prompts[1]


@needs_prism
def test_pick_candidates_keeps_the_list_certified_on_most_members(tmp_path, grids, monkeypatch):
    """Two chains, every round of both competes: the list that passes both members wins, and the result records the
    candidates and the exact values of the chosen list."""
    backend = FakeBackend(lambda task: CLOSER if task.meta["instance"].endswith("chain1") else RIGHT)
    monkeypatch.setattr(run_symbolic, "make_backend", lambda config: backend)
    cfg = load_config(overrides=[*PORT, f"domain.dataset={grids.as_posix()}", "run.workers=2", "planner.max_rounds=1",
                                 "run.train_sets=[[0, 1]]", "planner.chains=2", "planner.pick=candidates",
                                 "planner.repair=0"])
    run_dir = tmp_path / "run"
    run_symbolic.run(cfg, str(run_dir))
    record = json.loads((run_dir / "outputs" / "sample_000.json").read_text(encoding="utf-8"))
    pick = record["pick"]
    assert len(pick["candidates"]) == 2 and pick["candidates"][pick["chosen"]]["from"] == [1, 1]
    assert record["success"] and pick["candidates"][pick["chosen"]]["final_score"][0] == 2
    assert record["final_rules"] == [{"condition": "closer & !early & !obstacle", "action": "any"},
                                     {"condition": "true", "action": "right"}]
    assert all(m["success"] for m in record["members"])
    resolved = json.loads((run_dir / "determinized.json").read_text(encoding="utf-8"))["0"]
    order = pick["candidates"][pick["chosen"]]["resolved_order"]
    assert resolved["order"] == order and [r[1] for r in resolved["rules"][:4]] == order
    assert "norepair" not in pick and not (run_dir / "norepair.json").exists()
    shutil.rmtree(run_dir)


@needs_prism
def test_pick_with_repair_also_records_the_pick_without_repair(tmp_path, grids, monkeypatch):
    """With repair the result also keeps the pick among the same candidates as the loops wrote them, with its exact
    values on the members, and norepair.json gives transfer.py that list as chosen and resolved."""
    backend = FakeBackend(lambda task: CLOSER if task.meta["instance"].endswith("chain1") else RIGHT)
    monkeypatch.setattr(run_symbolic, "make_backend", lambda config: backend)
    cfg = load_config(overrides=[*PORT, f"domain.dataset={grids.as_posix()}", "run.workers=2", "planner.max_rounds=1",
                                 "run.train_sets=[[0, 1]]", "planner.chains=2", "planner.pick=candidates",
                                 "planner.repair=3", "planner.repair_tries=10"])
    run_dir = tmp_path / "run"
    run_symbolic.run(cfg, str(run_dir))
    plain = json.loads((run_dir / "outputs" / "sample_000.json").read_text(encoding="utf-8"))["pick"]["norepair"]
    alt = plain["candidates"][plain["chosen"]]
    assert not any(c["repaired"] for c in plain["candidates"]) and len(plain["candidates"]) == 2
    assert alt["from"] == [1, 1] and plain["success"] and all(m["success"] for m in plain["members"])
    rules = [("closer & !early & !obstacle", "any"), ("true", "right")]
    assert transfer.norepair_rules(run_dir) == {0: rules}
    resolved = transfer.norepair_rules(run_dir, "determinized")[0]
    assert [a for _, a in resolved[:4]] == alt["resolved_order"] and resolved[-1] == rules[-1]
    shutil.rmtree(run_dir)


@needs_prism
def test_pick_survives_a_list_no_prism_solver_finishes(tmp_path, grids, monkeypatch):
    """Slowly mixing lists (seen without features and coordinates) can run every solver past `prism.timeout_s`: the
    pick then reports the fast checker's worst case instead of losing the run."""
    def slow(self, *args, **kwargs):
        raise subprocess.TimeoutExpired(["prism"], 900.0)
    monkeypatch.setattr(run_symbolic, "make_backend", lambda config: FakeBackend(lambda task: CLOSER))
    monkeypatch.setattr(PolicyVerifier, "verify", slow)
    monkeypatch.setattr(PolicyVerifier, "verify_exact", lambda self, policy: (None, None))
    cfg = load_config(overrides=[*PORT, f"domain.dataset={grids.as_posix()}", "planner.max_rounds=1",
                                 "run.train_sets=[[0, 1]]", "planner.pick=candidates", "planner.repair=0"])
    run_dir = tmp_path / "run"
    run_symbolic.run(cfg, str(run_dir))
    record = json.loads((run_dir / "outputs" / "sample_000.json").read_text(encoding="utf-8"))
    assert record["final_check"] == "fast checker" and record["success"]
    assert record["final_worst"]["complete_sequence"] >= 0.8


def test_repair_climbs_to_a_passing_list_and_choose_prefers_more_members():
    """Repair keeps the first improving neighbour: a list whose value depends on its action reaches the action that
    passes, within its steps."""
    req = Requirement("ok", 'F "goal"', 0.5)
    good = {"up": 1.0, "right": 0.6, "down": 0.2, "left": 0.0}

    def evaluate(rules):
        return [{"ok": good.get(rules[-1][1], 0.0)}]
    fixed = repair([("true", "left")], evaluate, [[req]], ["wall", "!wall"], ["up", "right", "down", "left"], steps=20,
                   tries=60, seed=0)
    assert evaluate(fixed)[0]["ok"] >= 0.55
    a = {"rules": [("a", "up")], "final_score": (1, 0.0, 0.1), "resolved_score": (1, 0.0, 0.1)}
    b = {"rules": [("b", "up")], "final_score": (2, 0.0, 0.01), "resolved_score": (2, 0.0, 0.01)}
    assert choose([a, b]) is b
