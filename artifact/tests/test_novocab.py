"""The no-vocabulary conditions (port_{ts,fam}_history_novocab[_xy]): what they change, what their rules may name, and
that the loop, pick and repair run without any feature."""
import json
import shutil

import pytest

import run_symbolic
from config import load_config
from core.domain import load_domain
from core.planner import SymbolicPlanner
from core.rules import RuleError
from core.training import training_sets
from fakes import TINY_GRID, FakeBackend, answer

needs_prism = pytest.mark.skipif(not shutil.which("prism"), reason="PRISM not on PATH")

BASES = ["port_ts_history", "port_fam_history"]
NO_XY, XY = "novocab", "novocab_xy"


def flat(config, prefix=""):
    return {k2: v2 for k, v in config.items()
            for k2, v2 in (flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {prefix + k: v}).items()}


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("arm, changed", [(NO_XY, {"rules.hidden_features"}),
                                          (XY, {"rules.hidden_features", "rules.strict"})])
def test_only_the_vocabulary_differs_from_the_base_condition(base, arm, changed):
    old, new = flat(load_config(base).to_dict()), flat(load_config(f"{base}_{arm}").to_dict())
    assert old.keys() == new.keys() and {k for k in old if old[k] != new[k]} == changed | {"condition"}    # its name


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("arm", [NO_XY, XY])
def test_what_conditions_may_name(base, arm):
    """On the condition's own first training set: no feature in either arm; goal flags and phases in both; coordinates
    and named constants only with coordinates; numbers other than 0 and 1 in neither."""
    cfg = load_config(f"{base}_{arm}")
    domain = load_domain(cfg.domain.name, cfg.domain.visible_extra)
    target = training_sets(domain.load_instances(cfg.domain.dataset), cfg.run.train_sets)[0]
    planner = SymbolicPlanner(domain, FakeBackend(lambda task: answer()), cfg, runner=object())    # PRISM never runs
    ep = planner._episode(target, lambda text: None)
    assert all(m.verifier.spec.features and not m.vocabulary.features for m in ep.members)

    def accepted(condition):
        try:
            return bool(planner._parse(ep, [(condition, "right")]))
        except RuleError:
            return False
    assert accepted("g1 & !g2") and accepted("obs_idx = 1 + 1") and accepted("true")
    for condition in ("x < G1R", "y = N - 1", "!g1 & x = G1R & y < G1C"):
        assert accepted(condition) == (arm == XY)
    for condition in ("x = 3", "obs_idx = 2", "closer", "!wall", "hazard"):
        assert not accepted(condition)
    # what the re-ask offers instead of an unknown name: only names this arm accepts
    with pytest.raises(RuleError) as error:
        planner._parse(ep, [("closer", "right")])
    names = str(error.value).split("allowed names: ")[1].split(", ")
    assert {"g1", "g2", "obs_idx"} <= set(names)
    assert all((n in names) == (arm == XY) for n in ("x", "y", "N", "G1R"))
    # and instead of a number: no feature in either arm, the named constants only with coordinates
    with pytest.raises(RuleError, match="number 2 is not allowed") as error:
        planner._parse(ep, [("obs_idx = 2", "right")])
    text = str(error.value)
    assert "feature" not in text and "obs_idx = 1 + 1" in text and ("named constants (N, G1R" in text) == (arm == XY)


def test_the_base_condition_keeps_its_message():
    cfg = load_config("port_ts_history")
    domain = load_domain(cfg.domain.name, cfg.domain.visible_extra)
    target = training_sets(domain.load_instances(cfg.domain.dataset), cfg.run.train_sets)[0]
    planner = SymbolicPlanner(domain, FakeBackend(lambda task: answer()), cfg, runner=object())
    with pytest.raises(RuleError, match=r"use the named constants \(N, G1R.*\) or the features instead$"):
        planner._parse(planner._episode(target, lambda text: None), [("obs_idx = 2", "right")])


@needs_prism
@pytest.mark.parametrize("arm, good", [(NO_XY, ("true", "right")), (XY, ("y < G1C", "right"))])
def test_loop_pick_and_repair_run_without_features(tmp_path, monkeypatch, arm, good):
    """The whole run on two tiny grids, with an answer that names a feature first: it is rejected and asked again, and
    the pick and the repair finish with lists that name no feature."""
    grids = tmp_path / "grids.csv"
    grids.write_text(TINY_GRID + '4,"{1: (0, 3), 2: (3, 3)}","[(0, 1)]","[(2, 1), (2, 2)]",6\n', encoding="utf-8")
    backend = FakeBackend(lambda task: answer(good, ("true", "any")) if task.meta["fixup"]
                          else answer(("closer", "right")))
    monkeypatch.setattr(run_symbolic, "make_backend", lambda config: backend)
    cfg = load_config(f"port_ts_history_{arm}", [
        f"domain.dataset={grids.as_posix()}", "run.train_sets=[[0, 1]]", "run.workers=2", "planner.max_rounds=2",
        "planner.chains=2", "planner.repair=3", "planner.repair_tries=10"])
    run_dir = tmp_path / "run"
    run_symbolic.run(cfg, str(run_dir))
    record = json.loads((run_dir / "outputs" / "sample_000.json").read_text(encoding="utf-8"))
    assert all("closer" in it["invalid_answers"][0] for it in record["iterations"])
    assert record["final_rules"] and record["pick"]["candidates"]
    resolved = json.loads((run_dir / "determinized.json").read_text(encoding="utf-8"))["0"]["rules"]
    names = " ".join(condition for condition, _ in resolved)
    assert resolved and not any(f in names for f in cfg.rules.hidden_features)
