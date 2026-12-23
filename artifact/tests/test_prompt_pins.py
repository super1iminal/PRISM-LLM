"""The prompts of the paper's gridworld conditions, pinned to the stored runs: one chain of a run is replayed with the
answers it got, and every prompt must have the logged one's lines. Guards the stored runs against prompt changes meant
for other conditions. Lines are compared in any order: failure states with equal shares of runs are listed in an order
that depends on the machine's rounding."""
import json
import logging
import shutil
from pathlib import Path

import pytest

from config import load_config
from core.domain import load_domain
from core.planner import SymbolicPlanner
from core.training import chains, training_sets
from fakes import FakeBackend
from settings import RESULTS_PATH

needs_prism = pytest.mark.skipif(not shutil.which("prism"), reason="PRISM not on PATH")


def logged(condition, unit, rounds):
    """The first `rounds` exchanges of `unit` (a training set's chain) in the condition's first stored run:
    [(prompt, answer)]."""
    log = sorted(Path(RESULTS_PATH, "core", condition).glob("seed_*/llm_tasks.jsonl"))[0]
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["task"]["meta"]["instance"] == unit][:rounds]
    return [(r["task"]["messages"][-1]["content"], r["result"]["text"]) for r in rows]


@needs_prism
@pytest.mark.parametrize("condition", ["port_ts_history", "port_fam_history", "port_ts_noclose"])
def test_replaying_a_stored_chain_sends_the_logged_prompts(condition):
    exchanges = logged(condition, "set0.chain0", 3)
    assert len(exchanges) == 3 and "## Its exact worst-case results" in exchanges[1][0]
    cfg = load_config(condition, ["planner.max_rounds=3"])
    domain = load_domain(cfg.domain.name, cfg.domain.visible_extra)
    target = training_sets(domain.load_instances(cfg.domain.dataset), cfg.run.train_sets)[0]
    answers = iter([text for _, text in exchanges])
    llm = FakeBackend(lambda task: next(answers))
    SymbolicPlanner(domain, llm, cfg).solve(chains(target, cfg.planner.chains)[0], logging.getLogger("test_pins"))
    assert llm.prompts[0] == exchanges[0][0]
    for sent, (prompt, _) in zip(llm.prompts, exchanges, strict=True):
        assert sorted(sent.splitlines()) == sorted(prompt.splitlines())
