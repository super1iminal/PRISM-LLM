"""Synthesis of one strategy for several requirements at once, for an instance alone (the adaptation manager's
fallback on the grid worlds, src/sequential.py).

PRISM's multi-objective query with linear programming (`prism.multi_engine` sparse, `prism.multi_method` lp) decides
whether one strategy meets every threshold. With `-exportadv`, it also writes such a strategy as the Markov chain it
induces on the product of the model with one automaton per requirement, and `-exportprodstates` and `-exportprodtrans`
write the product's states and transitions (`PrismRunner.strategy_steps`). The strategy is randomized and has memory,
namely the automata's states, which follow from the observed run, so a controller can play it from the product
(`JointStrategy`).

The linear program may return a strategy that meets a threshold with no slack, which the certification rule cannot
tell apart from missing it, so we query thresholds tightened by `margin`. In a state of an accepting end component, the
strategy may also stop with some probability (`_ec` in PRISM's export), i.e., stay in that end component forever, which
meets the requirements whose automata accept there. We play a stop by switching, for the rest of the run, to the actions
that keep the run, and the automata's states, in the state's maximal end component, uniformly (`end_components`). This
switch is one more bit of memory. Elsewhere we play the exported action weights, normalized per state, and every
available action uniformly in a state where no weight remains, which the linear program's flow leaves unreached up to
rounding. We then certify the
chain this strategy induces, with the exact solvers and the certification rule used for every controller
(`core.verifier.exact_solvers`, `exact_verdict`). The manager deploys the strategy only if it is certified.
"""
import os
import re
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from core.domain import Requirement
from core.prism import PrismError, PrismRunner, PrismSteps, StateKey, _error_excerpt, _parse_states
from core.verifier import exact_band, exact_solvers, exact_verdict

EC = "_ec"      # PRISM's pseudo-action for staying in an end component


def tightened(req: Requirement, margin: float) -> str:
    """`req` as a bounded PRISM property whose threshold is moved `margin` to the passing side."""
    if req.reward is not None:
        raise ValueError("joint synthesis supports probability requirements only")
    threshold = min(1.0, req.threshold + margin) if req.maximize else max(0.0, req.threshold - margin)
    return f"P{req.bound}{threshold!r} [ {req.formula} ]"


def joint_query(reqs: List[Requirement], margin: float) -> str:
    return "multi(" + ", ".join(tightened(r, margin) for r in reqs) + ")"


Option = Tuple[str, bool]   # an action, and whether the run then stays in an end component (`JointStrategy`)


@dataclass
class JointStrategy:
    """A randomized strategy with memory, played on the product of the model with the requirements' automata.

    The memory is the current product state and whether the run has stopped, i.e., stays in an end component from now
    on. A memory value below `size` is a product state of a run that has not stopped, and `size` more marks a stopped
    run. `choice` gives the probability of each option there, an action and whether the run is stopped after it, and
    after the controller takes the action and observes the model's next state, `next` gives the next memory value.
    """
    variables: List[str]                                   # model variables, the order of each model state
    model_state: List[StateKey]                            # per product state: the model state it pairs with
    initial: int                                           # the product's initial state
    size: int                                              # number of product states
    choice: Dict[int, Dict[Option, float]]                 # memory -> option -> probability
    successors: Dict[Tuple[int, str], Dict[StateKey, int]] = field(default_factory=dict)  # see `next`

    def distribution(self, memory: int) -> Dict[str, float]:
        """The probability of each action in `memory`."""
        dist: Dict[str, float] = defaultdict(float)
        for (action, _), p in self.choice[memory].items():
            dist[action] += p
        return dict(dist)

    def act(self, memory: int, rng: np.random.Generator) -> Option:
        options, probs = zip(*self.choice[memory].items())
        return options[rng.choice(len(options), p=np.asarray(probs) / sum(probs))]

    def next(self, memory: int, option: Option, observed: StateKey) -> int:
        """The memory after taking `option` in `memory` and observing the model state `observed`. The automata are
        deterministic, so there is exactly one next product state."""
        action, stopped = option
        state = self.successors[(memory % self.size, action)][observed]
        return state + self.size if stopped else state


@dataclass
class JointSynthesis:
    outcome: str                         # certified | failed | inconclusive (certification), none | undecided (query)
    strategy: Optional[JointStrategy] = None
    solver: Optional[str] = None         # the weakest exact solver the certification needed
    worst: Dict[str, float] = field(default_factory=dict)    # requirement -> its probability under the strategy
    margin: Optional[float] = None       # smallest margin over the requirements
    states: int = 0                      # memory values the strategy reaches


def read_product(out_dir: str) -> Tuple[List[str], List[StateKey], Dict[int, Dict[str, List[Tuple[int, float]]]]]:
    """The product's variables, states and choices (state -> action -> successors) from PRISM's exports."""
    variables, states = _parse_states(os.path.join(out_dir, "prod.sta"))
    choices: Dict[int, Dict[str, List[Tuple[int, float]]]] = defaultdict(dict)
    with open(os.path.join(out_dir, "prod.tra"), encoding="utf-8") as f:
        f.readline()                                     # header: states choices transitions
        for line in f:
            parts = line.split()
            if len(parts) >= 4:
                action = parts[4] if len(parts) > 4 else str(parts[1])
                choices[int(parts[0])].setdefault(action, []).append((int(parts[2]), float(parts[3])))
    return variables, states, choices


def read_strategy(out_dir: str) -> Dict[int, Dict[str, float]]:
    """Per product state, the normalized weight of each action in PRISM's exported strategy, and of stopping (`EC`).

    Each exported row is the choice's weight times one successor's probability, divided by the state's total weight
    in the linear program's solution, and a stop is one row of its weight. Summing a choice's rows gives its weight up
    to that common factor, whose sign the solution's rounding can flip, so we normalize the absolute values per
    state."""
    weights: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    with open(os.path.join(out_dir, "adv.tra"), encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.split()
            if len(parts) >= 4:
                weights[int(parts[0])][parts[3]] += float(parts[2])
    strategy = {}
    for state, by_action in weights.items():
        positive = {a: abs(w) for a, w in by_action.items() if abs(w) > 0}
        total = sum(positive.values())
        if total > 0:
            strategy[state] = {a: w / total for a, w in positive.items()}
    return strategy


def end_components(choices: Dict[int, Dict[str, List[Tuple[int, float]]]], size: int,
                   group: Optional[List[tuple]] = None) -> Dict[int, List[str]]:
    """Per state in a maximal end component, the actions that keep the run in it.

    With `group`, only actions whose successors all share the state's group count, so each end component lies within
    one group. We pass the automata's states as the group, so that staying in the end component keeps the automata in
    the states they are in when the run stops."""
    actions: Dict[int, Dict[str, List[int]]] = {}
    for s, by_action in choices.items():
        kept = {a: [j for j, _ in succ] for a, succ in by_action.items()
                if group is None or all(group[j] == group[s] for j, _ in succ)}
        if kept:
            actions[s] = kept
    while True:
        rows, cols = [], []
        for s, by_action in actions.items():
            for succ in by_action.values():
                rows += [s] * len(succ)
                cols += succ
        graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(size, size))
        _, scc = connected_components(graph, directed=True, connection="strong")
        changed = False
        for s in list(actions):
            for a in [a for a, succ in actions[s].items()
                      if any(j not in actions or scc[j] != scc[s] for j in succ)]:
                del actions[s][a]
                changed = True
            if not actions[s]:
                del actions[s]
                changed = True
        if not changed:
            return {s: sorted(by_action) for s, by_action in actions.items()}


def build_strategy(model_variables: List[str], product_variables: List[str], product_states: List[StateKey],
                   choices: Dict[int, Dict[str, List[Tuple[int, float]]]], weights: Dict[int, Dict[str, float]],
                   initial: int) -> JointStrategy:
    """The strategy on the memory values it reaches from `initial` (module docstring)."""
    size = len(product_states)
    index = [product_variables.index(v) for v in model_variables]
    model_of = [tuple(s[i] for i in index) for s in product_states]
    stay: Dict[int, List[str]] = {}
    stops = [s for s, w in weights.items() if w.get(EC, 0) > 0]
    if stops:
        automata = [i for i, v in enumerate(product_variables) if v not in model_variables]
        stay = end_components(choices, size, [tuple(s[i] for i in automata) for s in product_states])
        if any(s not in stay for s in stops):
            stay = end_components(choices, size)
        missing = [s for s in stops if s not in stay]
        if missing:
            raise PrismError(f"PRISM's strategy stops in {len(missing)} states outside every end component")
    choice: Dict[int, Dict[Option, float]] = {}
    successors: Dict[Tuple[int, str], Dict[StateKey, int]] = {}
    seen, todo = {initial}, [initial]
    while todo:
        memory = todo.pop()
        state, stopped = memory % size, memory >= size
        available = choices.get(state, {})
        options: Dict[Option, float] = defaultdict(float)
        if stopped:
            for a in stay[state]:
                options[(a, True)] = 1.0 / len(stay[state])
        else:
            w = weights.get(state, {})
            for a, p in w.items():
                if a in available:
                    options[(a, False)] += p
            if w.get(EC, 0) > 0:
                for a in stay[state]:
                    options[(a, True)] += w[EC] / len(stay[state])
            if not options:
                for a in available:
                    options[(a, False)] = 1.0 / len(available)
        total = sum(options.values())
        choice[memory] = {o: p / total for o, p in options.items()}
        for action, after in choice[memory]:
            successors[(state, action)] = {model_of[j]: j for j, _ in available[action]}
            for j, _ in available[action]:
                nxt = j + size if after else j
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
    return JointStrategy(model_variables, model_of, initial, size, choice, successors)


def write_chain(strategy: JointStrategy, choices, labels_of: Dict[StateKey, set], label_names: List[str],
                out_dir: str) -> Tuple[str, str]:
    """The chain the strategy induces on its memory values, as an MDP with one choice per state (so that every exact
    solver applies), and its labels, in PRISM's explicit formats. Returns the two paths."""
    order = sorted(strategy.choice)
    number = {s: n for n, s in enumerate(order)}
    rows = []
    for m in order:
        out: Dict[int, float] = defaultdict(float)
        for (action, stopped), p_option in strategy.choice[m].items():
            for j, p in choices[m % strategy.size][action]:
                out[number[j + strategy.size if stopped else j]] += p_option * p
        rows += [(number[m], j, p) for j, p in sorted(out.items())]
    tra, lab = os.path.join(out_dir, "chain.tra"), os.path.join(out_dir, "chain.lab")
    with open(tra, "w", encoding="utf-8") as f:
        f.write(f"{len(order)} {len(order)} {len(rows)}\n")
        f.writelines(f"{i} 0 {j} {p!r}\n" for i, j, p in rows)
    names = ["init", "deadlock"] + [n for n in label_names if n not in ("init", "deadlock")]
    with open(lab, "w", encoding="utf-8") as f:
        f.write(" ".join(f'{k}="{n}"' for k, n in enumerate(names)) + "\n")
        for m in order:
            held = sorted(names.index(n) for n in labels_of.get(strategy.model_state[m % strategy.size], set())
                          if n in names[2:])
            held = ([0] if m == strategy.initial else []) + held
            if held:
                f.write(f"{number[m]}: " + " ".join(map(str, held)) + "\n")
    return tra, lab


def _results(stdout: str, count: int) -> List[Optional[float]]:
    """Per property, in order, its value, or None where PRISM reported an error (e.g. no convergence)."""
    blocks = re.split(r"^Model checking: ", stdout, flags=re.M)[1:]
    values = []
    for block in blocks[:count]:
        m = re.search(r"^Result: ([-0-9.eE]+)", block, re.M)
        values.append(float(m.group(1)) if m else None)
    return values + [None] * (count - len(values))


def certify_steps(runner: PrismRunner, cfg, reqs: List[Requirement], tra: str, lab: str) -> PrismSteps[
        Tuple[Dict[str, float], Dict[str, str]]]:
    """Each requirement's probability on the chain, by the exact solvers in turn (`exact_solvers`), and the solver
    that gave it."""
    worst, solver_of = {}, {}
    with tempfile.TemporaryDirectory(prefix="prism_") as tmp:
        for solver, args in exact_solvers(cfg):
            todo = [r for r in reqs if r.name not in worst]
            if not todo:
                break
            props = os.path.join(tmp, "props.props")
            with open(props, "w", encoding="utf-8") as f:
                f.writelines(f"{r.worst_op()}=? [ {r.formula} ];\n" for r in todo)
            cmd = [runner.prism_path, "-importtrans", tra, "-importlabels", lab, "-mdp", props, "-explicit",
                   "-javamaxmem", runner.java_max_mem, "-maxiters", str(cfg.exact_max_iters), *args]
            stdout = yield from runner._call(cmd)
            for r, value in zip(todo, _results(stdout, len(todo))):
                if value is not None:
                    worst[r.name], solver_of[r.name] = value, solver
    return worst, solver_of


def synthesize_joint_steps(runner: PrismRunner, cfg, model: str, reqs: List[Requirement],
                           margin: float) -> PrismSteps[JointSynthesis]:
    """Synthesize one strategy for all of `reqs` on `model` with thresholds tightened by `margin`, and certify it
    against the original thresholds (module docstring)."""
    with tempfile.TemporaryDirectory(prefix="joint_") as out_dir:
        answer, stdout = yield from runner.strategy_steps(model, joint_query(reqs, margin), out_dir)
        if answer is None:
            return JointSynthesis("undecided")
        if not answer:
            return JointSynthesis("none")
        m = re.search(r"Initial state index: (\d+)", stdout)
        if not m:
            raise PrismError("PRISM did not report the product's initial state:\n" + _error_excerpt(stdout))
        model_variables, model_states, labels = yield from runner.labels_steps(model)
        product_variables, product_states, choices = read_product(out_dir)
        strategy = build_strategy(model_variables, product_variables, product_states, choices,
                                  read_strategy(out_dir), int(m.group(1)))
        labels_of = dict(zip(model_states, labels))
        label_names = sorted({n for held in labels for n in held})
        tra, lab = write_chain(strategy, choices, labels_of, label_names, out_dir)
        worst, solver_of = yield from certify_steps(runner, cfg.prism, reqs, tra, lab)
    if len(worst) < len(reqs):
        return JointSynthesis("inconclusive", strategy, worst=worst, states=len(strategy.choice))
    margins = {r.name: r.margin(worst[r.name]) for r in reqs}
    verdicts = [exact_verdict({n: margins[n]}, solver_of[n], cfg.prism) for n in margins]
    outcome = ("certified" if all(v == "certified" for v in verdicts) else
               "failed" if "failed" in verdicts else "inconclusive")
    weakest = max(solver_of.values(), key=lambda s: exact_band(cfg.prism, s))
    return JointSynthesis(outcome, strategy, weakest, worst, min(margins.values()), len(strategy.choice))
