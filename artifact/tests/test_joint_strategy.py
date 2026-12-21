"""Rebuilding a joint strategy from PRISM's multi-objective export (src/core/joint_strategy.py), on hand-written export
files: the action weights, stops in an end component, the memory a stop adds, and the chain the strategy induces."""
import numpy as np
import pytest

from core import joint_strategy as js

# Model variable x, automaton variable _da. Product states:
#   0 (x=0): a -> 1, b -> 2
#   1 (x=1): stay -> 1, leave -> 2, flip -> 3
#   2 (x=2): loop -> 2
#   3 (x=1, other automaton state): back -> 1
STATES = ["(x,_da)", "0:(0,0)", "1:(1,0)", "2:(2,0)", "3:(1,1)"]
TRANS = ["4 7 7", "0 0 1 1 a", "0 1 2 1 b", "1 0 1 1 stay", "1 1 2 1 leave", "1 2 3 1 flip", "2 0 2 1 loop",
         "3 0 1 1 back"]


def write(tmp_path, adv_rows):
    (tmp_path / "prod.sta").write_text("\n".join(STATES) + "\n")
    (tmp_path / "prod.tra").write_text("\n".join(TRANS) + "\n")
    (tmp_path / "adv.tra").write_text("\n".join(["4 ?"] + adv_rows) + "\n")
    return js.read_product(str(tmp_path))


@pytest.mark.parametrize("sign", [1, -1])
def test_weights_keep_stops_and_survive_a_flipped_sign(tmp_path, sign):
    """Every exported value shares the solution's sign, so normalizing absolute values recovers the weights, stops
    included."""
    write(tmp_path, [f"0 1 {sign * 1.0} a", f"1 2 {sign * 0.25} leave", f"1 1 {sign * 0.75} _ec"])
    weights = js.read_strategy(str(tmp_path))
    assert weights[0] == {"a": 1.0}
    assert weights[1] == pytest.approx({"leave": 0.25, js.EC: 0.75})


def test_strategy_switches_to_its_end_component_after_a_stop(tmp_path):
    """Without groups, states 1 and 3 form one end component, and 2's self-loop another. Grouped by the automaton's
    state, `flip` and `back` leave the group, so only `stay` keeps state 1 in its end component, and a stop in 1 plays
    `stay` from then on."""
    variables, states, choices = write(tmp_path, ["0 1 1.0 a", "1 2 0.25 leave", "1 1 0.75 _ec"])
    assert js.end_components(choices, 4) == {1: ["flip", "stay"], 2: ["loop"], 3: ["back"]}
    automata = [(s[1],) for s in states]
    assert js.end_components(choices, 4, automata) == {1: ["stay"], 2: ["loop"]}

    strategy = js.build_strategy(["x"], variables, states, choices, js.read_strategy(str(tmp_path)), 0)
    size = strategy.size
    assert strategy.choice[0] == {("a", False): 1.0}
    assert strategy.choice[1] == pytest.approx({("leave", False): 0.25, ("stay", True): 0.75})
    assert strategy.choice[1 + size] == {("stay", True): 1.0}
    assert strategy.choice[2] == {("loop", False): 1.0}          # no weight left: every available action
    assert 3 not in strategy.choice                              # `flip` is never played
    assert strategy.distribution(1) == pytest.approx({"leave": 0.25, "stay": 0.75})
    assert strategy.next(1, ("stay", True), (1,)) == 1 + size
    assert strategy.next(0, ("a", False), (1,)) == 1
    assert strategy.act(1 + size, np.random.default_rng(0)) == ("stay", True)


def test_chain_tracks_the_stop(tmp_path):
    variables, states, choices = write(tmp_path, ["0 1 1.0 a", "1 2 0.25 leave", "1 1 0.75 _ec"])
    strategy = js.build_strategy(["x"], variables, states, choices, js.read_strategy(str(tmp_path)), 0)
    tra, lab = js.write_chain(strategy, choices, {(1,): {"one"}}, ["one"], str(tmp_path))
    lines = open(tra).read().split("\n")
    order = sorted(strategy.choice)                 # memory values 0, 1, 2, 1 + size
    number = {m: n for n, m in enumerate(order)}
    rows = {(int(i), int(j)): float(p) for i, _, j, p in (line.split() for line in lines[1:] if line)}
    assert lines[0] == f"{len(order)} {len(order)} {len(rows)}"
    stopped = number[1 + strategy.size]
    assert rows == pytest.approx({(number[0], number[1]): 1.0, (number[1], number[2]): 0.25,
                                  (number[1], stopped): 0.75, (number[2], number[2]): 1.0, (stopped, stopped): 1.0})
    labels = open(lab).read().split("\n")
    assert labels[0] == '0="init" 1="deadlock" 2="one"'
    assert f"{number[0]}: 0" in labels and f"{number[1]}: 2" in labels and f"{stopped}: 2" in labels


def test_a_stop_outside_every_end_component_is_refused(tmp_path):
    variables, states, choices = write(tmp_path, ["0 1 0.5 a", "0 0 0.5 _ec"])
    with pytest.raises(js.PrismError, match="outside every end component"):
        js.build_strategy(["x"], variables, states, choices, js.read_strategy(str(tmp_path)), 0)


def test_tightened_thresholds_move_to_the_passing_side():
    at_least = js.Requirement(name="g", formula='F "g"', threshold=0.8)
    at_most = js.Requirement(name="c", formula='F "crash"', threshold=0.5, bound="<=")
    assert js.joint_query([at_least, at_most], 0.01) == 'multi(P>=0.81 [ F "g" ], P<=0.49 [ F "crash" ])'
