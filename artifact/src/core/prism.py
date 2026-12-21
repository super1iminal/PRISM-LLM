"""Run PRISM on an MDP and parse per-state results, reachable states and transitions."""
import locale
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence, Set, Tuple, TypeVar

from config import PrismConfig
from settings import get_prism_path

StateKey = Tuple  # valuation of all model variables, in PRISM's variable order


class PrismError(RuntimeError):
    pass


@dataclass
class Choice:
    action: Optional[str]
    successors: List[Tuple[int, float]]    # (state index, probability)


@dataclass
class PrismResult:
    variables: List[str]                          # model variable names (PRISM order)
    states: List[StateKey]                        # reachable states, indexed as PRISM does
    initial_values: List[float]                   # one per property: value in the initial state
    state_values: List[Optional[List[float]]]     # one per property: per-state values (printall filters)
    choices: List[List[Choice]] = field(default_factory=list)   # per state (only if transitions exported)
    initial_state: int = 0
    stdout: str = ""

    def index_of(self) -> Dict[StateKey, int]:
        return {s: i for i, s in enumerate(self.states)}

    @cached_property
    def positions(self) -> Dict[str, int]:
        """Variable name -> its position in every state tuple."""
        return {name: i for i, name in enumerate(self.variables)}


def _parse_value(text: str):
    if text == "true":
        return True
    if text == "false":
        return False
    return int(text)


def _parse_states(path: str) -> Tuple[List[str], List[StateKey]]:
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip()
        variables = header.strip("()").split(",") if header != "()" else []
        states = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            _, vals = line.split(":", 1)
            vals = vals.strip("()")
            states.append(tuple(_parse_value(v) for v in vals.split(",")) if vals else ())
    return variables, states


def _parse_transitions(path: str, num_states: int) -> List[List[Choice]]:
    choices: List[List[Choice]] = [[] for _ in range(num_states)]
    with open(path, encoding="utf-8") as f:
        f.readline()  # header: states choices transitions
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            s, c, t, p = int(parts[0]), int(parts[1]), int(parts[2]), float(parts[3])
            action = parts[4] if len(parts) > 4 else None
            while len(choices[s]) <= c:
                choices[s].append(Choice(action, []))
            choices[s][c].successors.append((t, p))
    return choices


def _parse_labels(path: str, num_states: int) -> List[Set[str]]:
    """Per state, the names of the labels that hold in it (PRISM's .lab format)."""
    labels: List[Set[str]] = [set() for _ in range(num_states)]
    with open(path, encoding="utf-8") as f:
        names = {int(k): v for k, v in re.findall(r'(\d+)="([^"]*)"', f.readline())}
        for line in f:
            if ":" in line:
                state, held = line.split(":", 1)
                labels[int(state)] = {names[int(k)] for k in held.split()}
    return labels


def _parse_initial_states(path: str) -> List[int]:
    with open(path, encoding="utf-8") as f:
        header = f.readline()
        init_label = next(int(k) for k, v in re.findall(r'(\d+)="([^"]*)"', header) if v == "init")
        return [int(line.split(":")[0]) for line in f
                if ":" in line and str(init_label) in line.split(":")[1].split()]


_SECTION_SPLIT = re.compile(r"^-{20,}\s*$", re.M)
_STATE_VALUE = re.compile(r"^(\d+):\((.*)\)=(\S+)\s*$")


def _parse_sections(stdout: str, num_properties: int, num_states: int):
    """Split stdout into one section per 'Model checking:' block and extract values."""
    sections = [s for s in _SECTION_SPLIT.split(stdout) if "Model checking:" in s]
    if len(sections) != num_properties:
        raise PrismError(f"expected {num_properties} results, PRISM reported {len(sections)}.\n"
                         + _error_excerpt(stdout))
    initial_values, state_values = [], []
    for section in sections:
        m = re.search(r"Value in the initial state: (\S+)", section) or re.search(r"^Result: (\S+)", section, re.M)
        if not m:
            raise PrismError("could not find a result in PRISM output:\n" + section[-2000:])
        initial_values.append(float(m.group(1)))
        if "Results (including zeros)" in section:
            values = [0.0] * num_states
            for line in section.splitlines():
                sm = _STATE_VALUE.match(line.strip())
                if sm:
                    values[int(sm.group(1))] = float(sm.group(3))
            state_values.append(values)
        else:
            state_values.append(None)
    return initial_values, state_values


def _error_excerpt(stdout: str) -> str:
    lines = [l for l in stdout.splitlines() if "Error" in l or "error" in l]
    return "\n".join(lines[:10]) or stdout[-2000:] or "PRISM produced no output"


@dataclass(frozen=True)
class PrismCall:
    """One PRISM process to run, yielded by the `*_steps` generators like an LLM task.

    Whoever drives the generator runs it and sends back PRISM's output (stdout and stderr together, as
    text), or throws `subprocess.TimeoutExpired` into the generator when it runs past `timeout` seconds.
    """
    cmd: Tuple[str, ...]
    timeout: float
    max_concurrent: Optional[int] = None    # machine-wide PRISM processes at once (`prism.max_concurrent`); None: no cap


# ---------------------------------------------------------------- machine-wide slots (`prism.max_concurrent`)

SLOT_DIR = Path(tempfile.gettempdir()) / "prism_slots"
SLOT_POLL_SECONDS = 0.2

if os.name == "nt":
    import msvcrt

    def _lock(f) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)   # raises OSError if another handle holds it

    def _unlock(f) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(f) -> None:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(f) -> None:
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


class Slot:
    """One of `n` slots for a PRISM process, shared by every process on the machine: a lock file in SLOT_DIR held with
    an OS file lock, which the OS releases when the holder exits, however it ends."""

    def __init__(self, file):
        self._file = file

    @classmethod
    def take(cls, n: int) -> Optional["Slot"]:
        """A free slot among the first `n`, or None if every one is held."""
        SLOT_DIR.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            f = open(SLOT_DIR / f"slot_{i}.lock", "a+b")
            try:
                _lock(f)
            except OSError:
                f.close()
                continue
            return cls(f)
        return None

    @classmethod
    def wait(cls, n: int) -> "Slot":
        """A slot among the first `n`, once one is free."""
        while (slot := cls.take(n)) is None:
            time.sleep(SLOT_POLL_SECONDS)
        return slot

    def release(self) -> None:
        if not self._file.closed:
            _unlock(self._file)
            self._file.close()


T = TypeVar("T")
PrismSteps = Generator[PrismCall, str, T]


class PrismRunner:
    """Thin wrapper around the PRISM command line (explicit engine).

    `run_steps` and `check_steps` are generators: they yield each PRISM process to run as a `PrismCall`
    and are sent its output, so a scheduler can run many instances' PRISM processes at once from one
    thread. `run` and `check` run them to the end here, one process at a time.
    """

    def __init__(self, config: PrismConfig, extra_args: Sequence[str] = (), prism_path: Optional[str] = None):
        """`extra_args` are appended to every model-checking call (not to `check`)."""
        self.prism_path = prism_path or get_prism_path()
        self.extra_args = list(extra_args)
        self.java_max_mem = config.java_max_mem
        self.max_iters = config.max_iters
        self.timeout = config.timeout_s
        self.max_concurrent = config.max_concurrent
        self.multi_args = [f"-{config.multi_engine}"] + ([f"-{config.multi_method}"] if config.multi_method else [])
        self.method_args = [f"-{config.method}"] if config.method else []
        self.fallback_args = [[f"-{m}"] for m in config.fallback_methods] if config.method else []

    def check(self, model: str, prop: str) -> Optional[bool]:
        """`check_steps`, run here."""
        return run_now(self.check_steps(model, prop))

    def run(self, model: str, properties: Sequence[str], export_transitions: bool = False) -> PrismResult:
        """`run_steps`, run here."""
        return run_now(self.run_steps(model, properties, export_transitions))

    def check_steps(self, model: str, prop: str) -> PrismSteps[Optional[bool]]:
        """Decide one boolean property, e.g. a multi-objective achievability query `multi(...)`.

        Uses `prism.multi_engine` (sparse: the explicit engine has no multi-objective support) and
        `prism.multi_method` (lp: exact, where value iteration can fail on periodic chains). Returns None
        (undecided) when LP cannot handle the query.
        """
        with tempfile.TemporaryDirectory(prefix="prism_") as tmp:
            stdout = yield from self._call(self._command(*self._write_inputs(tmp, model, [prop]), self.multi_args))
        if "not currently supported with linear programming" in stdout:
            # e.g. step-bounded objectives (UUV's deadline). PRISM's value-iteration alternative is
            # approximate and wrongly answers "no" at tight thresholds, so report "undecided".
            return None
        m = re.search(r"^Result: (true|false)", stdout, re.M)
        if "Error:" in stdout or not m:
            raise PrismError(_error_excerpt(stdout))
        return m.group(1) == "true"

    def strategy_steps(self, model: str, prop: str, out_dir: str) -> PrismSteps[Tuple[Optional[bool], str]]:
        """`check_steps` for a multi-objective achievability query that also exports a strategy meeting it.

        With linear programming, PRISM writes into `out_dir` the chain that the strategy induces on the product of
        the model with the requirements' automata (`adv.tra`), and the product's states (`prod.sta`) and
        transitions (`prod.tra`). Returns the query's answer (None: undecided, as in `check_steps`) and PRISM's
        output, which holds the product's initial state ("Initial state index").
        """
        files = {name: os.path.join(out_dir, name) for name in ("adv.tra", "prod.sta", "prod.tra")}
        with tempfile.TemporaryDirectory(prefix="prism_") as tmp:
            cmd = self._command(*self._write_inputs(tmp, model, [prop]), self.multi_args)
            cmd += ["-exportadv", files["adv.tra"], "-exportprodstates", files["prod.sta"],
                    "-exportprodtrans", files["prod.tra"]]
            stdout = yield from self._call(cmd)
        if "not currently supported with linear programming" in stdout:
            return None, stdout
        m = re.search(r"^Result: (true|false)", stdout, re.M)
        if "Error:" in stdout or not m:
            raise PrismError(_error_excerpt(stdout))
        return m.group(1) == "true", stdout

    def labels_steps(self, model: str) -> PrismSteps[Tuple[List[str], List[StateKey], List[Set[str]]]]:
        """The reachable states of `model` (variable names and each state's values) and the labels that hold in each
        state, from PRISM's explicit engine."""
        with tempfile.TemporaryDirectory(prefix="prism_") as tmp:
            states_path, labels_path = os.path.join(tmp, "states.sta"), os.path.join(tmp, "labels.lab")
            cmd = self._command(*self._write_inputs(tmp, model, []), ["-explicit"])
            stdout = yield from self._call(cmd + ["-exportstates", states_path, "-exportlabels", labels_path])
            if "Error:" in stdout or not os.path.exists(labels_path):
                raise PrismError(_error_excerpt(stdout))
            variables, states = _parse_states(states_path)
            labels = _parse_labels(labels_path, len(states))
        return variables, states, labels

    def run_steps(self, model: str, properties: Sequence[str], export_transitions: bool = False) -> PrismSteps[PrismResult]:
        """Check `properties` (one per entry) on `model`.

        Properties wrapped in `filter(printall, ...)` also yield per-state values. The reachable
        states are always exported; transitions (with action labels) only if requested.
        """
        with tempfile.TemporaryDirectory(prefix="prism_") as tmp:
            states_path, trans_path, labels_path = (os.path.join(tmp, name)
                                                    for name in ("states.sta", "trans.tra", "labels.lab"))
            cmd = self._command(*self._write_inputs(tmp, model, properties), ["-explicit"])
            cmd += ["-exportstates", states_path, "-exportlabels", labels_path]
            if export_transitions:
                cmd += ["-exporttrans", trans_path]
            # Try the configured method, then the fallbacks, while PRISM reports non-convergence
            for method_args in [self.method_args] + self.fallback_args:
                stdout = yield from self._call(cmd + method_args + self.extra_args)
                if "did not converge" not in stdout:
                    break
            if "Error:" in stdout or not os.path.exists(states_path):
                raise PrismError(_error_excerpt(stdout))

            variables, states = _parse_states(states_path)
            initial_values, state_values = _parse_sections(stdout, len(properties), len(states))
            choices = _parse_transitions(trans_path, len(states)) if export_transitions else []
            initial = _parse_initial_states(labels_path)

        if len(initial) != 1:
            raise PrismError(f"models must have exactly one initial state (found {len(initial)})")
        return PrismResult(variables, states, initial_values, state_values, choices,
                           initial_state=initial[0], stdout=stdout)

    @staticmethod
    def _write_inputs(tmp: str, model: str, properties: Sequence[str]) -> Tuple[str, str]:
        """Write the model and the properties file into `tmp`; returns their paths."""
        model_path, props_path = os.path.join(tmp, "model.prism"), os.path.join(tmp, "props.props")
        with open(model_path, "w", encoding="utf-8") as f:
            f.write(model)
        with open(props_path, "w", encoding="utf-8") as f:
            f.write("\n".join(p.rstrip(";") + ";" for p in properties) + "\n")
        return model_path, props_path

    def _command(self, model_path: str, props_path: str, engine_args: Sequence[str]) -> List[str]:
        return [self.prism_path, model_path, props_path, *engine_args, "-javamaxmem", self.java_max_mem,
                "-maxiters", str(self.max_iters)]

    def _call(self, cmd: List[str]) -> PrismSteps[str]:
        """One PRISM process: yields it and returns its output. Its input files must outlive the yield."""
        return (yield PrismCall(tuple(cmd), self.timeout, self.max_concurrent))


# ---------------------------------------------------------------- running PRISM calls

def run_call(call: PrismCall) -> str:
    """Run `call` here once it has a slot, and wait for it: its output, or `subprocess.TimeoutExpired` after killing
    the whole process tree."""
    slot = Slot.wait(call.max_concurrent) if call.max_concurrent else None
    try:
        with subprocess.Popen(list(call.cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              start_new_session=os.name != "nt") as proc:
            try:
                return proc.communicate(timeout=call.timeout)[0]
            except subprocess.TimeoutExpired:
                _kill_tree(proc)
                proc.communicate()
                raise
    finally:
        if slot:
            slot.release()


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill `proc` and its children. Killing only the child leaves PRISM's JVM running (prism.bat on Windows
    starts it as a grandchild), and it keeps the output pipe open, so reading the output would block until it ends."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        os.killpg(proc.pid, signal.SIGKILL)


def send_output(steps: Generator, output_of: Callable[[], str]) -> Any:
    """Hand a generator waiting on a PRISM call the call's output (`output_of()`), or throw its
    `subprocess.TimeoutExpired` into it; return what the generator yields next."""
    try:
        output = output_of()
    except subprocess.TimeoutExpired as e:
        return steps.throw(e)
    return steps.send(output)


def run_calls(steps: Generator, item: Any) -> Any:
    """Run the generator's PRISM calls here, one at a time, starting from `item` (what it yielded last), until it
    yields something else (returned) or returns (StopIteration propagates)."""
    while isinstance(item, PrismCall):
        item = send_output(steps, lambda call=item: run_call(call))
    return item


def run_now(steps: PrismSteps[T]) -> T:
    """Drive a generator that only yields `PrismCall`s, running each with `run_call`; return its value."""
    try:
        item = run_calls(steps, next(steps))
    except StopIteration as done:
        return done.value
    raise TypeError(f"expected only PRISM calls, got {type(item).__name__}")


def _text_encoding() -> str:
    """The encoding `subprocess` uses for text=True, so both ways of running PRISM read the same text."""
    return "utf-8" if sys.flags.utf8_mode else locale.getencoding()


class PrismProcess:
    """A `PrismCall` running in the background without a thread: started as soon as it has a slot (at once if one is
    free, else at a later `done()`), checked with `done()`. Its timeout counts from the start.

    Output goes to a temporary file, not a pipe, so PRISM never blocks on a full pipe while nobody reads.
    """

    def __init__(self, call: PrismCall):
        self.call = call
        self._out = tempfile.TemporaryFile()
        self._proc: Optional[subprocess.Popen] = None
        self._slot: Optional[Slot] = None
        self._timed_out = False
        self._start()

    def _start(self) -> bool:
        """Start the process if it has not started and a slot is free; whether it has started."""
        if self._proc is None:
            if self.call.max_concurrent:
                self._slot = Slot.take(self.call.max_concurrent)
                if self._slot is None:
                    return False
            self._proc = subprocess.Popen(list(self.call.cmd), stdout=self._out, stderr=subprocess.STDOUT,
                                          start_new_session=os.name != "nt")
            self._deadline = time.monotonic() + self.call.timeout
        return True

    def _release(self) -> None:
        if self._slot is not None:
            self._slot.release()
            self._slot = None

    def done(self) -> bool:
        """Whether the process has exited, or has been killed for running past its timeout; False while it waits
        for a slot."""
        if self._timed_out:
            return True
        if not self._start():
            return False
        if self._proc.poll() is not None:
            self._release()
            return True
        if time.monotonic() > self._deadline:
            _kill_tree(self._proc)
            self._proc.wait()
            self._timed_out = True
            self._release()
            return True
        return False

    def output(self) -> str:
        """PRISM's output once `done()`, decoded like `run_call`'s; `subprocess.TimeoutExpired` if killed."""
        try:
            if self._timed_out:
                raise subprocess.TimeoutExpired(list(self.call.cmd), self.call.timeout)
            self._out.seek(0)
            data = self._out.read().decode(_text_encoding())
            return data.replace("\r\n", "\n").replace("\r", "\n")
        finally:
            self._out.close()

    def kill(self) -> None:
        """Stop the process if it still runs, wait for it to exit, and drop its output (and its slot)."""
        if self._proc is not None and self._proc.poll() is None:
            _kill_tree(self._proc)
            self._proc.wait()
        self._release()
        self._out.close()
