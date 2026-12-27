# Revision runs: results on the validation targets

Two things were asked for: the ablation without the hand-built features, and the wall-clock time of generating the seed
library. Both ran on one desktop, not on Fir (closed 23 December to 5 January): Xeon w5-2555X, 14 cores. **The sealed
test targets have not been checked.**

## 1. Without the vocabulary

`port_ts_history` (grids) and `port_fam_history` (families) with every feature hidden, 3 repeats each; model, budgets,
training sets, repair and pick unchanged.

- **With coordinates** (`_novocab_xy`): `x`, `y`, the named constants (`N`, `G1R`, ...), goal flags, obstacle phase.
- **Without coordinates** (`_novocab`): goal flags and obstacle phase only.

Certified coverage of the frozen lists on the validation targets (grids: 8 per list; families: the 20 of the list's own
family), with the corrections of section 3:

| | Full system (stored) | With coordinates | Without coordinates | DT-raw (stored) |
|---|---|---|---|---|
| Grids | 92.7% (89/96) | 10.4% (10/96) | 1.0% (1/96) | 0% (0/40) |
| by repeat | 30, 28, 31 of 32 | 3, 3, 4 of 32 | 0, 0, 1 of 32 | |
| Families | 87.2% (157/180) | 16.7% (30/180) | 0% (0/180) | 0% (0/60) |
| by repeat | 50, 54, 53 of 60 | 11, 12, 7 of 60 | 0, 0, 0 of 60 | |

- Most of the coverage comes from the features. With coordinates the loop still certifies more than DT-raw; without
  them, one check in 276.
- All 30 certified family checks are lists of the third family (30 of 60 there, none of 120 on the other two).
- The permissive lists certify the same counts in all four new cells.

How the runs went:

| | Training sets solved | Rounds | Re-asked after an invalid first answer | Rounds lost to PRISM's 900 s limit |
|---|---|---|---|---|
| Grids, full system | 9 of 12 | 669 | 0% | 0 |
| Grids, with coordinates | 4 of 12 | 672 | 3% | 0 |
| Grids, without | 0 of 12 | 672 | 20% | 22 (3.3%) |
| Families, full system | 9 of 9 | 327 | 0.3% | 0 |
| Families, with coordinates | 3 of 9 | 371 | 17% | 0 |
| Families, without | 0 of 9 | 378 | 53% | 0 |

## 2. Wall clock of the seed library

`port_fam_history`, one repeat, alone on the machine: **761 s**.

| Chains (18, 4 at once) | Pick and repair | Fixing the action order |
|---|---|---|
| 431 s | 230 s | 100 s |

- One run, so no spread. The new lists are a fresh sample; only the time is meant to be used.
- **The stored `total_time` is not wall clock.** It adds up chains that ran side by side and leaves out the pick and the
  repair: 1655 s for this same run, 1820 s for the stored one. `viz/paper_results.py` labels it wall time (P4 and the
  generation cost per list). The long sequences' `generation_seconds` is elapsed time.

## 3. PRISM's linear programming is unreliable on weak lists

`src/recertify.py` takes linear programming's answer where interval iteration does not converge. Under weak lists the
agent can circle for a very long time before it leaves, and PRISM's linear programming then returns probabilities that
are off by up to 1. `cluster/checks/accurate_verdicts.py` solves every validation check again with an elimination that
never subtracts (`out/cluster/accurate_verdicts.csv`):

| Runs | PRISM's solver | Checks | Largest difference | Wrong verdicts |
|---|---|---|---|---|
| New | interval iteration | 764 | 5e-10 | 0 |
| New | linear programming | 1778 | 1.0 | 6 |
| Full system (stored) | interval iteration | 1129 | 5e-10 | 0 |
| Full system (stored) | linear programming | 143 | 2e-4 | 0 |

- The 6 are three checks, each in its frozen and permissive list: two grid checks without coordinates, certified by PRISM
  (0.990 and 0.999), fail (0.0007 and 0.013; repeated squaring of the chain gives the same values to 1e-15); one family
  check with coordinates, failed by PRISM, passes. The `transfer_exact_*.csv` files hold PRISM's verdicts, uncorrected.
- **Not checked again:** the stored baselines and the stored sealed checks. In the committed result files, 700 of 9245
  certified checks rest on linear programming, and so do about half of DT-raw's verdicts. Lists as strong as the full
  system's showed no problem.
- The loop's own solver (Gauss-Seidel) also stops early on such chains, so the feedback under weak lists was sometimes
  inaccurate. "Training sets solved" above is PRISM's verdict.

## 4. Changes to the code the paper uses

- **Fast checker** (`core/checker.py`): on the same slow chains, policy iteration could go round for ever and end the run
  with an error. It now stops at ties and otherwise solves again accurately. Only cases that ended in the error take the
  new path, so no stored value changes.
- **Prompts:** no feature wording when a run hides every feature. The prompts of all other conditions are unchanged.

Two runs hit that error after their last LLM answer: families with coordinates, repeat 3, and grids without coordinates,
repeat 1. Both were finished by replaying their recorded answers, each to the identical prompt, with the lost rounds lost
again. Their `wall.json` has no total time and says so, and their `total_time` leaves out the model's time.

## 5. Limits

- The 22 lost rounds depend on this machine's speed.
- Times of the 12 ablation runs are not comparable with each other: they shared the machine.
- In the coordinate arm, repair adds only goal flags and phases, never coordinates.
- `git_commit` in `wall.json` and the job records is the branch's tip when the run ended, not when it started.
