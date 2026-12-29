# Revision runs: results

Two things were asked for: the ablation without the hand-built features, and the wall-clock time of generating the seed
library. Both ran on one desktop, not on Fir (closed 23 December to 5 January): Xeon w5-2555X, 14 cores. The sealed test
targets were checked once, after the validation results were committed.

## 1. Without the vocabulary

`port_ts_history` (grids) and `port_fam_history` (families) with every feature hidden, 3 repeats each; model, budgets,
training sets, repair and pick unchanged.

- **With coordinates** (`_novocab_xy`): `x`, `y`, the named constants (`N`, `G1R`, ...), goal flags, obstacle phase.
- **Without coordinates** (`_novocab`): goal flags and obstacle phase only.

Certified coverage of the frozen lists, with the corrections of section 3 (except DT-raw, which was not checked again).

**Validation targets** (grids: 8 per list; families: the 20 of the list's own family):

| | Full system (stored) | With coordinates | Without coordinates | DT-raw (stored) |
|---|---|---|---|---|
| Grids | 92.7% (89/96) | 10.4% (10/96) | 1.0% (1/96) | 0% (0/40) |
| by repeat | 30, 28, 31 of 32 | 3, 3, 4 of 32 | 0, 0, 1 of 32 | |
| Families | 87.2% (157/180) | 16.7% (30/180) | 0% (0/180) | 0% (0/60) |
| by repeat | 50, 54, 53 of 60 | 11, 12, 7 of 60 | 0, 0, 0 of 60 | |

**Sealed test targets** (grids: 42 per list; families: the 24 of the list's own family):

| | Full system (stored) | With coordinates | Without coordinates | DT-raw (stored) |
|---|---|---|---|---|
| Grids | 91.3% (460/504) | 13.9% (70/504) | 2.2% (11/504) | 1.2% (2/168) |
| by repeat | 153, 149, 158 of 168 | 21, 25, 24 of 168 | 5, 5, 1 of 168 | |
| Families | 89.4% (193/216) | 18.1% (39/216) | 0% (0/216) | 0% (0/72) |
| by repeat | 63, 66, 64 of 72 | 18, 16, 5 of 72 | 0, 0, 0 of 72 | |

- Most of the coverage comes from the features, on both sets of targets. Without coordinates almost nothing is certified.
- With coordinates the loop certifies more than DT-raw's stored verdicts. More than half of DT-raw's sealed verdicts rest
  on the linear programming of section 3, so its numbers could move.
- All certified family checks are lists of the third family: 30 of 60 on validation, 39 of 72 sealed, none on the other two.
- The permissive lists certify the same counts in all new cells.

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
are off by up to 1. `cluster/checks/accurate_verdicts.py` solves every check of the new runs and of the full system's
frozen and permissive lists again with an elimination that never subtracts (`out/cluster/accurate_verdicts.csv`, and
`accurate_verdicts_sealed.csv` with `--sealed`):

| Targets | Runs | PRISM's solver | Checks | Largest difference | Wrong verdicts |
|---|---|---|---|---|---|
| Validation | New | interval iteration | 764 | 5e-10 | 0 |
| Validation | New | linear programming | 1778 | 1.0 | 6 |
| Validation | Full system (stored) | interval iteration | 1129 | 5e-10 | 0 |
| Validation | Full system (stored) | linear programming | 143 | 2e-4 | 0 |
| Sealed | New | interval iteration | 873 | 5e-10 | 0 |
| Sealed | New | linear programming | 1906 | 1.0 | 64 |
| Sealed | New | none (both ran out) | 101 | | 5 pass |
| Sealed | Full system (stored) | interval iteration | 1302 | 5e-10 | 0 |
| Sealed | Full system (stored) | linear programming | 138 | 0.64 | 1 |

- The 6 on validation are three checks, each in its frozen and permissive list: two grid checks without coordinates,
  certified by PRISM, fail; one family check with coordinates, failed by PRISM, passes.
- PRISM's verdicts on the sealed targets, frozen lists: grids without coordinates 21 (here 11), grids with coordinates 67
  (70), families with coordinates 31 (39), full system on grids 459 (460). It errs both ways: 17 checks it certified fail,
  and 16 it failed pass.
- **One stored verdict of the paper's full system is wrong:** grids, repeat 2, the frozen list of training set 3 (from 0), sealed target 6. PRISM
  gives 0.36 for reaching the second goal and fails it; the value is 0.99994 and it passes.
- All 36 changed sealed verdicts of frozen lists were confirmed by a second method, squaring the list's Markov chain
  until it is absorbed: the two agree to 5e-14.
- The `transfer_exact_*.csv` and `transfer_sealed_*.csv` files hold PRISM's verdicts, uncorrected.
- **Not checked again:** the stored baselines, and the full system's lists before repair and from one shot. DT-raw's trees
  were not saved, so they would have to be fitted again first; linear programming gave 76 of its 168 sealed grid verdicts
  and 50 of its 72 on families.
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
