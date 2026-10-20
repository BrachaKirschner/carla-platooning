# Phase 6 — Evaluation Pipeline and Ablation Study

**Status: complete and validated.** 313 automated tests pass; `verify_all.py`
reproduces 35/35 quantitative claims. Every scenario from Phases 1–5 still
passes unchanged.

This is where the debt built up over five phases is collected. Every earlier
phase retained at least one component *specifically* as a control condition —
the ground-truth estimator, the fixed-mode planner, the pass-through governor,
the constant-distance spacing policy, the PID controller. None was a
development shortcut; each exists so that the contribution of the thing that
replaced it can be **measured rather than asserted**. Phase 6 measures them.

---

## 1. Scope

| Deliverable | Module |
|---|---|
| Statistics | `analysis/statistics.py` — t-intervals, bootstrap, paired comparison |
| Experiment runner | `analysis/experiment.py` — condition grids over seeded repetitions |
| Ablation study | `scripts/run_ablations.py` — five studies |
| Baseline scenario | `configs/scenarios/phase6_ablation_base.yaml` |
| Test suite | `tests/test_phase6_evaluation.py` — 29 tests |

No control-stack code changed in this phase. Every ablation axis was already a
first-class config value, which is exactly why they were built that way.

---

## 2. Decisions and rationale

### 2.1 The statistics were validated before anything was concluded with them

**Student's t, not the normal approximation.** Measured over 3000 synthetic
samples at n=5: the t-interval achieves **94.6%** coverage against a nominal
95%, while the normal approximation achieves **87.1%**. The t critical value at
4 degrees of freedom is 2.776 against 1.960 — a 42% wider interval. Using the
normal approximation would have overstated every result in this phase.

**Bootstrap for peaks, with its shortfall stated.** Peak gap error and peak
jerk are extreme-value statistics: skewed, bounded, and not normally
distributed, so a t-interval around their mean is not meaningful. They get a
percentile bootstrap. That bootstrap is **not exact at small n** — measured
against Gumbel-distributed peaks at n=8 its coverage is **87.8%**. The
shortfall is printed at the end of every ablation run rather than left for the
reader to discover.

### 2.2 Conditions share seeds, so comparisons are paired

Repetition *r* of every condition uses the same derived seed: the same leader
profile, the same sensor-noise sequence, the same channel losses. Between-seed
variance in this system is larger than most of the effects being measured, and
it cancels exactly under pairing. This is why
:class:`~platoon.utils.seeding.SeedManager` was built in Phase 0 to derive
per-repetition seeds rather than per-run ones.

`test_pairing_removes_between_seed_variance` demonstrates the difference
directly: a 0.5 shift under a shared σ=10 seed effect is detected when paired
and invisible when not.

### 2.3 Effect sizes alongside intervals

A difference can be statistically detectable and practically irrelevant. The
planner ablation is the clearest case in this project: the FSM improves peak
spacing error by **0.0003 m** with a *large* effect size (d = 1.43) and a
95% interval excluding zero. It is a real, reproducible, statistically
significant difference of three tenths of a millimetre. Reporting only the
p-value would present that as a finding.

### 2.4 Direction-ambiguous metrics get no verdict

`safety_interventions` is the treatment in the governor ablation and a damning
outcome in the spacing ablation. The same number means opposite things
depending on the study, so the script reports it descriptively and leaves the
reading to the analyst. `min_gap` is the same: larger is safer in cruise,
but in a braking event it partly reflects how early the platoon reacted.

### 2.5 Failures are recorded, not fatal

A 200-run sweep must not be lost to one bad seed. A run that raises is captured
with its traceback; the sweep continues; the failure rate is reported per study.
An *invalid condition* is distinguished from a *failed run*, because the former
will fail for every repetition and is a specification error rather than a
result.

---

## 3. Defects found and fixed

### 3.1 Repetitions were measuring nothing

The first ablation run reported confidence intervals of **±0.000**. The Phase 2
determinism fix had seeded radar noise from the vehicle's *role name* alone —
correct for making runs reproducible across processes, but it meant every
repetition of an experiment drew an identical noise sequence. The repetitions
were replicating the deterministic part of the system and nothing else.

Fixed by seeding from role **and** the run's derived seed, carried through the
`noise_seed` blueprint attribute that CARLA sensors already expose. Verified by
`test_repetitions_draw_different_sensor_noise`, which asserts both that
different master seeds diverge and that the same seed still reproduces exactly.

This is a good illustration of a fix creating a defect elsewhere: the Phase 2
change was right, and its consequence three phases later was invisible until a
statistic made it visible.

### 3.2 The spacing study varied two axes at once

The constant-distance arm set both `spacing.policy` and `spacing.fixed_gap_m`
while the other set only the policy, so the comparison was not attributable.
`fixed_gap_m` moved into the base configuration — it is what makes the two
policies comparable at the cruise operating point, and it is inert for the
time-headway arm. Caught by `test_every_ablation_reverts_exactly_one_axis`,
which is the test that exists for precisely this.

### 3.3 The governor ablation measured nothing

On the benign leader step both arms were byte-identical: the governor never
triggers, so an ablation of it has no signal. Moved to a hard braking event —
the only regime in which an emergency governor has anything to contribute —
where it fires 262 times per run.

### 3.4 The string-stability test had too little data

Not a Phase 6 component, but surfaced by the seeding change. At 2400 ticks
(~6 excitation periods) the measured error gain read **1.001**; at 3200 ticks
(~8 periods) the same configuration reads **0.973**. That is the difference
between "string stable" and "not", from estimator noise alone. The test now
uses enough periods, and the sensitivity is documented in the helper.

### 3.5 A verification claim stopped being checked, silently

Making `safety_interventions` a descriptive metric (§2.4) changed the wording
of its verdict line — and `verify_all.py` was matching that line with a regular
expression. The claim simply stopped being checked: the ledger total fell from
34 to 33 with nothing failing and nothing reported.

Scraping formatted output for verification is the defect, not the regex. The
ablation claims are now read from the script's JSON output, which cannot change
wording, and a further claim asserts that every ablation run completed — so a
silently failing arm cannot be reported as a result either.

### 3.6 Cohen's d blew up on vanishing spread

A constant paired difference gives a standard deviation that is not exactly
zero in floating point, so `d` came out at order 1e15 and read as a real
number. Now guarded: a spread negligible relative to the difference yields
`inf` and the effect is labelled `undefined`.

---

## 4. Results

Baseline: 4 vehicles, fused estimation, CACC (kff=0.55), constant time headway,
tactical FSM, TTC governor. Leader steps 80 → 60 km/h at t=25 s. Five
repetitions per condition, paired across arms. Zero run failures in every study.

A leader *step* is used rather than steady cruise deliberately: at constant
speed nearly every condition performs identically, so a disturbance is needed
for the comparison to have any resolution.

### 4.1 Perception — what does measurement cost?

| metric | ground truth | radar | radar + V2V |
|---|---|---|---|
| mean \|gap error\| (m) | 0.2221 | 0.2944 ± 0.042 | 0.2944 ± 0.042 |
| peak \|gap error\| (m) | 2.4964 | 2.6477 ± 0.049 | 2.6477 ± 0.049 |
| gap estimate RMS (m) | 0.0000 | 0.0281 ± 0.002 | 0.0281 ± 0.002 |
| peak comfort jerk (m/s³) | 0.5607 | 0.5954 ± 0.018 | 0.5954 ± 0.018 |

Perception costs **+0.072 m** of mean spacing error (d = 2.13) and **+0.15 m**
of peak (d = 2.40) — small in absolute terms, unambiguous statistically.

**The radar and radar+V2V arms are identical.** This is not a bug and it is the
most interesting result in the study: with the feedforward disabled, V2V
contributes *nothing* to the spacing estimate. That is exactly what PHASE3 §2.1
argued when it kept the gap radar-derived and refused to compute it by
differencing two GNSS fixes. **V2V's entire value is in the feedforward**, which
the next study measures.

### 4.2 Feedforward — what does CACC buy?

| metric | ACC (kff=0) | CACC (kff=0.55) | paired difference |
|---|---|---|---|
| mean \|gap error\| (m) | 0.2944 | **0.0979** | −0.197 [−0.239, −0.154], d = 5.74 |
| peak \|gap error\| (m) | 2.6477 | **0.6269** | −2.021 [−2.103, −1.939], d = 30.55 |
| min gap (m) | 15.80 | 17.56 | descriptive |
| peak comfort jerk (m/s³) | 0.5954 | 0.7938 | +0.198 [0.169, 0.228], d = 8.36 |

A **4.2× reduction in peak spacing error**, at a measurable cost in ride
smoothness — the trade-off PHASE4 §3.2 identified when the feedforward was
found to propagate acceleration ripple down the string. Both effects are large
and both are reported.

### 4.3 Spacing policy — the Phase 0 baseline finally earns its keep

| metric | constant distance | constant time headway |
|---|---|---|
| mean \|gap error\| (m) | 49.92 ± 0.671 | **0.0979** |
| peak \|gap error\| (m) | 117.75 ± 0.096 | **0.6269** |
| min gap (m) | 3.00 ± 2.762 | 17.56 |
| safety interventions | **310.2 ± 45.2** | **0.0** |
| peak deceleration (m/s²) | 7.72 | 1.82 |

The constant-distance policy has been carried since Phase 0 as the
string-unstable baseline, on the theoretical grounds that it cannot be
stabilised by local feedback. Measured, it produces **310 safety-governor
interventions per run**, a minimum gap of 3.0 m, and a peak spacing error of
118 m. The platoon survives only because the governor holds it together.

This is the strongest result in the study and it justifies four phases of
carrying a condition nobody would ever run in production.

### 4.4 Planner — significance without relevance

| metric | fixed mode | FSM | paired difference |
|---|---|---|---|
| peak \|gap error\| (m) | 0.6272 | 0.6269 | −0.0003, d = 1.43, **significant** |

Everything else: no detectable difference. On a benign leader step the FSM
never leaves `PLATOON_FOLLOW`, so it *should* behave identically — and it does,
to within three tenths of a millimetre. The difference is statistically
significant with a large effect size and is practically meaningless, which is
why §2.3 reports effect sizes and magnitudes together.

**The FSM's contribution is not visible in this scenario by construction.** It
is measured in the Phase 5 cut-in and emergency-braking scenarios, where the
fixed-mode planner has no `CUTIN_RESPONSE` state at all. A fair ablation of the
FSM needs those scenarios, and the Phase 5 report is where that evidence lives.

### 4.5 Governor — under hard braking

| metric | no governor | TTC governor |
|---|---|---|
| min gap (m) | 2.63 ± 0.732 | 3.07 ± 0.847 |
| safety interventions | 0.0 | 261.8 ± 41.5 |
| gap estimate RMS (m) | 21.49 ± 0.957 | **11.83 ± 2.170** |
| peak deceleration (m/s²) | 7.263 | 7.328 |

The governor roughly **halves the gap-estimation error** (−9.66 m, d = 5.70) —
not because it improves the estimator, but because it keeps the platoon in a
regime where the target stays tracked. Minimum gap improves 2.63 → 3.07 m,
though the interval is wide and the difference is not statistically resolved at
n=5; a firmer conclusion needs more repetitions.

---

## 5. Known limitations

- **Real CARLA remains untested.** All validation is against the in-memory fake.
  Every number in §4 describes the offline vehicle model.
- **n=5.** Adequate for the large effects reported here, thin for the marginal
  ones — the governor's minimum-gap improvement in particular. The bootstrap
  under-coverage (§2.1) compounds this for peaks.
- **One scenario per study.** Each ablation runs on a single disturbance. The
  planner study shows why that matters: a component invisible on one scenario
  can be decisive on another.
- **No sweep over the continuous axes.** Headway, `kff` and link quality are
  swept in Phases 3–4 by dedicated scripts, not by this harness. Unifying them
  would be a natural extension.
- **Wall-clock cost.** The full study is 125 runs and takes several minutes
  offline; against a real simulator it would be hours. The runner is serial by
  design — parallelism would complicate the determinism guarantee — so a large
  sweep is an overnight job.

---

## 6. The project as a whole

Seven phases, 313 tests, 35 independently reproducible claims, and a headline
result — the CACC feedforward converts a string-**unstable** platoon (error
gain 1.048) into a string-**stable** one (0.973) across the tested excitation
band — that is measured rather than asserted, with the baseline it is measured
against having been carried deliberately since Phase 0 for that purpose.

What remains before this could be called finished rather than complete:
validation against a real CARLA build, which every phase report flags, and
which no amount of offline work can substitute for.
