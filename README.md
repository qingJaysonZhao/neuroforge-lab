# TUF-E: Self-Learning Agent Framework

*A viability-driven self-learning agent framework: open hypothesis, pre-registered experiments, baselines reported honestly.*

## Table of Contents

- [What is TUF-E?](#what-is-tuf-e)
- [Honest status](#honest-status)
- [How TUF-E differs](#how-tuf-e-differs)
- [Core concepts](#core-concepts)
- [Quick start](#quick-start)
- [Built-in demo domains](#built-in-demo-domains)
- [Build your own domain](#build-your-own-domain)
- [Known limitations and the v1.1 pre-registration](#known-limitations-and-the-v11-pre-registration)
- [Sister project](#sister-project)
- [Installation](#installation)
- [Research background](#research-background)
- [License](#license)

## What is TUF-E?

TUF-E (Thermodynamic Universal Framework for Emergence) is a research framework for building self-learning agents on a different premise from reinforcement learning: instead of optimizing a reward function, the agent learns by maintaining its own viability under thermodynamic constraints. Knowledge exists as dissipative structures — alive only while actively maintained, gone when maintenance ceases.

## Honest status

> **This repository is a research framework with an open hypothesis — not a validated learner.**
>
> The theory (pivot three-layer ontology, dissipative knowledge, cross-observer consensus) and the code `DomainSpec` interface are the substantive contribution. The **bundled demo domains do NOT yet demonstrate that pivot-based learning beats simple baselines.** An external peer review (Oct 2026) ran the released code `TUFEAgent` against trivial controls and found:
>
> - **ArithmeticDomain**: the correct answer is *unobservable by design* (the target is never shown), so viability is capped near 1/3 by chance. A "always-add" control matches the agent.
> - **NKDomain**: the viability band `[0.3, 0.7]` is passed by *random* and *do-nothing* policies (~98%), so the high viability rate proves nothing about learning.
> - **IsingDomain**: the agent's viability is *below* a random-flip baseline — consensus currently hurts in this continuous domain.
> - The released engine's default path is effectively a **state-blind bandit** with a binary viability update; state-conditional pivot machinery exists but is off-by-default or a minority path.
> - "Phase transitions" counted in earlier notes are **Betti-number churn**, not validated topological reorganization.
>
> We are keeping this text public rather than quietly editing it away. See [Known limitations and the v1.1 pre-registration](#known-limitations-and-the-v11-pre-registration) and the pre-registered `v1.1` experiment that must make a state-dependent pivot learner beat *all* of: random, no-op, best-fixed-action, and a state-blind bandit — reported together, honestly, even if it loses.
>
> **Update (2026-12-07): v1.1 has run, and it lost.** Verdict **H-NOADV**: the state-dependent learner beat the best fixed action by 0.031, short of the pre-registered 0.10 margin. Numbers in [Known limitations](#known-limitations-and-the-v11-pre-registration).

## How TUF-E differs

| | Reinforcement Learning | LLMs | TUF-E |
|---|---|---|---|
| Learning signal | External reward scalar | Training data distribution | Viability (can I keep going?) |
| Knowledge | Policy/value function | Frozen probability distribution | Living dissipative structure |
| Structure | Fixed architecture | Fixed at inference | Self-organizing, phase transitions |
| Forgetting | Catastrophic or absent | Not applicable | Thermodynamic necessity |
| Goal | Maximize reward | Predict next token | Maintain existence |

## Core concepts

- **Pivot (枢机)** — the irreducible unit of learning: a complete causal transformation closing the loop of input pattern + action + output pattern. Three inseparable layers: **Structure** (the causal transformation itself), **Time** (the complete working cycle), **Function** (maintaining the dissipative steady state).
- **Consensus** — a pivot becomes confirmed knowledge only after verification by multiple independent observers; the consensus mechanism adapts to a domain's *consensability* (how far independent observers can agree in that domain).
- **Dissipation** — all knowledge decays. Not a bug: a thermodynamic requirement. Only knowledge that is actively used and reinforced survives. Dead knowledge is worse than no knowledge, because it no longer adapts.
- **Viability** — the learning signal is survival, not optimization: "Can I continue to operate effectively?" rather than "Is my score going up?" This guards against reward hacking and drives genuine adaptation.

## Quick start

```python
from tufe import TUFEAgent
from tufe.examples import ArithmeticDomain

domain = ArithmeticDomain(seed=42)
agent = TUFEAgent(domain, seed=42)
report = agent.run(n_cycles=5000, report_every=500)
print(f"Viability rate: {report['viability_rate']:.3f}")
print(f"Confirmed pivots: {report['knowledge']['n_confirmed']}")
```

## Built-in demo domains

**Treat their viability rates as unvalidated until read against a baseline.**

- **ArithmeticDomain** — discrete, exact causality; high consensability. *(Demo caveat: target unobservable, viability chance-capped ~1/3.)*
- **IsingDomain** — continuous, probabilistic causality; low consensability. *(Demo caveat: agent viability is currently below the random-flip baseline.)*
- **NKDomain** — combinatorial, epistatic causality; medium consensability. *(Demo caveat: the `[0.3, 0.7]` viability band is passed by random and no-op policies.)*
- **RegexDomain** (plus `RegexOpenDomain`, `RegexLoopDomain` — the GC-1 arms) — pattern-construction learning on a 12-action regex builder; the domain where the agent is expected to *build programs*, and the one that most exposes the open-operation-space problem (GC-1).

## Build your own domain

Implement the `DomainSpec` interface: `name`, `observers`, `observe`, `action_space_size`, `act`, `assess_viability`, `apply_dissipation`. `observers` must return 2+ independent observation channels; `act` returns an `ActionResult`. The six growth conditions (GC-1–GC-6) are encoded as interface requirements — see `docs/tufe-design-language-v03.md`.

## Known limitations and the v1.1 pre-registration

v1.0's numbers were reported as viability rates without baselines, which made trivially-passable tasks look like learning. The honest comparison (5000 cycles, seed 0):

| Domain | TUF-E | Random | No-op | Best fixed action |
|---|---|---|---|---|
| Arithmetic | 0.305 | 0.136 | 0.020 | 0.339 (always-add) |
| Ising | 0.451 | 0.657 | 0.413 | 0.349 |
| NK | 0.966 | 0.981 | 0.986 | 0.969 |

Plain reading: on Arithmetic the agent is below a fixed action; on Ising it is below random; on NK everything passes, so the numbers mean nothing. **None of this demonstrates that pivot-based learning works.**

The v1.1 pre-registration targets the missing piece: on one domain, a state-dependent pivot learner must beat random, no-op, best-fixed-action, and a state-blind bandit — all five numbers reported together, honestly, even if it loses.

### v1.1 result: H-NOADV (2026-12-07)

Pre-registration `experiments/preregister/v11_state_dependent_pivot.yaml`, script `experiments/scripts/v11_state_dependent_pivot.py`, results `poc/results/v11_results.json`. Task: `ArithmeticObservableDomain` (target observable), 5 seeds × 20,000 cycles.

| Arm | Viability (mean over 5 seeds) |
|---|---|
| A0 random | 0.136 |
| A1 no-op | 0.017 |
| A2 best fixed action (state-blind ceiling) | 0.336 |
| A3 shipped bandit (v1.0 engine) | 0.315 |
| A4 state-dependent pivots | 0.367 ± 0.024 |

- **P-HEADROOM: pass** (0.665). The task can separate a state-conditional learner from a bandit.
- **P-BANDIT-CEILING: fail.** A4 − A2 = 0.031 < 0.10. **P-ALL-BASELINES: fail.**
- **P-EXCESS: pass** (0.864). When the state-addressed memory fires it is viable 100% of the time, but it fires on only ~22% of cycles. The shortfall is coverage, not accuracy.
- Deviation, flagged: the pre-registration names a `frozen_random` control for the OC-9 background rate; the script used A0 random instead.

The verdict stands and is not re-tuned. A follow-up with new mechanisms named in advance is drafted in `experiments/preregister/v11b_credit_scorer_calibration.yaml` (not yet run).

Engineering corrections already applied: the report key is `report['viability_rate']` (a flat float) — not `report['viability']['rate']` as earlier release notes wrote; the pyproject status is now `2 - Pre-Alpha` (it previously incorrectly claimed `4 - Beta`).

## Sister project

This repository is the **experimental line**: a from-scratch viability learner, no LLM, pre-registered falsifiable experiments, frozen constants, public failure ledger. A **design line** lives in the `qingJaysonZhao/tuf-organism` repository (a five-volume architecture documentation suite, not code). The two lines share a theoretical upstream (condition-layer engineering, viability instead of reward, dissipation, distill-not-copy, append-only ledger) and were organized by the same AI partner — so their agreement is same-source consistency, not double evidence. The disagreements are where experiments are worth running.

Terminology trap: **"pivot"** in this repository = the minimal causal transformation unit (the learning atom, three inseparable layers); in the tuf-organism design constitution = the approval gate for macro structural changes.

## Installation

```bash
pip install numpy networkx
pip install -e .
```

**Requirements:** Python >= 3.10, NumPy >= 1.24, NetworkX >= 3.0

## Research background

Thermodynamics of computation (dissipative structures), epistemological constraints (heterogeneous observation, practice verification), cross-domain validation (arithmetic, physics, biology domains), and Design Language v0.3 (six growth conditions + four cross-domain laws). See `docs/tufe-design-language-v03.md`.

## License

MIT
