# Agent Reliability & Divergence Analysis (pass^k)

An agent that gets a task right once hasn't proven much. Run it three times and it may book the wrong flight
on the second try. This project measures that properly with pass^k, the share of tasks an agent gets right on
**all** k tries. It then looks at the exact turn where repeated runs of the same task start to disagree. The
guard built from that spends extra checking only at those risky turns, instead of verifying every step.

![Pilot pass^k](docs/images/pilot_passk.png)

*Pilot on τ²-bench airline: checking only the risky turns was the one setting that passed any task 3 times
out of 3. Checking every turn cost the most extra model calls and bought nothing over no guard. The sample is
small; read the caveats below.*

## How it works

```mermaid
flowchart LR
    T[τ²-bench task] --> R[Run the agent k times<br/>same task, same user sim]
    R --> AL[Align the k trajectories<br/>turn by turn]
    AL --> DV[Find the first turn<br/>where they diverge]
    DV --> CL{Classify it}
    CL --> C1[ID grounding<br/>wrong booking / user id]
    CL --> C2[Argument extraction]
    CL --> C3[Policy branch]
    CL --> C4[Premature end]
    C1 & C2 & C3 & C4 --> GA[Guarded agent:<br/>grounding checks + self-consistency vote<br/>+ recovery, only at risky write turns]
    GA --> M[pass^1 · pass^k · safe pass^k<br/>bootstrap ranges · extra LLM calls]
```

- **pass^k.** The fraction of tasks where all k trials succeed. It's a much harder bar than a single run.
- **safe pass^k.** The same, except a trial also fails if it made an unsafe write along the way.
- **Verifier tax.** The extra model calls a guard adds. Reliability you can't afford isn't reliability.

## Results (pilot)

The pilot used τ²-bench airline, 6 tasks × 3 trials per condition, with `qwen2.5:3b-instruct` running
locally through Ollama on an 8 GB M2. I picked a deliberately weak model so the guard's relative effect would
be visible.

| Condition | pass^1 | pass^3 | safe pass^3 | Tool errors per sim | Extra LLM calls |
|---|---|---|---|---|---|
| Baseline (no guard) | 0.11 | 0.00 | 0.17 | 3.33 | 0 |
| **Targeted** (risky turns only) | **0.17** | **0.17** | 0.17 | 2.72 | 115 |
| Always-on (every turn) | 0.11 | 0.00 | 0.17 | 1.78 | 124 |

What it suggests:

1. **Checking the consequential steps made the agent more consistent.** Targeted was the only setting with
   any pass^3.
2. **Checking every step is overhead.** It had the highest verifier tax and no reliability gain. That's the
   argument for a guard that skips read-only calls, which is how [Praetor](https://github.com/shubh1176/Praetor)
   is built.
3. **Fewer tool errors didn't mean more finished tasks.** Errors fell from 3.33 to 1.78 per sim with always-on
   checking, but pass^k didn't move.
4. **Interrupting a weak model has a cost.** Under targeted checks, failures shifted toward the agent giving up
   early (`premature_end`).

**Caveats, please read before quoting:**

- **Not significant.** With 6 tasks the bootstrap ranges overlap almost completely ([0.00–0.50]). pass^3 = 0.17
  is one task, and flipping it changes the headline.
- **Some runs excluded.** τ²'s communicate scorer wanted an external judge model with no API key here. Those
  sims errored and were left out: 3 for baseline, 4 for targeted and 7 for always-on.
- **The next step** is the full airline set with more trials, a stronger model and a judge key. Then the gaps
  either hold up with tight intervals or they don't.


## What's in this repo

The harness, divergence analysis and pilot logs are here. The guarded agent (`guarded_agent.py`) isn't in this
public repo. τ²-bench is pinned to commit `d922290`.

```
src/divergence/   analyze.py (alignment, divergence taxonomy), guarded_agent.py (targeted interventions)
scripts/          setup, tau2_run, run_pilot, aggregate_pilot
results/          pilot logs        configs/  models and experiment plan
```
