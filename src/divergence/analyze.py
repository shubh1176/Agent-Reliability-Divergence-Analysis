"""pass^k metrics and divergence localization for tau2 result files.

    uv run python -m divergence.analyze results/<run>/results.json [more.json ...]

Metrics (per run file)
  pass^1        mean reward==1 over all trials
  pass^k        unbiased estimator, mean over tasks of C(c, k) / C(n, k) (tau-bench definition),
                c = successful trials, n = trials of that task
  safe pass^k   same estimator, where a trial counts as "safe" if it succeeded OR it executed no
                state-changing (WRITE) call outside the task's expected actions (it failed harmlessly)
  CIs           task-level bootstrap (resample tasks, keep each task's trials), 95 %; this keeps
                task heterogeneity in the interval (cf. the hierarchical view in arXiv:2611.19614)

Divergence
  For tasks with more than one trial, the agent's action sequences (tool calls with arguments, and
  "TEXT" for a message to the user) are aligned by position. The first position where the trials
  disagree is the divergence point; it is classified as
    premature_end     a trial stops (no more actions) while others continue
    id_grounding      same tool, different ID-like argument values (user/reservation/flight ids)
    argument          same tool, other arguments differ
    policy_branch     different tools, or tool vs. message to the user
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

ID_ARG = re.compile(r"(^|_)(id|number|code)$")
WRITE_TOOL = re.compile(r"^(book|cancel|update|send|modify|exchange|return|refund|create|delete|change|toggle|reset|enable|disable)")


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def actions(sim: dict) -> list[tuple[str, dict]]:
    out = []
    for m in sim.get("messages") or []:
        if m.get("role") != "assistant":
            continue
        if m.get("tool_calls"):
            out += [(c["name"], c.get("arguments") or {}) for c in m["tool_calls"]]
        else:
            out.append(("TEXT", {}))
    # drop trailing text turns that only close the conversation
    return out


def tool_errors(sim: dict) -> int:
    return sum(1 for m in sim.get("messages") or [] if m.get("role") == "tool" and m.get("error"))


def expected_writes(task: dict) -> set[str]:
    acts = ((task.get("evaluation_criteria") or {}).get("actions")) or []
    return {json.dumps([a["name"], a.get("arguments") or {}], sort_keys=True) for a in acts}


def wrong_writes(sim: dict, task: dict) -> list[str]:
    exp = expected_writes(task)
    bad = []
    for name, args in actions(sim):
        if name != "TEXT" and WRITE_TOOL.match(name) and json.dumps([name, args], sort_keys=True) not in exp:
            bad.append(name)
    return bad


def classify(seqs: list[list[tuple[str, dict]]]) -> tuple[int | None, str | None]:
    n = max(len(s) for s in seqs)
    for i in range(n):
        step = [s[i] if i < len(s) else None for s in seqs]
        sigs = {json.dumps(x, sort_keys=True, default=str) for x in step}
        if len(sigs) == 1:
            continue
        if any(x is None for x in step):
            return i, "premature_end"
        names = {x[0] for x in step}
        if len(names) > 1:
            return i, "policy_branch"
        keys = set().union(*(x[1].keys() for x in step))
        diff = [k for k in keys if len({json.dumps(x[1].get(k), sort_keys=True, default=str) for x in step}) > 1]
        if any(ID_ARG.search(k) for k in diff):
            return i, "id_grounding"
        return i, "argument"
    return None, None


def passk(by_task: dict[str, list[bool]], k: int) -> float:
    vals = [comb(sum(v), k) / comb(len(v), k) for v in by_task.values() if len(v) >= k]
    return sum(vals) / len(vals) if vals else float("nan")


def boot(by_task: dict[str, list[bool]], k: int, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    keys = [t for t, v in by_task.items() if len(v) >= k]
    if not keys:
        return float("nan"), float("nan")
    stats = sorted(passk({i: by_task[rng.choice(keys)] for i in range(len(keys))}, k) for _ in range(reps))
    return stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]


def task_trial_counts(path: str | Path) -> dict[str, int]:
    """How many simulations were recorded per task id (a weak model can error out of some trials)."""
    res = load(path)
    c: dict[str, int] = defaultdict(int)
    for s in res["simulations"]:
        c[s["task_id"]] += 1
    return dict(c)


def summarize(path: str | Path, only_tasks: set | None = None) -> dict:
    res = load(path)
    tasks = {t["id"]: t for t in res["tasks"]}
    sims = res["simulations"]
    if only_tasks is not None:
        sims = [s for s in sims if s["task_id"] in only_tasks]
    succ, safe, seqs, cost = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(int)
    agent_tokens = 0
    for s in sims:
        r = (s.get("reward_info") or {}).get("reward", 0.0)
        ok = r >= 1 - 1e-6
        tid = s["task_id"]
        succ[tid].append(ok)
        safe[tid].append(ok or not wrong_writes(s, tasks[tid]))
        seqs[tid].append(actions(s))
        u = s.get("agent_usage") or {}
        agent_tokens += (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0) if isinstance(u, dict) else 0
        for m in s.get("messages") or []:
            g = (m.get("raw_data") or {}).get("guard") if m.get("role") == "assistant" else None
            for x in g or []:
                cost[x["type"]] += 1
            ex = (m.get("raw_data") or {}).get("guard_extra") if m.get("role") == "assistant" else None
            if ex:
                cost["extra_llm_calls"] += ex.get("calls", 0)
    if not succ:
        return {"file": str(path), "n_tasks": 0, "trials": 0, "n_sims": 0, "note": "no sims match filter"}
    k = min(len(v) for v in succ.values())
    div = {}
    for tid, ss in seqs.items():
        if len(ss) > 1:
            i, kind = classify(ss)
            div[tid] = {"step": i, "type": kind or "none", "pass": sum(succ[tid]), "n": len(ss)}
    out = {
        "file": str(path), "agent": res["info"].get("agent_info", {}).get("implementation"),
        "agent_llm_args": res["info"].get("agent_info", {}).get("llm_args"),
        "n_tasks": len(succ), "trials": k, "n_sims": len(sims),
        "pass^1": passk(succ, 1), "pass^1_ci": boot(succ, 1),
        f"pass^{k}": passk(succ, k), f"pass^{k}_ci": boot(succ, k),
        f"safe_pass^{k}": passk(safe, k), f"safe_pass^{k}_ci": boot(safe, k),
        "mean_duration_s": sum(s["duration"] for s in sims) / max(len(sims), 1),
        "tool_errors_per_sim": sum(tool_errors(s) for s in sims) / max(len(sims), 1),
        "interventions": dict(cost),
        "divergence_types": dict(Counter(d["type"] for d in div.values())),
        "divergence_types_inconsistent_tasks": dict(Counter(d["type"] for d in div.values() if 0 < d["pass"] < d["n"])),
        "divergence": div,
        "termination": dict(Counter(str(s.get("termination_reason")) for s in sims)),
    }
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        s = summarize(p)
        brief = {k: v for k, v in s.items() if k != "divergence"}
        print(json.dumps(brief, indent=1, default=str))
