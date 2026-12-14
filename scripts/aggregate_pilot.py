"""Compare the pilot's three conditions on a common, fully-completed task set.

    .venv/bin/python scripts/aggregate_pilot.py

Tasks where a weak local model errored out of some trials (e.g. empty generations) would otherwise
collapse pass^k (k = min trials per task), so we restrict the headline comparison to tasks that have
the full K trials in ALL conditions, and list the dropped tasks separately.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from divergence.analyze import summarize, task_trial_counts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "third_party/tau2-bench/data/simulations/results/pilot"
CONDS = [("baseline", "llm_agent"), ("targeted", "guarded/targeted"), ("always_on", "guarded/always")]
K = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def main():
    paths = {name: SIM / name / "results.json" for name, _ in CONDS}
    have = {n: p for n, p in paths.items() if p.exists()}
    if not have:
        print("No pilot results yet at", SIM)
        return
    # per-task trial counts per condition; keep tasks with the full K everywhere present
    counts = {n: task_trial_counts(p) for n, p in have.items()}
    all_tasks = sorted({t for c in counts.values() for t in c})
    full = {t for t in all_tasks if all(counts[n].get(t, 0) >= K for n in have)}
    dropped = {t: {n: counts[n].get(t, 0) for n in have} for t in all_tasks if t not in full}

    print(f"# P2 pilot — pass^k comparison (K={K})\n")
    print(f"Common fully-completed tasks ({len(full)}): {sorted(full)}")
    if dropped:
        print(f"\nDropped (incomplete trials, reported separately): {dropped}")
    print()
    hdr = ["condition", "agent", "n_tasks", "pass^1", f"pass^{K}", f"safe_pass^{K}",
           "mean_dur_s", "tool_err/sim", "extra_llm_calls", "divergence_types"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "|".join("---" for _ in hdr) + "|")
    for name, label in CONDS:
        if name not in have:
            continue
        s = summarize(have[name], only_tasks=full)
        kk = s.get("trials")
        def ci(key):
            lo, hi = s.get(key + "_ci", (None, None))
            v = s.get(key)
            return f"{v:.2f} [{lo:.2f}–{hi:.2f}]" if v is not None else "—"
        row = [name, label, str(s["n_tasks"]), ci("pass^1"), ci(f"pass^{kk}"),
               ci(f"safe_pass^{kk}"), f"{s['mean_duration_s']:.1f}",
               f"{s['tool_errors_per_sim']:.2f}", str(s["interventions"].get("extra_llm_calls", 0)),
               str(s["divergence_types"]) or "{}"]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
