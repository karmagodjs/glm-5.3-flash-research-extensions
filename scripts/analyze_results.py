"""Statistical analysis: exact McNemar, Holm correction, Wilson + bootstrap CI."""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats


def load_eval_results(path):
    """Load per-task pass/fail from evaluate.py JSON (uses 'episodes')."""
    with open(path) as handle:
        data = json.load(handle)
    results = {}
    for episode in data.get("episodes", []):
        results[episode["task_id"]] = bool(episode["evaluation"]["passed"])
    return results


def exact_mcnemar(results_a, results_b):
    """Exact (binomial) McNemar test on paired binary outcomes."""
    common = sorted(set(results_a) & set(results_b))
    b = sum(1 for t in common if results_a[t] and not results_b[t])
    c = sum(1 for t in common if not results_a[t] and results_b[t])
    n = b + c
    if n == 0:
        return b, c, 1.0
    p = min(1.0, 2.0 * stats.binom.cdf(min(b, c), n, 0.5))
    return b, c, float(p)


def holm_correction(p_values):
    """Holm-Bonferroni adjustment for multiple comparisons."""
    order = np.argsort(p_values)
    m = len(p_values)
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def wilson_interval(n_passed, n_total, z=1.96):
    """Wilson score interval — valid even at 0% or 100%."""
    if n_total == 0:
        return 0.0, 0.0, 0.0
    p = n_passed / n_total
    denom = 1 + z * z / n_total
    centre = (p + z * z / (2 * n_total)) / denom
    half = (z / denom) * np.sqrt(p * (1 - p) / n_total + z * z / (4 * n_total * n_total))
    return p, max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_ci(scores, n_bootstrap=10000, ci=0.95, seed=0):
    """Bootstrap CI for a mean score. Returns (mean, lower, upper)."""
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = rng.choice(scores, size=(n_bootstrap, scores.size), replace=True).mean(axis=1)
    lower = np.percentile(means, (1 - ci) / 2 * 100)
    upper = np.percentile(means, (1 + ci) / 2 * 100)
    return float(scores.mean()), float(lower), float(upper)


def report_config(label, results):
    n_total = len(results)
    n_passed = sum(results.values())
    p, lo, hi = wilson_interval(n_passed, n_total)
    print(f"{label:<16} {n_passed:>2}/{n_total:<3} {100*p:5.1f}%   Wilson 95% CI [{100*lo:5.1f}%, {100*hi:5.1f}%]")


def compare_configs(title, configs):
    """configs: dict label -> results dict."""
    print("=" * 78)
    print(title)
    print("=" * 78)
    if not configs:
        print("No result files found - skipped.\n")
        return
    for label, results in configs.items():
        report_config(label, results)

    labels = list(configs)
    if len(labels) < 2:
        print()
        return
    pairs = list(combinations(labels, 2))
    raw, rows = [], []
    for a, b in pairs:
        gain, loss, p = exact_mcnemar(configs[a], configs[b])
        raw.append(p)
        rows.append((a, b, gain, loss, p))
    adjusted = holm_correction(raw)

    print("\nExact McNemar (paired), Holm-corrected:")
    print(f"{'comparison':<26} {'A-only':>7} {'B-only':>7} {'raw p':>9} {'Holm p':>9}")
    print("-" * 78)
    for (a, b, gain, loss, p), padj in zip(rows, adjusted):
        print(f"{a + ' vs ' + b:<26} {gain:>7} {loss:>7} {p:>9.4f} {padj:>9.4f}")
    print("\nNote: 'A-only' = tasks A solved but B failed; 'B-only' = the reverse.")
    print("      Holm p > 0.05 means no statistically detectable difference.\n")


def gather(pattern, keys):
    configs = {}
    for key in keys:
        path = Path(pattern.format(key=key))
        if path.exists():
            results = load_eval_results(path)
            if results:
                configs[str(key)] = results
    return configs


def analyze_seeds():
    seeds = [42, 123, 456, 789, 1011]
    configs = gather("runs/confirm-seed{key}.json", seeds)
    print("=" * 78)
    print("SEED VARIANCE (5 independent training runs)")
    print("=" * 78)
    if not configs:
        print("No seed result files found.\n")
        return
    rates = []
    for label, results in configs.items():
        n_total = len(results)
        n_passed = sum(results.values())
        rates.append(n_passed / n_total)
        print(f"seed {label:<6} {n_passed:>2}/{n_total}  ({100*n_passed/n_total:5.1f}%)")
    rates = np.asarray(rates)
    mean = rates.mean()
    std = rates.std(ddof=1) if rates.size > 1 else 0.0
    print(f"\nMean pass@1 : {100*mean:.1f}%  +/- {100*std:.1f}% (sample SD, n={rates.size})")
    print(f"Range       : {100*rates.min():.1f}% - {100*rates.max():.1f}%")
    if rates.size > 1:
        ci = stats.t.interval(0.95, rates.size - 1, loc=mean, scale=stats.sem(rates))
        print(f"t 95% CI    : [{100*ci[0]:.1f}%, {100*ci[1]:.1f}%]")
    _, lo, hi = bootstrap_ci(rates)
    print(f"Bootstrap CI: [{100*lo:.1f}%, {100*hi:.1f}%]  (seed-level resampling)")
    print()


if __name__ == "__main__":
    compare_configs("TEMPERATURE ABLATION", gather("runs/confirm-temp{key}.json", [0.2, 0.35, 0.8]))
    compare_configs("GROUP SIZE ABLATION", gather("runs/confirm-gs{key}.json", [4, 8, 16]))
    compare_configs("INVALID PENALTY ABLATION", gather("runs/confirm-pen{key}.json", ["0", "m0p1", "m1"]))
    analyze_seeds()