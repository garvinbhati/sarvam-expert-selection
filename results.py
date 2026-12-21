"""Analyse saved observations. This never calls a model or executes model output."""
import csv
from collections import defaultdict
from random import Random
from statistics import mean, quantiles

from selector import ROOT


def records(table):
    with (ROOT / "data" / (table + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def by_problem(rows, cap=65536):
    scores = defaultdict(list)
    observed = set()
    for row in rows:
        key = row["dataset"], row["item"], row["sample"]
        if key in observed:
            raise ValueError(f"Repeated sample {key}")
        observed.add(key)
        scores[key[:2]].append(int(row["correct"]) if int(row["tokens"]) <= cap else 0)
    return [mean(group) for group in scores.values()]


def interval(scores, draws=5000, seed=1711):
    """Resample problems with replacement, keeping samples from a problem together."""
    rng = Random(seed)
    boot = [mean(rng.choices(scores, k=len(scores))) for _ in range(draws)]
    q = quantiles(boot, n=200, method="inclusive")
    return q[4], q[194]


def main():
    screens = {r["config"]: r for r in records("screen")}
    print("Recorded teacher-forced KL | lower is closer to the reference")
    print(f"{'Recipe':<20} {'Target':>9} {'Indic':>9} {'General':>9}")
    for key in ("math_HSUM_80", "math_HSUMIT_80", "code_HSUM_80", "code_HSUMI2_80"):
        row = screens[key]
        print(f"{key:<20}", *(f"{float(row[k]):9.5f}" for k in ("domain_KL", "indic_KL", "gen_KL")))
    samples = records("generation")
    print("\nRecorded NVFP4 generation | 80 retained experts per layer")
    math = [r for r in samples if r["dataset"] == "aime25"]
    print("AIME 2025 | resampling the 30 problems, with four samples per problem")
    lo, hi = interval(by_problem(math))
    print(f"Problem bootstrap 95% interval: {lo:.1%} to {hi:.1%}")
    for cap in [16384, 32768, 65536]:
        print(f"Correct completions within {cap:,} tokens: {mean(by_problem(math, cap)):.1%}")
    hmmt = [r for r in samples if r["dataset"] == "hmmt25"]
    print(f"HMMT Feb 2025: {mean(by_problem(hmmt)):.1%} on {len(hmmt)} problems")
    code = [r for r in samples if r["dataset"] == "lcb30"]
    mix = {"easy": 0.24, "medium": 0.31, "hard": 0.45}
    scores = {d: mean(by_problem(r for r in code if r["difficulty"] == d)) for d in mix}
    print("LiveCodeBench, stratified slice:", scores)
    print(f"Raw slice: {mean(by_problem(code)):.1%}")
    print(f"Approximate 24/31/45 mix: {sum(scores[d] * mix[d] for d in mix):.1%}")
    print("The code sample is small. The scores do not establish full-model parity.")


if __name__ == "__main__":
    main()
