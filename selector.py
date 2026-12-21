"""Build routed-expert keep lists from aggregate calibration statistics."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_STATS = ROOT / "data" / "router.csv.gz"
GUARDS = ("close", "end", "special")
RECIPES = {"math": ("HSUMIT", (0.7, 0.3, 0.0), 8),
           "code": ("HSUMI2", (0.6, 0.2, 0.2), 0)}
FIELDS = ("math", "code", "general", "indic") + tuple(
    f"{d}_{label}" for d in RECIPES for label in ("think", *GUARDS)
)


def load_layers(path=DEFAULT_STATS):
    """Each layer is a dict from original expert index to nonnegative mass."""
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    layers = {}
    with op(path, "rt", encoding="utf8", newline="") as stream:
        table = csv.DictReader(stream)
        missing = {"layer", "expert", *FIELDS} - set(table.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        for row in table:
            layer, expert = int(row["layer"]), int(row["expert"])
            stats = {key: float(row[key]) for key in FIELDS}
            if not all(math.isfinite(v) and v >= 0 for v in stats.values()):
                raise ValueError("Masses must be finite and nonnegative")
            block = layers.setdefault(layer, {})
            if layer < 1 or expert < 0 or expert in block:
                raise ValueError(f"Invalid/duplicate expert {expert} on layer {layer}")
            block[expert] = stats
    if not layers:
        raise ValueError("Empty calibration file")
    for layer, block in layers.items():
        if set(block) != set(range(len(block))):
            raise ValueError(f"Expert IDs must be contiguous from zero on layer {layer}")
    if len({len(block) for block in layers.values()}) != 1:
        raise ValueError("Inconsistent original expert count")
    return layers


def select(layer, domain, k=80, protect=True, apply_guards=True):
    """Rank a single layer. Return the sorted keep list and diagnostic swaps."""
    if domain not in RECIPES:
        raise ValueError("Choose math or code")
    _, weights, reserve = RECIPES[domain]
    if not protect:
        weights, reserve = (0.7, 0.3, 0.0), 0
    if not 16 + reserve <= k <= len(layer):
        raise ValueError(f"k must be between {16+reserve} and {len(layer)}")
    keep, frozen, swaps = set(), set(), []
    core = {i: sum(weight * row[name] for name, weight in
                   zip((domain, "general", "indic"), weights)) for i, row in layer.items()}

    def fill(count, score):
        order = sorted(layer.keys() - keep, key=lambda i: (-score(i), i))
        keep.update(order[:count])

    fill(k - 16 - reserve, core.__getitem__)
    fill(16, lambda i: layer[i][domain])
    fill(reserve, lambda i: layer[i]["indic"])

    def loss(label):
        key = f"{domain}_{label}"
        total = sum(row[key] for row in layer.values())
        removed = sum(layer[i][key] for i in layer.keys() - keep)
        return removed / total if total else 0

    for label in GUARDS if apply_guards else ():
        for _ in range(2):
            if loss(label) <= 1.25 * loss("think") + 0.02:
                break
            add = min(layer.keys() - keep, key=lambda e: (-layer[e][f"{domain}_{label}"], e))
            drop = min(keep - frozen, key=lambda e: (layer[e][domain], e))
            keep.remove(drop)
            keep.add(add)
            frozen.add(add)
            swaps.append((label, drop, add))
    return sorted(keep), swaps


def build(layers, domain, k, protect=True):
    return {str(i): select(rows, domain, k, protect=protect)[0]
            for i, rows in sorted(layers.items())}


def verify():
    layers = load_layers()
    with gzip.open(ROOT / "data" / "reference.json.gz", "rt") as stream:
        reference = json.load(stream)
    checks = 0
    for domain, (name, _, _) in RECIPES.items():
        for k in (72, 80, 88, 96, 104, 112, 120):
            key = f"{domain}_{name}_{k}"
            actual = build(layers, domain, k)
            if actual != reference[key]:
                bad = [i for i in actual if actual[i] != reference[key].get(i)]
                raise ValueError(f"Mismatch for {key} at layers {bad}")
            checks += len(actual)
        if build(layers, domain, 80, False) != reference[domain+"_HSUM_80"]:
            raise ValueError(f"Baseline mismatch: {domain}")
        checks += len(layers)
    return checks


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--domain", choices=RECIPES, default="math")
    cli.add_argument("--keep", type=int, default=80)
    cli.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    cli.add_argument("--output", type=Path, help="save selected expert IDs as JSON")
    cli.add_argument("--no-indic", action="store_true", help="remove Indic score and reserve")
    cli.add_argument("--verify", action="store_true", help="compare the bundled statistics and original masks")
    args = cli.parse_args()
    if args.verify:
        print(f"{verify()} layer masks match the original runs")
        return
    layers = load_layers(args.stats)
    selected = build(layers, args.domain, args.keep, protect=not args.no_indic)
    width = len(next(iter(layers.values())))
    print(f"{args.domain}: keeping {args.keep}/{width} in {len(layers)} layers")
    print(f"Removed routed-expert instances: {(width-args.keep)*len(layers)}")
    if args.output:
        with args.output.open("x", encoding="utf8") as target:
            json.dump(selected, target, indent=2)
            target.write("\n")
    else:
        print("First layer:", selected[str(min(layers))])


if __name__ == "__main__":
    main()
