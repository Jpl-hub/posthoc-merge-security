"""Join archived count records by ordered task pair, merger, scope, defense and dataset."""

import csv
import json
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
NBP = RESULTS / "phase3/bias_weight_only"
TASKS = ("MNIST", "SVHN", "DTD", "SUN397", "Cars", "RESISC45", "GTSRB")
PAIRS = {t: "SVHN" if t == "MNIST" else "MNIST" for t in TASKS}
RULES = ("TA", "TIES", "DARE+TA")
METHODS = ("Unprotected", "PaRaMS", "MergeLock", "NBP")
SCOPES = {"None": "direct", "Protected expert": "AGA"}


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def accuracy(row):
    correct, n = int(row["correct"]), int(row["n"])
    assert 0 <= correct <= n and n > 0
    return 100 * correct / n


def paired_counts():
    cells = {}
    sizes = {}

    def add(t, method, rule, condition, dataset, r):
        key = (t, method, rule, condition, dataset)
        assert key not in cells and dataset in (t, PAIRS[t]), key
        assert sizes.setdefault(dataset, int(r["n"])) == int(r["n"]), key
        cells[key] = accuracy(r)

    matrix = rows(NBP / "partner_analysis/comparison.csv")
    for r in matrix:
        t = r["target"]
        if r["partner"] == PAIRS[t]:
            m = {"None": "Unprotected", "NBP": "NBP"}[r["defense"]]
            add(t, m, "TA", SCOPES[r["attack_scope"]], r["dataset"], r)

    params = {
        r["target"]: r["rows"]
        for r in read(NBP / "eight_expert/remaining_pairs_result.json")["records"]
    }
    params["MNIST"] = read(RESULTS / "phase3/results.json")
    for t, folder in (("SVHN", "01_SVHN_MNIST"), ("DTD", "00_DTD_MNIST")):
        params[t] = read(
            RESULTS / "params_reference/other_tasks/evaluation/full" / folder / "results.json"
        )
    for t, data in params.items():
        for r in data:
            if (
                r["defense"] in ("PaRaMS", "PaRaMS_" + t)
                and r["merger"] == "TA"
                and r["attack_scope"] in SCOPES
                and r.get("target", t) == t
                and r.get("partner", PAIRS[t]) == PAIRS[t]
            ):
                add(t, "PaRaMS", "TA", SCOPES[r["attack_scope"]], r["dataset"], r)

    for r in rows(NBP / "fusion_methods/extension/comparison.csv"):
        if r["merger"] == "Standalone":
            continue
        t = r["target"]
        assert r["partner"] == PAIRS[t]
        method = {"Unprotected": "Unprotected", "PaRaMS_" + t: "PaRaMS", "Defense1_" + t: "NBP"}
        add(t, method[r["defense"]], r["merger"], SCOPES[r["attack_scope"]], r["dataset"], r)

    lock = read(HERE / "mergelock.json")
    for t, peer in PAIRS.items():
        task = lock["tasks"][t]
        assert task["companion"] == peer
        checks = lock["sanity_vs_archive"][t]
        assert len(checks) == 3 and all(x["got"] == x["ref"] for x in checks.values())
        for rule in RULES:
            for scope in SCOPES.values():
                row = task[rule + "__" + scope]
                for dataset, role in ((t, "target"), (peer, "companion")):
                    add(t, "MergeLock", rule, scope, dataset, row[role])
    assert len(cells) == 336
    return cells


def fixed_pairs(cells):
    print("## Fixed coefficients (ViT-B/32)\n")
    print("| Rule | Method | Direct | After AGA |")
    print("|---|---|---:|---:|")
    for rule in RULES:
        for method in METHODS:
            values = []
            for scope in SCOPES.values():
                pairs = [
                    (cells[t, method, rule, scope, t], cells[t, method, rule, scope, p])
                    for t, p in PAIRS.items()
                ]
                values.append(" / ".join(f"{mean(column):.2f}" for column in zip(*pairs)))
            print(f"| {rule} | {method} | {values[0]} | {values[1]} |")


def pair_mean(rows):
    columns = zip(*[(accuracy(r["target"]), accuracy(r["companion"])) for r in rows])
    return " / ".join(f"{mean(col):.2f}" for col in columns)


def coefficient_selection():
    data = read(HERE / "coefficients.json")
    rule = read(NBP / "coefficient_selection/selection_rule.json")
    grid = rule["coefficient_grid"]
    methods = ("Unprotected", "PaRaMS", "NBP")
    assert set(data) == set(TASKS)
    for t, p in PAIRS.items():
        entry = data[t]
        assert entry["partner"] == p
        records = entry["records"]
        for method in methods:
            trials = entry["grids"][method]
            assert [r["coefficient"] for r in trials] == grid
            assert all(0 <= r[k] <= rule["calibration_n"] for r in trials for k in (t, p))
            for objective in ("mean", "target"):
                # Both calibration sets have the same size. Break ties in tenths.
                def rank(r):
                    correct = r[t] + (r[p] if objective == "mean" else 0)
                    step = round(10 * r["coefficient"])
                    return correct, -abs(step - 5), -step

                best = max(trials, key=rank)
                assert best["coefficient"] == records[method][objective]["coefficient"], (
                    t,
                    method,
                    objective,
                )
        shared = records["Unprotected"]["mean"]["coefficient"]
        assert (
            records["PaRaMS"]["mean"]["coefficient"]
            == records["NBP"]["shared"]["coefficient"]
            == shared
        )

    print("\n## Coefficient selection (ViT-B/32, AGA + TA)\n")
    print("| Selection | Unprotected | PaRaMS | NBP |")
    print("|---|---:|---:|---:|")
    for obj, label in (
        ("shared", "Shared"),
        ("mean", "Per method, pair mean"),
        ("target", "Per method, target"),
    ):
        values = []
        for method in methods:
            # The first two methods independently selected the same pair-mean optima.
            key = "mean" if obj == "shared" and method != "NBP" else obj
            values.append(pair_mean([data[t]["records"][method][key] for t in TASKS]))
        print(f"| {label} | " + " | ".join(values) + " |")

    print("\n| Target | Companion | NBP coefficient (pair mean) | NBP test accuracy |")
    print("|---|---|---:|---:|")
    for t, p in PAIRS.items():
        r = data[t]["records"]["NBP"]["mean"]
        print(f"| {t} | {p} | {r['coefficient']:.1f} | {pair_mean([r])} |")


def margin_counts():
    records = read(HERE / "margins.json")
    grid = read(NBP / "coefficient_selection/selection_rule.json")["coefficient_grid"]
    assert len(records) == len(TASKS) * len(grid)
    assert {(r["task"], r["coefficient"]) for r in records} == {(t, c) for t in TASKS for c in grid}
    for row in records:
        assert row["partner"] == PAIRS[row["task"]]
        assert row["certified"] == (row["minimum_margin_lower_bound"] > 0)
    count = sum(r["certified"] for r in records)
    print(
        f"\nThe sufficient condition for a single predicted class holds at {count}/{len(records)} grid points."
    )
    print(f"The other {len(records) - count} points are inconclusive.")


def backbone():
    new = read(HERE / "vit_b16.json")
    old = read(RESULTS / "backbone_b16/summary.json")
    archive = {(r["target"], r["key"]): r for r in old["full_rows"]}
    tasks = ("MNIST", "SVHN", "DTD")
    assert new["TA_coefficient"] == 0.5
    print("\n## Target accuracy (ViT-B/16)\n")
    print("| Setting | Method | MNIST | SVHN | DTD | Mean |")
    print("|---|---|---:|---:|---:|---:|")
    for setting, merger, scope in (
        ("Standalone", "Standalone", "None"),
        ("TA", "TA", "None"),
        ("AGA+TA", "TA", "Protected expert"),
    ):
        for method in METHODS:
            values = []
            for t in tasks:
                task = new["tasks"][t]
                assert task["partner"] == PAIRS[t]
                if method in ("Unprotected", "NBP"):
                    name = "Unprotected" if method == "Unprotected" else f"Defense1_{t}"
                    row = archive[t, f"{name}/{merger}/{scope}/{t}"]
                else:
                    row = task["methods"][method][setting][t]
                values.append(accuracy(row))
            numbers = " | ".join(f"{v:.2f}" for v in values + [mean(values)])
            print(f"| {setting} | {method} | {numbers} |")


def direction_controls(cells):
    print("\n## Standalone and merged target accuracy (ViT-B/32)\n")
    print(
        "| Target | Standalone, clean | Standalone, NBP | AGA + TA, random (mean ± SD) | AGA + TA, NBP |"
    )
    print("|---|---:|---:|---:|---:|")
    extra = read(HERE / "directions.json")
    standalone = []
    old = NBP / "ablation"
    archived = read(old / "direction_controls/summary.json")
    for task, peer in PAIRS.items():
        if task in ("MNIST", "SVHN", "DTD"):
            first = (
                old / "results.json"
                if task == "MNIST"
                else old / "extension" / task / "results.json"
            )
            (row,) = [
                r
                for r in read(first)
                if r["defense"] == "Random_null"
                and r["dataset"] == task
                and r["attack_scope"] == "Protected expert"
                and r["merger"] == "TA"
            ]
            draws = [accuracy(row)]
            for seed in archived["random_seeds"][1:]:
                (row,) = [
                    r
                    for r in archived["rows"]
                    if r["target"] == task
                    and r["merger"] == "TA"
                    and r["attack_scope"] == "Protected expert"
                    and r["defense"] == f"Random_null_{seed}"
                ]
                draws.append(accuracy(row))
            native = {
                r["defense"]: r
                for r in read(first)
                if r["dataset"] == task and r["merger"] == "Standalone"
            }
            clean, protected = native["Unprotected"], native["NBP"]
        else:
            data = extra[task]
            assert data["partner"] == peer and data["coefficient"] == 0.5
            clean, protected = data["standalone"]["clean"], data["standalone"]["NBP"]
            draws = [accuracy(data["merged"][str(seed)]) for seed in archived["random_seeds"]]
        assert len(draws) == 5 and clean["n"] == protected["n"]
        a, b = accuracy(clean), accuracy(protected)
        standalone.append((a, b))
        value = cells[task, "NBP", "TA", "AGA", task]
        print(
            f"| {task} | {a:.2f} | {b:.2f} | {mean(draws):.2f} ± {stdev(draws):.2f} | {value:.2f} |"
        )
    a, b = map(mean, zip(*standalone))
    print(f"\nMean standalone accuracy: {a:.2f}% unprotected and {b:.2f}% with NBP.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable record checks.")
    cells = paired_counts()
    fixed_pairs(cells)
    coefficient_selection()
    margin_counts()
    backbone()
    direction_controls(cells)
