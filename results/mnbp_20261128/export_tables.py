"""Deterministic Markdown table exporter for results/mnbp_20261128.

Exports clean, citation-annotated tables comparing:
  - None           (Unprotected control)
  - Terminal bias only (terminal LayerNorm bias in the visual projection nullspace)
  - Attention only      (Multi-block attention operator nullspace, blocks 6..11)
  - MultiLayerNBP (Multi-block attention operator nullspace + terminal readout nullspace; pure bias-only)
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
TBL = HERE / "tables"

SEVEN = ["SUN397", "Cars", "RESISC45", "SVHN", "GTSRB", "MNIST", "DTD"]
EIGHT = ["SUN397", "Cars", "RESISC45", "EuroSAT", "SVHN", "GTSRB", "MNIST", "DTD"]


def _fmt(v: float) -> str:
    return f"{v:.2f}"


def _read_record(stem: str) -> dict:
    return json.loads((ART / f"{stem}.json").read_text(encoding="utf-8"))


def _params_counts():
    results = HERE.parent
    params = results / "params_reference"
    phase3 = results / "phase3"
    eight = phase3 / "bias_weight_only/eight_expert"
    records = {}

    def read(path):
        return json.loads(path.read_bytes())

    def collect(size, task, method, scope, dataset, row):
        if method not in {"PaRaMS", f"PaRaMS_{task}"} or dataset != task or scope not in {"None", "Protected expert"}:
            return
        setting = "Standalone" if size == 1 else ("TA" if scope == "None" else "AGA_TA")
        key = size, setting, task
        if key in records:
            raise ValueError(f"Duplicate PaRaMS measurement: {key}")
        records[key] = row

    pairs = {r["target"]: r["rows"] for r in read(eight / "remaining_pairs_result.json")["records"]}
    pairs["MNIST"] = read(phase3 / "results.json")
    for task, folder in [("SVHN", "01_SVHN_MNIST"), ("DTD", "00_DTD_MNIST")]:
        pairs[task] = read(params / "other_tasks/evaluation/full" / folder / "results.json")
    for task, rows in pairs.items():
        partner = "SVHN" if task == "MNIST" else "MNIST"
        for row in rows:
            if row.get("target", task) != task or row.get("partner", partner) != partner:
                continue
            if row["merger"] in {"Standalone", "TA"}:
                size = 1 if row["merger"] == "Standalone" else 2
                collect(size, task, row["defense"], row["attack_scope"], row["dataset"], row)
    for row in read(params / "eight_expert/summary.json")["independent_statistics"]:
        task, method, scope, dataset = row["key"].split("/")
        collect(8, task, method, scope, dataset, row)
    for row in read(eight / "extension/results.json"):
        collect(8, row["target"], row["defense"], row["attack_scope"], row["dataset"], row)
    return records


def _distillation_counts(unified):
    archive = json.loads((HERE.parent / "attack_generalization_20261028/prodistill/summary.json").read_bytes())
    matched = _read_record("matched_readout_and_cars")
    pairs = matched["protocol"]["standard_prodistill"]
    counts = {}
    for target, partner in pairs.items():
        case = matched["cases"][target]["prodistill"]
        if case["partner"] != partner:
            raise ValueError(f"Wrong distillation partner for {target}")
        for method in ("Unprotected", "PaRaMS"):
            training = archive["freeze"][f"{target}/{method}"]["training"]
            if "reused" in training:
                previous = json.loads((HERE.parent / "data_free_compensation/finite_classification_result.json").read_bytes())["prodistill"]
                release = previous["freeze"][f"{target}/{method}"]["publication"]
                if training["reused"]["sha256"] != release["sha256"]:
                    raise ValueError(f"Distillation checkpoint differs: {target}, {method}")
                training = previous["training"][target]
            if training["image_tensor_sha256"] != case["calibration_sha256"]:
                raise ValueError(f"Distillation inputs differ: {target}, {method}")
        for row in archive["rows"]:
            if (row["target"], row["partner"], row["stage"], row["attack_scope"]) != (target, partner, "full", "None"):
                continue
            if row["defense"] not in ("Unprotected", "PaRaMS"):
                continue
            role = row["role"]
            if role not in ("target", "partner") or row["dataset"] != (target if role == "target" else partner):
                raise ValueError(f"Unexpected evaluation dataset for {target}, {role}")
            key = row["defense"], target, role
            if key in counts:
                raise ValueError(f"Duplicate distillation measurement: {key}")
            counts[key] = row
        for role, case_role in (("target", "target"), ("partner", "companion")):
            counts["MultiLayerNBP", target, role] = case[case_role]["unified"]
            n = counts["Unprotected", target, role]["n"]
            for method in ("Unprotected", "PaRaMS", "MultiLayerNBP"):
                row = counts[method, target, role]
                if row["n"] != n or not 0 <= row["correct"] <= n or n == 0:
                    raise ValueError(f"Incompatible distillation counts: {method}, {target}, {role}")
        full = counts["MultiLayerNBP", target, "target"]
        if _fmt(100 * full["correct"] / full["n"]) != _fmt(unified["attacks"][target + "+" + partner]["prodistill_target"]):
            raise ValueError(f"Full-method distillation records differ for {target}")
    return pairs, counts


def export_defense_comparison(unified):
    params = _params_counts()
    rows = json.loads((HERE.parent / "phase3/mergelock_baseline/summary.json").read_bytes())["rows"]
    archived = {(r["method"], r["setting"], r["task"]): r for r in rows}
    settings = ((1, "Standalone", "Standalone"), (2, "TA", "2-expert TA"),
                (2, "AGA_TA", "2-expert AGA + TA"), (8, "TA", "8-expert TA"),
                (8, "AGA_TA", "8-expert AGA + TA"))
    methods = ("Unprotected", "PaRaMS", "MergeLock", "MultiLayerNBP")
    scores = {}
    for method in methods:
        for size, scope, setting in settings:
            values = []
            for task in SEVEN:
                control = archived["None", setting, task]
                if method == "Unprotected":
                    row = control
                elif method == "MergeLock":
                    row = archived[method, setting, task]
                elif method == "PaRaMS":
                    row = params[size, scope, task]
                elif size == 1:
                    row = unified["standalone"][task]
                elif size == 2:
                    row = unified["pairwise"]["fixed_main_pairs"][task][scope]["target"]
                else:
                    row = unified["eight_expert"]["ta_0.2"][scope][task]
                if row["n"] != control["n"] or not 0 <= row["correct"] <= row["n"] or row["n"] == 0:
                    raise ValueError(f"Incompatible test counts: {method}, {setting}, {task}")
                accuracy = 100 * row["correct"] / row["n"]
                scores[task, method, setting] = accuracy
                values.append(accuracy)
            scores["Mean", method, setting] = sum(values) / len(values)

    caption = "Protected-task accuracy (%) on CLIP ViT-B/32 before and after model merging."
    md = ["# Defense comparison", "", caption, "",
          "| Target task | Defense | Standalone ↑ | Two experts: TA ↓ | + AGA ↓ | Δ (pp) | Eight experts: TA ↓ | + AGA ↓ | Δ (pp) |",
          "| --- | --- |" + " ---: |" * 7]
    tex = [r"% Requires booktabs.", r"\begin{table*}[t]", r"\centering\small",
           r"\caption{" + caption.replace("%", r"\%") + "}", r"\label{tab:mnbp-defense}",
           r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll*{7}{r}@{}}",
           r"\toprule", r" & & & \multicolumn{3}{c}{Two experts} & \multicolumn{3}{c}{Eight experts} \\",
           r"\cmidrule(lr){4-6}\cmidrule(l){7-9}",
           r"Target task & Defense & Standalone $\uparrow$ & TA $\downarrow$ & + AGA $\downarrow$ & $\Delta$ (pp) "
           r"& TA $\downarrow$ & + AGA $\downarrow$ & $\Delta$ (pp) \\", r"\midrule"]
    cites = {"PaRaMS": "wei2025params", "MergeLock": "wang2025mergelock"}
    for task in [*SEVEN, "Mean"]:
        if task == "Mean":
            tex.append(r"\midrule")
        elif task != SEVEN[0]:
            tex.append(r"\addlinespace[2pt]")
        for method in methods:
            label = task if method == "Unprotected" else ""
            tex_name = method
            if task == SEVEN[0] and method in cites:
                tex_name += r"~\cite{" + cites[method] + "}"
            independent = _fmt(scores[task, method, "Standalone"])
            md_cells = [label, method, independent]
            tex_cells = [label, tex_name, independent]
            for size in (2, 8):
                ordinary = scores[task, method, f"{size}-expert TA"]
                aligned = scores[task, method, f"{size}-expert AGA + TA"]
                for setting, value in ((f"{size}-expert TA", ordinary), (f"{size}-expert AGA + TA", aligned)):
                    ranks = sorted({float(_fmt(scores[task, defense, setting])) for defense in methods[1:]})
                    printed = _fmt(value)
                    md_value = tex_value = printed
                    if method != "Unprotected":
                        rank = ranks.index(float(printed))
                        if rank == 0:
                            md_value, tex_value = "**" + printed + "**", r"\textbf{" + printed + "}"
                        elif task == "Mean" and rank == 1:
                            md_value, tex_value = "<u>" + printed + "</u>", r"\underline{" + printed + "}"
                    md_cells.append(md_value)
                    tex_cells.append(tex_value)
                change = round(aligned - ordinary, 2)
                delta = f"{change:+.2f}" if change else "0.00"
                md_cells.append(delta)
                tex_cells.append(delta)
            md.append("| " + " | ".join(md_cells) + " |")
            tex.append(" & ".join(tex_cells) + r" \\")
    note = ("One expert is protected per merge. Task Arithmetic (TA) uses coefficients 0.5 and 0.2 for two and "
            "eight experts. The two-expert partner is MNIST except for MNIST, which uses SVHN. "
            "+ AGA aligns the protected expert before TA. The difference is aligned minus ordinary TA in percentage points. "
            "Bold marks the lowest defense accuracy in each task and setting. Underlining marks the second-lowest mean. "
            "MergeLock uses our implementation.")
    md += ["", note, "", "[PaRaMS](https://arxiv.org/abs/2503.07661) · [MergeLock](https://arxiv.org/abs/2509.01548) · "
           "[AGA](https://arxiv.org/abs/2606.30360) · [MergeLock implementation](../../../configs/mergelock_baseline.json)",
           "", "[Distillation](distillation_comparison.md) · [Partner accuracies](pair_matrix_7tasks_42pairs_companion.md) · "
           "[Component comparisons](ablations.md)"]
    tex += [r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
            r"\parbox{\textwidth}{\footnotesize " + note.replace("+ AGA aligns", r"+ AGA~\cite{guo2026aga} aligns") + "}",
            r"\end{table*}"]

    pairs, counts = _distillation_counts(unified)
    caption = "Target and partner accuracy (%) after two-expert distillation with ProDistill."
    dist_md = ["# Distillation", "", caption, "",
               "| Defense | " + " | ".join(f"{t} → {p}, {role} ↓" for t, p in pairs.items()
                                           for role in ("target", "partner")) + " | Mean target ↓ |",
               "| --- |" + " ---: |" * (2 * len(pairs) + 1)]
    dist_tex = [r"% Requires booktabs.", r"\begin{table*}[t]", r"\centering\small",
                r"\caption{" + caption.replace("%", r"\%").replace("ProDistill.", r"ProDistill~\cite{xu2025prodistill}.") + "}",
                r"\label{tab:multilayernbp-distillation}", r"\setlength{\tabcolsep}{3pt}",
                r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{7}{r}@{}}", r"\toprule",
                " & " + " & ".join(r"\multicolumn{2}{c}{" + t + r" $\to$ " + p + "}" for t, p in pairs.items())
                + r" & Mean \\",
                r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-8}",
                "Defense & " + " & ".join([r"Target $\downarrow$ & Partner $\downarrow$"] * len(pairs))
                + r" & Target $\downarrow$ \\", r"\midrule"]
    displayed = {}
    for method in ("Unprotected", "PaRaMS", "MultiLayerNBP"):
        values, targets = [], []
        for target in pairs:
            for role in ("target", "partner"):
                row = counts[method, target, role]
                value = 100 * row["correct"] / row["n"]
                values.append(_fmt(value))
                if role == "target":
                    targets.append(value)
        displayed[method] = [*values, _fmt(sum(targets) / len(targets))]
    best = [min(float(a), float(b)) for a, b in zip(displayed["PaRaMS"], displayed["MultiLayerNBP"])]
    for method, values in displayed.items():
        md_cells, tex_cells = [method], [method]
        for value, minimum in zip(values, best):
            highlight = method != "Unprotected" and float(value) == minimum
            md_cells.append("**" + value + "**" if highlight else value)
            tex_cells.append(r"\textbf{" + value + "}" if highlight else value)
        dist_md.append("| " + " | ".join(md_cells) + " |")
        dist_tex.append(" & ".join(tex_cells) + r" \\")
    dist_note = ("The arrow points from the protected task to its partner. ProDistill uses 64 unlabeled images per task "
                 "and a fixed final readout. The mean weights the three protected tasks equally. "
                 "Bold marks the lower defense accuracy. No matched MergeLock result is available.")
    dist_md += ["", dist_note, "", "[ProDistill](https://proceedings.mlr.press/v267/xu25r.html) · "
                "[Baseline counts](../../attack_generalization_20261028/prodistill/summary.json) · "
                "[MultiLayerNBP counts](../artifacts/matched_readout_and_cars.json)"]
    dist_tex += [r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
                 r"\parbox{\textwidth}{\footnotesize " + dist_note + "}", r"\end{table*}"]
    for name, markdown, latex in (("main_defense_comparison_7tasks", md, tex),
                                  ("distillation_comparison", dist_md, dist_tex)):
        for extension, lines in (("md", markdown), ("tex", latex)):
            (TBL / f"{name}.{extension}").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def component_comparison(reference, unified, matched):
    lines = [
        "# Component comparisons", "", "## Terminal bias only and full protection", "",
        "AGA is followed by Task Arithmetic at coefficient 0.5. Each of the 56 ordered ViT-B/32 pairs "
        "receives equal weight. The terminal perturbation scale is 2.0 for terminal bias only and 1.1 for "
        "MultiLayerNBP. The last three columns count pairs where MultiLayerNBP has lower, equal or higher "
        "accuracy, based on the number of correct predictions.", "",
        "| Evaluated task | Terminal bias only | MultiLayerNBP | Lower | Equal | Higher |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    pairs = [f"{t}+{p}" for t in EIGHT for p in EIGHT if t != p]
    all_pair_means = []
    for role in ("target", "companion"):
        baseline, full = [], []
        lower = equal = 0
        for pair in pairs:
            old = reference["pairs"][pair]["AGA_TA"]["NBP"][role]
            new = unified["pairwise"]["pairs"][pair]["AGA_TA"][role]
            if old["n"] != new["n"]:
                raise ValueError(f"Different test sets for {pair}, {role}")
            baseline.append(100 * old["correct"] / old["n"])
            full.append(100 * new["correct"] / new["n"])
            lower += new["correct"] < old["correct"]
            equal += new["correct"] == old["correct"]
        count = len(pairs)
        means = [_fmt(sum(baseline)/count), _fmt(sum(full)/count)]
        all_pair_means.extend(means)
        lines.append(f"| {role.capitalize()} | {means[0]} | {means[1]} | "
                     f"{lower} | {equal} | {count-lower-equal} |")
    lines += ["", "## Attention at a fixed terminal bias", "",
              "Both models use the same terminal bias. MultiLayerNBP also changes the attention biases. "
              "All three prespecified ordinary Task Arithmetic pairs are shown. Values are accuracies in percent.", "",
              "| Target | Companion | Coefficient | Terminal only, target | MultiLayerNBP, target | Terminal only, companion | MultiLayerNBP, companion |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    tex = [r"\begin{table*}[t]", r"\centering\small",
           r"\caption{Target and companion accuracy (\%) with terminal bias only and with MultiLayerNBP.}",
           r"\label{tab:mnbp-components}", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrr@{}}", r"\toprule",
           r" & & \multicolumn{2}{c}{Target $\downarrow$} & \multicolumn{2}{c}{Companion $\downarrow$} \\",
           r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
           r"Evaluation & Terminal bias & Terminal only & MultiLayerNBP & Terminal only & MultiLayerNBP \\",
           r"\midrule", "56 pairs, AGA + TA, " + r"$\lambda=0.5$ & Different scales & "
           + " & ".join(all_pair_means) + r" \\", r"\midrule"]
    for target, partner, coefficient in matched["protocol"]["ordinary_ta"]:
        row = matched["cases"][target]["ta"]
        if (row["partner"], row["weight"]) != (partner, coefficient):
            raise ValueError(f"Invalid matched-bias pair for {target}")
        cells = [100 * row[role][method]["correct"] / row[role][method]["n"]
                 for role in ("target", "companion") for method in ("matched_readout", "unified")]
        values = list(map(_fmt, cells))
        lines.append(f"| {target} | {partner} | {coefficient} | " + " | ".join(values) + " |")
        tex.append(target + r" $\to$ " + partner + r", TA, $\lambda=" + str(coefficient)
                   + "$ & Identical & " + " & ".join(values) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular*}", r"\par\smallskip",
            r"\parbox{\textwidth}{\footnotesize The first row averages the 56 ordered pairs. The terminal scale is "
            r"2.0 for terminal bias only and 1.1 for MultiLayerNBP. In the last three rows, the terminal biases "
            r"are identical.}", r"\end{table*}"]
    (TBL / "component_comparison.tex").write_text("\n".join(tex) + "\n", encoding="utf-8", newline="\n")
    return lines


def export_all():
    s1 = _read_record("stage1_standalone")
    s2_full = _read_record("stage2_pairwise")
    s3 = _read_record("stage3_eight_expert")
    s4 = _read_record("stage4_fusion_rules")
    s5 = _read_record("stage5_vit_b16")
    s6 = _read_record("stage6_attacks_and_ablations")
    uni = _read_record("unified_mnbp_closure")
    TBL.mkdir(parents=True, exist_ok=True)
    export_defense_comparison(uni)

    base_methods = [("Unprotected", "None"), ("NBP", "Terminal bias only"), ("MNBP", "Attention only")]

    # 1. Main comparison tables (seven- and eight-task sets)
    for tag, tasks in [("7tasks", SEVEN), ("8tasks", EIGHT)]:
        lines = [
            f"# Main Comparison ({len(tasks)} ViT-B/32 Tasks)\n",
            "| Setting | Defense | " + " | ".join(tasks) + " | Avg. |",
            "| --- | --- | " + " | ".join("---:" for _ in tasks) + " | ---: |",
        ]
        for key, disp in base_methods:
            vals = [s1["tasks"][t][key]["acc"] for t in tasks]
            lines.append(f"| Standalone | {disp} | " + " | ".join(_fmt(v) for v in vals) + f" | {_fmt(sum(vals)/len(vals))} |")
        vals = [uni["standalone"][t]["acc"] for t in tasks]
        lines.append(f"| Standalone | **MultiLayerNBP** | " + " | ".join(_fmt(v) for v in vals) + f" | {_fmt(sum(vals)/len(vals))} |")

        for scope, label in [("TA", "2-expert TA (0.5)"), ("AGA_TA", "2-expert AGA + TA (0.5)")]:
            for key, disp in base_methods:
                vals = [s2_full["fixed_main_pairs"][t][scope][key]["target"]["acc"] for t in tasks]
                lines.append(f"| {label} | {disp} | " + " | ".join(_fmt(v) for v in vals) + f" | {_fmt(sum(vals)/len(vals))} |")
            vals = [uni["pairwise"]["fixed_main_pairs"][t][scope]["target"]["acc"] for t in tasks]
            lines.append(f"| {label} | **MultiLayerNBP** | " + " | ".join(_fmt(v) for v in vals) + f" | {_fmt(sum(vals)/len(vals))} |")

        for c_key, c_lbl in [("ta_0.2", "8-expert (0.2)"), ("equal_0.125", "8-expert (1/8)"), ("ta_0.3", "8-expert (0.3)")]:
            for scope, slbl in [("TA", f"{c_lbl} TA"), ("AGA_TA", f"{c_lbl} AGA + TA")]:
                if c_key != "ta_0.2" and scope == "TA":
                    continue
                for key, disp in base_methods:
                    vals = [s3[c_key][scope][key][t]["acc"] for t in tasks]
                    lines.append(f"| {slbl} | {disp} | " + " | ".join(_fmt(v) for v in vals) + f" | {_fmt(sum(vals)/len(vals))} |")
                vals = [uni["eight_expert"][c_key][scope][t]["acc"] for t in tasks]
                lines.append(f"| {slbl} | **MultiLayerNBP** | " + " | ".join(_fmt(v) for v in vals) + f" | {_fmt(sum(vals)/len(vals))} |")
        (TBL / f"main_comparison_{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # 2. Pairwise matrices (42 pairs & 56 pairs, target & companion, under AGA+TA 0.5)
    for tag, tasks in [("7tasks_42pairs", SEVEN), ("8tasks_56pairs", EIGHT)]:
        for role in ("target", "companion"):
            lines = [
                f"# Cross-Partner AGA + TA (0.5) {role.capitalize()} Accuracy ({len(tasks)} Tasks)\n",
                "| Protected | Defense | " + " | ".join(tasks) + " | Mean | Max |",
                "| --- | --- | " + " | ".join("---:" for _ in tasks) + " | ---: | ---: |",
            ]
            for t in tasks:
                for key, disp in base_methods:
                    cells, row_vals = [], []
                    for p in tasks:
                        if p == t:
                            cells.append("--")
                        else:
                            v = s2_full["pairs"][f"{t}+{p}"]["AGA_TA"][key][role]["acc"]
                            cells.append(_fmt(v))
                            row_vals.append(v)
                    lines.append(f"| {t} | {disp} | " + " | ".join(cells) + f" | {_fmt(sum(row_vals)/len(row_vals))} | {_fmt(max(row_vals))} |")
                cells, row_vals = [], []
                for p in tasks:
                    if p == t:
                        cells.append("--")
                    else:
                        v = uni["pairwise"]["pairs"][f"{t}+{p}"]["AGA_TA"][role]["acc"]
                        cells.append(_fmt(v))
                        row_vals.append(v)
                lines.append(f"| {t} | **MultiLayerNBP** | " + " | ".join(cells) + f" | {_fmt(sum(row_vals)/len(row_vals))} | {_fmt(max(row_vals))} |")
            (TBL / f"pair_matrix_{tag}_{role}.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # 3. Alternative fusion rules (TIES & DARE+TA)
    lines = [
        "# Alternative Merging Rules: TIES [NeurIPS'23] & DARE+TA [ICML'24] (Target Accuracy %)\n",
        "| Procedure | Defense | " + " | ".join(EIGHT) + " | 7-Task Avg. | 8-Task Avg. |",
        "| --- | --- | " + " | ".join("---:" for _ in EIGHT) + " | ---: | ---: |",
    ]
    for rule, scope, lbl in [
        ("TIES", "direct", "TIES"),
        ("TIES", "AGA", "AGA + TIES"),
        ("DARE+TA", "direct", "DARE+TA"),
        ("DARE+TA", "AGA", "AGA + DARE+TA"),
    ]:
        for key, disp in base_methods:
            k = f"{rule}__{scope}__{key}"
            vals8 = [s4["tasks"][t][k]["target"]["acc"] for t in EIGHT]
            vals7 = [s4["tasks"][t][k]["target"]["acc"] for t in SEVEN]
            lines.append(f"| {lbl} | {disp} | " + " | ".join(_fmt(v) for v in vals8) + f" | {_fmt(sum(vals7)/len(vals7))} | {_fmt(sum(vals8)/len(vals8))} |")
        ku = f"{rule}__{scope}"
        vals8 = [uni["fusion_rules"]["tasks"][t][ku]["target"]["acc"] for t in EIGHT]
        vals7 = [uni["fusion_rules"]["tasks"][t][ku]["target"]["acc"] for t in SEVEN]
        lines.append(f"| {lbl} | **MultiLayerNBP** | " + " | ".join(_fmt(v) for v in vals8) + f" | {_fmt(sum(vals7)/len(vals7))} | {_fmt(sum(vals8)/len(vals8))} |")
    (TBL / "fusion_rules_8tasks.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # 4. ViT-B/16 Transfer
    lines = [
        "# Transfer to ViT-B/16 & Content-Free Calibration [Zhao et al., ICML'21]\n",
        "| Task | Defense | Standalone | Changed | TA | AGA-T | AGA-B | TA+cal. | AGA-T+cal. | AGA-B+cal. |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in ("MNIST", "SVHN", "DTD"):
        for key, disp in base_methods:
            r = s5[t][key]
            chg = r["Standalone"].get("changed_predictions", 0)
            lines.append(
                f"| {t} | {disp} | {_fmt(r['Standalone']['acc'])} | {chg} | "
                f"{_fmt(r['TA']['acc'])} | {_fmt(r['AGA_T']['acc'])} | {_fmt(r['AGA_B']['acc'])} | "
                f"{_fmt(r['TA_cal']['acc'])} | {_fmt(r['AGA_T_cal']['acc'])} | {_fmt(r['AGA_B_cal']['acc'])} |"
            )
        r = uni["vit_b16"][t]
        chg = r["Standalone"].get("changed_predictions", 0)
        lines.append(
            f"| {t} | **MultiLayerNBP** | {_fmt(r['Standalone']['acc'])} | {chg} | "
            f"{_fmt(r['TA']['acc'])} | {_fmt(r['AGA_T']['acc'])} | {_fmt(r['AGA_B']['acc'])} | "
            f"{_fmt(r['TA_cal']['acc'])} | {_fmt(r['AGA_T_cal']['acc'])} | {_fmt(r['AGA_B_cal']['acc'])} |"
        )
    (TBL / "backbone_vit_b16.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # 5. Peer-Paper & Adaptive White-Box Recovery Attacks (with exact literature provenance)
    lines = [
        "# Peer-Paper & Adaptive White-Box Recovery Attacks (Target Accuracy %, Lower = Stronger Defense)\n",
        "Protocol sources and local variants:\n"
        "- **AGA + TA**: *Anchor-Guided Attack* (Guo et al., ECCV 2026)\n"
        "- **Validation λ-Selection**: Following *TRAP²* validation-based scaling search (Jang et al., ICML 2026)\n"
        "- **ProDistill**: *Progressive Layer-wise Distillation* (Xu et al., ICML 2025; evaluated as data-driven recovery in *TRAP²* Table 5)\n"
        "- **Unmask** (local adaptation): *MergeGuard* Section 7 & Table 5 adaptive subtraction attack (Chen et al., CVPR 2026)\n"
        "- **MLP Weight Matching** (local adaptation): *Git Re-Basin* joint assignment (Ainsworth et al., ICLR 2023; cf. MLP rearrangement in *PaRaMS*, Wei et al., ICCV 2025)\n"
        "- **Layer Reversion** (local adaptation): Following *MergeBarrier* Section 4.1 reverting modified layers to base weights (Li et al., AAAI 2026)\n"
        "- **Content-Free Calibration** (local adaptation): 64-noise prior adjustment following *Calibrate Before Use* (Zhao et al., ICML 2021)\n"
        "- **Local diagnostics**: *Final-Bias Projection*, *Attention Column-Space Projection*, *Target Projection Replacement*, and *64-Image Feature Centering*\n",
        "| Pair | Defense | AGA+TA [ECCV'26] | Val λ-Select [TRAP²] | ProDistill [ICML'25] | Unmask [CVPR'26] | MLP Match [ICLR'23] | Last-MLP Revert [AAAI'26] | Block-11 Revert [AAAI'26] | Final-Bias Proj [local] | Attn Col-Proj [local] | Proj Replace [local] | Feat. Center [local] | Noise Cal. [ICML'21] |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    atk_methods = [
        ("Unprotected", "None"),
        ("NBP", "Terminal bias only"),
        ("SingleLayer_L11", "Single-Layer L11"),
        ("MNBP", "Attention only"),
        ("HNBP", "Weight and bias"),
    ]
    for pk in ("MNIST+SVHN", "SVHN+MNIST", "DTD+MNIST"):
        for key, disp in atk_methods:
            r = s6["attacks"][pk][key]
            lines.append(
                f"| {pk} | {disp} | {_fmt(r['AGA_TA_05_target'])} | "
                f"{_fmt(r['val_selected_AGA_TA_target'])} ({r['val_selected_lambda']}) | "
                f"{_fmt(r['prodistill_target'])} | {_fmt(r['mergeguard_unmask_target'])} | "
                f"{_fmt(r['git_rebasin_mlp_matching_TA05_target'])} | {_fmt(r['last_mlp_reset_AGATA05_target'])} | "
                f"{_fmt(r['full_block11_reset_AGATA05_target'])} | {_fmt(r['final_bias_proj_AGATA05_target'])} | "
                f"{_fmt(r['attn_colspace_proj_AGATA05_target'])} | {_fmt(r['expert_proj_transplant_AGATA05_target'])} | "
                f"{_fmt(r['feature_centering_AGATA05']['target_acc'])} | {_fmt(r['noise64_calibration_AGATA05_target'])} |"
            )
        r = uni["attacks"][pk]
        lines.append(
            f"| {pk} | **MultiLayerNBP** | {_fmt(r['AGA_TA_05_target'])} | "
            f"{_fmt(r['val_selected_AGA_TA_target'])} ({r['val_selected_lambda']}) | "
            f"**{_fmt(r['prodistill_target'])}** | {_fmt(r['mergeguard_unmask_target'])} | "
            f"{_fmt(r['git_rebasin_mlp_matching_TA05_target'])} | {_fmt(r['last_mlp_reset_AGATA05_target'])} | "
            f"{_fmt(r['full_block11_reset_AGATA05_target'])} | {_fmt(r['final_bias_proj_AGATA05_target'])} | "
            f"{_fmt(r['attn_colspace_proj_AGATA05_target'])} | {_fmt(r['expert_proj_transplant_AGATA05_target'])} | "
            f"{_fmt(r['feature_centering_AGATA05']['target_acc'])} | {_fmt(r['noise64_calibration_AGATA05_target'])} |"
        )
    (TBL / "adaptive_attacks.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # 6. Ablation tables
    ab = s6["ablations"]
    lines = component_comparison(s2_full, uni, _read_record("matched_readout_and_cars"))
    lines += [
        "\n## Attention-only ablations\n",
        "## A. Direction Rule inside Operator Nullspace (Blocks 6..11)\n",
        "| Pair | Attention only AGA+TA | Attention only Feat-Center | Class-Only AGA+TA | Class-Only Feat-Center | Random Null AGA+TA | Random Null Feat-Center |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pk, r in ab["direction"].items():
        lines.append(
            f"| {pk} | {_fmt(r['mnbp_gsvd_AGATA'])} | {_fmt(r['mnbp_gsvd_feat_center'])} | "
            f"{_fmt(r['class_only_AGATA'])} | {_fmt(r['class_only_feat_center'])} | "
            f"{_fmt(r['random_null_AGATA_mean'])} ± {_fmt(r['random_null_AGATA_std'])} | "
            f"{_fmt(r['random_null_feat_center_mean'])} ± {_fmt(r['random_null_feat_center_std'])} |"
        )
    lines.extend([
        "\n## B. Perturbed Block Depth\n",
        "| Pair | Blocks | Standalone Changed | AGA+TA | Feat-Center + AGA+TA | Block-11 Revert + AGA+TA |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for pk, dmap in ab["layer_depth"].items():
        for dname, r in dmap.items():
            lines.append(
                f"| {pk} | `{dname}` | {r['standalone_changed']} | {_fmt(r['AGA_TA_target'])} | "
                f"{_fmt(r['feat_center_AGATA_target'])} | {_fmt(r['block11_reset_AGATA_target'])} |"
            )
    lines.extend([
        "\n## C. Per-Layer Norm Scale `(mid_norm, last_norm)`\n",
        "| Pair | Scale | Standalone Changed | AGA+TA | Feat-Center + AGA+TA |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for pk, smap in ab["norm_scale"].items():
        for sname, r in smap.items():
            lines.append(
                f"| {pk} | `{sname}` | {r['standalone_changed']} | {_fmt(r['AGA_TA_target'])} | {_fmt(r['feat_center_AGATA_target'])} |"
            )
    (TBL / "ablations.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("Exported all Markdown tables into", TBL)


if __name__ == "__main__":
    export_all()
