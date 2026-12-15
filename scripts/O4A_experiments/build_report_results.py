#!/usr/bin/env python3
"""Generate the Multi-Source probing report tables from experiment CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = {2, 4, 24, 42, 64}
MODEL = {"Llama-3.1-8B-Instruct": "Llama", "gemma-2-9b-it": "Gemma", "Qwen2.5-7B": "Qwen"}
DATASET = {"belief_bank_constraints": "BeliefBankConstraints", "belief_bank_facts": "BeliefBankFacts", "halu_eval": "HaluEval"}
SCOPE = {"one_one_same": "1 model, 1 dataset; same dataset", "one_one_shift": "1 model, 1 dataset; unseen dataset", "one_all": "1 model, all datasets", "all_one": "All models, 1 dataset", "all_all": "All models, all datasets"}


def load_pairwise(artifacts_dir: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for filename in sorted((artifacts_dir / "single_source").rglob("results_all.csv")):
        for row in pd.read_csv(filename).to_dict("records"):
            rows.append({"family": "one_one_same", "balance": "Label-balanced", "train_model": MODEL[row["trainer"]], "test_model": MODEL[row["tester"]], "train_dataset": DATASET[row["dataset"]], "test_dataset": DATASET[row["dataset"]], "layer": row["layer_type"], "seed": int(row["seed"]), "f1": row["one_for_all_tester_f1"], "auroc": row["one_for_all_tester_auroc"]})
    for filename in sorted((artifacts_dir / "cross_domain").rglob("results.csv")):
        for row in pd.read_csv(filename).to_dict("records"):
            rows.append({"family": "one_one_shift", "balance": "Label-balanced", "train_model": MODEL[row["trainer"]], "test_model": MODEL[row["tester"]], "train_dataset": DATASET[row["dataset_train"]], "test_dataset": DATASET[row["dataset_activation"]], "layer": row["layer_type"], "seed": int(row["seed"]), "f1": row["student_adapter_on_eval_f1"], "auroc": row["student_adapter_on_eval_auroc"]})
    return pd.DataFrame(rows)


def retained_multi(path: Path, balance_label: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    if balance_label == "Label-balanced":
        keep = ((data["protocol"].eq("joint-all") & data["loss_variant"].eq("joint") & data["class_balancing"].astype(bool)) | data["protocol"].eq("joint-one") | data["protocol"].eq("single-model-transfer"))
        data = data[keep].copy()
    return pd.DataFrame({"family": data["protocol"].map({"joint-all": "all_all", "joint-one": "all_one", "single-model-transfer": "one_all"}), "balance": balance_label, "train_model": np.where(data["protocol"].eq("single-model-transfer"), data["source_model"].map(MODEL), "All"), "test_model": data["eval_model"].map(MODEL), "train_dataset": np.where(data["protocol"].eq("joint-one"), data["train_datasets"].map(DATASET), "All"), "test_dataset": data["eval_dataset"].map(DATASET), "layer": data["layer_type"], "seed": data["seed"].astype(int), "f1": data["f1"], "auroc": data["auroc"]})


def audit(data: pd.DataFrame) -> pd.DataFrame:
    required = ["family", "balance", "train_model", "test_model", "train_dataset", "test_dataset", "layer", "seed", "f1", "auroc"]
    if data[required].isna().any().any() or not data["seed"].isin(SEEDS).all() or set(data["seed"]) != SEEDS:
        raise ValueError("Invalid retained results")
    if not data[["f1", "auroc"]].apply(lambda col: col.between(0, 1).all()).all():
        raise ValueError("Metrics outside [0, 1]")
    keys = [c for c in required if c not in {"seed", "f1", "auroc"}]
    counts = data.groupby(keys)["seed"].agg(["count", "nunique"]).reset_index()
    if not ((counts["count"] == 5) & (counts["nunique"] == 5)).all():
        raise ValueError("At least one condition does not contain exactly five distinct seeds")
    expected = {("one_one_same", "Label-balanced"): 270, ("one_one_shift", "Label-balanced"): 540, ("one_all", "Label-balanced"): 270, ("all_one", "Label-balanced"): 405, ("all_all", "Label-balanced"): 135, ("one_all", "Label + dataset-balanced"): 270, ("all_one", "Label + dataset-balanced"): 405, ("all_all", "Label + dataset-balanced"): 135}
    actual = data.groupby(["family", "balance"]).size().to_dict()
    if actual != expected:
        raise ValueError(f"Unexpected retained row inventory: {actual}")
    return counts


def aggregate(data: pd.DataFrame) -> pd.DataFrame:
    groups = ["family", "balance", "train_model", "test_model", "train_dataset", "test_dataset", "layer"]
    summary = data.groupby(groups)[["f1", "auroc"]].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(filter(None, col)) if isinstance(col, tuple) else col for col in summary.columns]
    return summary


def macro_summary(data: pd.DataFrame) -> pd.DataFrame:
    per_seed = data.groupby(["family", "balance", "seed"])[["f1", "auroc"]].mean().reset_index()
    out = per_seed.groupby(["family", "balance"])[["f1", "auroc"]].agg(["mean", "std"]).reset_index()
    out.columns = ["_".join(filter(None, col)) if isinstance(col, tuple) else col for col in out.columns]
    return out


def fmt(mean: float, std: float, bold: bool = False, color: str | None = None, tint: str | None = None) -> str:
    value = f"{mean:.3f} $\\pm$ {std:.3f}"
    if bold and color is not None and tint is not None:
        return f"\\cellcolor{{{tint}}}\\textcolor{{{color}}}{{\\textbf{{{value}}}}}"
    if bold and color is not None:
        return f"\\textcolor{{{color}}}{{\\textbf{{{value}}}}}"
    return f"\\textbf{{{value}}}" if bold else value


def latex_escape(value: object) -> str:
    return str(value).replace("_", r"\_").replace("%", r"\%")


def write_main_tables(data: pd.DataFrame, output_dir: Path) -> None:
    macro = macro_summary(data)
    label = macro[macro["balance"].eq("Label-balanced")].set_index("family")
    all_one = data[(data.family == "all_one") & (data.balance == "Label-balanced")]

    rows = []
    row = label.loc["one_one_same"]
    rows.append(f"\\RefMark & 1 model, 1 dataset; same dataset & {fmt(row.f1_mean, row.f1_std)} & {fmt(row.auroc_mean, row.auroc_std)} \\\\")
    for seen, mark, description in [(True, r"\ModelMark", "All models, 1 dataset; same dataset"), (False, r"\ModelMark", "All models, 1 dataset; unseen dataset")]:
        subset = all_one[all_one.train_dataset.eq(all_one.test_dataset) == seen].groupby("seed")[["f1", "auroc"]].mean()
        rows.append(f"{mark} & {description} & {fmt(subset.f1.mean(), subset.f1.std())} & {fmt(subset.auroc.mean(), subset.auroc.std())} \\\\")
    for family, mark in [("one_all", r"\DataMark"), ("all_all", r"\UniversalMark")]:
        row = label.loc[family]
        rows.append(f"{mark} & {latex_escape(SCOPE[family])} & {fmt(row.f1_mean, row.f1_std)} & {fmt(row.auroc_mean, row.auroc_std)} \\\\")
    (output_dir / "main_headline_rows.tex").write_text("\n".join(rows) + "\n\\bottomrule")

    balanced = macro[macro["family"].isin(["one_all", "all_all"])].pivot(index="family", columns="balance")
    rows = []
    for family, mark in [("one_all", r"\DataMark"), ("all_all", r"\UniversalMark")]:
        if rows:
            rows.append(r"\midrule")
        significant = paired_significant(data, family)
        for index, (metric, key) in enumerate([("F1", "f1"), ("AUROC", "auroc")]):
            a, astd = balanced.loc[family, (f"{key}_mean", "Label-balanced")], balanced.loc[family, (f"{key}_std", "Label-balanced")]
            b, bstd = balanced.loc[family, (f"{key}_mean", "Label + dataset-balanced")], balanced.loc[family, (f"{key}_std", "Label + dataset-balanced")]
            head = f"{mark} & {latex_escape(SCOPE[family].split(';')[0])} & " if index == 0 else " & & "
            delta = f"{b-a:+.3f}"
            if key == "f1" and significant:
                delta = f"\\underline{{{delta}}}"
            rows.append(f"{head}{metric} & {fmt(a, astd)} & {fmt(b, bstd)} & {delta} \\\\")
    (output_dir / "main_balance_rows.tex").write_text("\n".join(rows) + "\n\\bottomrule")

    dataset = data[data.family.eq("all_all")]
    per_seed = dataset.groupby(["balance", "test_dataset", "seed"])[["f1", "auroc"]].mean().reset_index()
    ds = per_seed.groupby(["balance", "test_dataset"])[["f1", "auroc"]].agg(["mean", "std"]).reset_index()
    ds.columns = ["_".join(filter(None, col)) if isinstance(col, tuple) else col for col in ds.columns]
    rows = []
    for balance, mark in [("Label-balanced", r"\LabelBalanceMark"), ("Label + dataset-balanced", r"\DatasetBalanceMark")]:
        for name in [DATASET["belief_bank_constraints"], DATASET["belief_bank_facts"], DATASET["halu_eval"]]:
            row = ds[(ds.balance == balance) & (ds.test_dataset == name)].iloc[0]
            f1_cell = fmt(row.f1_mean, row.f1_std)
            if balance == "Label + dataset-balanced" and paired_significant(data, "all_all", name):
                f1_cell = f"\\underline{{{f1_cell}}}"
            rows.append(f"{mark} & {latex_escape(balance)} & {name} & {f1_cell} & {fmt(row.auroc_mean, row.auroc_std)} \\\\")
    (output_dir / "main_dataset_rows.tex").write_text("\n".join(rows) + "\n\\bottomrule")


def paired_significant(data: pd.DataFrame, family: str, dataset: str | None = None, alpha: float = 0.05) -> bool:
    """Paired t-test on F1 across the five seeds between the two balancing conditions.

    Per seed the arm is the macro F1 over the family's remaining dimensions; the test is on
    the five paired seed-level differences.
    """
    from scipy import stats as st

    def per_seed(balance: str) -> pd.Series:
        frame = data[(data.family == family) & (data.balance == balance)]
        if dataset is not None:
            frame = frame[frame.test_dataset == dataset]
        return frame.groupby("seed")["f1"].mean().sort_index()

    before, after = per_seed("Label-balanced"), per_seed("Label + dataset-balanced")
    index = before.index.intersection(after.index)
    if len(index) < 2:
        return False
    _, p_value = st.ttest_rel(after.loc[index], before.loc[index])
    return bool(p_value < alpha)


FAMILY_LABEL = {
    "one_one_same": r"\RefMark~1 model, 1 dataset",
    "one_one_shift": r"\RefMark~1 model, 1 dataset; unseen",
    "all_one": r"\ModelMark~all models, 1 dataset",
    "one_all": r"\DataMark~1 model, all datasets",
    "all_all": r"\UniversalMark~all models, all datasets",
}
DATASET_SHORT = {"BeliefBankConstraints": "BBC", "BeliefBankFacts": "BBF", "HaluEval": "HE"}
MODELS_ORDER = ["Llama", "Gemma", "Qwen"]
DATASETS_ORDER = ["BeliefBankConstraints", "BeliefBankFacts", "HaluEval"]


def _header(cells: list[str]) -> str:
    """One header row."""
    return "\n".join([r"\rowcolor{tableHeader}", " & ".join(cells) + r" \\"])


def _cross_table(
    caption: str,
    label: str,
    header: str,
    rows: list[str],
    align: str,
    insight: str,
    full_width: bool = False,
) -> str:
    table_start = rf"\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}{align}@{{}}}}" if full_width else rf"\begin{{tabular}}{{{align}}}"
    table_end = r"\end{tabular*}" if full_width else r"\end{tabular}"
    return "\n".join([
        r"\noindent\begin{minipage}{\textwidth}",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{6pt}",
        table_start,
        r"\toprule",
        header,
        r"\midrule",
        *rows,
        r"\bottomrule",
        table_end,
        rf"\captionof{{table}}{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{minipage}",
        rf"\insight{{{insight}}}",
        r"\vspace{1.2em}",
        "",
    ])


def write_cross_tables(data: pd.DataFrame, output_dir: Path) -> None:
    """Synthesis tables that cut across the per-condition appendix tables.

    Every value is an unweighted mean over the five seeds and over whatever dimensions the
    table does not name; each caption states which runs and dimensions are involved.
    """
    universal = data[(data.family == "all_all") & (data.balance == "Label-balanced")]
    blocks: list[str] = []

    # (1) Which factor moves F1
    all_one = data[(data.family == "all_one") & (data.balance == "Label-balanced")]
    shift_axis = pd.Series({
        "in-domain": all_one[all_one.train_dataset.eq(all_one.test_dataset)]["f1"].mean(),
        "unseen dataset": all_one[all_one.train_dataset.ne(all_one.test_dataset)]["f1"].mean(),
    })
    axes = [
        ("Evaluation dataset", universal.groupby("test_dataset")["f1"].mean()),
        ("Evaluation relation", shift_axis),
        ("Target model", universal.groupby("test_model")["f1"].mean()),
        ("Balancing", data[data.family == "all_all"].groupby("balance")["f1"].mean()),
        ("Activation type", universal.groupby("layer")["f1"].mean()),
    ]
    rows = []
    spreads = {}
    for name, series in axes:
        series = series.sort_values(ascending=False)
        spreads[name] = series.iloc[0] - series.iloc[-1]
        rows.append(f"{name} & {series.index[0]} & {series.iloc[0]:.3f} & {series.index[-1]} & {series.iloc[-1]:.3f} & {series.iloc[0]-series.iloc[-1]:.3f} \\\\")
    blocks.append(_cross_table(
        "Which factor moves F1. Each row varies one factor while averaging over the rest, so the spread is that factor's marginal effect. Basis: \\UniversalMark~all models, all datasets, label-balanced, for the evaluation-dataset, target-model and activation rows (27 conditions, 135 rows); \\ModelMark~all models, 1 dataset, label-balanced, split by whether evaluation uses the training dataset or an unseen dataset (81 conditions, 405 rows); and \\UniversalMark~all models, all datasets under both balancing conditions for the balancing row (54 conditions, 270 rows). Values are unweighted means over the five seeds and the averaged dimensions; $\\Delta$ is best minus worst.",
        "tab:cross-axis",
        _header([r"\textbf{Factor}", r"\textbf{Best level}", r"\textbf{F1}", r"\textbf{Worst level}", r"\textbf{F1}", r"$\boldsymbol{\Delta}$\textbf{F1}"]),
        rows, "lccccr",
        f"The evaluation dataset produces the largest F1 spread ({spreads['Evaluation dataset']:.3f}); activation type produces the smallest ({spreads['Activation type']:.3f}).",
    ))

    # (2) Source -> target model transfer
    one_all = data[(data.family == "one_all") & (data.balance == "Label-balanced")]
    for metric, block in [("f1", "F1"), ("auroc", "AUROC")]:
        table = one_all.pivot_table(index="train_model", columns="test_model", values=metric, aggfunc="mean")
        pairs = [(table.loc[src, tgt], src, tgt) for src in MODELS_ORDER for tgt in MODELS_ORDER if src != tgt]
        best, worst = max(pairs), min(pairs)
        rows = [f"{src} & " + " & ".join("---" if src == tgt else f"{table.loc[src, tgt]:.3f}" for tgt in MODELS_ORDER) + r" \\" for src in MODELS_ORDER]
        blocks.append(_cross_table(
            f"Source $\\rightarrow$ target model transfer ({block}). Basis: \\DataMark~1 model, all datasets, label-balanced: one source model is trained on all three datasets, the target adapter is fitted, and that target is evaluated on all three datasets (54 conditions, 270 rows). Rows are the source model, columns the target model; each cell is a mean over 3 evaluation datasets $\\times$ 3 activation types $\\times$ 5 seeds = 45 rows. The diagonal (same source and target) is not run.",
            f"tab:cross-model-{metric}",
            _header([r"\textbf{Source}", *[rf"\textbf{{{tgt}}}" for tgt in MODELS_ORDER]]),
            rows, "lccc",
            f"{best[1]}$\\rightarrow${best[2]} gives the highest {block} ({best[0]:.3f}); {worst[1]}$\\rightarrow${worst[2]} gives the lowest ({worst[0]:.3f}).",
        ))

    # (3) Dataset -> dataset transfer
    shift = data[(data.family == "one_one_shift") & (data.balance == "Label-balanced")]
    for metric, block in [("f1", "F1"), ("auroc", "AUROC")]:
        table = shift.pivot_table(index="train_dataset", columns="test_dataset", values=metric, aggfunc="mean")
        pairs = [(table.loc[src, tgt], src, tgt) for src in DATASETS_ORDER for tgt in DATASETS_ORDER if src != tgt]
        best, worst = max(pairs), min(pairs)
        rows = [f"{DATASET_SHORT[src]} & " + " & ".join("---" if src == tgt else f"{table.loc[src, tgt]:.3f}" for tgt in DATASETS_ORDER) + r" \\" for src in DATASETS_ORDER]
        blocks.append(_cross_table(
            f"Dataset $\\rightarrow$ dataset transfer ({block}). Basis: \\RefMark~1 model, 1 dataset, evaluated on an unseen dataset and label-balanced (108 conditions, 540 rows). Rows are the training dataset, columns the unseen evaluation dataset; each cell is a mean over 6 source$\\rightarrow$target model pairs $\\times$ 3 activation types $\\times$ 5 seeds = 90 rows. The diagonal, which evaluates on the training dataset, is not shown here.",
            f"tab:cross-dataset-{metric}",
            _header([r"\textbf{Train}", *[rf"\textbf{{{DATASET_SHORT[ds]}}}" for ds in DATASETS_ORDER]]),
            rows, "lccc",
            f"{DATASET_SHORT[best[1]]}$\\rightarrow${DATASET_SHORT[best[2]]} gives the highest {block} ({best[0]:.3f}); {DATASET_SHORT[worst[1]]}$\\rightarrow${DATASET_SHORT[worst[2]]} gives the lowest ({worst[0]:.3f}).",
        ))

    # (4) Balancing effect by evaluation dataset
    rows = []
    balance_f1 = {}
    for dataset in DATASETS_ORDER:
        cells = [DATASET_SHORT[dataset]]
        for family in ["all_all", "one_all"]:
            left = data[(data.family == family) & (data.balance == "Label-balanced") & (data.test_dataset == dataset)][["f1", "auroc"]].mean()
            right = data[(data.family == family) & (data.balance == "Label + dataset-balanced") & (data.test_dataset == dataset)][["f1", "auroc"]].mean()
            balance_f1[(family, dataset)] = right.f1 - left.f1
            delta_f1 = f"{right.f1-left.f1:+.3f}"
            if paired_significant(data, family, dataset):
                delta_f1 = f"\\underline{{{delta_f1}}}"
            cells += [delta_f1, f"{right.auroc-left.auroc:+.3f}"]
        rows.append(" & ".join(cells) + r" \\")
    balance_header = "\n".join([
        r"\rowcolor{tableHeader}",
        r"& \multicolumn{2}{c}{\textbf{\UniversalMark~All models, all datasets}} & \multicolumn{2}{c}{\textbf{\DataMark~1 model, all datasets}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"\rowcolor{tableHeader}",
        r"\textbf{Test} & $\Delta$F1 & $\Delta$AUROC & $\Delta$F1 & $\Delta$AUROC \\",
    ])
    blocks.append(_cross_table(
        "Effect of equalizing dataset contributions, by evaluation dataset, for two configurations. \\UniversalMark~\\emph{All models, all datasets} trains the three adapters jointly on all datasets and evaluates every model (9 conditions per balancing arm, 45 rows); \\DataMark~\\emph{1 model, all datasets} trains one source model on all datasets, fits the target adapter and evaluates that target (18 conditions, 90 rows). Each value is the label + dataset-balanced score minus the label-balanced score, a mean over the five seeds and over the configuration's target models and activation types. Negative F1 means equalizing hurts. Underlined $\\Delta$F1 values differ significantly between the two balancing conditions in a paired $t$-test over the five seeds ($p<0.05$); the test is on F1 only. The two configurations respond very differently, most sharply on BBF.",
        "tab:cross-balance",
        balance_header,
        rows, "lcccc",
        f"For \\UniversalMark~all models, all datasets, equal contributions raise HE F1 by {balance_f1[('all_all', 'HaluEval')]:+.3f} and lower BBF F1 by {balance_f1[('all_all', 'BeliefBankFacts')]:+.3f}.",
    ))

    # (5) Universal vs the best configuration per cell
    rows = []
    gaps = []
    for model_index, model in enumerate(MODELS_ORDER):
        for dataset in DATASETS_ORDER:
            group = data[(data.test_model == model) & (data.test_dataset == dataset)]
            per_config = group.groupby(["family", "balance", "layer"])["f1"].mean().sort_values(ascending=False)
            best_f1 = per_config.iloc[0]
            family, balance, layer = per_config.index[0]
            label = rf"\shortstack[l]{{{FAMILY_LABEL[family]}\\ {'L+D' if balance.startswith('Label +') else 'L'} $\cdot$ {layer.upper()}}}"
            uni = group[(group.family == "all_all") & (group.balance == "Label-balanced")]["f1"].mean()
            gaps.append((best_f1 - uni, model, dataset))
            rows.append(f"{model} & {DATASET_SHORT[dataset]} & {label} & {best_f1:.3f} & {uni:.3f} & {best_f1-uni:+.3f} \\\\")
        if model_index < len(MODELS_ORDER) - 1:
            rows.append(r"\midrule")
    blocks.append(_cross_table(
        "\\UniversalMark~All models, all datasets compared with the best configuration in each target-model $\\times$ evaluation-dataset cell. Basis: all retained rows for that cell (270 rows, covering the four training configurations, same- and unseen-dataset evaluation where applicable, both balancing conditions, 3 activation types and 5 seeds). \\emph{Best F1} is the highest seed-mean F1 among the 24 configurations available for that cell, and the third column names that configuration by model count, dataset count, balancing (L = label-balanced, L+D = also dataset-balanced), and activation type. \\emph{All models, all datasets F1} is the score of \\UniversalMark~all models, all datasets, label-balanced, for the same target model and dataset. This score is within 0.03 F1 of the best configuration on both BeliefBank datasets, but up to 0.46 lower on HaluEval, where training directly on HaluEval retains an advantage.",
        "tab:cross-best",
        _header([r"\textbf{Target}", r"\textbf{Test}", r"\textbf{Best configuration}", r"\textbf{Best F1}", r"\UniversalMark~\textbf{\shortstack{All models,\\all datasets F1}}", r"$\boldsymbol{\Delta}$\textbf{F1}"]),
        rows, "lllccr",
        f"The largest gap occurs for {max(gaps)[1]} on {DATASET_SHORT[max(gaps)[2]]} ({max(gaps)[0]:.3f} F1); the largest BeliefBank gap is {max(gap for gap, _, dataset in gaps if dataset != 'HaluEval'):.3f}.",
        full_width=True,
    ))

    (output_dir / "cross_tables.tex").write_text("\n".join(blocks))


MODEL_ICON = {"Llama": "llama", "Gemma": "gemma", "Qwen": "qwen"}
ALL_ICONS = r"\micon{llama}\,\micon{gemma}\,\micon{qwen}"


def model_cell(name: str) -> str:
    if name == "All":
        return f"{ALL_ICONS}~All"
    icon = MODEL_ICON.get(name)
    return f"\\micon{{{icon}}}~{name}" if icon else name


def appendix_insight(summary: pd.DataFrame, family: str, balance: str, block: pd.DataFrame) -> str:
    """Return one data-backed sentence for an appendix table."""
    by_dataset = block.groupby("test_dataset")["f1_mean"].mean()
    overall_f1 = block["f1_mean"].mean()
    overall_auroc = block["auroc_mean"].mean()

    if family == "one_one_same":
        return f"BBC has the highest mean F1 ({by_dataset['BeliefBankConstraints']:.3f}); HE has the lowest ({by_dataset['HaluEval']:.3f})."
    if family == "one_one_shift":
        by_layer = block.groupby("layer")["f1_mean"].mean()
        return f"Across unseen datasets, mean F1 is {overall_f1:.3f} and mean AUROC is {overall_auroc:.3f}; the attention rows have the highest mean F1 ({by_layer['attn']:.3f})."
    if family == "all_one" and balance == "Label-balanced":
        same = block[block.train_dataset.eq(block.test_dataset)]["f1_mean"].mean()
        unseen = block[block.train_dataset.ne(block.test_dataset)]["f1_mean"].mean()
        return f"Mean F1 falls from {same:.3f} on the training dataset to {unseen:.3f} on unseen datasets."
    if family == "all_one":
        baseline = summary[(summary.family == family) & (summary.balance == "Label-balanced")]
        max_change = (block.set_index(["train_model", "test_model", "train_dataset", "test_dataset", "layer"])["f1_mean"] - baseline.set_index(["train_model", "test_model", "train_dataset", "test_dataset", "layer"])["f1_mean"]).abs().max()
        return f"Dataset equalization leaves these rows unchanged (maximum absolute F1 change {max_change:.3f}) because each run trains on one dataset."
    if family == "one_all" and balance == "Label-balanced":
        return f"BBC reaches {by_dataset['BeliefBankConstraints']:.3f} mean F1, while HE reaches {by_dataset['HaluEval']:.3f}; training one model on all datasets does not close this gap."
    if family == "one_all":
        baseline = summary[(summary.family == family) & (summary.balance == "Label-balanced")]["f1_mean"].mean()
        return f"Equal dataset contributions change overall mean F1 from {baseline:.3f} to {overall_f1:.3f} ({overall_f1 - baseline:+.3f})."
    if family == "all_all" and balance == "Label-balanced":
        return f"BBC and BBF reach {by_dataset['BeliefBankConstraints']:.3f} and {by_dataset['BeliefBankFacts']:.3f} mean F1; HE remains at {by_dataset['HaluEval']:.3f}."

    baseline = summary[(summary.family == family) & (summary.balance == "Label-balanced")]
    baseline_dataset = baseline.groupby("test_dataset")["f1_mean"].mean()
    return f"Equal dataset contributions raise HE F1 by {by_dataset['HaluEval'] - baseline_dataset['HaluEval']:+.3f} and lower BBF F1 by {by_dataset['BeliefBankFacts'] - baseline_dataset['BeliefBankFacts']:+.3f}."


def write_appendix(summary: pd.DataFrame, output_dir: Path) -> None:
    families = [("one_one_same", "Label-balanced"), ("one_one_shift", "Label-balanced"), ("one_all", "Label-balanced"), ("all_one", "Label-balanced"), ("all_all", "Label-balanced"), ("one_all", "Label + dataset-balanced"), ("all_one", "Label + dataset-balanced"), ("all_all", "Label + dataset-balanced")]
    marks = {"one_one_same": r"\RefMark", "one_one_shift": r"\RefMark", "one_all": r"\DataMark", "all_one": r"\ModelMark", "all_all": r"\UniversalMark"}
    colors = {"one_one_same": "cReference", "one_one_shift": "cReference", "one_all": "cDataset", "all_one": "cModel", "all_all": "cUniversal"}
    tints = {"one_one_same": "tintRef", "one_one_shift": "tintRef", "one_all": "tintData", "all_one": "tintModel", "all_all": "tintUniversal"}
    groups = ["train_model", "test_model", "train_dataset", "test_dataset"]
    header = r"\textbf{Train model} & \textbf{Test model} & \textbf{Train dataset} & \textbf{Test dataset} & \textbf{Activation type} & \textbf{F1} & \textbf{AUROC} \\"
    lines = []
    for index, (family, balance) in enumerate(families, start=1):
        tint, color = tints[family], colors[family]
        block = summary[(summary.family == family) & (summary.balance == balance)].sort_values(groups + ["layer"]).copy()
        block["f1_best"] = block.groupby(groups)["f1_mean"].transform("max")
        block["auroc_best"] = block.groupby(groups)["auroc_mean"].transform("max")
        head = [r"\toprule", rf"\rowcolor{{{tint}}}", header, r"\midrule"]
        lines += [r"\clearpage", r"\subsection{" + marks[family] + " " + latex_escape(SCOPE[family]) + " --- " + latex_escape(balance) + "}", r"\begingroup", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{0.96}", r"\begin{longtable}{lllllcc}", r"\caption{" + latex_escape(SCOPE[family]) + ", " + latex_escape(balance) + r". Every row is a distinct experimental condition and reports mean $\pm$ standard deviation over the five seeds.}\label{tab:appendix-" + str(index) + r"}\\", *head, r"\endfirsthead", *head, r"\endhead"]
        previous = None
        for row in block.itertuples():
            current = tuple(getattr(row, column) for column in groups)
            if previous is not None and current != previous:
                lines.append(r"\midrule")
            lines.append(f"{model_cell(row.train_model)} & {model_cell(row.test_model)} & {row.train_dataset} & {row.test_dataset} & {row.layer.upper()} & {fmt(row.f1_mean, row.f1_std, row.f1_mean == row.f1_best, color, tint)} & {fmt(row.auroc_mean, row.auroc_std, row.auroc_mean == row.auroc_best, color, tint)} \\\\")
            previous = current
        lines += [r"\bottomrule", r"\end{longtable}", r"\endgroup", r"\insight{" + appendix_insight(summary, family, balance, block) + "}", ""]
    (output_dir / "appendix_all_results.tex").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed-csv", type=Path, help="Normalized all_retained_seed_results.csv.")
    source.add_argument("--artifacts-dir", type=Path, help="Original reports_ready_artifacts directory.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "generated" / "multi_source")
    args = parser.parse_args()

    if args.seed_csv is not None:
        data = pd.read_csv(args.seed_csv, float_precision="round_trip")
    else:
        artifacts = args.artifacts_dir
        data = pd.concat(
            [
                load_pairwise(artifacts),
                retained_multi(artifacts / "multi_source/results.csv", "Label-balanced"),
                retained_multi(
                    artifacts / "balanced_datasets/multi_source/results.csv",
                    "Label + dataset-balanced",
                ),
            ],
            ignore_index=True,
        )
    audit(data)
    summary = aggregate(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_main_tables(data, args.output_dir)
    write_appendix(summary, args.output_dir)
    write_cross_tables(data, args.output_dir)
    print(f"Generated five LaTeX files from {len(data)} seed-level results ({len(summary)} conditions).")


if __name__ == "__main__":
    main()
