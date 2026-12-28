"""Rebuild the manuscript summary tables from plot_paper_results.py's seed_records.csv."""
import argparse
from pathlib import Path

import pandas as pd

from plot_paper_results import (
    CODES, DATASETS, KEYS, LABELS, METHODS, ROOT, SEEDS,
    aggregate, macro_stats, paper_panel, pareto_points,
)

FAMILIES = {"cross_llm": 108, "cross_domain": 72, "cross_llm_domain": 216}


def independent_costs(records):
    """Match A->B with B->A on the dataset, activation and split seed."""
    keys = ["trainer", "tester", "train_dataset", "layer_type", "seed"]
    costs = ["detector_time_s", "detector_params"]
    fits = records.loc[(records.family == "cross_llm") & (records.role == "trainer")
                       & (records.method == "ridge_regressor"), keys + costs].set_index(keys, verify_integrity=True)
    reverse = fits.swaplevel("trainer", "tester").rename_axis(keys)
    paired = fits + reverse
    if paired.empty or paired.isna().any().any():
        raise ValueError("Missing or invalid reciprocal logistic fit")
    return paired.rename(columns={"detector_time_s": "total_train_time_s",
                                  "detector_params": "total_params"}).reset_index()


def table(label, caption, headings, rows, groups=()):
    header = []
    if groups:
        header.append(" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{name}}}" for name in groups) + r" \\")
    return "\n".join([r"\begin{table*}[t]", r"\centering\small", rf"\caption{{{caption}}}",
                      rf"\label{{tab:{label}}}", r"\begin{tabular}{@{}l" + "c"*headings.count("&") + "@{}}",
                      r"\toprule", *header, headings + r" \\", r"\midrule",
                      *[" & ".join(row) + r" \\" for row in rows],
                      r"\bottomrule", r"\end{tabular}", r"\end{table*}"])


def overview(records):
    if records.duplicated(KEYS + ["seed"]).any() or set(records.seed) != set(SEEDS):
        raise ValueError("Duplicate or unexpected seeds")
    summary = aggregate(records)
    scores = {}
    for family, n in FAMILIES.items():
        for metric in ("f1", "auroc"):
            panel, coverage = paper_panel(records.assign(score=records[metric]), family)
            if coverage["common_configs"] != n or coverage["available_configs"] != n:
                raise ValueError(f"Unexpected {family} coverage: {coverage}")
            scores[family, metric] = macro_stats(panel)["mean"]
    rows = [[LABELS[m], *(f"{v[m]:.3f}" for v in scores.values())] for m in METHODS]
    yield table("score-overview",
                "Mean F1 and AUROC when the model, the type, or both change. "
                "We average over seeds within each configuration, then give equal weight to configurations "
                "(108, 72 and 216 per method, respectively).",
                "Method" + " & F1 & AUROC"*3, rows, ["Model", "Type", "Both"])
    data = summary[(summary.family == "cross_llm") & (summary.role == "tester")]
    by_dataset = data.groupby(["method", "train_dataset"])[["f1_mean", "auroc_mean"]].mean()
    rows = [[LABELS[m], *(f"{v:.3f}" for d in DATASETS for v in by_dataset.loc[m, d])] for m in METHODS]
    yield table("dataset-overview",
                "Same-type tester scores by dataset. Each mean covers 12 ordered model pairs and three activation types.",
                "Method" + " & F1 & AUROC"*3, rows, ["BBF", "BBC", "HE"])
    jl = summary[(summary.method == "one_for_all") & (summary.train_dataset != summary.eval_dataset)
                 & (summary.role != "trainer")]
    means = jl.groupby(["train_dataset", "eval_dataset", "role"])[["f1_mean", "auroc_mean"]].mean()
    rows = [[CODES[x] + r"$\to$" + CODES[y], *(f"{v:.3f}" for role in ("single", "tester")
             for v in means.loc[(x, y, role), :])] for x in DATASETS for y in DATASETS if x != y]
    yield table("jl-directions",
                "JL transfer from source to target type for a fixed model (12 configurations per direction) "
                "or a change of model (36). F, L and C denote BBF, BBC and HaluEval.",
                "Direction" + " & F1 & AUROC"*2, rows, ["Same model", "Different model"])
    fits = records[(records.family == "cross_llm") & (records.role == "tester")]
    costs = {"Two local probes": independent_costs(records),
             "LA-LP": fits[fits.method == "ridge_regressor"], "JL": fits[fits.method == "one_for_all"]}
    rows = []
    for label, frame in costs.items():
        fields = ["total_train_time_s", "total_params"]
        groups = frame.groupby(["train_dataset", "seed"])
        if (len(groups) != len(SEEDS) * len(DATASETS) or not groups.size().eq(36).all()
                or frame[fields].isna().any().any()):
            raise ValueError(f"Invalid cost panel for {label}")
        per_seed = groups[fields].mean()
        time = per_seed.total_train_time_s.groupby(level=0).agg(["mean", "std"])
        rows.append([label, *(rf"{time.at[d, 'mean']:.1f} $\pm$ {time.at[d, 'std']:.1f}" for d in DATASETS),
                     f"{per_seed.total_params.mean():,.0f}"])
    yield table("fit-overview",
                "Fitting time in seconds and mean stored parameter count. Each seed averages 12 ordered pairs "
                "and three activation types per dataset. Times show the mean and sample SD over ten seeds. "
                "The local baseline sums two logistic regression fits, excluding alignment.",
                "Pipeline & BBF & BBC & HE & Parameters", rows)
    pair = data[(data.trainer == "Falcon3-7B-Base") & (data.tester == "gemma-2-9b-it")]
    rows = []
    for method in METHODS:
        counts = []
        for metric in ("f1_mean", "auroc_mean"):
            for cost in ("total_train_time_s_mean", "total_params_mean"):
                hits = 0
                for _, group in pair.groupby(["train_dataset", "layer_type"]):
                    points = group.set_index("method")[[cost, metric]]
                    hits += tuple(points.loc[method]) in pareto_points(points.to_numpy())
                counts.append(str(hits))
        rows.append([LABELS[method], *counts])
    yield table("pair-frontiers",
                r"Falcon$\to$Gemma. Number of dataset and activation combinations (out of nine) "
                "on each Pareto frontier, computed separately for each score and cost.",
                "Method & Time & Parameters & Time & Parameters", rows, ["F1", "AUROC"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=ROOT / "output/paper_figures/seed_records.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "generated/paper_overview.tex")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n\n".join(overview(pd.read_csv(args.records))) + "\n", encoding="utf-8")
