"""Count, per probing method, the cross-LLM pairs in which it is Pareto-optimal.

For every (trainer, tester) pair, dataset and activation type, a method is
Pareto-optimal for a cost (training time or parameter count) when no other
method reaches a higher mean tester score at a lower or equal cost. Seeds are
averaged within each configuration first (the *_mean columns of
seed_summary.csv). Only pairs where every method has a valid score and cost are
counted, so all methods share the same denominator.

Writes one LaTeX table (a block per activation type, or only --layer) plus a CSV of the counts. Without
--layer it also writes, with an _avg suffix, a table whose cells are the mean of the per-activation-type
percentages.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from plot_paper_results import DATASETS, LABELS, LAYER_LABELS, LAYERS, METHODS, pareto_points

ROOT = Path(__file__).resolve().parents[2]
DATASET_HEADERS = dict(zip(DATASETS, ["BBF", "BBC", "HE"]))
COSTS = {"time": ("total_train_time_s_mean", "Time"), "params": ("total_params_mean", "Params")}
# Same best-cell highlight as generated/transfer_results.tex (needs xcolor with the table option).
HIGHLIGHT = [
    r"\definecolor{transferModel}{HTML}{E4F1EC}",
    r"\definecolor{transferBest}{HTML}{007D5B}",
    r"\providecommand{\transferBestScore}[1]{\cellcolor{transferModel}\textcolor{transferBest}{\textbf{#1}}}",
]


def pareto_counts(summary, metric, layer):
    """Rows of (dataset, cost, method, pareto_pairs, n_pairs) for one activation type."""
    data = summary[(summary.family == "cross_llm") & (summary.role == "tester") & (summary.layer_type == layer)]
    score_col = f"{metric}_mean"
    rows = []
    for dataset in DATASETS:
        part = data[data.train_dataset == dataset]
        columns = [score_col] + [column for column, _ in COSTS.values()]
        table = part.set_index(["trainer", "tester", "method"])[columns].unstack("method")
        table = table[np.isfinite(table).all(axis=1)]
        missing = set(METHODS) - set(table[score_col].columns)
        if table.empty or missing:
            raise ValueError(f"No complete LLM pair for {dataset} | {layer} (missing: {sorted(missing)})")
        scores = table[score_col][METHODS]
        for cost, (column, _) in COSTS.items():
            costs = table[column][METHODS]
            hits = pd.Series(0, index=METHODS)
            for pair in scores.index:
                points = pd.DataFrame({"cost": costs.loc[pair], "score": scores.loc[pair]})
                frontier = set(pareto_points(points.itertuples(index=False, name=None)))
                hits += [tuple(points.loc[m]) in frontier for m in METHODS]
            rows += [{"layer_type": layer, "dataset": dataset, "cost": cost, "method": m,
                      "pareto_pairs": int(hits[m]), "n_pairs": len(scores),
                      "pareto_percent": 100 * int(hits[m]) / len(scores)} for m in METHODS]
    return pd.DataFrame(rows)


def layer_rows(counts, groups):
    """Method rows for one activation type, or the mean over the activation types in counts.

    The percentage is computed per activation type (Total pools the datasets: total hits / total
    pairs), then averaged over activation types. The column maximum is highlighted.
    """
    columns = []
    for dataset, _ in groups:
        for cost in COSTS:
            part = counts[counts.cost == cost]
            if dataset != "total":
                part = part[part.dataset == dataset]
            sums = part.groupby(["layer_type", "method"])[["pareto_pairs", "n_pairs"]].sum()
            percent = 100 * sums.pareto_pairs / sums.n_pairs
            columns.append(percent.groupby("method").mean().reindex(METHODS))

    def cell(column, method):
        text = f"{column[method]:.0f}\\%"
        best = column.max()
        return rf"\transferBestScore{{{text}}}" if best > 0 and np.isclose(column[method], best) else text

    return [" & ".join([LABELS[m]] + [cell(column, m) for column in columns]) + r" \\" for m in METHODS]


def latex_table(counts, layers, metric_label, average=False):
    """One table: a block of method rows per activation type, (dataset, cost) columns."""
    groups = [(d, DATASET_HEADERS[d]) for d in DATASETS] + [("total", "Total")]
    width = 1 + 2 * len(groups)
    spec = "l" + "cc" * len(groups)
    head = " & ".join([""] + [rf"\multicolumn{{2}}{{c}}{{\textbf{{{name}}}}}" for _, name in groups])
    rules = "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(groups)))
    sub = " & ".join([r"\textbf{Method}"] + [COSTS[c][1] for _ in groups for c in COSTS])
    body = []
    if average:
        body += layer_rows(counts, groups)
    for i, layer in enumerate([] if average else layers):
        if len(layers) > 1:
            if i:
                body.append(r"\midrule")
            body.append(rf"\multicolumn{{{width}}}{{@{{}}l}}{{\textit{{{LAYER_LABELS[layer]}}}}} \\")
        body += layer_rows(counts[counts.layer_type == layer], groups)
    n_pairs = int(counts.n_pairs.max())
    if average:
        scope = ", averaged over the attention, hidden-state and MLP activation types"
    elif len(layers) > 1:
        scope = ""
    else:
        scope = f", {LAYER_LABELS[layers[0]] if layers[0] == 'mlp' else LAYER_LABELS[layers[0]].lower()} activations"
    per = " per dataset and activation type" if average else " per dataset"
    caption = (f"Percentage of cross-LLM pairs ($n = {n_pairs}${per}; Total pools the three datasets) "
               f"in which each method is Pareto-optimal "
               f"(tester {metric_label} vs.\\ training time or parameter count){scope}. "
               f"Bold: column maximum{' within each activation type' if len(layers) > 1 and not average else ''}.")
    label = "tab:pareto-avg" if average else "tab:pareto" if len(layers) > 1 else f"tab:pareto-{layers[0]}"
    return "\n".join([
        r"\begin{table}[t]", r"\centering", r"\small", *HIGHLIGHT,
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}", r"\toprule",
        head + r" \\", rules, sub + r" \\", r"\midrule",
        *body, r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary-csv", type=Path, default=ROOT / "output/paper_figures/seed_summary.csv",
                        help="Per-configuration seed_summary.csv written by plot_paper_results.py.")
    parser.add_argument("--metric", choices=["accuracy", "precision", "recall", "f1", "auroc"], default="f1")
    parser.add_argument("--layer", choices=LAYERS, default=None,
                        help="Only this activation type; default: all activation types in one table.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output .tex file (default: generated/pareto_optimality_<metric>[_<layer>].tex); "
                             "the CSV is written next to it.")
    args = parser.parse_args()

    summary = pd.read_csv(args.summary_csv)
    layers = [args.layer] if args.layer else LAYERS
    metric_label = {"f1": "F1", "auroc": "AUROC"}.get(args.metric, args.metric)
    output = args.output or ROOT / "generated" / (
        f"pareto_optimality_{args.metric}{'_' + args.layer if args.layer else ''}.tex")
    counts = pd.concat([pareto_counts(summary, args.metric, layer) for layer in layers], ignore_index=True)
    header = ("% Generated by scripts/O4A_experiments/generate_pareto_table.py\n"
              "% Requires \\usepackage{booktabs} and \\usepackage[table]{xcolor}\n\n")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(header + latex_table(counts, layers, metric_label) + "\n", encoding="utf-8")
    counts.to_csv(output.with_suffix(".csv"), index=False)
    print(f"Wrote the table to {output} and counts to {output.with_suffix('.csv')}")
    if len(layers) > 1:
        average = output.with_name(f"{output.stem}_avg{output.suffix}")
        average.write_text(header + latex_table(counts, layers, metric_label, average=True) + "\n", encoding="utf-8")
        print(f"Wrote the table averaged over activation types to {average}")


if __name__ == "__main__":
    main()
