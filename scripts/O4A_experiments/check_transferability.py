"""Measure how often target scores meet the relative threshold and beat the target baseline.

The first check is target >= K * source. For each configuration, the paper reports
both this check alone and the stricter definition of successful transfer (both checks).

Three settings are checked:
  cross_llm         m_i != m_j, t_1 == t_2   (results/experiments, tester role)
  cross_type        m_i == m_j, t_1 != t_2   (results/cross_domain_probers, single-LLM runs)
  cross_llm_type    m_i != m_j, t_1 != t_2   (results/cross_domain_probers, tester role)

The reference score(D, H(m_i, t_1)) is always the in-domain trainer score from results/experiments.
The trainer columns of the cross_domain_probers CSVs are measured on t_2, so they are not used.

Scores are averaged over the seeds where both source and target are valid, then compared; the number
of seeds that pass individually is reported too. Because a low reference makes K * reference easy to
reach, each configuration also records whether the target beats a trivial detector: always predicting
"hallucinated" for F1 (2p / (1 + p), with p the hallucination rate of the test split), 0.5 for AUROC.
The two counts have the same denominator, including configurations failing the first check.

Standard library only. Run from anywhere:
    python scripts/O4A_experiments/check_transferability.py --ks 0.8 0.9 0.95
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]

METHODS = {
    "ridge_regressor": "LA-LP", "procrustes": "Procrustes", "cka": "CKA", "cca": "CCA",
    "hybrid": "NA-LP", "full_nonlinear": "NA-NP", "reduced_nonlinear": "AEA-NP", "one_for_all": "JL",
}
# These methods differ only in the aligner, so within one LLM they are the same detector.
SAME_DETECTOR = ("procrustes", "cka", "cca")
DATASETS = {"belief_bank_facts": "BBF", "belief_bank_constraints": "BBC", "halu_eval": "HE"}
FAMILIES = {"cross_llm": "Cross-LLM", "cross_type": "Cross-type", "cross_llm_type": "Cross-LLM and type"}
METRICS = {"f1": "F1", "auroc": "AUROC"}
CONFIG_KEYS = ["family", "source_model", "target_model", "source_type", "target_type", "layer_type", "method"]


def number(value):
    """Parse a CSV cell; missing, "ERROR" and non-finite cells become None."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def positive_rate(accuracy, precision, recall):
    """Recover the share of hallucinated test samples from the stored metrics (None if undetermined)."""
    if None in (accuracy, precision, recall) or precision == 0 or recall == 0:
        return None
    # error rate = FP + FN = p * (recall * (1 - precision) / precision + 1 - recall)
    errors_per_positive = recall * (1 - precision) / precision + 1 - recall
    return (1 - accuracy) / errors_per_positive if errors_per_positive > 1e-9 else None


def read_rows(results_dir, folder, pattern):
    paths = sorted((results_dir / folder).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No result CSVs match {results_dir / folder / pattern}")
    for path in paths:
        with path.open(newline="", encoding="utf-8") as stream:
            yield from csv.DictReader(stream)


def load_scores(results_dir):
    """Return references, targets (both {config: {seed: {metric: score}}}) and hallucination rates."""
    reference, target = defaultdict(dict), defaultdict(dict)
    rates = defaultdict(list)

    def scores(row, prefix, model, dataset):
        rate = positive_rate(*(number(row[f"{prefix}_{m}"]) for m in ("accuracy", "precision", "recall")))
        if rate is not None:
            rates[model, dataset].append(rate)
        return {metric: number(row[f"{prefix}_{metric}"]) for metric in METRICS}

    for row in read_rows(results_dir, "experiments", "*/seed_*/results_*.csv"):
        source, tester, dataset, layer = row["trainer"], row["tester"], row["dataset"], row["layer_type"]
        for method in METHODS:
            # The in-domain score does not depend on the tester, so any valid pair can supply it.
            known = reference[source, dataset, layer, method].setdefault(row["seed"], {})
            for metric, value in scores(row, f"{method}_trainer", source, dataset).items():
                if value is None:
                    continue
                if not math.isclose(known.setdefault(metric, value), value, abs_tol=1e-6):
                    raise ValueError(f"Conflicting in-domain {metric}: {source}/{dataset}/{layer}/{method}/"
                                     f"seed {row['seed']}: {known[metric]} vs {value}")
            config = ("cross_llm", source, tester, dataset, dataset, layer, method)
            target[config][row["seed"]] = scores(row, f"{method}_tester", tester, dataset)

    for row in read_rows(results_dir, "cross_domain_probers", "*/seed_*/results.csv"):
        source, train, test = row["model"], row["train_dataset"], row["activation_dataset"]
        if train == test:
            continue
        cross_llm = "tester_model" in row
        tester = row["tester_model"] if cross_llm else source
        for method in METHODS:
            config = ("cross_llm_type" if cross_llm else "cross_type", source, tester, train, test,
                      row["layer_type"], method)
            prefix = f"{method}_tester" if cross_llm else method
            target[config][row["seed"]] = scores(row, prefix, tester, test)
    return reference, target, {key: median(values) for key, values in rates.items()}


def evaluate(reference, target, rates, ks):
    """One record per (configuration, metric, K)."""
    records = []
    for config, seeds in sorted(target.items()):
        _, source, tester, train, test, layer, method = config
        in_domain = reference.get((source, train, layer, method), {})
        for metric in METRICS:
            pairs = [(in_domain.get(seed, {}).get(metric), values[metric]) for seed, values in seeds.items()]
            pairs = [(ref, tgt) for ref, tgt in pairs if ref is not None and tgt is not None]
            if not pairs:
                raise ValueError(f"No seed has both a source and a target {metric} for {config}")
            ref_mean, tgt_mean = mean(p[0] for p in pairs), mean(p[1] for p in pairs)
            rate = rates[tester, test]
            trivial = 2 * rate / (1 + rate) if metric == "f1" else 0.5
            for k in ks:
                records.append({
                    **dict(zip(CONFIG_KEYS, config)), "metric": metric, "k": k,
                    "source_score": ref_mean, "target_score": tgt_mean,
                    "retention": tgt_mean / ref_mean if ref_mean else math.nan,
                    "required_score": k * ref_mean,
                    "transferable": tgt_mean >= k * ref_mean - 1e-12,
                    "n_seeds": len(pairs),
                    "n_seeds_transferable": sum(tgt >= k * ref - 1e-12 for ref, tgt in pairs),
                    "trivial_score": trivial, "beats_trivial": tgt_mean > trivial,
                })
    return records


def count(records):
    """(transferable, transferable and better than trivial, total)"""
    passed = [r for r in records if r["transferable"]]
    return len(passed), sum(r["beats_trivial"] for r in passed), len(records)


def summarize(records, ks):
    """Counts by method and by source -> target type, for each setting, metric and K."""
    groups = defaultdict(list)
    for r in records:
        base = (r["metric"], r["family"])
        groups[(*base, "method", METHODS[r["method"]], r["k"])].append(r)
        if r["family"] != "cross_type" or r["method"] not in SAME_DETECTOR:
            direction = f"{DATASETS[r['source_type']]}->{DATASETS[r['target_type']]}"
            groups[(*base, "types", direction, r["k"])].append(r)
            groups[(*base, "all", "all", r["k"])].append(r)
    summary = []
    for (metric, family, group_by, group, k), members in groups.items():
        passed, informative, total = count(members)
        summary.append({
            "metric": metric, "family": family, "group_by": group_by, "group": group, "k": k,
            "transferable": passed, "transferable_and_beats_trivial": informative, "total": total,
            "share": passed / total, "median_retention": median(r["retention"] for r in members),
        })
    return summary


HIGHLIGHT = [
    r"\definecolor{transferModel}{HTML}{E4F1EC}",
    r"\definecolor{transferBest}{HTML}{007D5B}",
    r"\providecommand{\transferBestScore}[1]{\cellcolor{transferModel}\textcolor{transferBest}{\textbf{#1}}}",
]


def latex_table(summary, metric, ks):
    """Percentage of transferable configurations per method; in parentheses, those that also beat the trivial detector."""
    cells = {(s["family"], s["group"], s["k"]): s for s in summary
             if s["metric"] == metric and s["group_by"] == "method"}

    def line(family, method):
        row = [method]
        for k in ks:
            s = cells[family, method, k]
            text = f"{100 * s['share']:.1f} ({100 * s['transferable_and_beats_trivial'] / s['total']:.1f})"
            best = max(cells[family, m, k]["share"] for m in METHODS.values())
            row.append(rf"\transferBestScore{{{text}}}" if best > 0 and s["share"] == best else text)
        return " & ".join(row) + r" \\"

    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize", *HIGHLIGHT,
        rf"\caption{{Percentage of configurations with target {METRICS[metric]} at least $K$ times source "
        rf"{METRICS[metric]}, using seed means. Parentheses give the percentage of all configurations "
        r"that also beat the " + ("always-positive baseline" if metric == "f1" else "chance level of 0.5")
        + r". Bold marks the largest percentage outside parentheses within each setting and column. "
        r"Methods with the same source probe coincide in the cross-type setting.}",
        rf"\label{{tab:transferability-{metric}}}",
        rf"\begin{{tabular}}{{@{{}}l{'c' * len(ks)}@{{}}}}", r"\toprule",
        " & ".join(["", *(f"$K={k:g}$" for k in ks)]) + r" \\",
    ]
    for family, title in FAMILIES.items():
        lines += [r"\midrule", rf"\multicolumn{{{len(ks) + 1}}}{{@{{}}l}}{{\textbf{{{title}}}}} \\"]
        for label in METHODS.values():
            lines.append(line(family, label))
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n"


def latex_table_family_mean(summary, metric, ks):
    """Like latex_table, but each cell is the mean of the method's shares over the three settings."""
    cells = {(s["family"], s["group"], s["k"]): s for s in summary
             if s["metric"] == metric and s["group_by"] == "method"}

    def shares(method, k):
        """(mean transferable share, mean transferable-and-beats-trivial share) over the settings."""
        members = [cells[family, method, k] for family in FAMILIES]
        return (mean(s["share"] for s in members),
                mean(s["transferable_and_beats_trivial"] / s["total"] for s in members))

    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize", *HIGHLIGHT,
        rf"\caption{{Percentage of configurations with target {METRICS[metric]} at least $K$ times source "
        rf"{METRICS[metric]}, averaged equally over the three settings. "
        r"Parentheses give the percentage meeting both this threshold and the requirement to beat the "
        + ("always-positive detector" if metric == "f1" else "chance level of 0.5")
        + r". Bold marks the largest value outside parentheses in each column.}",
        rf"\label{{tab:transferability-{metric}-avg}}",
        rf"\begin{{tabular}}{{@{{}}l{'c' * len(ks)}@{{}}}}", r"\toprule",
        " & ".join(["", *(f"$K={k:g}$" for k in ks)]) + r" \\", r"\midrule",
    ]
    for label in METHODS.values():
        row = [label]
        for k in ks:
            share, informative = shares(label, k)
            text = f"{100 * share:.1f} ({100 * informative:.1f})"
            best = max(shares(m, k)[0] for m in METHODS.values())
            row.append(rf"\transferBestScore{{{text}}}" if best > 0 and math.isclose(share, best) else text)
        lines.append(" & ".join(row) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def threshold(value):
    k = float(value)
    if not 0 < k <= 1:
        raise argparse.ArgumentTypeError(f"K must be in (0, 1], got {value}")
    return k


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ks", type=threshold, nargs="+", default=[0.8, 0.85, 0.9, 0.95, 1.0],
                        help="Retention thresholds K (default: 0.8 0.85 0.9 0.95 1.0).")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results",
                        help="Directory containing experiments/ and cross_domain_probers/.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/transferability",
                        help="Where the per-configuration and summary CSVs are written.")
    parser.add_argument("--latex", type=Path, default=ROOT / "generated/transferability.tex",
                        help="Output LaTeX file with one table per metric. A second file with an _avg suffix "
                             "holds the tables averaged over the three settings.")
    args = parser.parse_args()
    ks = sorted(set(args.ks))

    records = evaluate(*load_scores(args.results_dir), ks)
    summary = summarize(records, ks)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.latex.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "configurations.csv", records)
    write_csv(args.output_dir / "summary.csv", summary)
    args.latex.write_text("\n".join(latex_table(summary, metric, ks) for metric in METRICS), encoding="utf-8")
    avg_latex = args.latex.with_name(f"{args.latex.stem}_avg{args.latex.suffix}")
    avg_latex.write_text("\n".join(latex_table_family_mean(summary, metric, ks) for metric in METRICS),
                         encoding="utf-8")

    for metric, metric_label in METRICS.items():
        print(f"\n{metric_label}: transferable / total (in brackets: also better than a trivial detector)")
        for family, title in FAMILIES.items():
            rows = [s for s in summary if (s["metric"], s["family"], s["group_by"]) == (metric, family, "all")]
            for s in sorted(rows, key=lambda s: s["k"]):
                print(f"  {title:<20} K={s['k']:<5g} {s['transferable']:>4}/{s['total']:<4} "
                      f"{100 * s['share']:5.1f}%  [{s['transferable_and_beats_trivial']}]")
    print(f"\nWrote {args.output_dir / 'configurations.csv'}, {args.output_dir / 'summary.csv'}, {args.latex} and {avg_latex}")


if __name__ == "__main__":
    main()
