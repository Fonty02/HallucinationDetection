"""Generate the six LaTeX transfer tables from verified experiment CSVs."""

import argparse
import ast
import csv
import math
import re
from collections import defaultdict, Counter
from itertools import permutations
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]


def build_transfer_rows(summary_path, results_dir):
    """Check the summary against all per-seed runs and assemble the table rows."""
    plot = ast.parse(Path(__file__).with_name("plot_paper_results.py").read_text(encoding="utf-8"))
    constants = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in plot.body if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"MODELS", "METHODS", "DATASETS", "LAYERS", "SEEDS", "KEYS"}
    }
    models = dict(zip(constants["MODELS"], ["falcon", "gemma", "llama", "qwen"]))
    model_order = [constants["MODELS"][i] for i in [0, 2, 3, 1]]
    datasets = dict(zip(constants["DATASETS"], ["BBF", "BBC", "HE"]))
    layers = constants["LAYERS"]
    methods = dict(zip(constants["METHODS"], ["LA-LP", "Procrustes", "CKA", "CCA", "NA-LP", "NA-NP", "AEA-NP", "JL"]))
    metrics = ("f1", "auroc")
    expected_seeds = set(constants["SEEDS"])
    dataset_pairs = [(s, d) for d in datasets for s in datasets if s != d]

    with summary_path.open(newline="", encoding="utf-8") as stream:
        summary = {tuple(r[k] for k in constants["KEYS"]): r for r in csv.DictReader(stream)}
    if len(summary) != 5760:
        raise ValueError(f"{summary_path}: expected 5760 summary rows, found {len(summary)}.")

    def numeric(value):
        try:
            value = float(value)
            return value if math.isfinite(value) else math.nan
        except (TypeError, ValueError):
            return math.nan

    raw = defaultdict(dict)
    for folder, pattern in [("experiments", "*/seed_*/results_*.csv"), ("cross_domain_probers", "*/seed_*/results.csv")]:
        for path in sorted((results_dir / folder).glob(pattern)):
            with path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    is_classic = folder == "experiments"
                    is_single = not is_classic and "tester_model" not in row
                    family = "cross_llm" if is_classic else "cross_domain" if is_single else "cross_llm_domain"
                    trainer = row["trainer"] if is_classic else row["model"]
                    tester = row["tester"] if is_classic else row.get("tester_model", trainer)
                    train = row["dataset"] if is_classic else row["train_dataset"]
                    test = train if is_classic else row["activation_dataset"]
                    seed = int(row["seed"])
                    for method in methods:
                        for role in ["single"] if is_single else ["trainer", "tester"]:
                            key = (family, trainer, tester, train, test, row["layer_type"], method, role)
                            prefix = method if is_single else f"{method}_{role}"
                            assert seed not in raw[key]
                            values = {metric: numeric(row.get(f"{prefix}_{metric}")) for metric in metrics}
                            if is_classic and role == "tester":
                                for total, sources in {
                                    "total_train_time_s": ["detector_time_s", "aligner_time_s", "ae_trainer_time_s", "ae_tester_time_s"],
                                    "total_params": ["detector_params", "aligner_params", "ae_trainer_params", "ae_tester_params"],
                                }.items():
                                    values[total] = sum(numeric(row.get(f"{method}_{part}")) for part in sources)
                            raw[key][seed] = values
    if raw.keys() != summary.keys():
        raise ValueError(f"CSV results in {results_dir} do not match the configurations in {summary_path}.")
    for key, readings in raw.items():
        assert set(readings) == expected_seeds
        for metric in next(iter(readings.values())):
            values = [r[metric] for r in readings.values() if math.isfinite(r[metric])]
            assert len(values) == int(summary[key][metric + "_n"])
            if values:
                assert math.isclose(mean(values), float(summary[key][metric + "_mean"]), abs_tol=1e-14)
            if len(values) > 1 and metric != "total_params":
                assert math.isclose(stdev(values), float(summary[key][metric + "_std"]), abs_tol=1e-14)

    begin = r"""
% Source: output/paper_figures/seed_summary.csv.
% Verified against results/experiments/*/seed_*/results_*.csv and
% results/cross_domain_probers/*/seed_*/results.csv.
\begingroup
\graphicspath{{generated/}{latex/}{./}}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{0.96}
\setlength{\LTpre}{4pt}
\setlength{\LTpost}{4pt}
\definecolor{transferHeading}{HTML}{ECEFF3}
\definecolor{transferModel}{HTML}{E4F1EC}
\definecolor{transferDomain}{HTML}{F7F0DE}
\definecolor{transferCombined}{HTML}{F5EAF1}
\definecolor{transferOverview}{HTML}{ECEEF0}
\definecolor{transferBest}{HTML}{007D5B}
\definecolor{transferTesterFill}{HTML}{E3ECF7}
\definecolor{transferTesterBest}{HTML}{1F5A96}
\newcommand{\transferIcon}[1]{%
  \raisebox{\dimexpr0.5ex-0.5\height}{\includegraphics[height=1.5ex]{transfer-icon-#1.pdf}}}
\newcommand{\transferBestScore}[1]{\cellcolor{transferModel}\textcolor{transferBest}{\textbf{#1}}}
\newcommand{\transferBestTester}[1]{\cellcolor{transferTesterFill}\textcolor{transferTesterBest}{\textbf{#1}}}
\newcommand{\transferCount}[1]{\textsuperscript{[#1]}}
\newcommand{\transferHead}{%
  \toprule
  \rowcolor{transferHeading}
  \textbf{LLMs} & \textbf{Datasets} & \textbf{Method} & \textbf{Eval.} &
  \multicolumn{2}{c}{\textbf{Attention}} &
  \multicolumn{2}{c}{\textbf{Hidden states}} &
  \multicolumn{2}{c}{\textbf{MLP}} \\
  \midrule}
\newcommand{\transferSection}[2]{%
  \addlinespace[2pt]
  \rowcolor{#1}
  \multicolumn{10}{@{}l@{}}{\hspace{4pt}\strut\textbf{#2}} \\*
  \addlinespace[1pt]}
\begin{longtable}{@{}ll ll cc cc cc@{}}
\caption{Complete transfer results, aggregated comparisons, and training costs.}
\label{tab:transfer-results}\\
\transferHead
\endfirsthead
\multicolumn{10}{@{}l@{}}{\textit{Table \thetable\ continued}}\\
\transferHead
\endhead
\bottomrule
\endfoot
\bottomrule
\endlastfoot
\multicolumn{10}{@{}l@{}}{%
  \transferIcon{falcon}~Falcon \quad \transferIcon{llama}~Llama \quad
  \transferIcon{qwen}~Qwen \quad \transferIcon{gemma}~Gemma} \\*
\multicolumn{10}{@{}l@{}}{%
  BBF = BeliefBank Facts \quad BBC = BeliefBank Constraints \quad HE = HaluEval} \\*
\multicolumn{10}{@{}l@{}}{%
  Arrows run from training to evaluation. Tr. = trainer; Te. = tester; Same = same LLM.} \\*
\multicolumn{10}{@{}l@{}}{%
  Score pairs are F1 then AUROC (mean $\pm$ sample SD). Brackets give valid seed counts below ten.} \\*
\multicolumn{10}{@{}l@{}}{%
  Bold marks the highest unrounded mean across methods within each detailed comparison.} \\*
""".strip()
    lines = [begin]
    row_count = Counter()

    def add_row(fields, group):
        assert len(fields) == 10
        lines.append(" & ".join(fields) + r" \\")
        row_count[group] += 1

    def add_spanned_row(fields, group):
        lines.append(" & ".join(fields) + r" \\")
        row_count[group] += 1

    def section(color, title):
        lines.append(rf"\transferSection{{{color}}}{{{title}}}")

    def direction(a, b, names, fmt):
        first = fmt(names[a])
        return first if a == b else first + r"\(\to\)" + fmt(names[b])

    def model_direction(a, b):
        return direction(a, b, models, lambda x: rf"\transferIcon{{{x}}}")

    def dataset_direction(a, b):
        return direction(a, b, datasets, str)

    def score(row, metric, best, role="trainer"):
        n = int(row[f"{metric}_n"])
        if n == 0:
            return r"\textemdash"
        value = f"{float(row[f'{metric}_mean']):.3f}"
        if n > 1:
            value += rf" $\pm$ {float(row[f'{metric}_std']):.3f}"
        if best:
            macro = "transferBestScore" if role == "trainer" else "transferBestTester"
            value = rf"\{macro}{{{value}}}"
        return value + (rf"\transferCount{{{n}}}" if n < len(expected_seeds) else "")

    def group_rule(index):
        if index:
            lines.append(r"\midrule")

    pairs = list(permutations(model_order, 2))
    same_model_pairs = [(m, m) for m in model_order]
    matched_datasets = [(d, d) for d in datasets]
    activation_metrics = [(layer, metric) for layer in layers for metric in metrics]
    detail_keys = set()

    for color, title, family, llm_pairs, data_pairs, roles in [
        ("transferModel", "Cross-LLM transfer within one hallucination type", "cross_llm", pairs, matched_datasets, [("trainer", "Tr."), ("tester", "Te.")]),
        ("transferDomain", "Cross-type transfer within one LLM", "cross_domain", same_model_pairs, dataset_pairs, [("single", "Same")]),
        ("transferCombined", "Simultaneous cross-LLM and cross-type transfer", "cross_llm_domain", pairs, dataset_pairs, [("trainer", "Tr."), ("tester", "Te.")]),
    ]:
        section(color, title)
        index = 0
        for trainer, tester in llm_pairs:
            for train, test in data_pairs:
                group_rule(index)
                index += 1
                by_role = {}
                for role, _ in roles:
                    for layer in layers:
                        by_role[role, layer] = {}
                        for method in methods:
                            key = (family, trainer, tester, train, test, layer, method, role)
                            by_role[role, layer][method] = summary[key]
                            detail_keys.add(key)
                maxima = {
                    (role, layer, metric): max(float(r[f"{metric}_mean"]) for r in by_role[role, layer].values())
                    for role, _ in roles for layer, metric in activation_metrics
                }
                for method, name in methods.items():
                    for role, role_label in roles:
                        values = []
                        for layer, metric in activation_metrics:
                            row = by_role[role, layer][method]
                            values.append(score(row, metric, float(row[f"{metric}_mean"]) == maxima[role, layer, metric], role))
                        add_row([model_direction(trainer, tester), dataset_direction(train, test), name, role_label, *values], family)

    assert detail_keys == summary.keys()
    assert row_count == {"cross_llm": 576, "cross_domain": 192, "cross_llm_domain": 1152}

    def pooled(keys, metric):
        averages = [numeric(summary[key][f"{metric}_mean"]) for key in keys]
        return f"{mean(value for value in averages if math.isfinite(value)):.3f}"

    for label, family, role, llm_pairs in [
        ("Cross-type overview across models", "cross_domain", "single", same_model_pairs),
        ("Cross-type overview across ordered LLM pairs", "cross_llm_domain", "tester", pairs),
    ]:
        section("transferOverview", label + " (equal-weight means; F1 then AUROC)")
        for i, (train, test) in enumerate(dataset_pairs):
            group_rule(i)
            for method, name in methods.items():
                values = []
                for layer, metric in activation_metrics:
                    keys = [(family, trainer, tester, train, test, layer, method, role) for trainer, tester in llm_pairs]
                    values.append(pooled(keys, metric))
                add_row(["All", dataset_direction(train, test), name, "Same" if role == "single" else "Te.", *values], family + "_pooled")

    section("transferOverview", "Cross-LLM ablation overview (tester means pooled over the three activations)")
    for i, (trainer, tester, dataset) in enumerate((a, b, d) for a, b in pairs for d in datasets):
        group_rule(i)
        for method, name in methods.items():
            keys = [("cross_llm", trainer, tester, dataset, dataset, layer, method, "tester") for layer in layers]
            values = [pooled(keys, metric) for metric in metrics]
            add_spanned_row([
                model_direction(trainer, tester), datasets[dataset], name, "Pooled",
                rf"\multicolumn{{3}}{{c}}{{F1~{values[0]}}}",
                rf"\multicolumn{{3}}{{c@{{}}}}{{AUROC~{values[1]}}}",
            ], "ablation")

    section("transferOverview", "Cross-LLM training efficiency (seconds and millions of parameters per activation)")
    lines.append(r"\multicolumn{10}{@{}l@{}}{Costs include the detector, aligner, and autoencoders. Tester scores appear in the first block.} \\*")
    for i, (trainer, tester, dataset) in enumerate((a, b, d) for a, b in pairs for d in datasets):
        group_rule(i)
        for method, name in methods.items():
            values = []
            for layer in layers:
                row = summary["cross_llm", trainer, tester, dataset, dataset, layer, method, "tester"]
                time = float(row["total_train_time_s_mean"])
                params = float(row["total_params_mean"])
                values.extend([f"{time:.2f}~s", f"{params / 1e6:.4f}~M"])
            add_row([model_direction(trainer, tester), datasets[dataset], name, "Cost", *values], "efficiency")
    lines.extend([r"\end{longtable}", r"\endgroup"])
    assert row_count == {
        "cross_llm": 576, "cross_domain": 192, "cross_llm_domain": 1152,
        "cross_domain_pooled": 48, "cross_llm_domain_pooled": 48, "ablation": 288, "efficiency": 288,
    }
    return "\n".join(lines) + "\n", sum(row_count.values())


def format_transfer_tables(source):
    """Lay out the verified rows as six longtables."""
    chunks = re.split(r'^\\transferSection\{[^}]+\}\{[^}]+\}\n', source, flags=re.MULTILINE)[1:]
    assert len(chunks) == 7
    chunks[-1] = chunks[-1].split(r'\end{longtable}', 1)[0]
    chunks[-1] = '\n'.join(line for line in chunks[-1].splitlines() if not line.startswith(r'\multicolumn')) + '\n'
    out = [
        source.split(r'\newcommand{\transferHead}', 1)[0],
        r'''{\small
\noindent\transferIcon{falcon}~Falcon \quad \transferIcon{llama}~Llama \quad
\transferIcon{qwen}~Qwen \quad \transferIcon{gemma}~Gemma.

\noindent BBF = BeliefBank Facts, BBC = BeliefBank Constraints, HE = HaluEval.
Arrows run from training to evaluation. Tr. denotes evaluation on the trainer,
Te. on the tester, and Same within a single LLM.

\noindent In Tables~\ref{tab:transfer-results}--\ref{tab:transfer-combined}, cells report
mean $\pm$ sample standard deviation over valid seeds. Superscript brackets give the
number of valid seeds when fewer than ten are available. Bold marks the highest unrounded
mean across methods within each dataset direction, model direction, evaluation role,
activation type, and metric: \transferBestScore{green} for Tr.\ rows and
\transferBestTester{blue} for Te.\ and Same rows.\par}
''',
    ]

    def wrapped_row(fields):
        return ' & '.join(fields) + r' \\'

    def cell(text):
        return r'\textbf{' + text + '}'

    def make_table(title, label, lead, cols, stat_cols, rows, description='', padding=4):
        assert cols == len(lead) + (len(stat_cols) * 3 if stat_cols else 0)
        assert all(line == r'\midrule' or line.count(' & ') == cols - 1 for line in rows)
        first = (
            [cell(item) for item in lead] if not stat_cols else
            [''] * len(lead) + [
                r'\multicolumn{2}{c}{' + cell(item) + '}'
                for item in ('Attention', 'Hidden states', 'MLP')
            ]
        )
        header = [r'\toprule', r'\rowcolor{transferHeading}', wrapped_row(first)]
        if stat_cols:
            rules = ''.join(rf'\cmidrule(lr){{{i}-{i+1}}}' for i in range(len(lead)+1,cols,2))
            header.extend([rules, r'\rowcolor{transferHeading}', wrapped_row([cell(item) for item in lead + stat_cols * 3])])
        header.append(r'\midrule')
        preamble = [r'\begingroup', r'\scriptsize', rf'\setlength{{\tabcolsep}}{{{padding}pt}}']
        if description:
            preamble = [r'{\small\noindent ' + description + r'\par}', *preamble]
        preamble += [rf'\begin{{longtable}}{{@{{}}{"l"*len(lead) if stat_cols else "lll"}{"c"*(cols-len(lead) if stat_cols else 2)}@{{}}}}',
                     rf'\caption{{{title}.}}\label{{{label}}}\\',
                     *header, r'\endfirsthead',
                     rf'\caption[]{{{title} (continued).}}\\',
                     *header, r'\endhead', r'\bottomrule', r'\endfoot',
                     r'\bottomrule', r'\endlastfoot']
        return '\n'.join([*preamble,*rows,r'\end{longtable}',r'\endgroup'])

    performance = [
        ('Cross-LLM transfer within one hallucination type','tab:transfer-results'),
        ('Cross-type transfer within one LLM','tab:transfer-cross-type'),
        ('Simultaneous cross-LLM and cross-type transfer','tab:transfer-combined'),
    ]
    head = ['LLMs','Datasets','Method','Eval.']
    for (title, label), chunk in zip(performance, chunks[:3]):
        out.append(make_table(title, label, head, 10, ['F1', 'AUROC'], chunk.strip().splitlines()))

    overview = []
    for marker, chunk in [('Within LLM', chunks[3]), ('Across LLMs', chunks[4])]:
        if overview:
            overview.append(r'\midrule')
        for line in chunk.strip().splitlines():
            if line == r'\midrule':
                overview.append(line)
                continue
            _, data, method, _, *values = line.split(' & ')
            overview.append(' & '.join([marker, data, method, *values]))
    out.append(make_table(
        'Cross-type averages by dataset direction','tab:transfer-directions',
        ['Scope','Datasets','Method'],9,['F1','AUROC'],overview,
        r'Table~\ref{tab:transfer-directions} gives equal-weight means of configuration scores over the four individual models or twelve ordered model pairs, respectively.',
        6,
    ))

    ablation = []
    for line in chunks[5].strip().splitlines():
        if line == r'\midrule':
            ablation.append(line)
            continue
        models, data, method, _, f1, auroc = line.split(' & ')
        f1 = re.search(r'F1~(\d\.\d{3})', f1)[1]
        auroc = re.search(r'AUROC~(\d\.\d{3})', auroc)[1]
        ablation.append(wrapped_row([models,data,method,f1,auroc]))
    out.append(make_table(
        'Cross-LLM ablation averaged over activation types','tab:transfer-ablation',
        ['LLMs','Dataset','Method','F1','AUROC'],5,[],ablation,
        r'Table~\ref{tab:transfer-ablation} reports tester means across attention, hidden states, and MLP, with equal weight for each activation type.',
        14,
    ))

    costs = []
    for line in chunks[6].strip().splitlines():
        if line == r'\midrule':
            costs.append(line)
            continue
        models, data, method, _, *values = line.split(' & ')
        bare = re.findall(r'(\d+\.\d+)~(?:s|M)', ' '.join(values))
        assert len(bare) == 6
        costs.append(wrapped_row([models,data,method,*bare]))
    out.append(make_table(
        'Cross-LLM training efficiency','tab:transfer-costs',
        ['LLMs','Dataset','Method'],9,['Time (s)','Params (M)'],costs,
        r'Training costs include the detector, aligner, and autoencoders. Tester F1 and AUROC for the same configurations appear in Table~\ref{tab:transfer-results}.',
        7,
    ))

    out.append(r'\endgroup')
    text = '\n\n'.join(out) + '\n'
    for line in (
        '\\definecolor{transferDomain}{HTML}{F7F0DE}\n',
        '\\definecolor{transferCombined}{HTML}{F5EAF1}\n',
        '\\definecolor{transferOverview}{HTML}{ECEEF0}\n',
    ):
        text = text.replace(line, '', 1)
    expected = re.findall(r'\d\.\d{3} \$\\pm\$ \d\.\d{3}',source)
    actual = re.findall(r'\d\.\d{3} \$\\pm\$ \d\.\d{3}',text)
    assert len(actual)==11520 and actual==expected
    assert len(re.findall(r'\\caption\{[^}]+', text)) == 6
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results",
                        help="Directory containing experiments/ and cross_domain_probers/.")
    parser.add_argument("--summary-csv", type=Path, default=ROOT / "output/paper_figures/seed_summary.csv",
                        help="Per-configuration seed_summary.csv written by plot_paper_results.py.")
    parser.add_argument("--output", type=Path, default=ROOT / "generated/transfer_results.tex",
                        help="Output LaTeX file containing all six tables.")
    args = parser.parse_args()
    source, rows = build_transfer_rows(args.summary_csv, args.results_dir)
    tables = format_transfer_tables(source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(tables, encoding="utf-8")
    print(f"Wrote six tables with {rows} rows to {args.output}")


if __name__ == "__main__":
    main()
