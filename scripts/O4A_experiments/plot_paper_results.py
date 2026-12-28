"""Reproducible paper figures from the canonical per-seed CSV files.

Uses the per-seed outputs in experiments/ and cross_domain_probers/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]
METHODS = ["ridge_regressor", "procrustes", "cka", "cca", "hybrid",
           "full_nonlinear", "reduced_nonlinear", "one_for_all"]
LABELS = dict(zip(METHODS, ["LA-LP", "Procrustes", "CKA", "CCA",
                           "NA-LP", "NA-NP", "AEA-NP", "JL"]))
EFFICIENCY_MARKERS = dict(zip(METHODS, ["o", "s", "^", "v", "D", "P", "X", "*"]))
SINGLE_LABELS = LABELS
SHORT = LABELS
BAR_COLORS = dict(zip(METHODS, ["#FF6D00", "#F2C400", "#00B94D", "#F51A31",
                               "#00BFED", "#EC00B3", "#8215FC", "#0054FF"]))
MODELS = ["Falcon3-7B-Base", "gemma-2-9b-it", "Llama-3.1-8B-Instruct", "Qwen2.5-7B"]
MODEL_LABELS = dict(zip(MODELS, ["Falcon", "Gemma", "Llama", "Qwen"]))
DATASETS = ["belief_bank_facts", "belief_bank_constraints", "halu_eval"]
DATA_LABELS = dict(zip(DATASETS, ["Factual (BB Facts)", "Logical (BB Constraints)", "Contextual (HaluEval)"]))
CODES = dict(zip(DATASETS, ["F", "L", "C"]))
FILE_DATASETS = {"F": "BBF", "L": "BBC", "C": "HaluEval"}
FILE_LAYERS = {"attn": "attention", "hidden": "hidden_states", "mlp": "MLP"}
LAYERS = ["attn", "hidden", "mlp"]
LAYER_LABELS = {"attn": "Attention", "hidden": "Hidden states", "mlp": "MLP"}
SEEDS = [2, 4, 24, 42, 64, 67, 104, 123, 420, 511]
METRICS = ["accuracy", "precision", "recall", "f1", "auroc"]
KEYS = ["family", "trainer", "tester", "train_dataset", "eval_dataset", "layer_type", "method", "role"]
CONFIG_KEYS = KEYS[:-2]
EFFICIENCY_SUBDIRS = {"efficiency", "efficiency_aggregate"}
COSTS = ["detector_params", "aligner_params", "ae_trainer_params", "ae_tester_params",
         "detector_time_s", "aligner_time_s", "ae_trainer_time_s", "ae_tester_time_s"]


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else np.nan
    except (ValueError, TypeError):
        return np.nan


def load_results(root: Path):
    """One record per configuration, method, evaluation role and seed."""
    records, errors, inventory = [], [], []
    for folder, pattern in [("experiments", "*/seed_*/results_*.csv"),
                            ("cross_domain_probers", "*/seed_*/results.csv")]:
        for path in sorted((root / folder).glob(pattern)):
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            inventory.append({"file": str(path), "rows": len(rows)})
            for row in rows:
                classic = folder == "experiments"
                single = not classic and "tester_model" not in row
                trainer = row["trainer"] if classic else row["model"]
                tester = row["tester"] if classic else row.get("tester_model", trainer)
                train_ds = row["dataset"] if classic else row["train_dataset"]
                eval_ds = train_ds if classic else row["activation_dataset"]
                family = "cross_llm" if classic else "cross_domain" if single else "cross_llm_domain"
                for method in METHODS:
                    meta = {
                        "family": family, "trainer": trainer, "tester": tester,
                        "train_dataset": train_ds, "eval_dataset": eval_ds,
                        "layer_type": row["layer_type"], "seed": int(row["seed"]), "method": method,
                        "trainer_layers": row.get("trainer_layers", row.get("layers", "")),
                        "tester_layers": row.get("tester_layers", row.get("layers", "")),
                        "source_file": str(path), "training_source": row.get(method + "_source", "trained"),
                    }
                    if single:
                        mapping = {"detector_params": "params", "detector_time_s": "train_time_s",
                                   "ae_trainer_params": "ae_params", "ae_trainer_time_s": "ae_time_s"}
                        costs = {key: number(row.get(f"{method}_{mapping[key]}")) if key in mapping else 0.
                                 for key in COSTS}
                    else:
                        costs = {key: number(row.get(f"{method}_{key}")) for key in COSTS}
                    costs["total_params"] = sum(costs[k] for k in COSTS if k.endswith("params"))
                    costs["total_train_time_s"] = sum(costs[k] for k in COSTS if k.endswith("time_s"))
                    for role in (["single"] if single else ["trainer", "tester"]):
                        prefix = method if single else f"{method}_{role}"
                        scores = {metric: number(row.get(f"{prefix}_{metric}")) for metric in METRICS}
                        bad = [metric for metric, value in scores.items() if not math.isfinite(value)]
                        bad += [key for key, value in costs.items() if not math.isfinite(value)]
                        if bad:
                            errors.append({**meta, "role": role, "invalid_fields": ";".join(bad)})
                        for metric, value in scores.items():
                            if math.isfinite(value) and not 0 <= value <= 1:
                                raise ValueError(f"Score outside [0,1]: {path}, {method}, {metric}")
                        if any(value < 0 for value in costs.values() if math.isfinite(value)):
                            raise ValueError(f"Negative cost: {path}, {method}")
                        records.append({**meta, "role": role, **scores, **costs})
    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No canonical per-seed CSVs found in {root}")
    duplicates = df.duplicated(KEYS + ["seed"], keep=False)
    if duplicates.any():
        raise ValueError("Duplicate configuration/seed records:\n" + df.loc[duplicates, KEYS + ["seed"]].to_string(index=False))
    if not set(df.seed).issubset(SEEDS):
        raise ValueError("Unexpected seeds; update SEEDS explicitly for a new protocol.")
    if not set(df.trainer).issubset(MODELS) or not set(df.tester).issubset(MODELS):
        raise ValueError("Unexpected model names.")
    return df, pd.DataFrame(errors), inventory


def aggregate(df):
    grouped = df.groupby(KEYS, sort=True, dropna=False)
    result = grouped.size().rename("n_runs").to_frame()
    for field in METRICS + COSTS + ["total_train_time_s"]:
        stats = grouped[field].agg(["mean", "std", "count"])
        stats.columns = [f"{field}_{suffix}" for suffix in ["mean", "std", "n"]]
        result = result.join(stats)
        n = result[f"{field}_n"]
        result[f"{field}_ci95"] = t.ppf(.975, n - 1) * result[f"{field}_std"] / np.sqrt(n)
    # A fixed count is retained as an integer; varying CCA is explicitly reported.
    params = grouped.total_params.agg(["min", "max", "mean", "count", "nunique"])
    params.columns = ["total_params_min", "total_params_max", "total_params_mean", "total_params_n", "total_params_nunique"]
    result = result.join(params)
    result["total_params_fixed"] = result.total_params_min.where(result.total_params_nunique == 1).astype("Int64")
    result["params_constant"] = result.total_params_nunique == 1
    layers = grouped[["trainer_layers", "tester_layers"]].nunique()
    if (layers > 1).any().any():
        raise ValueError("Selected layers change across seeds within a configuration.")
    return result.reset_index()


def common_panel(df, family, expected_seeds=None, filters=None):
    """Keep the same configurations across methods, optionally requiring all seeds."""
    role = "single" if family == "cross_domain" else "tester"
    data = df[(df.family == family) & (df.role == role)].copy()
    for key, value in (filters or {}).items():
        data = data[data[key] == value]
    case = CONFIG_KEYS
    counts = data.groupby(case + ["method"])["score"].count().unstack("method").reindex(columns=METHODS)
    complete = (counts.gt(0) if expected_seeds is None else counts.eq(len(expected_seeds))).all(axis=1)
    keep = counts.index[complete].to_frame(index=False)
    if keep.empty:
        return data.iloc[:0], {"available_configs": len(counts), "common_configs": 0}
    panel = data.merge(keep, on=case, how="inner")
    return panel, {"available_configs": len(counts), "common_configs": int(complete.sum())}


def paper_panel(df, family, filters=None):
    """Match the tables: retain a configuration if each method has a score estimate."""
    return common_panel(df, family, filters=filters)


def macro_stats(panel, field="score"):
    """Average within configuration first, then weight configurations equally.

    Report seed-level dispersion only for a fixed set of configurations per seed.
    """
    by_case = panel.groupby(["method"] + CONFIG_KEYS)[field].mean()
    by_seed = panel.groupby(["method", "seed"])[field].agg(["mean", "count"])
    result = by_seed["mean"].groupby("method").agg(["std", "count"])
    sizes = by_case.groupby("method").count()
    complete = by_seed["count"].groupby("method").min().eq(sizes)
    result["mean"] = by_case.groupby("method").mean()
    result["std"] = result["std"].where(complete)
    result["ci95"] = t.ppf(.975, result["count"] - 1) * result["std"] / np.sqrt(result["count"])
    return result[["mean", "std", "count", "ci95"]].reindex(METHODS)


def pareto_points(points):
    """Return unique cost/score coordinates that minimize cost and maximize score."""
    frontier = []
    best = -math.inf
    for cost, score in sorted(points, key=lambda point: (point[0], -point[1])):
        if score > best:
            frontier.append((cost, score))
            best = score
    return frontier


class Figures:
    def __init__(self, output, metric, formats, error, pdf_dir=None):
        if set(formats) - {"pdf"}:
            raise ValueError("Paper figures are exported only as PDF.")
        self.output, self.metric, self.formats, self.error = output, metric, formats, error
        self.pdf_dir = pdf_dir if pdf_dir is not None else output.parent / "pdf"
        self.files, self.captions, self.panels = [], [], []
        self.preserve_heatmaps = False
        self.reuse_groups = False
        self.efficiency_layers = LAYERS
        self.metric_label = "F1" if metric == "f1" else "AUROC" if metric == "auroc" else metric.capitalize()
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "pdf.fonttype": 42})

    def save(self, fig, name, title, note, subdir="overview"):
        filename = self.group_filename(name, subdir)
        # Identify training and evaluation models without explanatory captions.
        transfer = self.transfer_identity(name, subdir)
        has_legend = getattr(fig, "_paper_legend", False)
        efficiency_plot = subdir in EFFICIENCY_SUBDIRS or name == "08_efficiency"
        if transfer and (not has_legend or efficiency_plot):
            fig.text(.5, .99, transfer, ha="center", va="top",
                     fontsize=18 if subdir in {"domains_same_llm", "domains_by_pair"} | EFFICIENCY_SUBDIRS else 11)
        tall = fig.get_figheight() >= 10
        top = (.90 if tall else .76) if subdir in EFFICIENCY_SUBDIRS else .78 if efficiency_plot else .90 if transfer and not has_legend else .94 if has_legend else 1
        if subdir in {"domains_same_llm", "domains_by_pair"}:
            top = .94
        heatmap_axes = [ax for ax in fig.axes if ax.images]
        if efficiency_plot:
            bottom = .08 if tall else .14
            if subdir == "efficiency_aggregate":  # room for the Pareto-count boxes
                bottom = .10 if tall else .30
            fig.subplots_adjust(left=.10 if tall else .05, right=.95 if tall else .98,
                                bottom=bottom, top=top)
        else:
            fig.tight_layout(rect=(0, 0, .94 if heatmap_axes else 1, top))
        scale_axis = None
        if heatmap_axes:
            scale_axis = self.heatmap_scale(
                fig, heatmap_axes[0].images[0], ax=heatmap_axes, fraction=.026, pad=.025
            )
        entry = {"figure": f"{self.metric}/{subdir}/{filename}", "plot_key": f"{subdir}/{name}",
                 "title": title, "caption": note}
        if "pdf" in self.formats:
            group_path = self.pdf_dir / self.metric / "groups" / subdir / f"{filename}.pdf"
            group_path.parent.mkdir(parents=True, exist_ok=True)
            if self.reuse_groups:
                if not group_path.is_file():
                    raise FileNotFoundError(f"Existing group required: {group_path}")
            else:
                fig.savefig(group_path, format="pdf", facecolor="white")
            self.files.append(str(group_path))
            entry["group_pdf"] = str(group_path)
            if efficiency_plot:
                entry["single_pdfs"] = self.save_efficiency_panels(fig, name, subdir)
            else:
                entry["single_pdfs"] = self.save_single_panels(fig, name, title, note, subdir, scale_axis)
        self.captions.append(entry)
        plt.close(fig)

    def group_filename(self, name, subdir):
        """Readable filenames; logical plotting keys are kept separately."""
        overview = {
            "01_methods": "all_LLM_pairs_cross_LLM_methods",
            "03_cross_domain": "all_models_cross_domain_performance",
            "04_cross_llm_domain": "all_LLM_pairs_cross_LLM_cross_domain_performance",
            "05_domain_directions_same_llm": "all_models_cross_domain_directions",
            "06_domain_directions_cross_llm": "all_LLM_pairs_cross_LLM_cross_domain_directions",
            "07_transfer_gap": "all_LLM_pairs_cross_LLM_transfer_gap",
            "08_efficiency": "all_LLM_pairs_cross_LLM_efficiency",
        }
        if subdir == "overview":
            if name.startswith("02_cross_llm_method_"):
                method = name.removeprefix("02_cross_llm_method_")
                stem = f"all_LLM_pairs_cross_LLM_BBF_BBC_HaluEval_{LABELS[method]}_heatmaps"
            elif name.startswith("02_cross_llm_"):
                stem = f"all_LLM_pairs_cross_LLM_{FILE_DATASETS[name.rsplit('_', 1)[1]]}_methods_heatmap"
            else:
                stem = overview[name]
        elif subdir == "methods_by_pair":
            stem = f"{name}_cross_LLM_methods"
        elif subdir == "methods_aggregate":
            stem = "all_LLM_pairs_cross_LLM_BBF_BBC_HaluEval_methods_mean_sd"
        elif subdir == "domains_same_llm":
            stem = f"{name.split('_to_')[0]}_cross_domain"
        elif subdir == "domains_by_pair":
            stem = f"{name}_cross_domain"
        elif subdir == "efficiency":
            layers = "" if len(self.efficiency_layers) > 1 else f"_{FILE_LAYERS[self.efficiency_layers[0]]}"
            stem = f"{name}_BBF_BBC_HaluEval{layers}_efficiency"
        elif subdir == "efficiency_aggregate":
            layers = "" if len(self.efficiency_layers) > 1 else f"_{FILE_LAYERS[self.efficiency_layers[0]]}"
            variant = "_pair_normalized" if name.endswith("_normalized") else ""
            stem = f"all_LLM_pairs_cross_LLM_BBF_BBC_HaluEval{layers}_efficiency_mean_sd{variant}"
        else:
            raise ValueError(f"Unknown figure family: {subdir}")
        return f"{stem}_{self.metric_label}"

    def panel_filename(self, name, subdir, panel):
        """A single PDF remains identifiable when copied out of its folder."""
        group = self.group_filename(name, subdir).removesuffix(f"_{self.metric_label}")
        if subdir in {"methods_by_pair", "methods_aggregate"} or name == "01_methods":
            dataset, layer = panel.split("_", 1)
            pair = name if subdir == "methods_by_pair" else "all_LLM_pairs_cross_LLM"
            suffix = "_mean_sd" if subdir == "methods_aggregate" else ""
            stem = f"{pair}_{FILE_DATASETS[dataset]}_{FILE_LAYERS[layer]}_methods{suffix}"
        elif subdir == "efficiency":
            dataset, layer, measure = panel.split("_", 2)
            stem = f"{name}_{FILE_DATASETS[dataset]}_{FILE_LAYERS[layer]}_{measure}"
        elif subdir == "efficiency_aggregate":
            dataset, layer, _ = panel.split("_", 2)
            variant = "_pair_normalized" if name.endswith("_normalized") else ""
            stem = f"all_LLM_pairs_cross_LLM_{FILE_DATASETS[dataset]}_{FILE_LAYERS[layer]}_efficiency_mean_sd{variant}"
        elif subdir == "domains_by_pair":
            role, layer = panel.split("_", 1)
            stem = f"{group}_{'trainer' if role == 'source' else 'tester'}_{FILE_LAYERS[layer]}"
        elif subdir == "domains_same_llm" or name.startswith(("05_", "06_", "07_")):
            stem = f"{group}_{FILE_LAYERS[panel]}"
        elif name.startswith("02_cross_llm_method_"):
            method = name.removeprefix("02_cross_llm_method_")
            stem = f"all_LLM_pairs_cross_LLM_{FILE_DATASETS[panel]}_{LABELS[method]}_heatmap"
        elif name.startswith("02_cross_llm_"):
            stem = f"{group.removesuffix('_methods_heatmap')}_{LABELS[panel]}_heatmap"
        elif name == "08_efficiency":
            dataset, measure = panel.split("_", 1)
            stem = f"all_LLM_pairs_cross_LLM_{FILE_DATASETS[dataset]}_{measure}"
        elif name.startswith(("03_", "04_")):
            stem = f"{group.removesuffix('_performance')}_to_{FILE_DATASETS[panel]}"
        else:
            raise ValueError(f"Unknown panel: {subdir}/{name}/{panel}")
        return f"{stem}_{self.metric_label}"

    def transfer_identity(self, name, subdir):
        """Model names for plots that collapse the Trainer/Tester dimensions."""
        if subdir == "domains_same_llm":
            return name.split("_to_")[0]
        if subdir == "efficiency_aggregate":
            return f"All LLM pairs (n = {self.aggregate_pairs}): mean ± SD across pairs"
        if subdir in {"methods_by_pair", "domains_by_pair", "efficiency"}:
            trainer, tester = name.split("_to_")
            tester = tester.split("_")[0]
            return f"Trainer: {trainer} | Tester: {tester}"
        if subdir == "overview" and name in {
            "01_methods", "04_cross_llm_domain", "06_domain_directions_cross_llm",
            "07_transfer_gap", "08_efficiency",
        }:
            models = ", ".join(MODEL_LABELS.values())
            return f"Trainer: {models}\nTester: {models}"
        # In cross-LLM matrices the model names appear on the axes themselves.
        return ""

    def pair_legend(self, name):
        if name == "all_LLM_pairs":
            labels = ["Trainer LLM", "Tester LLM"]
        else:
            trainer, tester = name.split("_to_")
            labels = [f"Trainer: {trainer}", f"Tester: {tester}"]
        return [
            Patch(facecolor="white", edgecolor="#111111", hatch="//", label=labels[0]),
            Patch(facecolor="white", edgecolor="#111111", label=labels[1]),
        ]

    def panel_identity(self, name, subdir, row, col):
        """Stable, semantic filenames for every subplot in a figure group."""
        costs = ["performance", "parameters", "training_time"]
        if subdir in EFFICIENCY_SUBDIRS:
            if len(self.efficiency_layers) == 1:
                ds, layer = DATASETS[col], self.efficiency_layers[0]
                # The activation is stated in the caption, not on the plot.
                return f"{CODES[ds]}_{layer}_efficiency", FILE_DATASETS[CODES[ds]]
            else:
                ds, layer = DATASETS[row], self.efficiency_layers[col]
            return f"{CODES[ds]}_{layer}_efficiency", f"{FILE_DATASETS[CODES[ds]]} | {LAYER_LABELS[layer]}"
        if subdir in {"methods_by_pair", "methods_aggregate"} or name == "01_methods":
            ds = DATASETS[row]
            return f"{CODES[ds]}_{LAYERS[col]}", f"{DATA_LABELS[ds]} | {LAYER_LABELS[LAYERS[col]]}"
        if subdir == "domains_by_pair":
            role = ["source", "target"][row]
            return f"{role}_{LAYERS[col]}", f"{role.capitalize()} LLM | {LAYER_LABELS[LAYERS[col]]}"
        if subdir == "domains_same_llm" or name.startswith(("05_", "06_", "07_")):
            return LAYERS[col], LAYER_LABELS[LAYERS[col]]
        if name.startswith("02_cross_llm_method_"):
            ds = DATASETS[col]
            return CODES[ds], DATA_LABELS[ds]
        if name.startswith("02_cross_llm_"):
            method = METHODS[row * 4 + col]
            return method, LABELS[method]
        if name == "08_efficiency":
            ds = DATASETS[col]
            return f"{CODES[ds]}_efficiency", DATA_LABELS[ds]
        if name.startswith(("03_", "04_")):
            ds = DATASETS[col]
            return CODES[ds], DATA_LABELS[ds]
        raise ValueError(f"Missing subplot naming scheme: {subdir}/{name}")

    def save_single_panels(self, fig, name, title, note, subdir, scale_axis=None):
        """Export each axis with its model identities and necessary legend.

        Other axes and figure decorations are hidden before applying a tight
        bounding box, so no neighbouring plots can leak into a single-panel PDF.
        """
        dest = self.pdf_dir / self.metric / "single" / subdir / self.group_filename(name, subdir)
        dest.mkdir(parents=True, exist_ok=True)
        axes = [ax for ax in fig.axes if ax is not scale_axis]
        decorations = list(fig.texts) + list(fig.legends)
        if scale_axis is not None:
            decorations.append(scale_axis)
        visibility = [(artist, artist.get_visible()) for artist in axes + decorations]
        singles = []
        for artist in decorations:
            artist.set_visible(False)
        try:
            for ax in axes:
                for other in axes:
                    other.set_visible(other is ax)
                spec = ax.get_subplotspec()
                slug, context = self.panel_identity(name, subdir, spec.rowspan.start, spec.colspan.start)
                old_title = ax.get_title()
                old_size = ax.title.get_fontsize()
                old_position = ax.title.get_position()
                transfer = self.transfer_identity(name, subdir)
                single_title = transfer if subdir not in {"methods_by_pair", "methods_aggregate"} else ""
                if name.startswith("02_cross_llm_method_"):
                    method = name.removeprefix("02_cross_llm_method_")
                    single_title = f"{LABELS[method]} | {context}"
                ax.set_title(single_title, fontsize=12 if subdir in {"efficiency", "domains_same_llm", "domains_by_pair"} else 9, pad=12)
                legend = None
                if subdir in {"methods_by_pair", "methods_aggregate"}:
                    legend = ax.legend(handles=self.pair_legend(name),
                        loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False, fontsize=11)
                single_scale = None
                if ax.images:
                    single_scale = ax.inset_axes([1.055, 0, .045, 1])
                    self.heatmap_scale(fig, ax.images[0], cax=single_scale)
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                bounds = [ax.get_tightbbox(renderer)]
                if single_scale is not None:
                    bounds.append(single_scale.get_tightbbox(renderer))
                bbox = Bbox.union(bounds).transformed(fig.dpi_scale_trans.inverted())
                path = dest / f"{self.panel_filename(name, subdir, slug)}.pdf"
                fig.savefig(path, format="pdf", bbox_inches=bbox.expanded(1.035, 1.035), facecolor="white")
                self.files.append(str(path))
                singles.append({"panel": slug, "context": context, "pdf": str(path)})
                if legend is not None:
                    legend.remove()
                if single_scale is not None:
                    single_scale.remove()
                ax.set_title(old_title, fontsize=old_size)
                ax.title.set_position(old_position)
        finally:
            for artist, visible in visibility:
                artist.set_visible(visible)
        return singles

    def save_efficiency_panels(self, fig, name, subdir):
        """Export both cost plots together for each dataset/activation."""
        dest = self.pdf_dir / self.metric / "single" / subdir / self.group_filename(name, subdir)
        dest.mkdir(parents=True, exist_ok=True)
        decorations = [*fig.texts, *fig.legends]
        for decoration in decorations:
            decoration.set_visible(False)

        singles = []
        axes = list(fig.axes)
        for left, right in zip(axes[::2], axes[1::2]):
            for ax in axes:
                ax.set_visible(ax in (left, right))
            spec = left.get_subplotspec().get_topmost_subplotspec()
            slug, context = self.panel_identity(name, subdir, spec.rowspan.start, spec.colspan.start)
            old_title = left.get_title(loc="left")
            left.set_title("", loc="left")
            positions = [ax.get_position() for ax in (left, right)]
            center = (positions[0].x0 + positions[1].x1) / 2
            heading = fig.text(center, max(pos.y1 for pos in positions) + .18 / fig.get_figheight(),
                               f"{self.transfer_identity(name, subdir)}\n{context}",
                               ha="center", va="bottom", fontsize=12)
            fig.canvas.draw()
            # Put the legend under everything drawn below the axes (labels, count boxes).
            lowest = min(ax.get_tightbbox(fig.canvas.get_renderer()).y0 for ax in (left, right))
            lowest = fig.transFigure.inverted().transform((0, lowest))[1]
            legend = fig.legend(handles=self.efficiency_legend(), loc="upper center", ncol=5,
                                bbox_to_anchor=(center, lowest - .12 / fig.get_figheight()),
                                frameon=False, fontsize=9, columnspacing=1.1, handletextpad=.45)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            bounds = [left.get_tightbbox(renderer), right.get_tightbbox(renderer),
                      heading.get_window_extent(renderer), legend.get_window_extent(renderer)]
            bbox = Bbox.union(bounds).transformed(fig.dpi_scale_trans.inverted())
            path = dest / f"{self.panel_filename(name, subdir, slug)}.pdf"
            fig.savefig(path, bbox_inches=bbox.padded(.12), facecolor="white")
            self.files.append(str(path))
            singles.append({"panel": slug, "context": context, "pdf": str(path)})
            heading.remove()
            legend.remove()
            left.set_title(old_title, loc="left")
        for artist in [*axes, *decorations]:
            artist.set_visible(True)
        return singles

    def error_values(self, stats):
        return stats["std" if self.error == "sd" else "ci95"].fillna(0)

    def bar_axes(self, ax, title, ylabel, signed=False):
        ax.set(title=title, ylabel=ylabel, xticks=np.arange(len(METHODS)),
               xticklabels=[SHORT[m] for m in METHODS], xlim=(-.7, len(METHODS) - .3))
        ax.tick_params(axis="x", labelrotation=38, labelsize=10)
        for label in ax.get_xticklabels():
            label.set_ha("right")
        ax.spines["left"].set_linewidth(2)
        ax.spines["bottom"].set_linewidth(2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.12, linewidth=.8)
        if not signed:
            ax.set_ylim(0, 1.15)
            ax.set_yticks([0, .25, .5, .75, 1])

    def method_bars(self, ax, stats, title, source=None, labels=None, signed=False):
        stats = stats.reindex(METHODS)
        x = np.arange(len(METHODS))
        colors = [BAR_COLORS[m] for m in METHODS]
        kwargs = dict(edgecolor="#333333", linewidth=.65, capsize=3,
                      error_kw={"elinewidth": 1.2, "capthick": 1.2})
        if source is None:
            means = stats["mean"].to_numpy()
            errors = self.error_values(stats).to_numpy()
            ax.bar(x, means, yerr=errors, width=.72, color=colors, **kwargs)
            for i, (mean, error) in enumerate(zip(means, errors)):
                if np.isfinite(mean):
                    positive = mean >= 0
                    ax.annotate(f"{mean:+.2f}" if signed else f"{mean:.2f}",
                                (i, mean + (error if positive else -error)),
                                xytext=(0, 5 if positive else -5), textcoords="offset points",
                                ha="center", va="bottom" if positive else "top", fontsize=9)
        else:
            source = source.reindex(METHODS)
            ax.bar(x - .19, source["mean"], yerr=self.error_values(source), width=.36,
                   color=[to_rgba(c, .70) for c in colors], hatch="//", **kwargs)
            ax.bar(x + .19, stats["mean"], yerr=self.error_values(stats), width=.36,
                   color=colors, **kwargs)
        self.bar_axes(ax, title, f"Tester - trainer {self.metric_label}" if signed else self.metric_label, signed)
        if signed:
            extent = np.nanmax(np.abs(stats["mean"]) + self.error_values(stats))
            limit = max(.12, float(extent) * 1.35)
            ax.set_ylim(-limit, limit)
            ax.axhline(0, color="#333333", linewidth=1.2)

    def summary_stats(self, data, role):
        sub = data[data.role == role]
        return sub.groupby("method").agg(mean=("score", "mean"), std=("score", "std"), count=("score", "count")).assign(
            ci95=lambda x: t.ppf(.975, x["count"] - 1) * x["std"] / np.sqrt(x["count"])).reindex(METHODS)

    def overview(self, raw):
        df = raw.assign(score=raw[self.metric])
        seed_list = sorted(df.seed.unique().tolist())
        macro_rows = []
        for family in ["cross_llm", "cross_domain", "cross_llm_domain"]:
            panel, coverage = paper_panel(df, family)
            macro_rows.append(macro_stats(panel).reset_index().assign(family=family, **coverage))
        pd.concat(macro_rows).to_csv(self.output / self.metric / "method_macro.csv", index=False)
        for i, dataset in enumerate(DATASETS):
            for j, layer in enumerate(LAYERS):
                panel, coverage = paper_panel(df, "cross_llm", {"train_dataset": dataset, "layer_type": layer})
                self.panels.append({"figure": "01_methods", "dataset": dataset, "layer": layer, **coverage})

        for family, title, name in [("cross_domain", "Cross-domain within the same LLM", "03_cross_domain"),
                                    ("cross_llm_domain", "Cross-domain and cross-LLM transfer", "04_cross_llm_domain")]:
            for dataset in DATASETS:
                panel, coverage = paper_panel(df, family, {"eval_dataset": dataset})
                self.panels.append({"figure": name, "dataset": dataset, **coverage})

        if not self.preserve_heatmaps:
            self.llm_matrices(df)
            self.domain_matrices(df)
        self.transfer_gaps(df, seed_list, plot=False)
        self.efficiency_overview(df, seed_list, plot=False)

    def efficiency_overview(self, df, seeds, plot=True):
        if plot:
            fig = plt.figure(figsize=(23, 5.2))
            grid = fig.add_gridspec(1, 3, wspace=.28)
        rows = []
        for j, dataset in enumerate(DATASETS):
            panel, coverage = paper_panel(df, "cross_llm", {"train_dataset": dataset})
            stats = pd.concat({cost: macro_stats(panel, cost)
                               for cost in ("total_train_time_s", "total_params")}, axis=1)
            scores = macro_stats(panel)
            if plot:
                self.efficiency_comparison(fig, grid[0, j], stats[("total_train_time_s", "mean")],
                                           stats[("total_params", "mean")], scores["mean"], DATA_LABELS[dataset])
            for i, cost in enumerate(["total_params", "total_train_time_s"], start=1):
                means = stats[(cost, "mean")].reindex(METHODS)
                errors = stats[(cost, "std")].reindex(METHODS)
                if self.error == "ci95":
                    n = stats[(cost, "count")].reindex(METHODS)
                    errors = errors * t.ppf(.975, n - 1) / np.sqrt(n)
                for method in METHODS:
                    x, y = stats.loc[method, (cost, "mean")], scores.loc[method, "mean"]
                    err = self.error_values(scores).loc[method]
                    rows.append({"dataset": dataset, "method": method, "cost": cost,
                                 "cost_mean": x, "score_mean": y, "score_error": err, **coverage})
            self.panels.append({"figure": "08_efficiency", "dataset": dataset, **coverage})
        pd.DataFrame(rows).to_csv(self.output / self.metric / "efficiency_overview.csv", index=False)
        if plot:
            self.add_efficiency_legend(fig)
            self.save(fig, "08_efficiency", "Cross-LLM: performance, parameters and training cost",
                      "Tester score versus each cost, evaluated on equal-weight common configurations. "
                      "The ring and step mark observed non-dominated points and the best score by cost budget.")

    def efficiency_legend(self):
        methods = [Line2D([], [], marker=EFFICIENCY_MARKERS[method], linestyle="none",
                          markerfacecolor=BAR_COLORS[method], markeredgecolor="#333333",
                          markersize=9, label=LABELS[method]) for method in METHODS]
        return methods + [Line2D([], [], color="#25354b", linestyle="--", marker="o",
                                 markerfacecolor="none", markersize=10, label="Pareto frontier")]

    def add_efficiency_legend(self, fig):
        fig.legend(handles=self.efficiency_legend(), loc="upper center",
                   bbox_to_anchor=(.5, .955 if fig.get_figheight() >= 10 else .88),
                   ncol=9, frameon=False, fontsize=11, columnspacing=1.2, handletextpad=.45)
        fig._paper_legend = True

    def efficiency_comparison(self, fig, slot, times, params, scores, title, score_err=None,
                              time_err=None, param_err=None, pareto_counts=None, ylabel=None,
                              normalized=False):
        """Score vs training time and vs parameters, with a Pareto frontier per cost.

        Optional arguments (aggregate figure only): score_err is a symmetric SD per
        method; time_err/param_err are DataFrames of lower/upper deltas per method;
        pareto_counts maps "time"/"params" to (counts per method, number of pairs).
        """
        pair = slot.subgridspec(1, 2, wspace=.16)
        left = fig.add_subplot(pair[0, 0])
        right = fig.add_subplot(pair[0, 1], sharey=left)
        left.set_title(title, fontsize=12, fontweight="bold", loc="left", pad=10)
        left.set_ylabel(ylabel or f"Tester {self.metric_label}", fontsize=14)
        right.tick_params(axis="y", labelleft=False)

        valid_scores = scores[np.isfinite(scores)]
        if valid_scores.empty:
            raise ValueError(f"No valid efficiency scores for {title}")
        spread = 0 if score_err is None else score_err.reindex(valid_scores.index).fillna(0)
        low, high = float((valid_scores - spread).min()), float((valid_scores + spread).max())
        padding = max(.035, (high - low) * .10)
        if normalized:
            left.set_ylim(low - padding, high + padding)
            left.axhline(0, color="#999999", linewidth=.8, zorder=1)
        else:
            left.set_ylim(max(-.02, low - padding), min(1.02, high + padding))
        left.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, prune="both"))

        for ax, cost, label, unit, cost_err, key in [
            (left, times, "Training time", "s", time_err, "time"),
            (right, params / 1e6, "Parameters", "M", None if param_err is None else param_err / 1e6, "params"),
        ]:
            points = pd.DataFrame({"cost": cost, "score": scores}).reindex(METHODS)
            points = points[np.isfinite(points).all(axis=1) & (points.cost >= 0)]
            log_scale = not points.empty and points.cost.min() > 0
            scale_note = ", log" if log_scale else ""
            ax.set_xlabel(f"{label} ({unit}{scale_note})", fontsize=14)
            ax.tick_params(labelsize=12)
            ax.grid(alpha=.22, linewidth=.55)
            ax.set_axisbelow(True)
            if points.empty:
                ax.text(.5, .5, "No valid costs", transform=ax.transAxes, ha="center")
                continue
            if log_scale:
                ax.set_xscale("log")
                ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
                ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            else:
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            ax.margins(x=.12)
            for method, (cost_value, score) in points.iterrows():
                if score_err is not None or cost_err is not None:
                    xerr = None if cost_err is None else [[cost_err.loc[method, "lower"]], [cost_err.loc[method, "upper"]]]
                    yerr = None if score_err is None else [score_err.get(method, 0)]
                    ax.errorbar(cost_value, score, xerr=xerr, yerr=yerr, fmt="none",
                                ecolor=BAR_COLORS[method], elinewidth=1.3, capsize=3, alpha=.85, zorder=2.5)
                ax.scatter(cost_value, score, s=110, marker=EFFICIENCY_MARKERS[method],
                           color=BAR_COLORS[method], edgecolors="#333333", linewidths=.6, zorder=3)
            frontier = pareto_points(points.itertuples(index=False, name=None))
            x, y = zip(*frontier)
            ax.step((*x, points.cost.max()), (*y, y[-1]), where="post",
                    color="#25354b", linestyle="--", linewidth=1.1, zorder=2)
            ax.scatter(x, y, s=260, facecolors="none", edgecolors="#25354b", linewidths=1.3, zorder=4)
            if cost_err is not None:
                # errorbar() registers bogus data limits on log axes; set them from the bars.
                lows = points.cost - cost_err.reindex(points.index)["lower"]
                highs = points.cost + cost_err.reindex(points.index)["upper"]
                low_x, high_x = float(lows.min()), float(highs.max())
                if log_scale and low_x > 0:
                    ax.set_xlim(low_x / 10 ** (.08 * np.log10(high_x / low_x) + .05),
                                high_x * 10 ** (.08 * np.log10(high_x / low_x) + .05))
                elif not log_scale:
                    pad = (high_x - low_x) * .08 or 1
                    ax.set_xlim(low_x - pad, high_x + pad)
            if log_scale:
                # Fewer ticks when error bars stretch the axis over several decades.
                low_x, high_x = ax.get_xlim()
                decades = np.log10(high_x / low_x)
                subs = (1, 2, 5) if decades <= 1.6 else (1, 3) if decades <= 2.6 else (1,)
                ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=subs, numticks=7))
            if pareto_counts is not None:
                # Below the axis, so the counts never cover a data point.
                counts, n_pairs = pareto_counts[key]
                items = [f"{LABELS[m]} {int(c)}/{n_pairs}" for m, c in counts.sort_values(ascending=False).items() if c > 0]
                lines = ["  ·  ".join(items[i:i + 3]) for i in range(0, len(items), 3)]
                ax.text(.5, -.30, "Pareto-optimal in:\n" + "\n".join(lines), transform=ax.transAxes,
                        ha="center", va="top", fontsize=10, linespacing=1.35,
                        bbox=dict(boxstyle="round,pad=.35", facecolor="#f6f6f6", edgecolor="#cccccc"))

    def cost_bars(self, ax, means, errors, ylabel, parameter_cost=False, log=False, ranges=None):
        divisor = 1e6 if parameter_cost else 1
        values = np.asarray(means, dtype=float) / divisor
        err = np.zeros_like(values) if errors is None else np.nan_to_num(np.asarray(errors, dtype=float)) / divisor
        if ranges is not None:
            lower, upper = ranges
            error = np.array([values - np.asarray(lower) / divisor, np.asarray(upper) / divisor - values])
        else:
            error = np.array([err.copy(), err.copy()])
        if log:
            # A drawing bound only; the exported moments remain unchanged.
            error[0] = np.minimum(error[0], values * .98)
        ax.bar(np.arange(len(METHODS)), values, width=.72, yerr=error,
               color=[BAR_COLORS[m] for m in METHODS], edgecolor="#333333", linewidth=.65,
               capsize=3, error_kw={"elinewidth": 1.2, "capthick": 1.2})
        self.bar_axes(ax, "", ylabel)
        finite = np.isfinite(values)
        tops = values + error[1]
        if log:
            ax.set_yscale("log")
            positive = values[finite & (values > 0)]
            bottom = max(.001, float(positive.min()) * .3)
            ax.set_ylim(bottom, float(np.nanmax(tops)) * 2.8)
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10))
            ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=[2, 5]))
        else:
            ax.set_ylim(0, max(.001, float(np.nanmax(tops))) * 1.24)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        for i, value in enumerate(values):
            if not np.isfinite(value):
                continue
            text = f"{value:.1f}" if parameter_cost or value < 100 else f"{value:.0f}"
            ax.annotate(text, (i, tops[i]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)

    def macro_note(self):
        return "Mean of configuration means; error bars: " + ("sample SD of seed-level macro means" if self.error == "sd" else "95% t CI of seed-level macro means")

    def heatmap(self, ax, matrix, title, xlabels, ylabels, cmap="viridis", vmin=0, vmax=1, flags=None):
        cmap_obj = plt.get_cmap(cmap).copy()
        cmap_obj.set_bad("#eeeeee")
        values = np.asarray(matrix, dtype=float)
        im = ax.imshow(np.ma.masked_invalid(values), vmin=vmin, vmax=vmax, cmap=cmap_obj, aspect="auto")
        ax.set(xticks=np.arange(len(xlabels)), xticklabels=xlabels,
               yticks=np.arange(len(ylabels)), yticklabels=ylabels, title=title)
        for (i, j), value in np.ndenumerate(values):
            if not np.isfinite(value):
                text, color = "-", "#777777"
            else:
                text = f"{value:.2f}"
                red, green, blue, _ = im.cmap(im.norm(value))
                brightness = .2126 * red + .7152 * green + .0722 * blue
                color = "white" if brightness < .49 else "#111111"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)
        return im

    def heatmap_scale(self, fig, image, **position):
        scale = fig.colorbar(image, ticks=np.linspace(*image.get_clim(), 5), **position)
        scale.set_label(self.metric_label)
        scale.ax.tick_params(labelsize=9, length=3)
        scale.outline.set_linewidth(.6)
        return scale.ax

    def llm_matrices(self, df):
        data = df[(df.family == "cross_llm") & (df.role == "tester")]
        per_case = data.groupby(["trainer", "tester", "train_dataset", "layer_type", "method"]).score.agg(["mean", "count"]).reset_index()
        for method in METHODS:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            for ax, dataset in zip(axes, DATASETS):
                sub = per_case[(per_case.train_dataset == dataset) & (per_case.method == method)]
                matrix = sub.pivot_table(index="trainer", columns="tester", values="mean").reindex(index=MODELS, columns=MODELS)
                flags = sub.assign(incomplete=sub["count"] < len(SEEDS)).groupby(["trainer", "tester"]).incomplete.any().unstack().reindex(index=MODELS, columns=MODELS).fillna(False).to_numpy()
                self.heatmap(ax, matrix, f"{LABELS[method]} | {DATA_LABELS[dataset]}", list(MODEL_LABELS.values()), list(MODEL_LABELS.values()), flags=flags)
                ax.set_xlabel("Tester LLM"); ax.set_ylabel("Trainer LLM")
            self.save(fig, f"02_cross_llm_method_{method}", f"Cross-LLM transfer | {LABELS[method]} | BBF, BBC, HaluEval | {self.metric_label}",
                      "Cell = mean of configuration means across the 3 activation types. Valid seed counts are recorded in seed_summary.csv.")

    def domain_matrices(self, df):
        transitions = [(s, d) for d in DATASETS for s in DATASETS if s != d]
        xlabels = [f"{CODES[s]} -> {CODES[d]}" for s, d in transitions]
        for family, name, title in [("cross_domain", "05_domain_directions_same_llm", "Domain transfer within the same LLM"),
                                    ("cross_llm_domain", "06_domain_directions_cross_llm", "Domain transfer across LLMs")]:
            role = "single" if family == "cross_domain" else "tester"
            sub = df[(df.family == family) & (df.role == role)]
            per_case = sub.groupby(CONFIG_KEYS + ["method"]).score.agg(["mean", "count"]).reset_index()
            fig, axes = plt.subplots(1, 3, figsize=(15, 5.7))
            for ax, layer in zip(axes, LAYERS):
                matrix = np.full((len(METHODS), len(transitions)), np.nan)
                flags = np.zeros_like(matrix, dtype=bool)
                for i, method in enumerate(METHODS):
                    for j, (source, target) in enumerate(transitions):
                        rows = per_case[(per_case.method == method) & (per_case.layer_type == layer) &
                                        (per_case.train_dataset == source) & (per_case.eval_dataset == target)]
                        matrix[i, j] = rows["mean"].mean()
                        flags[i, j] = (rows["count"] < len(SEEDS)).any()
                labels = SINGLE_LABELS if family == "cross_domain" else LABELS
                self.heatmap(ax, matrix, LAYER_LABELS[layer], xlabels, [labels[m] for m in METHODS], flags=flags)
            self.save(fig, name, f"{title} | {self.metric_label}",
                      "F = Factual; L = Logical; C = Contextual. Cells: equal-weight means over models / model pairs. Valid seed counts are recorded in seed_summary.csv.")

    def transfer_gaps(self, df, seeds, plot=True):
        if plot:
            fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
        rows = []
        for i, layer in enumerate(LAYERS):
            panel, coverage = paper_panel(df, "cross_llm", {"layer_type": layer})
            sources = df[(df.family == "cross_llm") & (df.role == "trainer")]
            key = CONFIG_KEYS + ["method", "seed"]
            paired = panel.merge(sources[key + ["score"]], on=key, suffixes=("", "_source"))
            paired["score"] -= paired.score_source
            stats = macro_stats(paired)
            rows.append(stats.reset_index().assign(layer_type=layer, **coverage))
            if plot:
                self.method_bars(axes[i], stats, LAYER_LABELS[layer], signed=True)
        pd.concat(rows).to_csv(self.output / self.metric / "transfer_gaps.csv", index=False)
        if plot:
            self.save(fig, "07_transfer_gap", "Cross-LLM: change relative to source-model held-out performance",
                      self.macro_note() + " | Paired by configuration and seed; positive values indicate a higher target score.")

    def details(self, raw, summary):
        df = raw.assign(score=raw[self.metric])
        self.pair_method_bars(df)
        self.pair_method_bars_aggregate(summary)
        if not self.preserve_heatmaps:
            self.domain_details(df)
        self.efficiency(summary)
        self.efficiency_aggregate(summary)

    def pair_method_bars(self, df):
        pairs = df[df.family == "cross_llm"][["trainer", "tester"]].drop_duplicates().sort_values(["trainer", "tester"])
        for trainer, tester in pairs.itertuples(index=False, name=None):
            slug = f"{MODEL_LABELS[trainer]}_to_{MODEL_LABELS[tester]}"
            data = df[(df.family == "cross_llm") & (df.trainer == trainer) & (df.tester == tester)]
            fig, axes = plt.subplots(3, 3, figsize=(18, 13))
            for i, dataset in enumerate(DATASETS):
                for j, layer in enumerate(LAYERS):
                    sub = data[(data.train_dataset == dataset) & (data.layer_type == layer)]
                    stats, source = self.summary_stats(sub, "tester"), self.summary_stats(sub, "trainer")
                    self.method_bars(axes[i, j], stats, f"{DATA_LABELS[dataset]} | {LAYER_LABELS[layer]}", source)
            fig.legend(handles=self.pair_legend(slug),
                       loc="upper center", bbox_to_anchor=(.5, .995), ncol=2, frameon=False, fontsize=13)
            fig._paper_legend = True
            self.save(fig, slug, f"{MODEL_LABELS[trainer]} -> {MODEL_LABELS[tester]} | held-out detector performance",
                      "Light / hatched bar = source LLM; solid bar = target LLM. Mean over valid seeds; error bars: " + self.error.upper() + ". Valid seed counts are recorded in seed_summary.csv.", "methods_by_pair")

    def pair_method_bars_aggregate(self, summary):
        """Compact alternative to the per-pair bar figures: same 3 x 3 layout and
        trainer (hatched) / tester (solid) bars, averaged over all LLM pairs.

        Seeds are averaged within each pair first; bars are the mean across pairs
        and error bars the SD across pairs. Only pairs where every method has a
        valid trainer and tester score are kept, so all bars rest on the same pairs.
        """
        score_col = f"{self.metric}_mean"
        data = summary[summary.family == "cross_llm"]
        fig, axes = plt.subplots(3, 3, figsize=(18, 13))
        rows, n_pairs = [], []
        for i, dataset in enumerate(DATASETS):
            for j, layer in enumerate(LAYERS):
                part = data[(data.train_dataset == dataset) & (data.layer_type == layer)
                            & data.role.isin(["trainer", "tester"])]
                table = part.set_index(["trainer", "tester", "role", "method"])[score_col].unstack(["role", "method"])
                table = table.reindex(columns=pd.MultiIndex.from_product([["trainer", "tester"], METHODS]))
                table = table[np.isfinite(table).all(axis=1)]
                if table.empty:
                    raise ValueError(f"No complete LLM pair for {dataset} | {layer}")
                n_pairs.append(len(table))
                stats = {}
                for role in ["trainer", "tester"]:
                    values = table[role]
                    stats[role] = pd.DataFrame({"mean": values.mean(), "std": values.std(ddof=1),
                                                "count": values.count()})
                    stats[role]["ci95"] = t.ppf(.975, stats[role]["count"] - 1) * stats[role]["std"] / np.sqrt(stats[role]["count"])
                    for m in METHODS:
                        rows.append({"dataset": dataset, "layer_type": layer, "role": role, "method": m,
                                     "n_pairs": len(table), "mean": stats[role].loc[m, "mean"],
                                     "sd": stats[role].loc[m, "std"], "ci95": stats[role].loc[m, "ci95"]})
                self.method_bars(axes[i, j], stats["tester"], f"{DATA_LABELS[dataset]} | {LAYER_LABELS[layer]}",
                                 stats["trainer"])
        pd.DataFrame(rows).to_csv(self.output / self.metric / "methods_aggregate.csv", index=False)
        self.aggregate_pairs = max(n_pairs)
        fig.legend(handles=self.pair_legend("all_LLM_pairs"), loc="upper center",
                   bbox_to_anchor=(.5, .995), ncol=2, frameon=False, fontsize=13)
        fig._paper_legend = True
        error = "SD" if self.error == "sd" else "95% CI"
        note = (f"Mean over all LLM pairs (n = {self.aggregate_pairs}; seeds averaged within each pair). "
                f"Hatched bar = source (trainer) LLM; solid bar = target (tester) LLM. Error bars: {error} across pairs.")
        self.save(fig, "all_LLM_pairs", f"All LLM pairs | held-out detector performance, mean ± {error}",
                  note, "methods_aggregate")

    def domain_details(self, df, families=None):
        for family, role, subdir in [("cross_domain", "single", "domains_same_llm"),
                                      ("cross_llm_domain", "tester", "domains_by_pair")]:
            if families is not None and family not in families:
                continue
            sub = df[df.family == family]
            for (trainer, tester), group in sub.groupby(["trainer", "tester"]):
                roles = ["single"] if family == "cross_domain" else ["trainer", "tester"]
                fig, axes = plt.subplots(len(roles), 3, figsize=(15, 5.7 if len(roles) == 1 else 10), squeeze=False)
                transitions = [(s, d) for d in DATASETS for s in DATASETS if s != d]
                for ri, eval_role in enumerate(roles):
                    for ax, layer in zip(axes[ri], LAYERS):
                        matrix = np.full((len(METHODS), 6), np.nan)
                        flags = np.zeros_like(matrix, dtype=bool)
                        for i, method in enumerate(METHODS):
                            for j, (s, d) in enumerate(transitions):
                                vals = group[(group.role == eval_role) & (group.method == method) & (group.layer_type == layer) & (group.train_dataset == s) & (group.eval_dataset == d)].score.dropna()
                                matrix[i, j] = vals.mean(); flags[i, j] = len(vals) < len(SEEDS)
                        labels = SINGLE_LABELS if family == "cross_domain" else LABELS
                        self.heatmap(ax, matrix, LAYER_LABELS[layer], [f"{CODES[s]} -> {CODES[d]}" for s, d in transitions], [labels[m] for m in METHODS], flags=flags)
                        ax.title.set_fontsize(13)
                        if family == "cross_llm_domain":
                            ax.set_ylabel(MODEL_LABELS[trainer if eval_role == 'trainer' else tester], fontsize=13)
                title = MODEL_LABELS[trainer] if family == "cross_domain" else f"{MODEL_LABELS[trainer]} -> {MODEL_LABELS[tester]}"
                self.save(fig, f"{MODEL_LABELS[trainer]}_to_{MODEL_LABELS[tester]}", f"{title} | cross-domain {self.metric_label}",
                          "F = Factual; L = Logical; C = Contextual. Mean over valid seeds (see seed_summary.csv for SD and n).", subdir)

    def efficiency(self, summary):
        data = summary[(summary.family == "cross_llm") & (summary.role == "tester")]
        layers = self.efficiency_layers
        single = len(layers) == 1
        for (trainer, tester), group in data.groupby(["trainer", "tester"]):
            # One activation: datasets side by side in a single row.
            fig = plt.figure(figsize=(23, 6) if single else (23, 12))
            grid = (fig.add_gridspec(1, 3, wspace=.28) if single
                    else fig.add_gridspec(3, len(layers), wspace=.28, hspace=.45))
            varying = False
            for i, dataset in enumerate(DATASETS):
                for j, layer in enumerate(layers):
                    slot = grid[0, i] if single else grid[i, j]
                    part = group[(group.train_dataset == dataset) & (group.layer_type == layer)].set_index("method").reindex(METHODS)
                    context = FILE_DATASETS[CODES[dataset]] if single else f"{FILE_DATASETS[CODES[dataset]]} | {LAYER_LABELS[layer]}"
                    self.efficiency_comparison(fig, slot, part.total_train_time_s_mean,
                                               part.total_params_mean, part[f"{self.metric}_mean"], context)
                    varying |= bool((~part.params_constant).any())
            self.add_efficiency_legend(fig)
            note = ("Y = mean held-out tester score. The two X axes show mean total training time and "
                    "mean total parameters, respectively. Costs include the detector, aligner, and "
                    "source/target autoencoders; the LLM backbone is excluded. A ring marks each observed "
                    "non-dominated point; the dashed step shows the best observed score at each cost budget.")
            note += " Scores and costs are configuration means over valid seeds (see CSV for n)."
            if varying: note += " CCA uses mean parameter count; observed min/max are in seed_summary.csv."
            scope = f" | {LAYER_LABELS[layers[0]]}" if single else ""
            self.save(fig, f"{MODEL_LABELS[trainer]}_to_{MODEL_LABELS[tester]}",
                      f"Efficiency | {MODEL_LABELS[trainer]} -> {MODEL_LABELS[tester]} | BBF, BBC, HaluEval{scope}", note, "efficiency")


    def efficiency_aggregate(self, summary):
        """Alternative to the per-pair efficiency figures: every method averaged over
        all LLM pairs, so the result does not rest on a single (trainer, tester) pair.

        Seeds are averaged within each pair first; the error bars are the SD across
        pairs. Costs use a geometric mean and a multiplicative SD (symmetric on the
        log axes). The boxes count, per cost, in how many pairs each method is on
        that pair's Pareto frontier. Two variants are exported: raw tester scores,
        and scores minus the pair's mean over methods (removes pair difficulty, so
        the bars show how consistently a method ranks). Both are written to
        efficiency_aggregate/ and never replace the per-pair figures.
        """
        score_col = f"{self.metric}_mean"
        data = summary[(summary.family == "cross_llm") & (summary.role == "tester")]
        layers = self.efficiency_layers
        single = len(layers) == 1
        cells, rows = {}, []
        for dataset in DATASETS:
            for layer in layers:
                part = data[(data.train_dataset == dataset) & (data.layer_type == layer)]
                table = part.set_index(["trainer", "tester", "method"])[
                    [score_col, "total_train_time_s_mean", "total_params_mean"]].unstack("method")
                # Same pairs for every method: keep only pairs where all methods are valid.
                table = table[np.isfinite(table).all(axis=1)]
                if table.empty:
                    raise ValueError(f"No complete LLM pair for {dataset} | {layer}")
                scores = table[score_col].reindex(columns=METHODS)
                normalized = scores.sub(scores.mean(axis=1), axis=0)
                costs = {"time": table["total_train_time_s_mean"].reindex(columns=METHODS),
                         "params": table["total_params_mean"].reindex(columns=METHODS)}
                center, err, counts = {}, {}, {}
                for key, values in costs.items():
                    if (values > 0).all().all():
                        logs = np.log(values)
                        g, gsd = np.exp(logs.mean()), np.exp(logs.std(ddof=1).fillna(0))
                        center[key] = g
                        err[key] = pd.DataFrame({"lower": g - g / gsd, "upper": g * gsd - g})
                    else:
                        sd = values.std(ddof=1).fillna(0)
                        center[key] = values.mean()
                        err[key] = pd.DataFrame({"lower": sd, "upper": sd})
                    hits = pd.Series(0, index=METHODS)
                    for pair in scores.index:
                        pts = pd.DataFrame({"cost": values.loc[pair], "score": scores.loc[pair]})
                        frontier = set(pareto_points(pts.itertuples(index=False, name=None)))
                        hits += [(pts.loc[m, "cost"], pts.loc[m, "score"]) in frontier for m in METHODS]
                    counts[key] = (hits, len(scores))
                cells[dataset, layer] = dict(scores=scores, normalized=normalized, center=center,
                                             err=err, counts=counts)
                for m in METHODS:
                    rows.append({"dataset": dataset, "layer_type": layer, "method": m, "n_pairs": len(scores),
                                 "score_mean": scores[m].mean(), "score_sd": scores[m].std(ddof=1),
                                 "pair_normalized_mean": normalized[m].mean(),
                                 "pair_normalized_sd": normalized[m].std(ddof=1),
                                 "time_s_center": center["time"][m],
                                 "time_s_lower": center["time"][m] - err["time"].loc[m, "lower"],
                                 "time_s_upper": center["time"][m] + err["time"].loc[m, "upper"],
                                 "params_center": center["params"][m],
                                 "params_lower": center["params"][m] - err["params"].loc[m, "lower"],
                                 "params_upper": center["params"][m] + err["params"].loc[m, "upper"],
                                 "pareto_pairs_time": int(counts["time"][0][m]),
                                 "pareto_pairs_params": int(counts["params"][0][m])})
        suffix = "" if not single else f"_{layers[0]}"
        pd.DataFrame(rows).to_csv(self.output / self.metric / f"efficiency_aggregate{suffix}.csv", index=False)
        self.aggregate_pairs = max(cell["counts"]["time"][1] for cell in cells.values())

        for normalized in (False, True):
            fig = plt.figure(figsize=(23, 8) if single else (23, 17))
            grid = (fig.add_gridspec(1, 3, wspace=.28) if single
                    else fig.add_gridspec(3, len(layers), wspace=.28, hspace=.95))
            for i, dataset in enumerate(DATASETS):
                for j, layer in enumerate(layers):
                    cell = cells[dataset, layer]
                    values = cell["normalized" if normalized else "scores"]
                    context = FILE_DATASETS[CODES[dataset]] if single else f"{FILE_DATASETS[CODES[dataset]]} | {LAYER_LABELS[layer]}"
                    self.efficiency_comparison(
                        fig, grid[0, i] if single else grid[i, j], cell["center"]["time"], cell["center"]["params"],
                        values.mean(), context, score_err=values.std(ddof=1).fillna(0),
                        time_err=cell["err"]["time"], param_err=cell["err"]["params"],
                        pareto_counts=cell["counts"], normalized=normalized,
                        ylabel=f"Tester {self.metric_label} − pair mean" if normalized else None)
            self.add_efficiency_legend(fig)
            what = "tester score minus the pair's mean over methods" if normalized else "tester score"
            note = (f"Each point: one method averaged over all LLM pairs (n = {self.aggregate_pairs}). "
                    f"Y = mean {what}, error bars = SD across pairs (seeds averaged within each pair). "
                    "X = geometric mean cost, error bars = multiplicative SD across pairs. "
                    "Rings and the dashed step mark the Pareto frontier of the averaged points; "
                    "boxes count the pairs in which each method is Pareto-optimal for that cost.")
            name = "all_LLM_pairs_normalized" if normalized else "all_LLM_pairs"
            scope = f" | {LAYER_LABELS[layers[0]]}" if single else ""
            self.save(fig, name, f"Efficiency | all LLM pairs, mean ± SD{' (pair-normalised)' if normalized else ''}"
                      f" | BBF, BBC, HaluEval{scope}", note, "efficiency_aggregate")


def retain_overview_matrices(report, output, pdf_dir):
    """Remove retired overview comparisons and their tracked image exports."""
    retained, obsolete = [], set()
    for entry in report["figures"]:
        key = entry.get("plot_key", entry["figure"].split("/", 1)[1])
        is_matrix = key.startswith(("overview/02_cross_llm_", "overview/05_", "overview/06_"))
        if not key.startswith("overview/") or is_matrix:
            retained.append(entry)
            continue
        obsolete.update(output / f"{entry['figure']}.{fmt}" for fmt in ("pdf", "png", "svg"))
        if "group_pdf" in entry:
            obsolete.add(Path(entry["group_pdf"]))
        obsolete.update(Path(panel["pdf"]) for panel in entry.get("single_pdfs", []))
    for path in obsolete:
        resolved = path.resolve()
        if not any(resolved.is_relative_to(root.resolve()) for root in (output, pdf_dir)):
            raise ValueError(f"Overview export is outside output directories: {path}")
        path.unlink(missing_ok=True)
    report["figures"] = retained
    report["outputs"] = [path for path in report["outputs"] if Path(path) not in obsolete]
    return report


def write_pdf_index(pdf_dir, metric, entries):
    metric_dir = pdf_dir / metric
    metric_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# Grafici {metric.upper()}", "", "Ogni PDF contiene una sola pagina.", "",
             "Il PDF di gruppo conserva la griglia completa. I PDF singoli mostrano una configurazione, con entrambi i pannelli nel caso dell'efficienza. Nei confronti cross-LLM sono indicati anche Trainer e Tester.", ""]
    for entry in entries:
        if "group_pdf" not in entry:
            continue
        group = Path(entry["group_pdf"]).relative_to(metric_dir)
        lines.extend([f"## {entry['title']}", "", f"[PDF del gruppo]({group.as_posix()})", ""])
        for panel in entry["single_pdfs"]:
            path = Path(panel["pdf"]).relative_to(metric_dir)
            lines.append(f"- [{panel['context']}]({path.as_posix()})")
        lines.append("")
    (metric_dir / "INDEX.md").write_text("\n".join(lines) + "\n")
    metrics = sorted(p.parent.name for p in pdf_dir.glob("*/INDEX.md"))
    (pdf_dir / "README.md").write_text(
        "# PDF dei grafici\n\n"
        "- `METRICA/groups/`: un PDF per gruppo di grafici simili, disposto in griglia.\n"
        "- `METRICA/single/`: un PDF per singolo grafico, organizzato per gruppo.\n\n"
        "I gruppi includono BBF, BBC e HaluEval insieme: griglie 3×3 per i metodi e per l'efficienza. "
        "Ogni configurazione di efficienza affianca punteggio vs tempo e punteggio vs parametri. "
        "Gli altri gruppi contengono "
        "tre matrici affiancate per metodo nei confronti cross-LLM, tutte le sei direzioni nelle matrici cross-domain.\n\n"
        + "\n".join(f"- [Indice {m.upper()}]({m}/INDEX.md)" for m in metrics) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output" / "paper_figures", help="Directory for CSV tables, manifests and documentation; no plot files.")
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "output" / "pdf", help="Directory for single-panel and grouped PDFs.")
    parser.add_argument("--metric", choices=METRICS, default="f1")
    parser.add_argument("--error", choices=["sd", "ci95"], default="sd")
    parser.add_argument("--formats", nargs="+", choices=["pdf"], default=["pdf"], help="PDF is the only supported output format.")
    parser.add_argument("--overview-only", action="store_true")
    parser.add_argument("--preserve-heatmaps", action="store_true", help="Restyle bar comparisons and costs while retaining existing heatmap files.")
    parser.add_argument("--reuse-group-pdfs", action="store_true", help="Export individual panels and copy existing grouped PDFs without regenerating the group files; use --formats pdf.")
    parser.add_argument("--efficiency-layer", choices=LAYERS, default=None,
                        help="Plot efficiency figures for this activation type only (one row of datasets); default: all activations.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / args.metric / "manifest.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if existing:
        retain_overview_matrices(existing, args.out_dir, args.pdf_dir)
    previous = existing if args.preserve_heatmaps or args.reuse_group_pdfs else None
    if args.preserve_heatmaps and previous is None:
        parser.error("--preserve-heatmaps requires a previous manifest and heatmap files.")
    df, errors, inventory = load_results(args.input_dir)
    summary = aggregate(df)
    df.to_csv(args.out_dir / "seed_records.csv", index=False)
    summary.to_csv(args.out_dir / "seed_summary.csv", index=False)
    errors.to_csv(args.out_dir / "invalid_runs.csv", index=False)
    varying = summary[(summary.role != "trainer") & ~summary.params_constant]
    varying.to_csv(args.out_dir / "varying_parameters.csv", index=False)
    figures = Figures(args.out_dir, args.metric, args.formats, args.error, args.pdf_dir)
    figures.preserve_heatmaps = args.preserve_heatmaps
    figures.reuse_groups = args.reuse_group_pdfs
    if args.efficiency_layer:
        figures.efficiency_layers = [args.efficiency_layer]
    (args.out_dir / args.metric).mkdir(exist_ok=True)
    figures.overview(df)
    if not args.overview_only:
        figures.details(df, summary)
    pd.DataFrame(figures.panels).to_csv(args.out_dir / args.metric / "common_panel_coverage.csv", index=False)
    report = {"metric": args.metric, "error_bars": args.error, "input_files": len(inventory),
              "input_rows": sum(x["rows"] for x in inventory), "normalized_records": len(df),
              "invalid_method_role_runs": len(errors), "varying_parameter_configurations": len(varying),
              "seeds": sorted(df.seed.unique().tolist()), "figures": figures.captions,
              "outputs": figures.files, "input_inventory": inventory}
    if previous:
        replacements = {entry["figure"]: entry for entry in figures.captions}
        report["figures"] = [replacements.pop(entry["figure"], entry) for entry in previous["figures"]]
        report["figures"].extend(replacements.values())
        report["outputs"] = list(dict.fromkeys(previous["outputs"] + report["outputs"]))
    report["comparison_style"] = "figures4papers bars"
    report["output_formats"] = ["pdf"]
    report["pdf_location"] = str(args.pdf_dir)
    report["efficiency_style"] = "tester score vs training time and tester score vs parameters, with separate Pareto frontiers"
    report["group_dataset_layout"] = {
        "methods_by_pair": "3 datasets x 3 activations",
        "efficiency": ("3 datasets x 3 activations" if not args.efficiency_layer
                       else f"3 datasets, {LAYER_LABELS[args.efficiency_layer]} only") + "; two cost plots per configuration",
        "cross_llm_matrices": "3 datasets per method",
        "cross_domain": "all 6 directed transfers among the 3 datasets",
    }
    if "pdf" in args.formats:
        write_pdf_index(args.pdf_dir, args.metric, report["figures"])
        report["pdf_index"] = str(args.pdf_dir / args.metric / "INDEX.md")
        report["group_pdf_count"] = sum("group_pdf" in entry for entry in report["figures"])
        report["single_pdf_count"] = sum(len(entry.get("single_pdfs", [])) for entry in report["figures"])
    manifest_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ["figures", "outputs", "input_inventory"]}, indent=2))
    print(f"Generated {len(figures.captions)} figure groups in {args.pdf_dir / args.metric}")


if __name__ == "__main__":
    main()
