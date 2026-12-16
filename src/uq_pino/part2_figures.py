"""Part II publication-ready diagnostic figures (Section 5 of PINO-Research-Extension v3).

Generates all four planned diagnostic figures using matplotlib's non-interactive Agg backend
and saves both `.pdf` and `.png` outputs for every figure:
  1. Figure 1: Poisson mechanism & discretization mismatch (Prop 1 reference, LLLA & PNO
     shell variance contraction, and three-way exact / target-shifted / 5-pt FD comparison).
  2. Figure 2: Pareto accuracy vs. calibration (|log r_B| with signed +/- direction and
     L^2 / H^1 Hilbert Energy Score across scale-matched lambda_tilde sweeps).
  3. Figure 3: Cross-resolution transfer across 32^2..256^2 (no-physics baseline log r_B,
     paired-bootstrap physics shifts separating Regime A vs B, spread-binned reliability,
     and Millard / Stent-Boulle conformal coverage & width).
  4. Figure 4: Implementation controls (pointwise vs structured dropout, anti-aliased vs
     point subsampling, full-grid smooth vs band-limited latent fields, and optional Part I
     hidden-forcing panel).
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

# Consistent, colorblind-friendly palette aligned with src/uq_pino/figures.py
PALETTE = {
    "teal": "#14655D",
    "orange": "#BD552B",
    "indigo": "#524F96",
    "ochre": "#926600",
    "crimson": "#B0304B",
    "slate": "#3B4252",
    "sky": "#2B7BBA",
    "gray": "#6E7781",
}

METHOD_STYLES: dict[str, dict[str, Any]] = {
    "none": {"label": "Data only", "color": PALETTE["slate"], "marker": "*", "ms": 9},
    "sample": {"label": "Sample-Physics", "color": PALETTE["teal"], "marker": "o", "ms": 6},
    "finite_mean": {"label": "Finite-Mean Physics", "color": PALETTE["orange"], "marker": "s", "ms": 6},
    "unbiased_mean": {"label": "Unbiased-Mean Physics", "color": PALETTE["indigo"], "marker": "D", "ms": 6},
    "deep_ensemble": {"label": "Deep Ensemble", "color": PALETTE["ochre"], "marker": "^", "ms": 6.5},
    "llla": {"label": "Fitted Linear-Gaussian LLLA", "color": PALETTE["crimson"], "marker": "P", "ms": 6.5},
}

PRECOND_LINESTYLES: dict[str, tuple[str, str]] = {
    "raw": ("--", "Raw $L^2$"),
    "raw_l2": ("--", "Raw $L^2$"),
    "l2": ("--", "Raw $L^2$"),
    "h_minus_2": ("-", "$H^{-2}$"),
    "h-2": ("-", "$H^{-2}$"),
    "sobolev": ("-", "$H^{-2}$"),
    "none": (":", "No physics"),
}

THREE_WAY_STYLES: dict[str, dict[str, Any]] = {
    "none": {"label": "Data only", "color": PALETTE["slate"], "ls": ":", "marker": "o"},
    "exact": {"label": "Exact spectral", "color": PALETTE["teal"], "ls": "-", "marker": "o"},
    "target_shifted": {"label": "Pure target-shifted", "color": PALETTE["orange"], "ls": "--", "marker": "s"},
    "fd5": {"label": "Natural 5-pt FD", "color": PALETTE["crimson"], "ls": "-.", "marker": "^"},
}


def _to_float(value: Any) -> float | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _to_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return default
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    return bool(value)


def _style_ax(ax: Any, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)
    if grid_axis:
        ax.grid(axis=grid_axis, lw=0.5, alpha=0.45, color="#C8D0D8")


def _save_figure(fig: Figure, out_stem: Path) -> list[Path]:
    stem = Path(out_stem)
    if stem.suffix.lower() in (".pdf", ".png"):
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in (".pdf", ".png"):
        target = stem.with_suffix(ext)
        fig.savefig(target, dpi=200, bbox_inches="tight")
        saved.append(target)
    return saved


def _canonical_method_key(row: dict[str, Any]) -> str:
    family = str(row.get("model_family", "")).strip().lower()
    arm = str(row.get("arm", "")).strip().lower()
    if family == "llla" or arm.startswith("llla"):
        return "llla"
    if family == "deep_ensemble":
        return "deep_ensemble" if arm != "none" else "none"
    if arm in METHOD_STYLES:
        return arm
    if "sample" in arm:
        return "sample"
    if "unbiased" in arm:
        return "unbiased_mean"
    if "finite" in arm or "mean" in arm:
        return "finite_mean"
    return "none"


def _canonical_precond_key(row: dict[str, Any]) -> str:
    if _canonical_method_key(row) == "none":
        return "none"
    pre = str(row.get("preconditioner", "")).strip().lower()
    if pre in PRECOND_LINESTYLES:
        return "raw_l2" if pre == "raw" else pre
    s_val = _to_float(row.get("sobolev_s"))
    if s_val is not None:
        return "h_minus_2" if s_val > 0.0 else "raw_l2"
    return "raw_l2"


# ---------------------------------------------------------------------------
# Figure 1: Poisson mechanism & discretization mismatch
# ---------------------------------------------------------------------------


def _normalize_ratio_series(
    entries: Any,
    default_shells: np.ndarray | None,
) -> list[dict[str, Any]]:
    """Convert dict or list-of-dict ratio inputs into uniform plotting records."""
    series: list[dict[str, Any]] = []
    if not entries:
        return series
    if isinstance(entries, dict):
        for label, val in entries.items():
            if isinstance(val, dict):
                sh = np.asarray(val.get("shells", default_shells), dtype=float)
                rt = np.asarray(val.get("ratio", val.get("values", [])), dtype=float)
                pre = str(val.get("preconditioner", "raw_l2"))
                series.append({"label": str(label), "shells": sh, "ratio": rt, "preconditioner": pre})
            else:
                rt = np.asarray(val, dtype=float)
                sh = (
                    np.asarray(default_shells, dtype=float)
                    if default_shells is not None
                    else np.arange(1, rt.size + 1, dtype=float)
                )
                series.append({"label": str(label), "shells": sh, "ratio": rt, "preconditioner": "raw_l2"})
    elif isinstance(entries, list):
        for item in entries:
            if not isinstance(item, dict):
                continue
            rt = np.asarray(item.get("ratio", item.get("values", [])), dtype=float)
            sh = np.asarray(
                item.get("shells", default_shells if default_shells is not None else np.arange(1, rt.size + 1)),
                dtype=float,
            )
            series.append(
                {
                    "label": str(item.get("label", "series")),
                    "shells": sh,
                    "ratio": rt,
                    "preconditioner": str(item.get("preconditioner", "raw_l2")),
                }
            )
    return [s for s in series if s["shells"].size > 0 and s["shells"].size == s["ratio"].size]


def plot_fig1_poisson_mechanism(data: dict[str, Any], out_stem: Path) -> list[Path]:
    """Plot Figure 1: Poisson variance-contraction mechanism & three-way mismatch comparison.

    Expected optional keys in `data`:
      - `shells`: 1D frequency shell centers |k|.
      - `prop1_ref`: dict[label -> ratio array] or single 1D array of (1 + lam * v0 * |L_k|^2)^{-1},
        or computed from (`v0_k`, `L_k`, `lam`).
      - `llla_ratios`: dict or list of dicts for fixed-feature Gaussian v_lam(k) / v_0(k).
      - `pno_ratios`: dict or list of dicts for empirical PNO v_lam(k) / v_0(k).
      - `three_way`: dict keyed by mode ('exact', 'target_shifted', 'fd5', optional 'none'), each
        holding {'shells', 'E_k', 'V_k', optional 'r_k'}.
      - `title_suffix`: optional string appended to figure suptitle.
    """
    if not data:
        return []

    default_shells = np.asarray(data["shells"], dtype=float) if "shells" in data and data["shells"] is not None else None

    prop1_raw = data.get("prop1_ref") or data.get("scalar_ref")
    if prop1_raw is None and all(k in data for k in ("v0_k", "L_k", "lam")):
        v0 = np.asarray(data["v0_k"], dtype=float)
        lk = np.asarray(data["L_k"], dtype=float)
        lam = float(data["lam"])
        prop1_raw = {"Prop 1 scalar ref": 1.0 / (1.0 + lam * v0 * (np.abs(lk) ** 2))}
    elif isinstance(prop1_raw, (list, tuple, np.ndarray)) and (
        len(prop1_raw) == 0 or not isinstance(prop1_raw[0], dict)
    ):
        prop1_raw = {"Prop 1 $(1 + \\lambda v_0 |L_k|^2)^{-1}$": np.asarray(prop1_raw, dtype=float)}

    prop1_series = _normalize_ratio_series(prop1_raw, default_shells)
    llla_series = _normalize_ratio_series(data.get("llla_ratios"), default_shells)
    pno_series = _normalize_ratio_series(data.get("pno_ratios"), default_shells)
    has_panel_a = bool(prop1_series or llla_series or pno_series)

    three_way = data.get("three_way") or {}
    valid_three_way: dict[str, dict[str, np.ndarray]] = {}
    if isinstance(three_way, dict):
        for mode, entry in three_way.items():
            if not isinstance(entry, dict):
                continue
            ek = np.asarray(entry.get("E_k", []), dtype=float)
            vk = np.asarray(entry.get("V_k", []), dtype=float)
            if ek.size == 0 or vk.size == 0 or ek.size != vk.size:
                continue
            sh = np.asarray(
                entry.get("shells", default_shells if default_shells is not None else np.arange(1, ek.size + 1)),
                dtype=float,
            )
            if sh.size != ek.size:
                continue
            if "r_k" in entry and entry["r_k"] is not None:
                rk = np.asarray(entry["r_k"], dtype=float)
            else:
                rk = np.where((ek > 1e-30) & (vk > 1e-30), ek / np.where(vk > 1e-30, vk, 1.0), np.nan)
            valid_three_way[str(mode)] = {"shells": sh, "E_k": ek, "V_k": vk, "r_k": rk}
    has_panel_b = bool(valid_three_way)

    if not has_panel_a and not has_panel_b:
        return []

    if has_panel_a and has_panel_b:
        fig = Figure(figsize=(12.2, 6.8), layout="constrained")
        gs = GridSpec(3, 2, figure=fig, width_ratios=[1.15, 1.0], hspace=0.28, wspace=0.26)
        ax_a = fig.add_subplot(gs[:, 0])
        ax_b1 = fig.add_subplot(gs[0, 1])
        ax_b2 = fig.add_subplot(gs[1, 1], sharex=ax_b1)
        ax_b3 = fig.add_subplot(gs[2, 1], sharex=ax_b1)
    elif has_panel_a:
        fig = Figure(figsize=(7.0, 5.0), layout="constrained")
        ax_a = fig.add_subplot(1, 1, 1)
        ax_b1 = ax_b2 = ax_b3 = None
    else:
        fig = Figure(figsize=(7.0, 6.8), layout="constrained")
        gs = GridSpec(3, 1, figure=fig, hspace=0.28)
        ax_a = None
        ax_b1 = fig.add_subplot(gs[0, 0])
        ax_b2 = fig.add_subplot(gs[1, 0], sharex=ax_b1)
        ax_b3 = fig.add_subplot(gs[2, 0], sharex=ax_b1)

    if ax_a is not None:
        all_pos: list[float] = []
        for idx, s in enumerate(prop1_series):
            mask = np.isfinite(s["ratio"]) & (s["ratio"] > 0)
            if mask.any():
                all_pos.extend(s["ratio"][mask].tolist())
                ax_a.plot(
                    s["shells"][mask],
                    s["ratio"][mask],
                    ls=":",
                    lw=2.0,
                    color=PALETTE["slate"] if idx == 0 else PALETTE["gray"],
                    label=s["label"],
                    zorder=2,
                )
        llla_colors = (PALETTE["crimson"], PALETTE["indigo"], PALETTE["sky"])
        for idx, s in enumerate(llla_series):
            mask = np.isfinite(s["ratio"]) & (s["ratio"] > 0)
            if mask.any():
                all_pos.extend(s["ratio"][mask].tolist())
                ls = "-" if "h" in s["preconditioner"].lower() or "sobolev" in s["preconditioner"].lower() else "--"
                ax_a.plot(
                    s["shells"][mask],
                    s["ratio"][mask],
                    ls=ls,
                    lw=1.9,
                    marker="^",
                    ms=5,
                    color=llla_colors[idx % len(llla_colors)],
                    label=s["label"],
                    zorder=3,
                )
        pno_colors = (PALETTE["teal"], PALETTE["orange"], PALETTE["ochre"])
        for idx, s in enumerate(pno_series):
            mask = np.isfinite(s["ratio"]) & (s["ratio"] > 0)
            if mask.any():
                all_pos.extend(s["ratio"][mask].tolist())
                ls = "-" if "h" in s["preconditioner"].lower() or "sobolev" in s["preconditioner"].lower() else "--"
                ax_a.plot(
                    s["shells"][mask],
                    s["ratio"][mask],
                    ls=ls,
                    lw=2.0,
                    marker="o",
                    ms=5,
                    color=pno_colors[idx % len(pno_colors)],
                    label=s["label"],
                    zorder=4,
                )
        ax_a.axhline(1.0, color=PALETTE["gray"], ls="--", lw=1.0, alpha=0.8)
        if all_pos and (max(all_pos) / max(min(all_pos), 1e-30) > 12.0):
            ax_a.set_yscale("log")
        ax_a.set_xlabel("Frequency shell $|k|$", fontsize=10)
        ax_a.set_ylabel("Modal variance ratio $v_\\lambda(k) / v_0(k)$", fontsize=10)
        ax_a.set_title("A. Spectral variance contraction vs. Prop. 1 reference", loc="left", fontweight="bold", fontsize=10.5)
        _style_ax(ax_a)
        ax_a.legend(frameon=False, fontsize=8.5, loc="best")

    if ax_b1 is not None and ax_b2 is not None and ax_b3 is not None:
        ordered_modes = [m for m in ("none", "exact", "target_shifted", "fd5") if m in valid_three_way]
        ordered_modes.extend(m for m in valid_three_way if m not in ordered_modes)
        fallback_colors = (PALETTE["teal"], PALETTE["orange"], PALETTE["crimson"], PALETTE["indigo"])

        for idx, mode in enumerate(ordered_modes):
            rec = valid_three_way[mode]
            style = THREE_WAY_STYLES.get(
                mode,
                {"label": mode, "color": fallback_colors[idx % len(fallback_colors)], "ls": "-", "marker": "o"},
            )
            sh = rec["shells"]
            for ax_sub, key in ((ax_b1, "E_k"), (ax_b2, "V_k"), (ax_b3, "r_k")):
                vals = rec[key]
                mask = np.isfinite(vals) & (vals > 0)
                if mask.any():
                    ax_sub.plot(
                        sh[mask],
                        vals[mask],
                        color=style["color"],
                        ls=style["ls"],
                        marker=style["marker"],
                        ms=4.5,
                        lw=1.8,
                        label=style["label"],
                    )

        ax_b1.set_yscale("log")
        ax_b2.set_yscale("log")
        ax_b3.set_yscale("log")
        ax_b3.axhline(1.0, color=PALETTE["gray"], ls="--", lw=1.0, alpha=0.85)
        ax_b1.set_ylabel("Shell MSE $E_k$", fontsize=9.5)
        ax_b2.set_ylabel("Shell Var $V_k$", fontsize=9.5)
        ax_b3.set_ylabel("Ratio $r_k = E_k / V_k$", fontsize=9.5)
        ax_b3.set_xlabel("Frequency shell $|k|$", fontsize=10)
        ax_b1.set_title("B. Three-way Poisson discretization mismatch", loc="left", fontweight="bold", fontsize=10.5)
        for ax_sub in (ax_b1, ax_b2, ax_b3):
            _style_ax(ax_sub)
        ax_b1.tick_params(labelbottom=False)
        ax_b2.tick_params(labelbottom=False)
        ax_b1.legend(frameon=False, fontsize=8, ncol=2, loc="best")

    suffix = f" · {data['title_suffix']}" if data.get("title_suffix") else ""
    fig.suptitle(f"Poisson mechanism and discretization mismatch{suffix}", fontsize=12.5, fontweight="bold")
    return _save_figure(fig, out_stem)


# ---------------------------------------------------------------------------
# Figure 2: Pareto accuracy vs calibration & Energy Score
# ---------------------------------------------------------------------------


def plot_fig2_pareto_calibration(
    rows: list[dict[str, Any]],
    out_stem: Path,
    title_suffix: str = "",
) -> list[Path]:
    """Plot Figure 2: Pareto frontiers across scale-matched lambda_tilde sweeps.

    Left panel: |log r_B| (annotated with + for overconfident r_B > 1 and - for underconfident
      r_B < 1) vs. relative L^2 mean error.
    Right panel(s): L^2 Hilbert Energy Score (and H^1 Hilbert Energy Score when present) vs.
      relative L^2 / H^1 mean error.
    Distinguishes Sample-Physics, Finite-Mean Physics, Unbiased-Mean Physics, Deep Ensemble,
    and Fitted Linear-Gaussian LLLA, plus raw L^2 (dashed) vs. H^{-2} (solid) preconditioners.
    """
    if not rows:
        return []

    # Prepare normalized records
    cal_points: list[dict[str, Any]] = []
    es_l2_points: list[dict[str, Any]] = []
    es_h1_points: list[dict[str, Any]] = []

    for r in rows:
        method = _canonical_method_key(r)
        precond = _canonical_precond_key(r)
        lam = _to_float(r.get("lambda_tilde"))
        if lam is None:
            lam = _to_float(r.get("lambda_raw")) or 0.0
        rel_l2 = _to_float(r.get("rel_l2_err", r.get("mean_rel_l2_err_raw", r.get("rel_l2_mean_error"))))
        rel_h1 = _to_float(r.get("rel_h1_err", r.get("mean_rel_h1_err_raw", r.get("rel_h1_mean_error"))))
        es_l2 = _to_float(r.get("es_l2", r.get("mean_es_l2")))
        es_h1 = _to_float(r.get("es_h1", r.get("mean_es_h1")))

        measurable = _to_bool(r.get("measurable"), default=True)
        log_r = _to_float(r.get("log_r_B"))
        abs_log_r = _to_float(r.get("abs_log_r_B"))
        if abs_log_r is None and log_r is not None:
            abs_log_r = abs(log_r)
        if log_r is None:
            r_b = _to_float(r.get("r_B"))
            if r_b is not None and r_b > 0.0:
                log_r = math.log(r_b)
                abs_log_r = abs(log_r)

        base_rec = {
            "method": method,
            "precond": precond,
            "lam": float(lam),
            "rel_l2": rel_l2,
            "rel_h1": rel_h1,
            "log_r": log_r,
            "abs_log_r": abs_log_r,
            "es_l2": es_l2,
            "es_h1": es_h1,
        }
        if measurable and rel_l2 is not None and abs_log_r is not None:
            cal_points.append(base_rec)
        if rel_l2 is not None and es_l2 is not None:
            es_l2_points.append(base_rec)
        if (rel_h1 is not None or rel_l2 is not None) and es_h1 is not None:
            es_h1_points.append(base_rec)

    panels: list[str] = []
    if cal_points:
        panels.append("cal")
    if es_l2_points:
        panels.append("es_l2")
    if es_h1_points:
        panels.append("es_h1")
    if not panels:
        return []

    ncols = len(panels)
    fig = Figure(figsize=(5.5 * ncols + 0.8, 4.9), layout="constrained")
    axes = fig.subplots(1, ncols)
    if ncols == 1:
        axes = [axes]

    used_methods: set[str] = set()
    used_preconds: set[str] = set()

    def _plot_trajectories(ax: Any, pts: list[dict[str, Any]], x_key: str, y_key: str, annotate_sign: bool = False) -> None:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for p in pts:
            if p[x_key] is None or p[y_key] is None:
                continue
            grouped[(p["method"], p["precond"])].append(p)
        for (method, precond), grp in sorted(grouped.items()):
            grp.sort(key=lambda z: z["lam"])
            xs = [g[x_key] for g in grp]
            ys = [g[y_key] for g in grp]
            mstyle = METHOD_STYLES.get(method, METHOD_STYLES["sample"])
            ls, _ = PRECOND_LINESTYLES.get(precond, ("-", precond))
            used_methods.add(method)
            if precond in ("raw_l2", "l2", "h_minus_2", "h-2", "sobolev"):
                used_preconds.add("h_minus_2" if precond in ("h_minus_2", "h-2", "sobolev") else "raw_l2")

            ax.plot(
                xs,
                ys,
                color=mstyle["color"],
                ls=ls if len(xs) > 1 else "none",
                marker=mstyle["marker"],
                ms=mstyle["ms"],
                lw=1.9,
                markeredgecolor="white",
                markeredgewidth=0.6,
                zorder=4 if method == "none" else 3,
            )
            if annotate_sign:
                for g in grp:
                    sign_char = "+" if (g["log_r"] is not None and g["log_r"] > 0) else ("−" if (g["log_r"] is not None and g["log_r"] < 0) else "0")
                    ax.annotate(
                        sign_char,
                        (g[x_key], g[y_key]),
                        textcoords="offset points",
                        xytext=(4, 4),
                        fontsize=8.5,
                        fontweight="bold",
                        color=mstyle["color"],
                    )

    for ax, kind in zip(axes, panels, strict=True):
        if kind == "cal":
            _plot_trajectories(ax, cal_points, "rel_l2", "abs_log_r", annotate_sign=True)
            ax.axhline(0.0, color=PALETTE["gray"], ls=":", lw=1.0)
            ax.set_xlabel("Relative $L^2$ mean error", fontsize=10)
            ax.set_ylabel("Calibration error $|\\log r_B|$  (+ overconf., − underconf.)", fontsize=9.5)
            ax.set_title("A. Calibration vs. accuracy Pareto frontier", loc="left", fontweight="bold", fontsize=10.5)
            _style_ax(ax)
        elif kind == "es_l2":
            _plot_trajectories(ax, es_l2_points, "rel_l2", "es_l2", annotate_sign=False)
            ax.set_xlabel("Relative $L^2$ mean error", fontsize=10)
            ax.set_ylabel("$L^2$ Hilbert Energy Score", fontsize=10)
            ax.set_title("B. $L^2$ Energy Score vs. accuracy", loc="left", fontweight="bold", fontsize=10.5)
            _style_ax(ax)
        elif kind == "es_h1":
            has_rel_h1 = all(p["rel_h1"] is not None for p in es_h1_points)
            x_key = "rel_h1" if has_rel_h1 else "rel_l2"
            _plot_trajectories(ax, es_h1_points, x_key, "es_h1", annotate_sign=False)
            ax.set_xlabel("Relative $H^1$ mean error" if has_rel_h1 else "Relative $L^2$ mean error", fontsize=10)
            ax.set_ylabel("$H^1$ Hilbert Energy Score", fontsize=10)
            ax.set_title("C. $H^1$ Energy Score vs. accuracy", loc="left", fontweight="bold", fontsize=10.5)
            _style_ax(ax)

    # Combined legend across figure bottom
    handles: list[Line2D] = []
    for key in ("none", "sample", "finite_mean", "unbiased_mean", "deep_ensemble", "llla"):
        if key in used_methods:
            st = METHOD_STYLES[key]
            handles.append(
                Line2D([], [], color=st["color"], marker=st["marker"], ms=st["ms"], lw=1.8, label=st["label"])
            )
    if "raw_l2" in used_preconds:
        handles.append(Line2D([], [], color=PALETTE["slate"], ls="--", lw=1.8, label="Raw $L^2$ (dashed)"))
    if "h_minus_2" in used_preconds:
        handles.append(Line2D([], [], color=PALETTE["slate"], ls="-", lw=1.8, label="$H^{-2}$ precond. (solid)"))

    if handles:
        fig.legend(handles=handles, loc="outside lower center", ncol=min(4, len(handles)), frameon=False, fontsize=9)

    suffix = f" · {title_suffix}" if title_suffix else ""
    fig.suptitle(f"Accuracy and calibration Pareto frontier{suffix}", fontsize=12.5, fontweight="bold")
    return _save_figure(fig, out_stem)


# ---------------------------------------------------------------------------
# Figure 3: Cross-resolution transfer (32^2 -> 256^2)
# ---------------------------------------------------------------------------


def plot_fig3_cross_resolution(
    band_rows: list[dict[str, Any]],
    contrast_rows: list[dict[str, Any]],
    reliability_data: dict[str, Any] | None,
    conformal_rows: list[dict[str, Any]] | None,
    out_stem: Path,
) -> list[Path]:
    """Plot Figure 3: 4-panel cross-resolution transfer figure across 32^2..256^2.

    Panel A: No-physics baseline log r_B across grids & measurable bands, separating
             fixed band-limited inputs vs. newly revealed fine inputs.
    Panel B: Physics shifts Delta log V_B, Delta log E_B, Delta log r_B with 95% paired
             bootstrap intervals, separating Regime A vs B and marking net_harmful_overconfidence
             and overshoot_improving.
    Panel C: Spread-binned reliability diagram (MSE vs variance with bin counts).
    Panel D: Conformal coverage (vs nominal 1 - alpha) and width/radius comparing frozen 32^2
             threshold vs. target-grid recalibration for Millard and Stent-Boulle.
    """
    # Filter Panel A baseline rows
    base_rows = [
        r
        for r in (band_rows or [])
        if str(r.get("arm", "")).strip().lower() == "none"
        and _to_bool(r.get("measurable"), default=True)
        and _to_float(r.get("log_r_B")) is not None
        and _to_float(r.get("grid_n")) is not None
        and str(r.get("error_mode", "corrected")) in ("corrected", "analytic")
    ]
    if not base_rows and band_rows:
        base_rows = [
            r
            for r in band_rows
            if str(r.get("arm", "")).strip().lower() == "none"
            and _to_bool(r.get("measurable"), default=True)
            and _to_float(r.get("log_r_B")) is not None
            and _to_float(r.get("grid_n")) is not None
        ]

    # Filter Panel B contrast rows
    valid_contrasts = [
        r
        for r in (contrast_rows or [])
        if _to_bool(r.get("measurable"), default=True)
        and _to_float(r.get("grid_n")) is not None
        and any(_to_float(r.get(k)) is not None for k in ("dlog_V", "dlog_E", "dlog_r"))
    ]

    # Filter Panel C reliability series
    rel_series: list[tuple[str, dict[str, Any]]] = []
    if isinstance(reliability_data, dict):
        if "mean_var" in reliability_data and "mean_sq_err" in reliability_data:
            rel_series.append(("Reliability", reliability_data))
        else:
            for k, v in reliability_data.items():
                if isinstance(v, dict) and "mean_var" in v and "mean_sq_err" in v:
                    rel_series.append((str(k), v))

    valid_conformal = [
        r
        for r in (conformal_rows or [])
        if _to_float(r.get("grid_n")) is not None
        and (_to_float(r.get("coverage_frozen")) is not None or _to_float(r.get("coverage_recal")) is not None)
    ]

    active_panels = []
    if base_rows:
        active_panels.append("A")
    if valid_contrasts:
        active_panels.append("B")
    if rel_series:
        active_panels.append("C")
    if valid_conformal:
        active_panels.append("D")
    if not active_panels:
        return []

    if len(active_panels) >= 3:
        fig = Figure(figsize=(13.0, 9.2), layout="constrained")
        axes_grid = fig.subplots(2, 2)
        ax_map = {
            "A": axes_grid[0, 0],
            "B": axes_grid[0, 1],
            "C": axes_grid[1, 0],
            "D": axes_grid[1, 1],
        }
        for key, ax in ax_map.items():
            if key not in active_panels:
                ax.set_axis_off()
    elif len(active_panels) == 2:
        fig = Figure(figsize=(12.2, 4.8), layout="constrained")
        axs = fig.subplots(1, 2)
        ax_map = {active_panels[0]: axs[0], active_panels[1]: axs[1]}
    else:
        fig = Figure(figsize=(6.8, 4.8), layout="constrained")
        ax_map = {active_panels[0]: fig.add_subplot(1, 1, 1)}

    # --- Panel A: No-physics baseline log r_B ---
    if "A" in active_panels:
        ax = ax_map["A"]
        band_colors = {
            "band1": PALETTE["teal"],
            "band2": PALETTE["orange"],
            "band3": PALETTE["indigo"],
            "band3_phys": PALETTE["sky"],
            "band3_beyond": PALETTE["crimson"],
        }
        grouped_a: dict[tuple[str, str], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in base_rows:
            band = str(r.get("band", "band1"))
            fam = str(r.get("input_family", "fixed_bandlimited"))
            g = int(float(r["grid_n"]))
            val = _to_float(r.get("log_r_B"))
            if val is not None:
                grouped_a[(band, fam)][g].append(val)

        all_grids_a = sorted({g for sub in grouped_a.values() for g in sub})
        for (band, fam), by_grid in sorted(grouped_a.items()):
            gs_sorted = sorted(by_grid)
            ys = [float(np.mean(by_grid[g])) for g in gs_sorted]
            is_fine = "fine" in fam.lower()
            color = band_colors.get(band, PALETTE["slate"])
            label = f"{band} ({'fine inputs' if is_fine else 'fixed band-lim.'})"
            ax.plot(
                gs_sorted,
                ys,
                color=color,
                ls="--" if is_fine else "-",
                marker="s" if is_fine else "o",
                mfc="white" if is_fine else color,
                ms=6,
                lw=1.9,
                label=label,
            )
        ax.axhline(0.0, color=PALETTE["slate"], ls=":", lw=1.1)
        ax.set_xscale("log", base=2)
        if all_grids_a:
            ax.set_xticks(all_grids_a, [f"${g}^2$" for g in all_grids_a])
        ax.set_xlabel("Evaluation grid $N^2$", fontsize=9.5)
        ax.set_ylabel("No-physics baseline $\\log r_B$", fontsize=9.5)
        ax.set_title("A. Baseline calibration across grids & input families", loc="left", fontweight="bold", fontsize=10.5)
        _style_ax(ax)
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="best")

    # --- Panel B: Physics shifts Delta log V_B, Delta log E_B, Delta log r_B ---
    if "B" in active_panels:
        ax = ax_map["B"]
        # Aggregate/select concise x-ticks by (regime, grid_n, band)
        # Prefer primary error_mode == 'corrected' or 'analytic'
        pref = [r for r in valid_contrasts if str(r.get("error_mode", "corrected")) in ("corrected", "analytic")]
        use_c = pref if pref else valid_contrasts

        # Pick up to 12 representative entries cleanly ordered by (regime, grid_n, band, arm)
        use_c = sorted(
            use_c,
            key=lambda r: (
                str(r.get("regime", "A")),
                int(float(r["grid_n"])),
                str(r.get("band", "")),
                str(r.get("arm", "")),
            ),
        )
        if len(use_c) > 12:
            # Keep distinct (regime, grid_n, band) preferring the first non-none arm
            seen_keys: set[tuple[str, int, str]] = set()
            slim: list[dict[str, Any]] = []
            for r in use_c:
                k = (str(r.get("regime", "A")), int(float(r["grid_n"])), str(r.get("band", "")))
                if k not in seen_keys:
                    seen_keys.add(k)
                    slim.append(r)
            use_c = slim[:12]

        xs = np.arange(len(use_c), dtype=float)
        xlabels = []
        regimes_present = {str(r.get("regime", "A")) for r in use_c}
        show_regime = len(regimes_present) > 1
        for r in use_c:
            g = int(float(r["grid_n"]))
            b = str(r.get("band", "")).replace("band", "B")
            reg = f"R{r.get('regime', 'A')}:" if show_regime else ""
            xlabels.append(f"{reg}{g}/{b}")

        metric_specs = (
            ("dlog_V", "dlog_V_low", "dlog_V_high", "$\\Delta\\log V_B$", PALETTE["teal"], -0.22, "o"),
            ("dlog_E", "dlog_E_low", "dlog_E_high", "$\\Delta\\log E_B$", PALETTE["orange"], 0.0, "s"),
            ("dlog_r", "dlog_r_low", "dlog_r_high", "$\\Delta\\log r_B$", PALETTE["crimson"], 0.22, "D"),
        )
        for mkey, lkey, hkey, mlabel, mcolor, offset, mmark in metric_specs:
            pts_x, pts_y, err_lo, err_hi = [], [], [], []
            for idx, r in enumerate(use_c):
                val = _to_float(r.get(mkey))
                if val is None:
                    continue
                lo = _to_float(r.get(lkey))
                hi = _to_float(r.get(hkey))
                pts_x.append(xs[idx] + offset)
                pts_y.append(val)
                err_lo.append(max(0.0, val - lo) if lo is not None else 0.0)
                err_hi.append(max(0.0, hi - val) if hi is not None else 0.0)
            if pts_x:
                ax.errorbar(
                    pts_x,
                    pts_y,
                    yerr=[err_lo, err_hi],
                    fmt=mmark,
                    color=mcolor,
                    ms=5,
                    lw=1.4,
                    capsize=2.5,
                    label=mlabel,
                )

        # Highlight net_harmful_overconfidence and overshoot_improving
        y_top = ax.get_ylim()[1]
        harmful_marked = False
        overshoot_marked = False
        for idx, r in enumerate(use_c):
            dec = str(r.get("decision", r.get("point_classification", "")))
            if dec == "net_harmful_overconfidence":
                ax.scatter(
                    [xs[idx]],
                    [y_top * 0.92 if y_top > 0 else 0.05],
                    marker="*",
                    s=95,
                    color=PALETTE["crimson"],
                    zorder=6,
                    label=None if harmful_marked else "Net-harmful overconf.",
                )
                harmful_marked = True
            elif dec == "overshoot_improving":
                ax.scatter(
                    [xs[idx]],
                    [y_top * 0.92 if y_top > 0 else 0.05],
                    marker="^",
                    s=65,
                    color=PALETTE["ochre"],
                    zorder=6,
                    label=None if overshoot_marked else "Overshoot improving",
                )
                overshoot_marked = True

        ax.axhline(0.0, color=PALETTE["slate"], ls="--", lw=1.0)
        ax.set_xticks(xs, xlabels, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Log shift (physics − baseline, 95% CI)", fontsize=9.5)
        ax.set_title("B. Physics calibration shifts (paired bootstrap)", loc="left", fontweight="bold", fontsize=10.5)
        _style_ax(ax, grid_axis="y")
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="best")

    # --- Panel C: Spread-binned reliability ---
    if "C" in active_panels:
        ax = ax_map["C"]
        rel_colors = (PALETTE["teal"], PALETTE["orange"], PALETTE["indigo"], PALETTE["crimson"], PALETTE["ochre"])
        all_vals: list[float] = []
        for idx, (label, rdict) in enumerate(rel_series[:5]):
            mv = np.asarray(rdict["mean_var"], dtype=float)
            me = np.asarray(rdict["mean_sq_err"], dtype=float)
            cnts = list(rdict.get("counts", []))
            mask = np.isfinite(mv) & np.isfinite(me) & (mv > 0) & (me > 0)
            if not mask.any():
                continue
            color = rel_colors[idx % len(rel_colors)]
            ax.plot(mv[mask], me[mask], color=color, marker="o", ms=5.5, lw=1.8, label=label)
            all_vals.extend(mv[mask].tolist())
            all_vals.extend(me[mask].tolist())
            if idx == 0 and len(cnts) == mv.size:
                for x_pt, y_pt, c in zip(mv[mask], me[mask], np.asarray(cnts)[mask], strict=True):
                    ax.annotate(
                        f"n={int(c)}",
                        (x_pt, y_pt),
                        textcoords="offset points",
                        xytext=(3, 4),
                        fontsize=7,
                        color=color,
                    )
        if all_vals:
            lo, hi = min(all_vals) * 0.7, max(all_vals) * 1.4
            ax.plot([lo, hi], [lo, hi], color=PALETTE["slate"], ls="--", lw=1.1, label="Ideal $E = V$")
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_xlabel("Binned predictive variance $V$", fontsize=9.5)
        ax.set_ylabel("Binned squared error $E$", fontsize=9.5)
        ax.set_title("C. Spread-binned reliability (with bin counts)", loc="left", fontweight="bold", fontsize=10.5)
        _style_ax(ax)
        ax.legend(frameon=False, fontsize=8, loc="best")

    # --- Panel D: Conformal coverage & width ---
    if "D" in active_panels:
        ax = ax_map["D"]
        ax_w = ax.twinx()
        by_method: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        targets: list[float] = []
        for r in valid_conformal:
            m = str(r.get("method", "millard")).lower()
            g = int(float(r["grid_n"]))
            by_method[m][g].append(r)
            tc = _to_float(r.get("target_coverage"))
            if tc is not None:
                targets.append(tc)

        method_col = {"millard": PALETTE["teal"], "stent_boulle": PALETTE["indigo"]}
        all_grids_d = sorted({g for sub in by_method.values() for g in sub})

        for mname, by_g in sorted(by_method.items()):
            gs_sorted = sorted(by_g)
            cov_f = [float(np.nanmean([_to_float(x.get("coverage_frozen")) or np.nan for x in by_g[g]])) for g in gs_sorted]
            cov_r = [float(np.nanmean([_to_float(x.get("coverage_recal")) or np.nan for x in by_g[g]])) for g in gs_sorted]
            w_f = [float(np.nanmean([_to_float(x.get("width_frozen")) or np.nan for x in by_g[g]])) for g in gs_sorted]
            w_r = [float(np.nanmean([_to_float(x.get("width_recal")) or np.nan for x in by_g[g]])) for g in gs_sorted]

            col = method_col.get(mname, PALETTE["orange"])
            pretty = "Millard" if "millard" in mname else "Stent–Boullé"
            ax.plot(gs_sorted, cov_f, color=col, ls="--", marker="o", mfc="white", ms=5.5, lw=1.7, label=f"{pretty} cov (frozen $32^2$)")
            ax.plot(gs_sorted, cov_r, color=col, ls="-", marker="o", ms=5.5, lw=1.9, label=f"{pretty} cov (recal.)")

            if any(math.isfinite(v) for v in w_f):
                ax_w.plot(gs_sorted, w_f, color=col, ls=":", marker="s", mfc="white", ms=4.5, lw=1.3, alpha=0.75, label=f"{pretty} width (frozen)")
            if any(math.isfinite(v) for v in w_r):
                ax_w.plot(gs_sorted, w_r, color=col, ls="-.", marker="s", ms=4.5, lw=1.3, alpha=0.75, label=f"{pretty} width (recal.)")

        nominal = float(np.mean(targets)) if targets else 0.90
        ax.axhline(nominal, color=PALETTE["crimson"], ls="--", lw=1.1, label=f"Nominal $1-\\alpha={nominal:.2f}$")
        ax.set_xscale("log", base=2)
        if all_grids_d:
            ax.set_xticks(all_grids_d, [f"${g}^2$" for g in all_grids_d])
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Evaluation grid $N^2$", fontsize=9.5)
        ax.set_ylabel("Empirical coverage", fontsize=9.5)
        ax_w.set_ylabel("Conformal width / radius", fontsize=9.5, color=PALETTE["gray"])
        ax_w.spines["top"].set_visible(False)
        ax_w.tick_params(labelsize=8.5, colors=PALETTE["gray"])
        ax.set_title("D. Conformal transfer: frozen $32^2$ vs. recalibrated", loc="left", fontweight="bold", fontsize=10.5)
        _style_ax(ax)

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_w.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.2, ncol=2, loc="lower left")

    fig.suptitle("Cross-resolution transfer and distributional calibration", fontsize=13, fontweight="bold")
    return _save_figure(fig, out_stem)


# ---------------------------------------------------------------------------
# Figure 4: Implementation controls & optional Part I hidden-forcing panel
# ---------------------------------------------------------------------------


def _load_part1_between_seeds(part1_csv: Path) -> list[dict[str, Any]]:
    """Read Part I `between_seeds.csv` for the 4 vs 16 draws + unbiased correction panel."""
    if not part1_csv.is_file():
        return []
    target_arms = ("none", "full_sample", "mean_4", "mean_16", "unbiased_mean")
    rows: list[dict[str, Any]] = []
    with part1_csv.open(newline="") as f:
        for r in csv.DictReader(f):
            if (
                r.get("checkpoint", "best") == "best"
                and r.get("policy", "fixed") == "fixed"
                and r.get("metric") == "t_h"
                and r.get("arm") in target_arms
            ):
                mean_v = _to_float(r.get("mean"))
                sd_v = _to_float(r.get("sample_sd"))
                if mean_v is not None:
                    rows.append(
                        {
                            "model": str(r.get("model", "fno")),
                            "arm": str(r["arm"]),
                            "mean": mean_v,
                            "sd": sd_v or 0.0,
                        }
                    )
    return rows


def _plot_control_series(ax: Any, panel_dict: dict[str, Any], default_title: str) -> bool:
    """Plot a generic control comparison dict: {'series': [...], 'xlabel', 'ylabel', 'title', 'hline'}."""
    series = panel_dict.get("series")
    if not series:
        return False
    colors = (PALETTE["teal"], PALETTE["orange"], PALETTE["indigo"], PALETTE["crimson"])
    markers = ("o", "s", "^", "D")
    plotted = False
    is_numeric_x = True
    all_x_num: list[float] = []

    for idx, s in enumerate(series):
        xs = s.get("x", s.get("grids", []))
        ys = s.get("y", s.get("values", []))
        if not xs or len(xs) != len(ys):
            continue
        try:
            x_arr = np.asarray(xs, dtype=float)
            all_x_num.extend(x_arr.tolist())
        except (TypeError, ValueError):
            is_numeric_x = False
            x_arr = np.arange(len(xs), dtype=float)
        y_arr = np.asarray([float("nan") if v is None else float(v) for v in ys], dtype=float)
        mask = np.isfinite(y_arr)
        if not mask.any():
            continue
        yerr = s.get("yerr")
        col = s.get("color", colors[idx % len(colors)])
        ls = s.get("ls", "-" if idx % 2 == 0 else "--")
        mk = s.get("marker", markers[idx % len(markers)])
        if yerr is not None:
            e_arr = np.asarray([0.0 if v is None else float(v) for v in yerr], dtype=float)
            ax.errorbar(
                x_arr[mask],
                y_arr[mask],
                yerr=e_arr[mask],
                color=col,
                ls=ls,
                marker=mk,
                ms=5.5,
                lw=1.8,
                capsize=2.5,
                label=str(s.get("label", f"Variant {idx + 1}")),
            )
        else:
            ax.plot(
                x_arr[mask],
                y_arr[mask],
                color=col,
                ls=ls,
                marker=mk,
                ms=5.5,
                lw=1.8,
                label=str(s.get("label", f"Variant {idx + 1}")),
            )
        if not is_numeric_x:
            ax.set_xticks(np.arange(len(xs)), [str(v) for v in xs])
        plotted = True

    if not plotted:
        return False

    if is_numeric_x and all_x_num and set(all_x_num).issubset({16.0, 32.0, 64.0, 128.0, 256.0, 512.0}):
        uniq = sorted(set(int(v) for v in all_x_num))
        ax.set_xscale("log", base=2)
        ax.set_xticks(uniq, [f"${g}^2$" for g in uniq])

    if panel_dict.get("hline") is not None:
        ax.axhline(float(panel_dict["hline"]), color=PALETTE["slate"], ls=":", lw=1.0)
    ax.set_xlabel(str(panel_dict.get("xlabel", "Evaluation grid $N^2$")), fontsize=9.5)
    ax.set_ylabel(str(panel_dict.get("ylabel", "$\\log r_B$")), fontsize=9.5)
    ax.set_title(str(panel_dict.get("title", default_title)), loc="left", fontweight="bold", fontsize=10.2)
    _style_ax(ax)
    ax.legend(frameon=False, fontsize=8.2, loc="best")
    return True


def plot_fig4_implementation_controls(
    control_data: dict[str, Any],
    out_stem: Path,
    part1_csv: Path | None = None,
) -> list[Path]:
    """Plot Figure 4: Implementation controls & optional Part I hidden-forcing panel.

    Optional keys in `control_data`:
      - `dropout`: pointwise vs. structured (`Dropout2d`) comparison.
      - `downsampling`: anti-aliased spectral projection vs. point subsampling.
      - `latent`: full-grid smooth vs. band-limited latent fields.
      - `part1_panel`: pre-parsed list of {'model', 'arm', 'mean', 'sd'} records, OR
        `part1_csv` path to Part I `between_seeds.csv` (4 vs 16 draws + unbiased correction).
    """
    ctrl = control_data or {}
    part1_rows: list[dict[str, Any]] = []
    if ctrl.get("part1_panel"):
        part1_rows = list(ctrl["part1_panel"])
    else:
        csv_candidate = part1_csv or (Path(ctrl["part1_csv"]) if ctrl.get("part1_csv") else None)
        if csv_candidate is not None:
            part1_rows = _load_part1_between_seeds(Path(csv_candidate))

    panel_specs: list[tuple[str, Any]] = []
    if isinstance(ctrl.get("dropout"), dict) and ctrl["dropout"].get("series"):
        panel_specs.append(("dropout", ctrl["dropout"]))
    if isinstance(ctrl.get("downsampling"), dict) and ctrl["downsampling"].get("series"):
        panel_specs.append(("downsampling", ctrl["downsampling"]))
    if isinstance(ctrl.get("latent"), dict) and ctrl["latent"].get("series"):
        panel_specs.append(("latent", ctrl["latent"]))
    if part1_rows:
        panel_specs.append(("part1", part1_rows))

    if not panel_specs:
        return []

    n_panels = len(panel_specs)
    if n_panels == 1:
        fig = Figure(figsize=(6.8, 4.6), layout="constrained")
        axes = [fig.add_subplot(1, 1, 1)]
    elif n_panels == 2:
        fig = Figure(figsize=(12.0, 4.6), layout="constrained")
        axes = list(fig.subplots(1, 2))
    else:
        fig = Figure(figsize=(12.4, 8.2), layout="constrained")
        grid_ax = fig.subplots(2, 2)
        axes = [grid_ax[0, 0], grid_ax[0, 1], grid_ax[1, 0], grid_ax[1, 1]]
        if n_panels == 3:
            axes[3].set_axis_off()

    default_titles = {
        "dropout": "(a) Pointwise vs. structured (Dropout2d)",
        "downsampling": "(b) Spectral projection vs. point subsampling",
        "latent": "(c) Full-grid smooth vs. band-limited latent",
    }

    any_plotted = False
    for idx, (kind, payload) in enumerate(panel_specs):
        ax = axes[idx]
        if kind != "part1":
            if _plot_control_series(ax, payload, default_titles[kind]):
                any_plotted = True
            else:
                ax.set_axis_off()
        else:
            arm_order = ("none", "full_sample", "mean_4", "mean_16", "unbiased_mean")
            arm_labels = {
                "none": "Data only",
                "full_sample": "Sample",
                "mean_4": "Mean (4)",
                "mean_16": "Mean (16)",
                "unbiased_mean": "Unbiased",
            }
            models_found = sorted({r["model"] for r in payload})
            lookup = {(r["model"], r["arm"]): r for r in payload}
            present_arms = [a for a in arm_order if any((m, a) in lookup for m in models_found)]
            if not present_arms:
                ax.set_axis_off()
                continue
            y_pos = np.arange(len(present_arms), dtype=float)
            m_colors = {"fno": PALETTE["teal"], "linear": PALETTE["indigo"]}
            for m_idx, m_name in enumerate(models_found):
                offset = (m_idx - 0.5 * (len(models_found) - 1)) * 0.24
                xs_v, ys_v, errs_v = [], [], []
                for a_idx, a in enumerate(present_arms):
                    rec = lookup.get((m_name, a))
                    if rec is not None:
                        xs_v.append(rec["mean"])
                        ys_v.append(y_pos[a_idx] + offset)
                        errs_v.append(rec["sd"])
                ax.errorbar(
                    xs_v,
                    ys_v,
                    xerr=errs_v,
                    fmt="o",
                    color=m_colors.get(m_name, PALETTE["orange"]),
                    ms=5.5,
                    lw=1.7,
                    capsize=3,
                    label=f"Part I {m_name.upper()} (mean ± seed SD)",
                )
            ax.axvline(1.0, color=PALETTE["slate"], ls="--", lw=1.0, label="Oracle variance")
            ax.set_yticks(y_pos, [arm_labels.get(a, a) for a in present_arms])
            ax.invert_yaxis()
            ax.set_xlabel("Hidden weighted variance / oracle ($T_H / T^*$)", fontsize=9.5)
            ax.set_title("(d) Part I hidden forcing: 4 vs. 16 draws & unbiased", loc="left", fontweight="bold", fontsize=10.2)
            _style_ax(ax, grid_axis="x")
            ax.legend(frameon=False, fontsize=8, loc="best")
            any_plotted = True

    if not any_plotted:
        return []

    fig.suptitle("Implementation controls and hidden-forcing reference", fontsize=12.5, fontweight="bold")
    return _save_figure(fig, out_stem)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def generate_all_part2_figures(
    report_data: dict[str, Any],
    out_dir: Path,
    part1_csv: Path | None = None,
) -> dict[str, list[str]]:
    """Generate whichever Part II diagnostic figures have data present and return saved paths."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    generated: dict[str, list[str]] = {}

    fig1_data = report_data.get("fig1_data")
    if fig1_data:
        paths = plot_fig1_poisson_mechanism(fig1_data, target / "fig1_poisson_mechanism")
        if paths:
            generated["fig1_poisson_mechanism"] = [str(p) for p in paths]

    fig2_rows = report_data.get("fig2_rows")
    if fig2_rows:
        paths = plot_fig2_pareto_calibration(
            fig2_rows,
            target / "fig2_pareto_calibration",
            title_suffix=str(report_data.get("title_suffix", "")),
        )
        if paths:
            generated["fig2_pareto_calibration"] = [str(p) for p in paths]

    band_rows = report_data.get("band_rows") or []
    contrast_rows = report_data.get("contrast_rows") or []
    reliability_data = report_data.get("reliability_data")
    conformal_rows = report_data.get("conformal_rows")
    if band_rows or contrast_rows or reliability_data or conformal_rows:
        paths = plot_fig3_cross_resolution(
            band_rows,
            contrast_rows,
            reliability_data,
            conformal_rows,
            target / "fig3_cross_resolution",
        )
        if paths:
            generated["fig3_cross_resolution"] = [str(p) for p in paths]

    control_data = report_data.get("control_data") or {}
    if control_data or (part1_csv is not None and Path(part1_csv).is_file()):
        paths = plot_fig4_implementation_controls(
            control_data,
            target / "fig4_implementation_controls",
            part1_csv=part1_csv,
        )
        if paths:
            generated["fig4_implementation_controls"] = [str(p) for p in paths]

    return generated
