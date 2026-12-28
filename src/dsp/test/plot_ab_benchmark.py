#!/usr/bin/env python3
"""
Paper-Grade Visualization & Ablation Plot Generator for Live DSP A/B Benchmarks.

Scans one or more `live_ab_*` result directories containing `report.json` and
`raw_chunks.csv`, and generates publication-ready figures (`300 DPI` PNG + optional
vector PDF):
  1. fig1_ablation_overview     : 2x2 cross-scenario ablation bars (Noise reduction,
                                  DOA Hit@15 & Ghost Rate, Seam smoothness, Pi 4 latency)
  2. fig2_temporal_diagnostics  : Per-chunk DOA tracking (S2) & RMS/Latency traces (S1)
  3. fig3_latency_quality_tradeoff : Latency P95 vs Noise Attenuation & Seam/HF trade-offs

Usage:
  python3 src/dsp/test/plot_ab_benchmark.py --input data/dsp/output
  python3 src/dsp/test/plot_ab_benchmark.py --input ~/Desktop/pi4_dsp_results/output --out ~/Desktop/pi4_dsp_results/figs --pdf
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if not os.environ.get("MPLCONFIGDIR"):
    os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

VARIANT_ORDER = [
    "V0_raw_mic0",
    "V1_legacy_dsp",
    "V2_new_loc_only",
    "V3_new_classical",
    "V4_plus_duofilter",
]

VARIANT_LABELS = {
    "V0_raw_mic0": "V0: Raw Mic 0",
    "V1_legacy_dsp": "V1: Legacy DSP",
    "V2_new_loc_only": "V2: +New Loc",
    "V3_new_classical": "V3: +K=1 Wiener & EMA",
    "V4_plus_duofilter": "V4: V3 + DuoFilter",
}

VARIANT_SHORT = {
    "V0_raw_mic0": "V0 Raw",
    "V1_legacy_dsp": "V1 Legacy",
    "V2_new_loc_only": "V2 +Loc",
    "V3_new_classical": "V3 Classical",
    "V4_plus_duofilter": "V4 +DuoFilter",
}

VARIANT_COLORS = {
    "V0_raw_mic0": "#64748b",       # Slate gray
    "V1_legacy_dsp": "#d97706",     # Amber
    "V2_new_loc_only": "#0284c7",   # Sky blue
    "V3_new_classical": "#059669",  # Emerald
    "V4_plus_duofilter": "#7c3aed", # Violet
}

SCENARIO_LABELS = {
    "S1_single_noise": "S1: Single + Noise",
    "S2_opposing_switch": "S2: Opposing 0/180",
    "S3_wall_reverb": "S3: Wall Reverb",
    "S4_clank": "S4: Impulsive Clank",
}


def _apply_paper_style() -> None:
    """Sets clean academic matplotlib typography and grid defaults."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _infer_scenario_key(folder_name: str) -> Tuple[str, str]:
    """Extracts canonical short key and readable label from folder name."""
    for key, label in SCENARIO_LABELS.items():
        if key in folder_name:
            return key, label
    parts = folder_name.split("_")
    tag = "_".join(parts[4:]) if len(parts) > 4 else folder_name
    return tag, tag.replace("_", " ")


def load_runs(input_dir: Path) -> List[Dict[str, Any]]:
    """Loads all `live_ab_*` runs sorted by scenario order and timestamp."""
    candidates = sorted(input_dir.glob("live_ab_*/report.json"))
    if not candidates and (input_dir / "report.json").exists():
        candidates = [input_dir / "report.json"]

    runs: List[Dict[str, Any]] = []
    for rep_path in candidates:
        run_dir = rep_path.parent
        with open(rep_path, encoding="utf-8") as f:
            report = json.load(f)

        chunks_by_var: Dict[str, List[Dict[str, Any]]] = {}
        csv_path = run_dir / "raw_chunks.csv"
        if csv_path.exists():
            with open(csv_path, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    vname = row["variant"]
                    angles = [float(x) for x in row["detected_angles"].split(";") if x.strip()]
                    chunks_by_var.setdefault(vname, []).append(
                        {
                            "idx": int(row["chunk_idx"]),
                            "is_speech": int(row["is_speech"]),
                            "latency_ms": float(row["latency_ms"]),
                            "rms_dbfs": float(row["rms_dbfs"]),
                            "angles": angles,
                        }
                    )

        key, label = _infer_scenario_key(run_dir.name)
        summary_map = {item["variant"]: item for item in report.get("summary", [])}
        runs.append(
            {
                "key": key,
                "label": label,
                "dir": run_dir,
                "metadata": report.get("metadata", {}),
                "summary": summary_map,
                "chunks": chunks_by_var,
            }
        )

    order_hint = list(SCENARIO_LABELS.keys())
    runs.sort(key=lambda r: (order_hint.index(r["key"]) if r["key"] in order_hint else 99, r["dir"].name))
    return runs


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, save_pdf: bool) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    saved.append(png_path)
    if save_pdf:
        pdf_path = out_dir / f"{stem}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        saved.append(pdf_path)
    plt.close(fig)
    return saved


def _grouped_bars(
    ax: plt.Axes,
    runs: List[Dict[str, Any]],
    variants: List[str],
    metric_key: str,
    ylabel: str,
    title: str,
    fmt: str = ".1f",
    ylim: Optional[Tuple[float, float]] = None,
    hline: Optional[Tuple[float, str]] = None,
) -> None:
    n_runs = len(runs)
    n_vars = len(variants)
    x = np.arange(n_runs, dtype=np.float64)
    total_width = 0.78
    bar_w = total_width / max(1, n_vars)

    for j, var in enumerate(variants):
        offset = (j - (n_vars - 1) / 2.0) * bar_w
        vals = []
        valid_x = []
        for i, run in enumerate(runs):
            entry = run["summary"].get(var)
            val = entry.get(metric_key) if entry else None
            if val is not None:
                vals.append(float(val))
                valid_x.append(x[i] + offset)

        if not vals:
            continue
        bars = ax.bar(
            valid_x,
            vals,
            width=bar_w * 0.90,
            color=VARIANT_COLORS[var],
            edgecolor="#1e293b",
            linewidth=0.6,
            label=VARIANT_LABELS[var],
        )
        for bar, v in zip(bars, vals):
            y_pos = bar.get_height()
            va = "bottom" if y_pos >= 0 else "top"
            pad = 0.35 if y_pos >= 0 else -0.35
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos + pad,
                format(v, fmt),
                ha="center",
                va=va,
                fontsize=7.2,
                color="#0f172a",
                rotation=0 if len(variants) <= 4 else 25,
            )

    if hline is not None:
        h_val, h_lbl = hline
        ax.axhline(h_val, color="#dc2626", linestyle="--", linewidth=1.3, label=h_lbl)

    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in runs], rotation=12, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ylim is not None:
        ax.set_ylim(*ylim)


def plot_fig1_ablation_overview(runs: List[Dict[str, Any]], out_dir: Path, save_pdf: bool) -> List[Path]:
    """2x2 cross-scenario ablation comparison across Noise, DOA/Ghost, Seam, and Latency."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    fig.suptitle(
        "Live Raspberry Pi 4 DSP Ablation Across Clinical Acoustic Scenarios",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    present_vars = [v for v in VARIANT_ORDER if any(v in r["summary"] for r in runs)]
    dsp_vars = [v for v in present_vars if v != "V0_raw_mic0"]
    loc_vars = [v for v in ("V1_legacy_dsp", "V2_new_loc_only", "V3_new_classical") if v in present_vars]

    # (a) Pause Noise Reduction vs Mic 0
    _grouped_bars(
        axes[0, 0],
        runs,
        dsp_vars,
        metric_key="delta_noise_db",
        ylabel="Noise Attenuation vs Mic 0 (dB) ↑",
        title="(a) Pause Background Noise Attenuation (ΔNoise)",
        fmt="+.1f",
        ylim=(0, max((r["summary"].get(v, {}).get("delta_noise_db") or 0) for r in runs for v in dsp_vars) * 1.18 + 1.0),
    )

    # (b) DOA Accuracy vs Ghost Rate
    ax_doa = axes[0, 1]
    n_runs = len(runs)
    n_loc = max(1, len(loc_vars))
    x = np.arange(n_runs, dtype=np.float64)
    bar_w = 0.72 / n_loc
    for j, var in enumerate(loc_vars):
        offset = (j - (n_loc - 1) / 2.0) * bar_w
        hits, ghosts, xs = [], [], []
        for i, run in enumerate(runs):
            entry = run["summary"].get(var, {})
            if entry.get("hit15_pct") is not None:
                xs.append(x[i] + offset)
                hits.append(entry["hit15_pct"])
                ghosts.append(entry.get("ghost_pct") or 0.0)
        if xs:
            bars = ax_doa.bar(
                xs,
                hits,
                width=bar_w * 0.88,
                color=VARIANT_COLORS[var],
                edgecolor="#1e293b",
                linewidth=0.6,
                label=f"{VARIANT_SHORT[var]} Hit@15%",
            )
            ax_doa.plot(
                xs,
                ghosts,
                marker="X",
                linestyle="",
                markersize=7,
                color="#dc2626",
                markeredgecolor="white",
                markeredgewidth=0.6,
            )
            for bar, h, g in zip(bars, hits, ghosts):
                ax_doa.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax_doa.plot([], [], marker="X", linestyle="", color="#dc2626", label="Ghost / Extra-Angle Rate (%)")
    ax_doa.set_xticks(x)
    ax_doa.set_xticklabels([r["label"] for r in runs], rotation=12, ha="right")
    ax_doa.set_ylim(0, 134)
    ax_doa.set_ylabel("Percentage (%)")
    ax_doa.set_title("(b) Localization Hit@15° (Bars ↑) vs. Ghost Rate (Red X ↓)")
    ax_doa.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True, framealpha=0.9)
    ax_doa.spines["top"].set_visible(False)
    ax_doa.spines["right"].set_visible(False)

    # (c) Inter-chunk Seam Smoothness
    max_seam = max((r["summary"].get(v, {}).get("seam_p95_db") or 0) for r in runs for v in present_vars)
    _grouped_bars(
        axes[1, 0],
        runs,
        present_vars,
        metric_key="seam_p95_db",
        ylabel="Inter-Chunk Seam Jump P95 (dB) ↓",
        title="(c) Chunk Boundary Level Continuity (Seam Step P95)",
        fmt=".2f",
        ylim=(0, max_seam * 1.18 + 1.0),
    )

    # (d) Real-time Pi 4 P95 Latency
    max_lat = max((r["summary"].get(v, {}).get("p95_ms") or 0) for r in runs for v in dsp_vars)
    _grouped_bars(
        axes[1, 1],
        runs,
        dsp_vars,
        metric_key="p95_ms",
        ylabel="Per-Chunk Latency P95 (ms) ↓",
        title="(d) Raspberry Pi 4 Real-Time Processing Latency (P95)",
        fmt=".0f",
        ylim=(0, max(575.0, max_lat * 1.16)),
        hline=(500.0, "500 ms ALSA Budget"),
    )
    axes[1, 1].legend(loc="upper right", frameon=True, framealpha=0.9)

    handles = [Patch(facecolor=VARIANT_COLORS[v], edgecolor="#1e293b", label=VARIANT_LABELS[v]) for v in present_vars]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(present_vars),
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    return _save_fig(fig, out_dir, "fig1_ablation_overview", save_pdf)


def plot_fig2_temporal_diagnostics(runs: List[Dict[str, Any]], out_dir: Path, save_pdf: bool) -> List[Path]:
    """Per-chunk temporal case studies: DOA tracking (S2) and RMS/Latency stability (S1)."""
    s1_run = next((r for r in runs if r["key"] == "S1_single_noise" and r["chunks"]), None)
    s2_run = next((r for r in runs if r["key"] == "S2_opposing_switch" and r["chunks"]), None)
    fallback_run = next((r for r in runs if r["chunks"]), None)

    fig, axes = plt.subplots(3, 1, figsize=(12.2, 9.6))
    fig.suptitle(
        "Temporal Chunk-by-Chunk Diagnostics on Raspberry Pi 4 (0.5 s Frames)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )

    # Panel 1: S2 Opposing speakers DOA tracking
    ax1 = axes[0]
    doa_run = s2_run or fallback_run
    if doa_run and doa_run["chunks"]:
        for vname, marker, sz, alpha in [
            ("V1_legacy_dsp", "x", 50, 0.85),
            ("V3_new_classical", "o", 38, 0.90),
        ]:
            pts_t, pts_a = [], []
            for row in doa_run["chunks"].get(vname, []):
                if row["is_speech"]:
                    for a in row["angles"]:
                        pts_t.append(row["idx"] * 0.5)
                        pts_a.append(a)
            ax1.scatter(pts_t, pts_a, marker=marker, s=sz, color=VARIANT_COLORS[vname], alpha=alpha, label=VARIANT_LABELS[vname])
        for ang in doa_run["metadata"].get("target_angles", []):
            ax1.axhspan(ang - 15, ang + 15, color="#cbd5e1", alpha=0.25)
            ax1.axhline(ang, color="#475569", linestyle=":", linewidth=1.0)
        ax1.set_ylim(-10, 365)
        ax1.set_yticks([0, 60, 120, 180, 240, 300, 360])
        ax1.set_ylabel("Azimuth (deg)")
        ax1.set_title(f"(a) Multi-Speaker DOA Trajectory ({doa_run['label']}): Eliminating Spurious 3rd Ghosts")
        ax1.legend(loc="upper right", frameon=True)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

    # Panel 2: S1 Level Trajectory (Pause vs Speech RMS)
    ax2 = axes[1]
    rms_run = s1_run or fallback_run
    if rms_run and rms_run["chunks"]:
        for vname in ["V0_raw_mic0", "V2_new_loc_only", "V3_new_classical", "V4_plus_duofilter"]:
            rows = rms_run["chunks"].get(vname)
            if not rows:
                continue
            ts = [r["idx"] * 0.5 for r in rows]
            vals = [r["rms_dbfs"] for r in rows]
            lw = 2.0 if vname in ("V3_new_classical", "V4_plus_duofilter") else 1.3
            ls = "--" if vname == "V0_raw_mic0" else "-"
            ax2.plot(ts, vals, linewidth=lw, linestyle=ls, color=VARIANT_COLORS[vname], label=VARIANT_LABELS[vname])
        # Shade VAD pause chunks
        ref_rows = rms_run["chunks"].get("V0_raw_mic0", [])
        for r in ref_rows:
            if not r["is_speech"]:
                ax2.axvspan(r["idx"] * 0.5 - 0.25, r["idx"] * 0.5 + 0.25, color="#f1f5f9", zorder=0)
        ax2.set_ylabel("Output RMS (dBFS)")
        ax2.set_title(f"(b) Output Level Over Time ({rms_run['label']} — Shaded = VAD Pause Windows)")
        ax2.legend(loc="lower right", ncol=2, frameon=True)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

    # Panel 3: Per-chunk Latency vs 500 ms Deadline
    ax3 = axes[2]
    if rms_run and rms_run["chunks"]:
        for vname in ["V1_legacy_dsp", "V3_new_classical", "V4_plus_duofilter"]:
            rows = rms_run["chunks"].get(vname)
            if not rows:
                continue
            ts = [r["idx"] * 0.5 for r in rows]
            lats = [r["latency_ms"] for r in rows]
            ax3.plot(ts, lats, linewidth=1.8, marker=".", markersize=5, color=VARIANT_COLORS[vname], label=VARIANT_LABELS[vname])
        ax3.axhline(500.0, color="#dc2626", linestyle="--", linewidth=1.3, label="500 ms ALSA Real-Time Deadline")
        ax3.set_xlabel("Recording Time (s)")
        ax3.set_ylabel("Chunk Latency (ms)")
        ax3.set_ylim(0, 540)
        ax3.set_title(f"(c) Per-Chunk Execution Time on Raspberry Pi 4 ({rms_run['label']})")
        ax3.legend(loc="upper right", ncol=2, frameon=True)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    return _save_fig(fig, out_dir, "fig2_temporal_diagnostics", save_pdf)


def plot_fig3_tradeoffs(runs: List[Dict[str, Any]], out_dir: Path, save_pdf: bool) -> List[Path]:
    """Pareto trade-offs: Latency vs Noise Attenuation and HF Preservation vs Seam Jump."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.6, 5.2))
    fig.suptitle(
        "Quality vs. Real-Time Compute Trade-Offs (Averaged Across Recorded Scenarios)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )

    present_vars = [v for v in VARIANT_ORDER if any(v in r["summary"] for r in runs)]
    agg: Dict[str, Dict[str, float]] = {}
    for var in present_vars:
        entries = [r["summary"][var] for r in runs if var in r["summary"]]
        agg[var] = {
            "p95_ms": float(np.mean([e["p95_ms"] for e in entries])),
            "d_noise": float(np.mean([e["delta_noise_db"] for e in entries if e.get("delta_noise_db") is not None])),
            "seam_p95": float(np.mean([e["seam_p95_db"] for e in entries if e.get("seam_p95_db") is not None])),
            "d_hf": float(np.mean([e["delta_hf_db"] for e in entries if e.get("delta_hf_db") is not None])),
        }

    # Left: Latency P95 vs Noise Suppression
    offsets_l = {
        "V1_legacy_dsp": (-8, -12, "right"),
        "V2_new_loc_only": (8, 5, "left"),
        "V3_new_classical": (8, 5, "left"),
        "V4_plus_duofilter": (-10, -2, "right"),
    }
    xs_l, ys_l = [], []
    for var in present_vars:
        if var == "V0_raw_mic0":
            continue
        x_val = agg[var]["p95_ms"]
        y_val = agg[var]["d_noise"]
        xs_l.append(x_val)
        ys_l.append(y_val)
        dx, dy, ha = offsets_l.get(var, (8, 4, "left"))
        ax_l.scatter(x_val, y_val, s=140, color=VARIANT_COLORS[var], edgecolor="#0f172a", linewidth=1.0, zorder=4)
        ax_l.annotate(
            VARIANT_SHORT[var],
            (x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.5,
            fontweight="bold",
        )
    ax_l.axvline(500.0, color="#dc2626", linestyle="--", linewidth=1.3, label="500 ms ALSA Budget")
    ax_l.axvspan(420.0, 500.0, color="#fef2f2", alpha=0.6, label="Tight Margin for Sync ECAPA")
    if xs_l:
        ax_l.set_xlim(min(120.0, min(xs_l) - 40.0), max(535.0, max(xs_l) + 40.0))
        ax_l.set_ylim(min(0.0, min(ys_l) - 1.5), max(ys_l) + 3.0)
    else:
        ax_l.set_xlim(120, 535)
    ax_l.set_xlabel("Mean P95 Latency on Pi 4 (ms) ← Better")
    ax_l.set_ylabel("Mean Pause Noise Reduction ΔNoise (dB) ↑ Better")
    ax_l.set_title("(a) Real-Time Latency vs. Noise Suppression")
    ax_l.legend(loc="upper left", frameon=True)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)

    # Right: Seam Smoothness vs High-Band (>3 kHz) Energy Delta
    offsets_r = {
        "V0_raw_mic0": (8, 5, "left"),
        "V1_legacy_dsp": (-6, 9, "right"),
        "V2_new_loc_only": (9, 5, "left"),
        "V3_new_classical": (8, -10, "left"),
        "V4_plus_duofilter": (-8, 8, "right"),
    }
    xs_r, ys_r = [], []
    for var in present_vars:
        x_val = agg[var]["seam_p95"]
        y_val = agg[var]["d_hf"]
        xs_r.append(x_val)
        ys_r.append(y_val)
        dx, dy, ha = offsets_r.get(var, (7, 5, "left"))
        ax_r.scatter(x_val, y_val, s=140, color=VARIANT_COLORS[var], edgecolor="#0f172a", linewidth=1.0, zorder=4)
        ax_r.annotate(
            VARIANT_SHORT[var],
            (x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.5,
            fontweight="bold",
        )
    ax_r.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
    if xs_r:
        ax_r.set_xlim(min(xs_r) - 1.5, max(xs_r) + 2.0)
        ax_r.set_ylim(min(ys_r) - 1.0, max(0.8, max(ys_r) + 0.8))
    ax_r.set_xlabel("Mean Seam Step P95 (dB) ← Smoother")
    ax_r.set_ylabel("Mean High-Band >3 kHz Delta vs Mic 0 (dB)")
    ax_r.set_title("(b) Boundary Smoothness vs. High-Frequency Attenuation")
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    return _save_fig(fig, out_dir, "fig3_latency_quality_tradeoff", save_pdf)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper-grade ablation figures from live_ab_* results")
    parser.add_argument("--input", type=Path, required=True, help="Directory containing live_ab_* result folders")
    parser.add_argument("--out", type=Path, default=None, help="Directory to save plots (default: <input>/figs)")
    parser.add_argument("--pdf", action="store_true", help="Also export vector PDF files for LaTeX papers")
    args = parser.parse_args()

    input_dir = args.input.expanduser().resolve()
    out_dir = (args.out.expanduser().resolve() if args.out else input_dir / "figs")

    _apply_paper_style()
    runs = load_runs(input_dir)
    if not runs:
        print(f"No live_ab_*/report.json found under {input_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(runs)} scenario runs from {input_dir}: {[r['key'] for r in runs]}")
    saved: List[Path] = []
    saved.extend(plot_fig1_ablation_overview(runs, out_dir, args.pdf))
    saved.extend(plot_fig2_temporal_diagnostics(runs, out_dir, args.pdf))
    saved.extend(plot_fig3_tradeoffs(runs, out_dir, args.pdf))

    for p in saved:
        print(f"  Saved: {p}")


if __name__ == "__main__":
    main()
