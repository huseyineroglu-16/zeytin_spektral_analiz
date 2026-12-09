"""Thread-safe grafik (PNG/PDF), Excel/CSV/ZIP ve çevrimdışı etkileşimli HTML dışa aktarım modülü."""

from __future__ import annotations

import html as html_lib
import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.general_analysis import prepare_table_for_export, prepare_tables_for_export, sanitize_metrics_for_json
from src.io_utils import assert_no_nans
from src.models import AnalizProfili

DPI_PUBLICATION: int = 300
SUPPORTED_FIGURE_KINDS: tuple[str, ...] = (
    "multi_spectrum_and_diff",
    "heatmap",
    "splice_three_way",
    "satellite_preview",
)
SUPPORTED_IMAGE_FORMATS: tuple[str, ...] = ("png", "pdf")
SUPPORTED_TABLE_FORMATS: tuple[str, ...] = ("xlsx", "csv", "zip")

_MUTED_CURVE_PALETTE: tuple[str, ...] = (
    "#94A3B8",
    "#64748B",
    "#9CA3AF",
    "#A1A1AA",
    "#78716C",
    "#6B7280",
)


def _write_optional_bytes(data: bytes, output_path: str | Path | None) -> None:
    """Hedef yol verilmişse bayt çıktısını diske yazar."""
    if output_path is None:
        return
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def _style_axis(ax: Any, grid_alpha: float = 0.45) -> None:
    """Matplotlib eksenine temiz yayın görünümü uygular (global rcParams kullanmadan)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors="#1E293B", labelsize=9)
    ax.grid(True, linestyle="--", linewidth=0.6, color="#CBD5E1", alpha=grid_alpha)


def _to_float_array(values: Any) -> np.ndarray:
    """None/NaN içerebilen listeyi 1B float64 NumPy dizisine çevirir."""
    if values is None:
        return np.array([], dtype=np.float64)
    if isinstance(values, np.ndarray):
        return np.asarray(values, dtype=np.float64)
    cleaned = [np.nan if v is None else float(v) for v in values]
    return np.asarray(cleaned, dtype=np.float64)


def _shade_excluded_ranges(
    ax: Any,
    excluded_ranges_nm: Sequence[Sequence[float]] | None,
    *,
    label_once: bool = True,
) -> None:
    """Dışlanan veya su buharı dalga boyu aralıklarını eksende açık gri şeritlerle gösterir."""
    if not excluded_ranges_nm:
        return
    labeled = False
    for rng in excluded_ranges_nm:
        if not isinstance(rng, (list, tuple)) or len(rng) < 2:
            continue
        start_nm, end_nm = float(rng[0]), float(rng[1])
        if not (math.isfinite(start_nm) and math.isfinite(end_nm)):
            continue
        low, high = min(start_nm, end_nm), max(start_nm, end_nm)
        lbl = "Dışlanan / Su Buharı Bandı" if (label_once and not labeled) else None
        ax.axvspan(low, high, color="#E2E8F0", alpha=0.72, zorder=0, label=lbl)
        labeled = True


def _format_nm_short(val: float) -> str:
    """Dalga boyunu kısa metin olarak biçimlendirir."""
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.1f}"


def _auto_ylim_for_range(
    ax: Any,
    wv: np.ndarray,
    arrays: Sequence[np.ndarray],
    xlim: tuple[float, float] | None,
    *,
    include_zero: bool = False,
    pad_frac: float = 0.08,
) -> None:
    """Verilen x aralığındaki görünür eğrilere göre y eksen sınırlarını temiz biçimde ayarlar."""
    if wv.size == 0:
        return
    if xlim is not None:
        x_low, x_high = min(float(xlim[0]), float(xlim[1])), max(float(xlim[0]), float(xlim[1]))
        x_mask = np.isfinite(wv) & (wv >= x_low) & (wv <= x_high)
    else:
        x_mask = np.isfinite(wv)

    vals: list[np.ndarray] = []
    for arr in arrays:
        if arr.shape == wv.shape:
            sub = arr[x_mask]
            fin = sub[np.isfinite(sub)]
            if fin.size > 0:
                vals.append(fin)
    if not vals:
        return
    merged = np.concatenate(vals)
    y_min = float(np.min(merged))
    y_max = float(np.max(merged))
    if include_zero:
        y_min = min(y_min, 0.0)
        y_max = max(y_max, 0.0)
    span = y_max - y_min
    pad = max(span * pad_frac, 1e-4)
    ax.set_ylim(y_min - pad, y_max + pad)


def _format_metric_summary_lines(summary: Mapping[str, Any]) -> list[str]:
    """Seçili metrik özetini grafik bilgi kutusu için Türkçe satırlara dönüştürür."""
    key_labels: dict[str, tuple[str, str, int]] = {
        "SAM": ("SAM", "°", 4),
        "sam_deg": ("SAM", "°", 4),
        "MdAD": ("MdAD", "", 5),
        "medyan_mutlak_fark": ("MdAD", "", 5),
        "SID": ("SID", "", 5),
        "sid": ("SID", "", 5),
        "SCM": ("SCM", "", 4),
        "scm": ("SCM", "", 4),
    }
    lines: list[str] = []
    for key, raw_val in summary.items():
        if raw_val is None or (isinstance(raw_val, (float, np.floating)) and not math.isfinite(float(raw_val))):
            val_txt = "Hesaplanamadı"
        elif isinstance(raw_val, (int, float, np.integer, np.floating)):
            _, unit, digits = key_labels.get(str(key), (str(key), "", 4))
            val_txt = f"{float(raw_val):.{digits}f}{unit}"
        else:
            val_txt = str(raw_val)
        display_name = key_labels.get(str(key), (str(key), "", 4))[0]
        lines.append(f"{display_name}: {val_txt}")
    return lines


def _render_multi_spectrum_and_diff(
    fig: Figure,
    payload: Mapping[str, Any],
    xlim: tuple[float, float] | None,
    ylim: tuple[float, float] | None,
) -> None:
    """Çoklu spektrum + (A − B) fark grafiğini iki panelli figüre çizer."""
    curves = payload.get("curves", payload)
    if not isinstance(curves, Mapping):
        raise ValueError("multi_spectrum_and_diff için 'curves' sözlüğü gereklidir.")

    wv = _to_float_array(curves.get("wavelengths") if "wavelengths" in curves else curves.get("wv"))
    if wv.size == 0:
        raise ValueError("Grafik için boş olmayan 'wavelengths' dizisi gereklidir.")

    raw_series_map = curves.get("raw_series") or {}
    proc_series_map = curves.get("series") or curves.get("proc_series") or {}
    show_raw = bool(payload.get("show_raw", curves.get("show_raw", False)))
    overlay_raw = bool(payload.get("overlay_raw", curves.get("overlay_raw", False)))

    primary_map = raw_series_map if (show_raw and raw_series_map) else (proc_series_map or raw_series_map)
    if not primary_map:
        raise ValueError("Grafik çizimi için en az bir spektral seri sağlanmalıdır.")

    series_arrays: dict[str, np.ndarray] = {
        str(k): _to_float_array(v) for k, v in primary_map.items()
    }
    raw_arrays: dict[str, np.ndarray] = {
        str(k): _to_float_array(v) for k, v in raw_series_map.items()
    }

    all_cols = list(series_arrays.keys())
    col_a = str(curves.get("col_a") or payload.get("col_a") or all_cols[0])
    default_b = all_cols[1] if len(all_cols) >= 2 else all_cols[0]
    col_b = str(curves.get("col_b") or payload.get("col_b") or default_b)

    raw_visible = curves.get("visible_cols") if "visible_cols" in curves else payload.get("visible_cols")
    if raw_visible is None:
        visible_cols = list(all_cols)
    else:
        visible_cols = [str(c) for c in raw_visible if str(c) in series_arrays]

    labels_map = {
        str(k): str(v)
        for k, v in (curves.get("labels") or payload.get("labels") or {}).items()
    }
    label_a = labels_map.get(col_a, col_a)
    label_b = labels_map.get(col_b, col_b)
    excluded_ranges = (
        payload.get("excluded_ranges_nm")
        if payload.get("excluded_ranges_nm") is not None
        else curves.get("excluded_ranges_nm")
    )

    fig.set_size_inches(11.5, 7.8)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.45, 1.0], hspace=0.28)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

    _shade_excluded_ranges(ax_top, excluded_ranges, label_once=True)
    _shade_excluded_ranges(ax_bot, excluded_ranges, label_once=False)

    # Diğer görünür eğrileri soluk ve ince çiz
    other_cols = [c for c in visible_cols if c not in {col_a, col_b}]
    plotted_arrays: list[np.ndarray] = []
    for idx, col in enumerate(other_cols):
        arr = series_arrays[col]
        if arr.shape != wv.shape:
            continue
        plotted_arrays.append(arr)
        color = _MUTED_CURVE_PALETTE[idx % len(_MUTED_CURVE_PALETTE)]
        lbl: str | None
        if len(other_cols) <= 6:
            lbl = labels_map.get(col, col)
        elif idx == 0:
            lbl = f"Diğer Görünür Eğriler ({len(other_cols)})"
        else:
            lbl = None
        ax_top.plot(wv, arr, color=color, linewidth=1.0, alpha=0.62, zorder=2, label=lbl)

    arr_a = series_arrays.get(col_a, np.full_like(wv, np.nan))
    arr_b = series_arrays.get(col_b, np.full_like(wv, np.nan))
    if arr_a.shape == wv.shape:
        plotted_arrays.append(arr_a)
        ax_top.plot(wv, arr_a, color="#1D4ED8", linewidth=2.2, zorder=4, label=f"A: {label_a}")
    if arr_b.shape == wv.shape:
        plotted_arrays.append(arr_b)
        ax_top.plot(wv, arr_b, color="#DC2626", linewidth=2.2, zorder=4, label=f"B: {label_b}")

    if overlay_raw and not show_raw and raw_arrays:
        if col_a in raw_arrays and raw_arrays[col_a].shape == wv.shape:
            ax_top.plot(
                wv,
                raw_arrays[col_a],
                color="#60A5FA",
                linewidth=1.1,
                linestyle="--",
                alpha=0.8,
                zorder=3,
                label=f"A Ham: {label_a}",
            )
        if col_b in raw_arrays and raw_arrays[col_b].shape == wv.shape:
            ax_top.plot(
                wv,
                raw_arrays[col_b],
                color="#F87171",
                linewidth=1.1,
                linestyle="--",
                alpha=0.8,
                zorder=3,
                label=f"B Ham: {label_b}",
            )

    _style_axis(ax_top)
    ax_top.set_ylabel(str(payload.get("ylabel", "Yansıtım (Reflektans)")), fontsize=10.5, color="#0F172A")
    mode_tag = "Ham" if show_raw else "İşlenmiş"
    default_title = f"Çoklu Spektral Eğriler ({mode_tag}) ve İkili Fark: {label_a} − {label_b}"
    ax_top.set_title(str(payload.get("title", default_title)), fontsize=11.5, fontweight="bold", color="#0F172A", pad=8)
    ax_top.legend(loc="best", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4, ncol=2 if len(other_cols) > 3 else 1)

    # Alt panel: A − B fark eğrisi
    diff = arr_a - arr_b if (arr_a.shape == wv.shape and arr_b.shape == wv.shape) else np.full_like(wv, np.nan)
    ax_bot.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.0, zorder=1)
    if diff.shape == wv.shape:
        ax_bot.plot(wv, diff, color="#0F172A", linewidth=1.55, zorder=3, label="Fark (A − B)")
        valid_diff = np.isfinite(wv) & np.isfinite(diff)
        ax_bot.fill_between(wv, 0.0, diff, where=valid_diff & (diff >= 0.0), color="#1D4ED8", alpha=0.14, interpolate=True)
        ax_bot.fill_between(wv, 0.0, diff, where=valid_diff & (diff < 0.0), color="#DC2626", alpha=0.14, interpolate=True)

    _style_axis(ax_bot)
    wv_unit = str(payload.get("wavelength_unit", "nm"))
    fin_wv_check = wv[np.isfinite(wv)]
    if wv_unit in {"um", "µm"} and fin_wv_check.size > 0 and float(np.nanmax(fin_wv_check)) > 50.0:
        wv_unit = "nm"
    ax_bot.set_xlabel(f"Dalga Boyu ({wv_unit})", fontsize=10.5, color="#0F172A")
    ax_bot.set_ylabel("Fark (A − B)", fontsize=10.5, color="#0F172A")
    ax_bot.set_title(f"Spektral Fark Eğrisi ({label_a} − {label_b})", fontsize=10.5, fontweight="bold", color="#0F172A", pad=6)

    # X/Y sınırları
    if xlim is not None:
        x_low, x_high = min(float(xlim[0]), float(xlim[1])), max(float(xlim[0]), float(xlim[1]))
        ax_top.set_xlim(x_low, x_high)
        ax_bot.set_xlim(x_low, x_high)
        range_mask = np.isfinite(wv) & (wv >= x_low) & (wv <= x_high)
    else:
        fin_wv = wv[np.isfinite(wv)]
        if fin_wv.size > 0:
            ax_top.set_xlim(float(np.min(fin_wv)), float(np.max(fin_wv)))
            ax_bot.set_xlim(float(np.min(fin_wv)), float(np.max(fin_wv)))
        range_mask = np.isfinite(wv)

    if ylim is not None:
        ax_top.set_ylim(float(ylim[0]), float(ylim[1]))
    else:
        _auto_ylim_for_range(ax_top, wv, plotted_arrays, xlim, include_zero=False)
    _auto_ylim_for_range(ax_bot, wv, [diff], xlim, include_zero=True)

    # Bilgi kutusu (yalnızca seçili metrikler, çift adları, aralık, geçerli bant sayısı)
    common_valid_count = payload.get("valid_band_count")
    if common_valid_count is None:
        if arr_a.shape == wv.shape and arr_b.shape == wv.shape:
            common_valid_count = int(np.sum(range_mask & np.isfinite(arr_a) & np.isfinite(arr_b)))
        else:
            common_valid_count = 0

    range_label = payload.get("analysis_range_label")
    if not range_label:
        vis_wv = wv[range_mask]
        if vis_wv.size > 0:
            range_label = f"{_format_nm_short(float(np.min(vis_wv)))}–{_format_nm_short(float(np.max(vis_wv)))} {wv_unit}"
        else:
            range_label = "—"

    box_lines = [
        f"A: {label_a}",
        f"B: {label_b}",
        f"Aralık: {range_label} | Geçerli Bant: {int(common_valid_count)}",
    ]
    selected_summary = payload.get("selected_metrics_summary") or {}
    if isinstance(selected_summary, Mapping) and selected_summary:
        box_lines.extend(_format_metric_summary_lines(selected_summary))

    ax_bot.text(
        0.015,
        0.96,
        "\n".join(box_lines),
        transform=ax_bot.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.92),
        zorder=5,
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.09)


def _render_heatmap(
    fig: Figure,
    payload: Mapping[str, Any],
    xlim: tuple[float, float] | None,
    ylim: tuple[float, float] | None,
) -> None:
    """N×N simetrik benzerlik matrisi ısı haritasını OO Matplotlib ile çizer."""
    raw_matrix = payload.get("matrix")
    if raw_matrix is None:
        raise ValueError("heatmap için 'matrix' alanı gereklidir.")

    if isinstance(raw_matrix, pd.DataFrame):
        labels = [str(x) for x in raw_matrix.index.tolist()]
        values = raw_matrix.to_numpy(dtype=np.float64)
    elif isinstance(raw_matrix, Mapping):
        labels = [str(x) for x in raw_matrix.get("labels", [])]
        raw_vals = raw_matrix.get("values", [])
        values = np.array(
            [[np.nan if v is None else float(v) for v in row] for row in raw_vals],
            dtype=np.float64,
        )
    else:
        raise ValueError("matrix bir DataFrame veya {'labels', 'values'} sözlüğü olmalıdır.")

    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("heatmap matrisi boş olmamalıdır.")
    n_rows, n_cols = values.shape
    if not labels or len(labels) != n_rows:
        labels = [f"Örnek {i + 1}" for i in range(n_rows)]
    col_labels = (
        [str(x) for x in raw_matrix.columns.tolist()]
        if isinstance(raw_matrix, pd.DataFrame)
        else labels
    )

    metric_label = str(payload.get("metric_label", "Benzerlik Metriği"))
    cmap_name = str(payload.get("cmap", "YlGnBu"))

    side = max(6.8, min(16.0, 0.55 * max(n_rows, n_cols) + 2.8))
    fig.set_size_inches(side + 1.2, side)
    ax = fig.add_subplot(1, 1, 1)

    masked = np.ma.masked_invalid(values)
    im = ax.imshow(masked, cmap=cmap_name, aspect="auto", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(metric_label, fontsize=10, color="#0F172A")
    cbar.ax.tick_params(labelsize=8.8)

    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(col_labels, rotation=40, ha="right", fontsize=8.5, color="#0F172A")
    ax.set_yticklabels(labels, fontsize=8.5, color="#0F172A")

    # Hücre değer açıklamaları
    finite_vals = values[np.isfinite(values)]
    vmin = float(np.min(finite_vals)) if finite_vals.size > 0 else 0.0
    vmax = float(np.max(finite_vals)) if finite_vals.size > 0 else 1.0
    vspan = vmax - vmin if vmax > vmin else 1.0
    font_sz = 8.0 if max(n_rows, n_cols) <= 10 else (6.8 if max(n_rows, n_cols) <= 16 else 5.5)

    for i in range(n_rows):
        for j in range(n_cols):
            val = values[i, j]
            if not np.isfinite(val):
                ax.text(j, i, "—", ha="center", va="center", fontsize=font_sz, color="#64748B")
                continue
            norm_v = (val - vmin) / vspan
            txt_color = "#FFFFFF" if norm_v > 0.58 else "#0F172A"
            txt = f"{val:.3f}" if abs(val) < 10.0 else f"{val:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=font_sz, color=txt_color, fontweight="normal")

    ax.set_title(
        str(payload.get("title", f"İkili Benzerlik Matrisi ({metric_label})")),
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    if xlim is not None:
        ax.set_xlim(float(xlim[0]), float(xlim[1]))
    if ylim is not None:
        ax.set_ylim(float(ylim[0]), float(ylim[1]))
    fig.subplots_adjust(left=0.20, right=0.90, top=0.90, bottom=0.22)


def _render_splice_three_way(
    fig: Figure,
    payload: Mapping[str, Any],
    xlim: tuple[float, float] | None,
    ylim: tuple[float, float] | None,
) -> None:
    """Üç yönlü splice önizleme grafiğini (Tam Aralık | Geçiş ±35 nm Yakınlaştırma) çizer."""
    junction_nm = float(payload.get("junction_nm", 1000.0))
    sample_label = str(payload.get("sample_label") or payload.get("sample_col") or "Seçili Spektrum")

    curves = payload.get("curves", {})
    if isinstance(curves, Mapping) and "full" in curves:
        full_src = curves["full"]
        wv_full = _to_float_array(full_src.get("wv") if "wv" in full_src else full_src.get("wavelengths"))
        arr_none = _to_float_array(full_src.get("none"))
        arr_add = _to_float_array(full_src.get("additive"))
        arr_mult = _to_float_array(full_src.get("multiplicative"))
    else:
        wv_full = _to_float_array(payload.get("wavelengths") if "wavelengths" in payload else payload.get("wv"))
        arr_none = _to_float_array(payload.get("none") if "none" in payload else payload.get("raw"))
        arr_add = _to_float_array(payload.get("additive"))
        arr_mult = _to_float_array(payload.get("multiplicative"))

    if wv_full.size == 0 or arr_none.size == 0:
        raise ValueError("splice_three_way için dalga boyu ve 'none' spektrum verisi gereklidir.")

    fig.set_size_inches(12.2, 5.4)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.24)
    ax_left = fig.add_subplot(gs[0])
    ax_right = fig.add_subplot(gs[1])

    series_specs = (
        ("Ham (Düzeltmesiz)", arr_none, "#475569", "--", 1.8),
        ("Toplamsal", arr_add, "#D97706", "-", 1.9),
        ("Çarpımsal", arr_mult, "#0284C7", "-", 2.0),
    )

    zoom_low = junction_nm - 35.0
    zoom_high = junction_nm + 35.0
    zoom_mask = np.isfinite(wv_full) & (wv_full >= zoom_low) & (wv_full <= zoom_high)

    # Etkilenen aralık (min_wv .. max_wv)
    fin_wv = wv_full[np.isfinite(wv_full)]
    full_xlim = xlim if xlim is not None else (float(np.min(fin_wv)), float(np.max(fin_wv)))

    neg_labeled_left = False
    neg_labeled_right = False
    left_arrays: list[np.ndarray] = []
    right_arrays: list[np.ndarray] = []

    for label, arr, color, ls, lw in series_specs:
        if arr.shape != wv_full.shape:
            continue
        left_arrays.append(arr)
        right_arrays.append(arr)
        ax_left.plot(wv_full, arr, color=color, linestyle=ls, linewidth=lw, label=label, zorder=3)
        if np.any(zoom_mask):
            ax_right.plot(
                wv_full[zoom_mask],
                arr[zoom_mask],
                color=color,
                linestyle=ls,
                linewidth=lw,
                marker="o",
                markersize=2.6,
                label=label,
                zorder=3,
            )

        neg_mask = np.isfinite(wv_full) & np.isfinite(arr) & (arr < 0.0)
        if np.any(neg_mask):
            ax_left.scatter(
                wv_full[neg_mask],
                arr[neg_mask],
                color="#DC2626",
                s=22,
                zorder=5,
                label="Negatif Yansıtım (<0)" if not neg_labeled_left else None,
            )
            neg_labeled_left = True
            neg_zoom = neg_mask & zoom_mask
            if np.any(neg_zoom):
                ax_right.scatter(
                    wv_full[neg_zoom],
                    arr[neg_zoom],
                    color="#DC2626",
                    s=28,
                    zorder=5,
                    label="Negatif Yansıtım (<0)" if not neg_labeled_right else None,
                )
                neg_labeled_right = True

    for ax, ttl in (
        (ax_left, f"Tüm Etkilenen Aralık ({sample_label})"),
        (ax_right, f"Geçiş Yakınlaştırma ({_format_nm_short(zoom_low)}–{_format_nm_short(zoom_high)} nm)"),
    ):
        ax.axvline(junction_nm, color="#DC2626", linestyle=":", linewidth=1.3, zorder=2, label=f"Geçiş ({_format_nm_short(junction_nm)} nm)")
        ax.axhline(0.0, color="#94A3B8", linestyle="-", linewidth=0.7, alpha=0.6, zorder=1)
        _style_axis(ax)
        ax.set_xlabel("Dalga Boyu (nm)", fontsize=10, color="#0F172A")
        ax.set_ylabel("Yansıtım (Reflektans)", fontsize=10, color="#0F172A")
        ax.set_title(ttl, fontsize=10.8, fontweight="bold", color="#0F172A", pad=8)

    ax_left.set_xlim(min(full_xlim), max(full_xlim))
    ax_right.set_xlim(zoom_low, zoom_high)
    if ylim is not None:
        ax_left.set_ylim(float(ylim[0]), float(ylim[1]))
        ax_right.set_ylim(float(ylim[0]), float(ylim[1]))
    else:
        _auto_ylim_for_range(ax_left, wv_full, left_arrays, full_xlim, include_zero=neg_labeled_left)
        _auto_ylim_for_range(ax_right, wv_full, right_arrays, (zoom_low, zoom_high), include_zero=neg_labeled_right)

    ax_left.legend(loc="best", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)
    ax_right.legend(loc="best", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)
    fig.suptitle(
        str(payload.get("title", f"Üç Yönlü Splice Karşılaştırması — {sample_label}")),
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.14)


def _render_satellite_preview(
    fig: Figure,
    payload: Mapping[str, Any],
    xlim: tuple[float, float] | None,
    ylim: tuple[float, float] | None,
) -> None:
    """Uydu sensörü SRF konvolüsyonu ve bant yansıtım karşılaştırma figürünü çizer."""
    band_table = payload.get("band_table")
    if isinstance(band_table, pd.DataFrame):
        band_df = band_table.copy()
    elif isinstance(band_table, Sequence):
        band_df = pd.DataFrame(list(band_table))
    elif isinstance(payload.get("bands"), Sequence):
        band_df = pd.DataFrame(list(payload["bands"]))
    else:
        raise ValueError("satellite_preview için 'band_table' veya 'bands' verisi gereklidir.")

    if band_df.empty:
        raise ValueError("satellite_preview için bant tablosu boş olamaz.")

    sensor_name = str(payload.get("sensor_name", "Uydu Sensörü"))
    col_a = str(payload.get("col_a", "Seçili Spektrum"))
    junction_nm = float(payload.get("junction_nm", 1000.0))

    # Sürekli ham/düzeltilmiş spektrum verisini çöz
    wv_cont = _to_float_array(payload.get("wavelengths") if "wavelengths" in payload else payload.get("wv"))
    raw_cont = _to_float_array(payload.get("raw_spectrum"))
    corr_cont = _to_float_array(payload.get("corr_spectrum"))
    if wv_cont.size == 0 and isinstance(payload.get("df_raw"), pd.DataFrame):
        df_raw_src: pd.DataFrame = payload["df_raw"]
        wv_cont = df_raw_src.index.to_numpy(dtype=np.float64)
        if col_a in df_raw_src.columns:
            raw_cont = df_raw_src[col_a].to_numpy(dtype=np.float64)
        elif df_raw_src.shape[1] > 0:
            raw_cont = df_raw_src.iloc[:, 0].to_numpy(dtype=np.float64)
        df_corr_src = payload.get("df_corr")
        if isinstance(df_corr_src, pd.DataFrame):
            if col_a in df_corr_src.columns:
                corr_cont = df_corr_src[col_a].to_numpy(dtype=np.float64)
            elif df_corr_src.shape[1] > 0:
                corr_cont = df_corr_src.iloc[:, 0].to_numpy(dtype=np.float64)

    centers = pd.to_numeric(band_df["center_nm"], errors="coerce").to_numpy(dtype=np.float64)
    fwhms = pd.to_numeric(band_df["fwhm_nm"], errors="coerce").to_numpy(dtype=np.float64)
    raw_col_key = "a_ham" if "a_ham" in band_df.columns else "raw"
    corr_col_key = "a_duzeltilmis" if "a_duzeltilmis" in band_df.columns else "corr"
    band_raw = pd.to_numeric(band_df[raw_col_key], errors="coerce").to_numpy(dtype=np.float64)
    band_corr = pd.to_numeric(band_df[corr_col_key], errors="coerce").to_numpy(dtype=np.float64)
    if "delta_r_a" in band_df.columns:
        delta_r = pd.to_numeric(band_df["delta_r_a"], errors="coerce").to_numpy(dtype=np.float64)
    elif "delta_r" in band_df.columns:
        delta_r = pd.to_numeric(band_df["delta_r"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        delta_r = band_corr - band_raw

    band_ids = [str(x) for x in band_df["band_id"].tolist()]

    fig.set_size_inches(11.6, 7.8)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.35)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1])

    # Üst panel: sürekli spektrum + sensör bant aralıkları + konvole noktalar
    for idx, (c_nm, fw) in enumerate(zip(centers, fwhms)):
        if not (np.isfinite(c_nm) and np.isfinite(fw)):
            continue
        lbl_span = "Sensör Bant Aralığı (±FWHM/2)" if idx == 0 else None
        ax_top.axvspan(c_nm - 0.5 * fw, c_nm + 0.5 * fw, color="#BAE6FD", alpha=0.38, zorder=0, label=lbl_span)
        ax_top.axvline(c_nm, color="#0284C7", linestyle=":", linewidth=0.8, alpha=0.55, zorder=1)

    top_arrays: list[np.ndarray] = []
    if wv_cont.size > 0 and raw_cont.shape == wv_cont.shape:
        ax_top.plot(wv_cont, raw_cont, color="#64748B", linestyle="--", linewidth=1.4, label="Sürekli Ham", zorder=2)
        top_arrays.append(raw_cont)
    if wv_cont.size > 0 and corr_cont.shape == wv_cont.shape:
        ax_top.plot(wv_cont, corr_cont, color="#1D4ED8", linewidth=1.8, label="Sürekli Düzeltilmiş", zorder=3)
        top_arrays.append(corr_cont)

    valid_pts = np.isfinite(centers) & np.isfinite(band_raw)
    if np.any(valid_pts):
        ax_top.scatter(centers[valid_pts], band_raw[valid_pts], color="#475569", marker="s", s=34, zorder=4, label="Bant Konvole (Ham)")
    valid_corr_pts = np.isfinite(centers) & np.isfinite(band_corr)
    if np.any(valid_corr_pts):
        ax_top.scatter(centers[valid_corr_pts], band_corr[valid_corr_pts], color="#DC2626", marker="o", s=36, zorder=5, label="Bant Konvole (Düzeltilmiş)")

    ax_top.axvline(junction_nm, color="#DC2626", linestyle="--", linewidth=1.1, alpha=0.75, label=f"Geçiş ({_format_nm_short(junction_nm)} nm)")
    _style_axis(ax_top)
    ax_top.set_xlabel("Dalga Boyu (nm)", fontsize=10, color="#0F172A")
    ax_top.set_ylabel("Yansıtım (Reflektans)", fontsize=10, color="#0F172A")
    ax_top.set_title(
        str(payload.get("title", f"Uydu Sensörü SRF Önizleme: {sensor_name} ({col_a})")),
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax_top.legend(loc="best", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2, ncol=2)

    if xlim is not None:
        x_low, x_high = min(float(xlim[0]), float(xlim[1])), max(float(xlim[0]), float(xlim[1]))
        ax_top.set_xlim(x_low, x_high)
        if wv_cont.size > 0 and top_arrays and ylim is None:
            _auto_ylim_for_range(ax_top, wv_cont, top_arrays, (x_low, x_high), include_zero=False)
    if ylim is not None:
        ax_top.set_ylim(float(ylim[0]), float(ylim[1]))

    # Alt panel: Bant bazında Ham vs Düzeltilmiş çubuk grafiği + ΔR açıklamaları
    x_pos = np.arange(len(band_ids), dtype=np.float64)
    width = 0.38 if len(band_ids) <= 25 else 0.42
    plot_raw = np.where(np.isfinite(band_raw), band_raw, 0.0)
    plot_corr = np.where(np.isfinite(band_corr), band_corr, 0.0)

    ax_bot.bar(x_pos - width / 2.0, plot_raw, width=width, color="#94A3B8", edgecolor="#475569", linewidth=0.5, label="Ham")
    ax_bot.bar(x_pos + width / 2.0, plot_corr, width=width, color="#2563EB", edgecolor="#1E3A8A", linewidth=0.5, label="Düzeltilmiş")

    if len(band_ids) <= 20:
        for i, (r_val, c_val, d_val) in enumerate(zip(band_raw, band_corr, delta_r)):
            if np.isfinite(d_val) and (np.isfinite(r_val) or np.isfinite(c_val)):
                top_y = max(
                    0.0 if not np.isfinite(r_val) else float(r_val),
                    0.0 if not np.isfinite(c_val) else float(c_val),
                )
                ax_bot.text(
                    float(x_pos[i]),
                    top_y + 0.008,
                    f"Δ{d_val:+.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#0F172A",
                    rotation=35 if len(band_ids) > 10 else 0,
                )

    _style_axis(ax_bot)
    if len(band_ids) <= 18:
        tick_labels = [
            f"{bid}\n({_format_nm_short(c)} nm)" if np.isfinite(c) else bid
            for bid, c in zip(band_ids, centers)
        ]
        ax_bot.set_xticks(x_pos)
        ax_bot.set_xticklabels(tick_labels, fontsize=8.2, rotation=25 if len(band_ids) > 10 else 0, ha="right" if len(band_ids) > 10 else "center")
    else:
        step = max(1, len(band_ids) // 16)
        sel = x_pos[::step]
        sel_lbls = [f"{band_ids[int(i)]} ({_format_nm_short(centers[int(i)])})" for i in sel]
        ax_bot.set_xticks(sel)
        ax_bot.set_xticklabels(sel_lbls, fontsize=7.8, rotation=30, ha="right")

    ax_bot.set_ylabel("Bant Yansıtımı", fontsize=10, color="#0F172A")
    ax_bot.set_title("Sensör Bantları: Düzeltme Öncesi vs Sonrası ve ΔR", fontsize=10.8, fontweight="bold", color="#0F172A", pad=6)
    ax_bot.legend(loc="best", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)
    ax_bot.margins(y=0.18)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.13)


def export_figure_png_or_pdf(
    figure_kind: str,
    payload: Mapping[str, Any],
    fmt: str = "png",
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    output_path: str | Path | None = None,
) -> bytes:
    """OO Matplotlib kullanarak thread-safe PNG (300 DPI) veya vektör PDF figür baytları üretir."""
    fmt_norm = str(fmt).strip().lower()
    if fmt_norm not in SUPPORTED_IMAGE_FORMATS:
        raise ValueError(
            f"Desteklenmeyen görüntü biçimi: {fmt!r}. Desteklenen biçimler: {SUPPORTED_IMAGE_FORMATS}"
        )

    kind_norm = str(figure_kind).strip()
    if kind_norm not in SUPPORTED_FIGURE_KINDS:
        raise ValueError(
            f"Desteklenmeyen figure_kind: {figure_kind!r}. Desteklenen türler: {SUPPORTED_FIGURE_KINDS}"
        )

    fig = Figure(facecolor="white")
    FigureCanvasAgg(fig)

    if kind_norm == "multi_spectrum_and_diff":
        _render_multi_spectrum_and_diff(fig, payload, xlim=xlim, ylim=ylim)
    elif kind_norm == "heatmap":
        _render_heatmap(fig, payload, xlim=xlim, ylim=ylim)
    elif kind_norm == "splice_three_way":
        _render_splice_three_way(fig, payload, xlim=xlim, ylim=ylim)
    else:
        _render_satellite_preview(fig, payload, xlim=xlim, ylim=ylim)

    buf = io.BytesIO()
    if fmt_norm == "png":
        fig.savefig(buf, format="png", dpi=DPI_PUBLICATION, facecolor="white")
    else:
        fig.savefig(buf, format="pdf", facecolor="white")

    data = buf.getvalue()
    _write_optional_bytes(data, output_path)
    return data


def _unique_sheet_name(candidate: str, used: set[str]) -> str:
    """Excel'in 31 karakter sınırına uygun benzersiz sekme adı üretir."""
    cleaned = str(candidate).strip() or "Sayfa"
    for ch in ("[", "]", ":", "*", "?", "/", "\\"):
        cleaned = cleaned.replace(ch, "_")
    base = cleaned[:31]
    if base not in used:
        used.add(base)
        return base
    idx = 2
    while True:
        suffix = f"_{idx}"
        truncated = base[: 31 - len(suffix)] + suffix
        if truncated not in used:
            used.add(truncated)
            return truncated
        idx += 1


def _build_splice_summary_sheet(
    splice_val_df: pd.DataFrame | None,
    tables: Mapping[str, pd.DataFrame],
    profile: AnalizProfili | None,
) -> pd.DataFrame | None:
    """Splice yöntem, deadband, katsayı/ofset, etkilenen aralık ve negatif bant özetini derler."""
    src_df: pd.DataFrame | None = None
    if splice_val_df is not None:
        src_df = splice_val_df.copy()
    elif "Splice_Dogrulama" in tables:
        src_df = tables["Splice_Dogrulama"].copy()

    if src_df is None:
        return None
    if src_df.empty:
        return src_df

    out = src_df.copy()
    if "splice_modu" not in out.columns:
        out["splice_modu"] = profile.splice_modu if profile is not None else "multiplicative"
    if "duzeltme_degeri" not in out.columns and "duzeltme_katsayisi" in out.columns:
        out["duzeltme_degeri"] = out["duzeltme_katsayisi"]
    if "etkilenen_aralik_nm" not in out.columns:
        j_nm = profile.junction_nm if profile is not None else 1000.0
        out["etkilenen_aralik_nm"] = [
            f"<= {j_nm:g} nm" if bool(flag) else ""
            for flag in out.get("splice_uygulandi", [False] * len(out))
        ]
    if "negatif_bant_sayisi" not in out.columns:
        out["negatif_bant_sayisi"] = 0
    if "negatif_aralik_nm" not in out.columns:
        out["negatif_aralik_nm"] = ""
    return out


def _build_profile_settings_df(profile: AnalizProfili) -> pd.DataFrame:
    """Analiz profilini Excel `Analiz_Ayarlari` sekmesi için iki sütunlu tabloya çevirir."""
    dev = profile.cihaz_profili
    excluded_txt = (
        "; ".join(f"{s:g}–{e:g} nm" for s, e in profile.dislanan_araliklar_nm)
        if profile.dislanan_araliklar_nm
        else "Yok"
    )
    transitions_txt = ", ".join(f"{x:g}" for x in dev.dedektor_gecisleri_nm) if dev.dedektor_gecisleri_nm else "Yok"
    rows = [
        ("Profil Adı", profile.profil_adi),
        ("Açıklama", profile.aciklama),
        ("Cihaz", f"{dev.marka} {dev.model}".strip()),
        ("Cihaz Seri No", dev.seri_no),
        ("Optik Prob", dev.optik_prob),
        ("Dedektör Geçişleri (nm)", transitions_txt),
        ("Dalga Boyu Birimi", profile.dalga_boyu_birimi),
        ("Yansıtım Ölçeği", profile.yansitim_olcegi),
        ("Dışlanan Aralıklar (nm)", excluded_txt),
        ("Splice Modu", profile.splice_modu),
        ("Splice Deadband Eşiği", float(profile.splice_esigi)),
        ("Birincil Geçiş (nm)", float(profile.junction_nm)),
        ("Uygulama Sırası", profile.uygulama_sirasi),
        ("Savitzky-Golay Etkin", bool(profile.apply_savgol)),
        ("Savitzky-Golay Pencere / Polinom", f"{profile.savgol_window} / {profile.savgol_polyorder}"),
        ("Seçili Metrikler", ", ".join(profile.secili_metrikler)),
        ("Bölge Modu", profile.bolge_modu),
        ("Karşılaştırma Modu", profile.karsilastirma_modu),
        ("Grup Anahtarları", ", ".join(profile.grup_anahtarlari)),
        ("Karşılaştırma Alanları", ", ".join(profile.karsilastirma_alanlari)),
        ("Koşul Alanı", profile.kosul_alani),
        ("Koşul Değerleri", ", ".join(profile.kosul_degerleri)),
        ("Zeytin Sütun Ayrıştırma", bool(profile.zeytin_sutun_ayristir)),
    ]
    return pd.DataFrame(rows, columns=["Ayar", "Deger"])


def _sanitize_curve_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ham/işlenmiş spektrum DataFrame'ini Pandas 3.1.1 uyumlu ve boşlukları koruyarak hazırlar."""
    out = df.copy()
    if out.index.name is None:
        out.index.name = "WV"
    out.columns = [str(c) for c in out.columns]
    return prepare_table_for_export(out)


def _build_difference_curve_df(
    df_raw: pd.DataFrame | None,
    df_proc: pd.DataFrame | None,
    col_a: str | None,
    col_b: str | None,
) -> pd.DataFrame | None:
    """Seçili A ve B çifti için `(WV, col_a, col_b, R_A_minus_R_B)` fark tablosunu oluşturur."""
    if not col_a or not col_b:
        return None
    source_df = df_proc if df_proc is not None else df_raw
    if source_df is None:
        return None

    col_lookup = {str(c): c for c in source_df.columns}
    if col_a not in col_lookup or col_b not in col_lookup:
        return None

    wv_vals = source_df.index.to_numpy(dtype=np.float64)
    arr_a = source_df[col_lookup[col_a]].to_numpy(dtype=np.float64)
    arr_b = source_df[col_lookup[col_b]].to_numpy(dtype=np.float64)
    diff_vals = arr_a - arr_b

    if col_a == col_b:
        col_a_hdr = f"{col_a}_A"
        col_b_hdr = f"{col_b}_B"
    else:
        col_a_hdr = str(col_a)
        col_b_hdr = str(col_b)

    df_diff = pd.DataFrame(
        {
            "WV": wv_vals,
            col_a_hdr: arr_a,
            col_b_hdr: arr_b,
            "R_A_minus_R_B": diff_vals,
        }
    )
    return prepare_table_for_export(df_diff)


def _write_workbook_bytes(
    prepared_tables: Mapping[str, pd.DataFrame],
    index_sheets: set[str],
) -> bytes:
    """Hazırlanmış NaN'sız tabloları stilli çok sekmeli openpyxl Excel baytlarına dönüştürür."""
    assert_no_nans(prepared_tables)

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    index_fill = PatternFill(start_color="E9EDF4", end_color="E9EDF4", fill_type="solid")
    index_font = Font(bold=True, size=10)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for sheet_name, df in prepared_tables.items():
            include_index = sheet_name in index_sheets or df.index.name is not None
            df.to_excel(writer, sheet_name=sheet_name, index=include_index)

            ws = writer.sheets[sheet_name]
            ws.freeze_panes = "B2" if include_index else "A2"

            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")

            if include_index:
                for row_idx in range(2, ws.max_row + 1):
                    idx_cell = ws.cell(row=row_idx, column=1)
                    idx_cell.fill = index_fill
                    idx_cell.font = index_font

            for col_idx in range(1, ws.max_column + 1):
                col_letter = get_column_letter(col_idx)
                max_len = 0
                for row_idx in range(1, min(ws.max_row, 200) + 1):
                    val = ws.cell(row=row_idx, column=col_idx).value
                    if val is None or val == "":
                        continue
                    text = f"{val:.6g}" if isinstance(val, float) else str(val)
                    max_len = max(max_len, len(text))
                ws.column_dimensions[col_letter].width = min(max(max_len + 3, 10), 34)

    return buf.getvalue()


def export_analysis_excel_and_csv(
    tables: Mapping[str, pd.DataFrame],
    df_raw: pd.DataFrame | None = None,
    df_proc: pd.DataFrame | None = None,
    col_a: str | None = None,
    col_b: str | None = None,
    profile: AnalizProfili | None = None,
    splice_val_df: pd.DataFrame | None = None,
    fmt: str = "xlsx",
    output_path: str | Path | None = None,
) -> bytes:
    """Analiz tablolarını, eğrileri ve profil ayarlarını `xlsx`, `csv` veya `zip` olarak dışa aktarır."""
    fmt_norm = str(fmt).strip().lower()
    if fmt_norm not in SUPPORTED_TABLE_FORMATS:
        raise ValueError(
            f"Desteklenmeyen tablo dışa aktarım biçimi: {fmt!r}. "
            f"Desteklenen biçimler: {SUPPORTED_TABLE_FORMATS}"
        )

    workbook_tables: dict[str, pd.DataFrame] = {}
    used_names: set[str] = set()
    consumed_source_keys: set[str] = set()
    index_sheets: set[str] = set()

    # 1. Ana karşılaştırma tablosu
    main_key = next(
        (k for k in ("Karsilastirma_Sonuclari", "Tam_Spektrum_Sonuclar", "S1_Ikili_Sonuclar") if k in tables),
        None,
    )
    if main_key is not None:
        sheet = _unique_sheet_name("Karsilastirma_Sonuclari", used_names)
        workbook_tables[sheet] = tables[main_key]
        consumed_source_keys.add(main_key)

    # 2. Bölgesel sonuçlar
    reg_key = next(
        (k for k in ("Bolgesel_Sonuclar", "Iki_Bolge_Detay", "Alt_Bolge_Detay") if k in tables),
        None,
    )
    if reg_key is not None:
        sheet = _unique_sheet_name("Bolgesel_Sonuclar", used_names)
        workbook_tables[sheet] = tables[reg_key]
        consumed_source_keys.add(reg_key)

    # 3. Splice kayıt özeti
    splice_sheet_df = _build_splice_summary_sheet(splice_val_df, tables, profile)
    if splice_sheet_df is not None:
        sheet = _unique_sheet_name("Splice_Kayit_Ozeti", used_names)
        workbook_tables[sheet] = splice_sheet_df
        if "Splice_Dogrulama" in tables and splice_val_df is None:
            consumed_source_keys.add("Splice_Dogrulama")

    # 4. Ham ve işlenmiş eğriler (su buharı NaN'ları boş hücre olarak korunur)
    if df_raw is not None:
        sheet = _unique_sheet_name("Egriler_Ham", used_names)
        workbook_tables[sheet] = _sanitize_curve_frame(df_raw)
        index_sheets.add(sheet)
    if df_proc is not None:
        sheet = _unique_sheet_name("Egriler_Islenmis", used_names)
        workbook_tables[sheet] = _sanitize_curve_frame(df_proc)
        index_sheets.add(sheet)

    # 5. Fark eğrisi
    diff_df = _build_difference_curve_df(df_raw=df_raw, df_proc=df_proc, col_a=col_a, col_b=col_b)
    if diff_df is not None:
        sheet = _unique_sheet_name("Fark_Egrisi", used_names)
        workbook_tables[sheet] = diff_df

    # 6. Profil ayarları
    if profile is not None:
        sheet = _unique_sheet_name("Analiz_Ayarlari", used_names)
        workbook_tables[sheet] = _build_profile_settings_df(profile)

    # 7. Matris ve diğer kalan tablolar
    for key, df in tables.items():
        if key in consumed_source_keys:
            continue
        sheet = _unique_sheet_name(key, used_names)
        workbook_tables[sheet] = df
        if key.startswith("Matris_") or key.startswith("S1_Matris_") or df.index.name is not None:
            index_sheets.add(sheet)

    if not workbook_tables:
        workbook_tables[_unique_sheet_name("Karsilastirma_Sonuclari", used_names)] = pd.DataFrame(
            {"Bilgi": ["Dışa aktarılacak tablo bulunamadı."]}
        )

    prepared = prepare_tables_for_export(workbook_tables)
    assert_no_nans(prepared)

    if fmt_norm == "csv":
        main_sheet = "Karsilastirma_Sonuclari" if "Karsilastirma_Sonuclari" in prepared else next(iter(prepared))
        df_main = prepared[main_sheet]
        include_index = main_sheet in index_sheets or df_main.index.name is not None
        csv_bytes = df_main.to_csv(index=include_index).encode("utf-8-sig")
        _write_optional_bytes(csv_bytes, output_path)
        return csv_bytes

    xlsx_bytes = _write_workbook_bytes(prepared, index_sheets=index_sheets)
    if fmt_norm == "xlsx":
        _write_optional_bytes(xlsx_bytes, output_path)
        return xlsx_bytes

    # fmt_norm == "zip"
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("spektral_analiz_sonuclari.xlsx", xlsx_bytes)
        for sheet_name, df in prepared.items():
            include_index = sheet_name in index_sheets or df.index.name is not None
            csv_data = df.to_csv(index=include_index).encode("utf-8-sig")
            zf.writestr(f"{sheet_name}.csv", csv_data)

    zip_bytes = zip_buf.getvalue()
    _write_optional_bytes(zip_bytes, output_path)
    return zip_bytes


def _df_to_records(value: Any) -> list[dict[str, Any]]:
    """DataFrame veya kayıt dizisini JSON-uyumlu sözlük listesine çevirir."""
    if value is None:
        return []
    if isinstance(value, pd.DataFrame):
        return sanitize_metrics_for_json(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return sanitize_metrics_for_json(list(value))
    return []


def _normalize_matrices_for_html(raw_matrices: Any) -> dict[str, dict[str, Any]]:
    """Matris sözlüğünü etkileşimli HTML gömmesi için standart biçime dönüştürür."""
    if not isinstance(raw_matrices, Mapping):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for metric_key, mat in raw_matrices.items():
        if isinstance(mat, pd.DataFrame):
            labels = [str(x) for x in mat.index.tolist()]
            vals = sanitize_metrics_for_json(mat.to_numpy(dtype=np.float64))
            out[str(metric_key)] = {"labels": labels, "values": vals}
        elif isinstance(mat, Mapping):
            entry: dict[str, Any] = {
                "labels": [str(x) for x in mat.get("labels", [])],
                "values": sanitize_metrics_for_json(mat.get("values", [])),
            }
            if "col_keys" in mat:
                entry["col_keys"] = [str(x) for x in mat.get("col_keys", [])]
            out[str(metric_key)] = entry
    return out


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__PAGE_TITLE__</title>
<style>
  :root {
    --bg: #f1f5f9;
    --card: #ffffff;
    --border: #cbd5e1;
    --text: #0f172a;
    --muted: #475569;
    --primary: #1d4ed8;
    --danger: #dc2626;
    --accent: #0f766e;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 18px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "DejaVu Sans", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  .container { max-width: 1420px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
  .header {
    background: #1e3a5f;
    color: #fff;
    padding: 14px 20px;
    border-radius: 10px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }
  .header h1 { margin: 0; font-size: 18px; }
  .header .meta { font-size: 12px; color: #dbeafe; }
  .grid { display: grid; grid-template-columns: 300px 1fr; gap: 14px; align-items: start; }
  @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  .card h2 { margin: 0 0 10px 0; font-size: 14px; color: #1e293b; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }
  .field { margin-bottom: 10px; }
  .field label { display: block; font-size: 12px; font-weight: 600; color: var(--muted); margin-bottom: 4px; }
  select, input[type="number"], button {
    font-family: inherit; font-size: 12.5px; padding: 6px 8px;
    border: 1px solid var(--border); border-radius: 6px; background: #fff; color: var(--text);
  }
  select { width: 100%; }
  button { cursor: pointer; font-weight: 600; background: #f8fafc; }
  button:hover { background: #e2e8f0; }
  button.primary { background: var(--primary); color: #fff; border-color: var(--primary); }
  button.primary:hover { background: #1e40af; }
  .btn-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .check-list {
    max-height: 220px; overflow-y: auto; border: 1px solid #e2e8f0;
    border-radius: 6px; padding: 6px 8px; background: #f8fafc;
  }
  .check-item { display: flex; align-items: center; gap: 6px; font-size: 12px; margin-bottom: 4px; cursor: pointer; }
  .metric-checks { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }
  .metric-checks label { display: flex; align-items: center; gap: 4px; font-size: 12.5px; font-weight: 600; cursor: pointer; }
  .canvas-wrap { position: relative; width: 100%; }
  canvas {
    width: 100%; display: block; border: 1px solid #e2e8f0;
    border-radius: 8px; background: #fff; cursor: crosshair;
  }
  .tooltip {
    position: absolute; pointer-events: none; display: none;
    background: rgba(15, 23, 42, 0.92); color: #fff; padding: 6px 9px;
    border-radius: 6px; font-size: 11.5px; z-index: 20; white-space: nowrap;
  }
  .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin-top: 10px; }
  .metric-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; }
  .metric-box h3 { margin: 0 0 6px 0; font-size: 12.5px; color: #334155; }
  .metric-line { display: flex; justify-content: space-between; font-size: 12.5px; padding: 2px 0; border-bottom: 1px dashed #e2e8f0; }
  .metric-line:last-child { border-bottom: none; }
  .warn { color: #b45309; font-size: 12px; font-weight: 600; margin-top: 6px; }
  .range-controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 8px; }
  .range-controls input { width: 88px; }
  .hint { font-size: 11.5px; color: var(--muted); }
  .table-scroll { overflow: auto; max-height: 360px; border: 1px solid #e2e8f0; border-radius: 8px; }
  table { border-collapse: collapse; width: 100%; font-size: 12px; }
  th, td { border: 1px solid #e2e8f0; padding: 5px 7px; text-align: right; white-space: nowrap; }
  th { background: #1f4e78; color: #fff; position: sticky; top: 0; z-index: 2; text-align: center; }
  td:first-child, th:first-child { text-align: left; font-weight: 600; }
  td.matrix-cell { cursor: pointer; text-align: center; transition: outline 0.1s; }
  td.matrix-cell:hover { outline: 2px solid #0f172a; }
  td.matrix-selected { outline: 2px solid #dc2626 !important; font-weight: 700; }
  .tabs { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 8px; }
  .tab-btn.active { background: #1e3a5f; color: #fff; border-color: #1e3a5f; }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h1 id="pageTitle">Spektral Benzerlik Analizi — Çevrimdışı Etkileşimli Rapor</h1>
      <div class="meta" id="metaLine"></div>
    </div>
    <div class="btn-row" style="margin:0;">
      <button id="btnResetZoom" class="primary" type="button">Tam Görünüme Dön</button>
    </div>
  </div>

  <div class="grid">
    <aside class="card">
      <h2>Spektrum ve Katman Kontrolleri</h2>
      <div class="field">
        <label for="selA">Spektrum A (Mavi)</label>
        <select id="selA"></select>
      </div>
      <div class="field">
        <label for="selB">Spektrum B (Kırmızı)</label>
        <select id="selB"></select>
      </div>
      <div class="field">
        <label>Veri Durumu</label>
        <div class="btn-row">
          <button id="btnModeProc" class="primary" type="button">İşlenmiş</button>
          <button id="btnModeRaw" type="button">Ham</button>
        </div>
      </div>
      <div class="field">
        <label>Seçili Metrikler (Anlık Alt Aralık Hesabı)</label>
        <div class="metric-checks" id="metricChecks"></div>
      </div>
      <div class="field">
        <label>Görünür Eğriler</label>
        <div class="btn-row">
          <button id="btnShowAll" type="button">Tümünü Göster</button>
          <button id="btnHideOthers" type="button">Sadece A ve B</button>
        </div>
        <div class="check-list" id="curveCheckboxes"></div>
      </div>
    </aside>

    <main style="display:flex; flex-direction:column; gap:14px;">
      <section class="card">
        <h2>Senkronize Spektral Eğri ve (A − B) Fark Grafiği</h2>
        <div class="range-controls">
          <span class="hint">Dalga Boyu Aralığı (nm):</span>
          <input id="inpMinWv" type="number" step="1" />
          <span>–</span>
          <input id="inpMaxWv" type="number" step="1" />
          <button id="btnApplyRange" type="button">Aralığı Uygula</button>
          <span class="hint">İpucu: Sürükleyerek kutu yakınlaştırma, fare tekerleği ile zum, Shift+Sürükle ile kaydırma yapabilirsiniz.</span>
        </div>
        <div class="canvas-wrap">
          <canvas id="cvSpec" height="310"></canvas>
          <canvas id="cvDiff" height="210" style="margin-top:10px;"></canvas>
          <div id="hoverTip" class="tooltip"></div>
        </div>
        <div class="metrics-grid">
          <div class="metric-box">
            <h3 id="fullMetricTitle">Tam Spektrum Metrikleri</h3>
            <div id="fullMetricBody"></div>
          </div>
          <div class="metric-box">
            <h3 id="subMetricTitle">Seçili Alt Aralık Metrikleri</h3>
            <div id="subMetricBody"></div>
          </div>
        </div>
        <div id="metricWarning" class="warn"></div>
      </section>

      <section class="card" id="matrixSection">
        <h2>Etkileşimli Benzerlik Matrisi (Hücreye Tıklayarak A ve B Seçin)</h2>
        <div class="tabs" id="matrixTabs"></div>
        <div class="table-scroll" id="matrixContainer"></div>
      </section>

      <section class="card">
        <h2>Analiz Tabloları ve Splice Özeti</h2>
        <div class="tabs">
          <button class="tab-btn active" data-tab="pair" type="button">İkili Sonuçlar</button>
          <button class="tab-btn" data-tab="regional" type="button">Bölgesel Sonuçlar</button>
          <button class="tab-btn" data-tab="splice" type="button">Splice Özeti</button>
        </div>
        <div id="tabPair" class="table-scroll"></div>
        <div id="tabRegional" class="table-scroll hidden"></div>
        <div id="tabSplice" class="table-scroll hidden"></div>
      </section>
    </main>
  </div>
</div>

<script id="spectralPayload" type="application/json">__EMBEDDED_JSON__</script>
<script>
(function() {
  const DATA = JSON.parse(document.getElementById("spectralPayload").textContent);
  const wv = (DATA.wavelengths || []).map(Number);
  const rawSeries = DATA.raw_series || {};
  const procSeries = DATA.proc_series || {};
  const hasProc = Object.keys(procSeries).length > 0;
  const hasRaw = Object.keys(rawSeries).length > 0;
  const labels = DATA.labels || {};
  const excludedRanges = DATA.excluded_ranges_nm || [];
  const allCurveKeys = Object.keys(hasProc ? procSeries : rawSeries);
  const labelToKey = {};
  allCurveKeys.forEach((k) => {
    labelToKey[k] = k;
    if (labels[k]) labelToKey[labels[k]] = k;
  });

  const ALL_METRICS = ["SAM", "MdAD", "SID", "SCM"];
  const state = {
    mode: hasProc ? "proc" : "raw",
    colA: DATA.col_a && allCurveKeys.includes(DATA.col_a) ? DATA.col_a : (allCurveKeys[0] || ""),
    colB: DATA.col_b && allCurveKeys.includes(DATA.col_b) ? DATA.col_b : (allCurveKeys[1] || allCurveKeys[0] || ""),
    visible: new Set(allCurveKeys),
    selectedMetrics: new Set((DATA.selected_metrics && DATA.selected_metrics.length) ? DATA.selected_metrics : ["SAM"]),
    wvMin: wv.length ? Math.min(...wv.filter(Number.isFinite)) : 350,
    wvMax: wv.length ? Math.max(...wv.filter(Number.isFinite)) : 2500,
    xMin: 350,
    xMax: 2500,
    activeMatrixKey: Object.keys(DATA.matrices || {})[0] || "",
    dragStartPx: null,
    dragCurPx: null,
    isPanning: false,
    panLastPx: null,
  };
  state.xMin = state.wvMin;
  state.xMax = state.wvMax;

  const meta = DATA.metadata || {};
  if (meta.title) document.getElementById("pageTitle").textContent = meta.title;
  const metaParts = [];
  if (meta.profile_name) metaParts.push("Profil: " + meta.profile_name);
  if (meta.device) metaParts.push("Cihaz: " + meta.device);
  if (meta.splice_mode) metaParts.push("Splice: " + meta.splice_mode);
  if (meta.generated_at) metaParts.push("Tarih: " + meta.generated_at);
  document.getElementById("metaLine").textContent = metaParts.join("  |  ") || "Tam Çevrimdışı Rapor";

  const selA = document.getElementById("selA");
  const selB = document.getElementById("selB");
  const btnModeProc = document.getElementById("btnModeProc");
  const btnModeRaw = document.getElementById("btnModeRaw");
  const inpMinWv = document.getElementById("inpMinWv");
  const inpMaxWv = document.getElementById("inpMaxWv");
  const cvSpec = document.getElementById("cvSpec");
  const cvDiff = document.getElementById("cvDiff");
  const hoverTip = document.getElementById("hoverTip");

  function displayLabel(k) { return labels[k] || k; }
  function activeSeriesMap() { return state.mode === "raw" && hasRaw ? rawSeries : (hasProc ? procSeries : rawSeries); }

  function populateSelects() {
    [selA, selB].forEach((sel, idx) => {
      sel.innerHTML = "";
      allCurveKeys.forEach((k) => {
        const opt = document.createElement("option");
        opt.value = k;
        opt.textContent = displayLabel(k);
        sel.appendChild(opt);
      });
      sel.value = idx === 0 ? state.colA : state.colB;
    });
    selA.addEventListener("change", () => { state.colA = selA.value; state.visible.add(state.colA); syncCheckboxes(); refresh(); });
    selB.addEventListener("change", () => { state.colB = selB.value; state.visible.add(state.colB); syncCheckboxes(); refresh(); });
  }

  function buildCurveCheckboxes() {
    const box = document.getElementById("curveCheckboxes");
    box.innerHTML = "";
    allCurveKeys.forEach((k) => {
      const lbl = document.createElement("label");
      lbl.className = "check-item";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.value = k;
      cb.checked = state.visible.has(k);
      cb.addEventListener("change", () => {
        if (cb.checked) state.visible.add(k); else state.visible.delete(k);
        refresh();
      });
      lbl.appendChild(cb);
      lbl.appendChild(document.createTextNode(displayLabel(k)));
      box.appendChild(lbl);
    });
  }

  function syncCheckboxes() {
    document.querySelectorAll("#curveCheckboxes input[type=checkbox]").forEach((cb) => {
      cb.checked = state.visible.has(cb.value);
    });
  }

  function buildMetricCheckboxes() {
    const box = document.getElementById("metricChecks");
    box.innerHTML = "";
    ALL_METRICS.forEach((m) => {
      const lbl = document.createElement("label");
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = state.selectedMetrics.has(m);
      cb.addEventListener("change", () => {
        if (cb.checked) state.selectedMetrics.add(m);
        else if (state.selectedMetrics.size > 1) state.selectedMetrics.delete(m);
        else { cb.checked = true; return; }
        updateMetricPanels();
      });
      lbl.appendChild(cb);
      lbl.appendChild(document.createTextNode(m));
      box.appendChild(lbl);
    });
  }

  function computePairMetrics(lowNm, highNm) {
    const sMap = activeSeriesMap();
    const arrA = sMap[state.colA] || [];
    const arrB = sMap[state.colB] || [];
    const va = [], vb = [];
    for (let i = 0; i < wv.length; i++) {
      const x = wv[i], a = arrA[i], b = arrB[i];
      if (!Number.isFinite(x) || x < lowNm || x > highNm) continue;
      if (a === null || b === null || a === undefined || b === undefined) continue;
      const fa = Number(a), fb = Number(b);
      if (Number.isFinite(fa) && Number.isFinite(fb)) { va.push(fa); vb.push(fb); }
    }
    const n = va.length;
    const res = { n: n, warning: "" };
    if (n < 2) {
      res.warning = "Seçili aralıkta metrik hesaplamak için en az 2 geçerli bant gerekir (bulunan: " + n + ").";
      return res;
    }
    if (state.selectedMetrics.has("SAM")) {
      let dot = 0, na = 0, nb = 0;
      for (let i = 0; i < n; i++) { dot += va[i] * vb[i]; na += va[i] * va[i]; nb += vb[i] * vb[i]; }
      na = Math.sqrt(na); nb = Math.sqrt(nb);
      if (na > 0 && nb > 0) {
        const cosT = Math.max(-1, Math.min(1, dot / (na * nb)));
        let rad;
        if (1 - cosT < 1e-12) {
          let d2 = 0, s2 = 0;
          for (let i = 0; i < n; i++) {
            const ua = va[i] / na, ub = vb[i] / nb;
            d2 += (ua - ub) * (ua - ub);
            s2 += (ua + ub) * (ua + ub);
          }
          rad = 2 * Math.atan2(Math.sqrt(d2), Math.sqrt(s2));
        } else {
          rad = Math.acos(cosT);
        }
        res.SAM = rad * 180 / Math.PI;
      } else res.SAM = null;
    }
    if (state.selectedMetrics.has("MdAD")) {
      const diffs = va.map((v, i) => Math.abs(v - vb[i])).sort((x, y) => x - y);
      const mid = Math.floor(diffs.length / 2);
      res.MdAD = (diffs.length % 2 === 1) ? diffs[mid] : 0.5 * (diffs[mid - 1] + diffs[mid]);
    }
    if (state.selectedMetrics.has("SID")) {
      const eps = 1e-10;
      let sumA = 0, sumB = 0;
      const ca = va.map((v) => { const c = Math.max(eps, v); sumA += c; return c; });
      const cb = vb.map((v) => { const c = Math.max(eps, v); sumB += c; return c; });
      let sid = 0;
      for (let i = 0; i < n; i++) {
        const p = ca[i] / sumA, q = cb[i] / sumB;
        sid += p * Math.log(p / q) + q * Math.log(q / p);
      }
      res.SID = Math.max(0, sid);
    }
    if (state.selectedMetrics.has("SCM")) {
      let ma = 0, mb = 0;
      for (let i = 0; i < n; i++) { ma += va[i]; mb += vb[i]; }
      ma /= n; mb /= n;
      let num = 0, da = 0, db = 0;
      for (let i = 0; i < n; i++) {
        const xa = va[i] - ma, xb = vb[i] - mb;
        num += xa * xb; da += xa * xa; db += xb * xb;
      }
      res.SCM = (da > 0 && db > 0) ? Math.max(-1, Math.min(1, num / Math.sqrt(da * db))) : null;
    }
    return res;
  }

  function renderMetricCard(el, res) {
    const fmt = (m, v) => {
      if (v === null || v === undefined || !Number.isFinite(v)) return "Hesaplanamadı";
      if (m === "SAM") return v.toFixed(4) + "°";
      if (m === "SCM") return v.toFixed(4);
      return v.toFixed(5);
    };
    let html = '<div class="metric-line"><span>Geçerli Bant</span><strong>' + res.n + '</strong></div>';
    ALL_METRICS.forEach((m) => {
      if (state.selectedMetrics.has(m)) {
        html += '<div class="metric-line"><span>' + m + '</span><strong>' + fmt(m, res[m]) + '</strong></div>';
      }
    });
    el.innerHTML = html;
  }

  function updateMetricPanels() {
    const fullRes = computePairMetrics(state.wvMin, state.wvMax);
    const subRes = computePairMetrics(state.xMin, state.xMax);
    document.getElementById("fullMetricTitle").textContent =
      "Tam Spektrum (" + Math.round(state.wvMin) + "–" + Math.round(state.wvMax) + " nm)";
    document.getElementById("subMetricTitle").textContent =
      "Seçili Aralık (" + Math.round(state.xMin) + "–" + Math.round(state.xMax) + " nm)";
    renderMetricCard(document.getElementById("fullMetricBody"), fullRes);
    renderMetricCard(document.getElementById("subMetricBody"), subRes);
    document.getElementById("metricWarning").textContent = subRes.warning || fullRes.warning || "";
  }

  function niceTicks(minV, maxV, count) {
    const span = maxV - minV;
    if (span <= 0) return [minV];
    const rough = span / Math.max(1, count);
    const pow10 = Math.pow(10, Math.floor(Math.log10(rough)));
    const frac = rough / pow10;
    const step = (frac <= 1.5 ? 1 : frac <= 3 ? 2 : frac <= 7 ? 5 : 10) * pow10;
    const start = Math.ceil(minV / step) * step;
    const ticks = [];
    for (let t = start; t <= maxV + 1e-9; t += step) ticks.push(Number(t.toFixed(6)));
    return ticks;
  }

  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(320, canvas.clientWidth || 720);
    const h = Number(canvas.getAttribute("height")) || 260;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  const PAD = { left: 60, right: 18, top: 24, bottom: 32 };

  function drawPlot(canvas, linesSpec, title, yLabel, includeZero) {
    const { ctx, w, h } = setupCanvas(canvas);
    const pw = w - PAD.left - PAD.right;
    const ph = h - PAD.top - PAD.bottom;
    ctx.clearRect(0, 0, w, h);

    const xToPx = (x) => PAD.left + ((x - state.xMin) / Math.max(1e-9, state.xMax - state.xMin)) * pw;

    let yMin = includeZero ? 0 : Infinity, yMax = includeZero ? 0 : -Infinity;
    linesSpec.forEach((ln) => {
      for (let i = 0; i < wv.length; i++) {
        const x = wv[i], y = ln.data[i];
        if (!Number.isFinite(x) || x < state.xMin || x > state.xMax) continue;
        if (y !== null && y !== undefined && Number.isFinite(Number(y))) {
          const fy = Number(y);
          if (fy < yMin) yMin = fy;
          if (fy > yMax) yMax = fy;
        }
      }
    });
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) { yMin = 0; yMax = 1; }
    const ySpan = Math.max(1e-4, yMax - yMin);
    yMin -= ySpan * 0.08;
    yMax += ySpan * 0.08;
    const yToPx = (y) => PAD.top + ph - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * ph;

    // Dışlanan aralık gölgesi
    ctx.fillStyle = "rgba(226, 232, 240, 0.72)";
    excludedRanges.forEach((rng) => {
      const a = Math.max(state.xMin, Math.min(rng[0], rng[1]));
      const b = Math.min(state.xMax, Math.max(rng[0], rng[1]));
      if (b > a) ctx.fillRect(xToPx(a), PAD.top, xToPx(b) - xToPx(a), ph);
    });

    // Izgara ve eksenler
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.font = "11px sans-serif";
    ctx.fillStyle = "#334155";
    niceTicks(state.xMin, state.xMax, 8).forEach((tx) => {
      const px = xToPx(tx);
      ctx.beginPath(); ctx.moveTo(px, PAD.top); ctx.lineTo(px, PAD.top + ph); ctx.stroke();
      ctx.textAlign = "center"; ctx.fillText(String(Math.round(tx)), px, PAD.top + ph + 15);
    });
    niceTicks(yMin, yMax, 5).forEach((ty) => {
      const py = yToPx(ty);
      ctx.beginPath(); ctx.moveTo(PAD.left, py); ctx.lineTo(PAD.left + pw, py); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(ty.toFixed(3), PAD.left - 6, py + 4);
    });

    if (includeZero && yMin <= 0 && yMax >= 0) {
      const py0 = yToPx(0);
      ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = "#64748b";
      ctx.beginPath(); ctx.moveTo(PAD.left, py0); ctx.lineTo(PAD.left + pw, py0); ctx.stroke();
      ctx.restore();
    }

    ctx.save();
    ctx.beginPath(); ctx.rect(PAD.left, PAD.top, pw, ph); ctx.clip();
    linesSpec.forEach((ln) => {
      ctx.strokeStyle = ln.color;
      ctx.lineWidth = ln.width;
      ctx.globalAlpha = ln.alpha !== undefined ? ln.alpha : 1;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < wv.length; i++) {
        const x = wv[i], y = ln.data[i];
        if (!Number.isFinite(x) || x < state.xMin - 5 || x > state.xMax + 5 || y === null || y === undefined || !Number.isFinite(Number(y))) {
          started = false;
          continue;
        }
        const px = xToPx(x), py = yToPx(Number(y));
        if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
      }
      ctx.stroke();
    });
    ctx.restore();
    ctx.globalAlpha = 1;

    // Çerçeve ve başlıklar
    ctx.strokeStyle = "#334155"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(PAD.left, PAD.top); ctx.lineTo(PAD.left, PAD.top + ph); ctx.lineTo(PAD.left + pw, PAD.top + ph); ctx.stroke();
    ctx.fillStyle = "#0f172a"; ctx.font = "bold 12px sans-serif"; ctx.textAlign = "left";
    ctx.fillText(title, PAD.left, 15);
    ctx.save(); ctx.translate(14, PAD.top + ph / 2); ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center"; ctx.font = "11px sans-serif"; ctx.fillText(yLabel, 0, 0); ctx.restore();

    if (state.dragStartPx !== null && state.dragCurPx !== null) {
      const rx = Math.min(state.dragStartPx, state.dragCurPx);
      const rw = Math.abs(state.dragCurPx - state.dragStartPx);
      ctx.fillStyle = "rgba(29, 78, 216, 0.14)";
      ctx.strokeStyle = "#1d4ed8";
      ctx.fillRect(rx, PAD.top, rw, ph);
      ctx.strokeRect(rx, PAD.top, rw, ph);
    }
  }

  function renderCanvases() {
    const sMap = activeSeriesMap();
    const specLines = [];
    const mutedPalette = ["#94a3b8", "#64748b", "#9ca3af", "#a1a1aa"];
    let mIdx = 0;
    allCurveKeys.forEach((k) => {
      if (!state.visible.has(k) || k === state.colA || k === state.colB) return;
      specLines.push({ data: sMap[k] || [], color: mutedPalette[mIdx++ % mutedPalette.length], width: 1.1, alpha: 0.65 });
    });
    if (state.visible.has(state.colA) && sMap[state.colA]) specLines.push({ data: sMap[state.colA], color: "#1d4ed8", width: 2.3, alpha: 1 });
    if (state.visible.has(state.colB) && sMap[state.colB]) specLines.push({ data: sMap[state.colB], color: "#dc2626", width: 2.3, alpha: 1 });

    const arrA = sMap[state.colA] || [];
    const arrB = sMap[state.colB] || [];
    const diffArr = wv.map((_, i) => {
      const a = arrA[i], b = arrB[i];
      if (a === null || b === null || a === undefined || b === undefined) return null;
      const fa = Number(a), fb = Number(b);
      return (Number.isFinite(fa) && Number.isFinite(fb)) ? (fa - fb) : null;
    });

    const modeTxt = state.mode === "raw" ? "Ham" : "İşlenmiş";
    drawPlot(cvSpec, specLines, "Spektral Eğriler (" + modeTxt + ") — Mavi A: " + displayLabel(state.colA) + " | Kırmızı B: " + displayLabel(state.colB), "Yansıtım", false);
    drawPlot(cvDiff, [{ data: diffArr, color: "#0f172a", width: 1.7, alpha: 1 }], "Fark Eğrisi (A − B)", "ΔR (A − B)", true);
  }

  function attachPlotEvents(canvas) {
    const pxToWv = (clientX) => {
      const rect = canvas.getBoundingClientRect();
      const px = clientX - rect.left;
      const pw = rect.width - PAD.left - PAD.right;
      const frac = Math.max(0, Math.min(1, (px - PAD.left) / Math.max(1, pw)));
      return { px, wvVal: state.xMin + frac * (state.xMax - state.xMin), rect };
    };
    canvas.addEventListener("mousedown", (e) => {
      const info = pxToWv(e.clientX);
      if (e.shiftKey || e.button === 1) {
        state.isPanning = true; state.panLastPx = info.px;
      } else if (e.button === 0) {
        state.dragStartPx = Math.max(PAD.left, Math.min(info.rect.width - PAD.right, info.px));
        state.dragCurPx = state.dragStartPx;
      }
    });
    window.addEventListener("mousemove", (e) => {
      const info = pxToWv(e.clientX);
      if (state.isPanning && state.panLastPx !== null) {
        const pw = Math.max(1, info.rect.width - PAD.left - PAD.right);
        const dxWv = -((info.px - state.panLastPx) / pw) * (state.xMax - state.xMin);
        state.panLastPx = info.px;
        const span = state.xMax - state.xMin;
        state.xMin = Math.max(state.wvMin, Math.min(state.wvMax - span, state.xMin + dxWv));
        state.xMax = state.xMin + span;
        refresh(false);
        return;
      }
      if (state.dragStartPx !== null) {
        state.dragCurPx = Math.max(PAD.left, Math.min(info.rect.width - PAD.right, info.px));
        renderCanvases();
      }
    });
    window.addEventListener("mouseup", () => {
      if (state.isPanning) { state.isPanning = false; state.panLastPx = null; return; }
      if (state.dragStartPx !== null && state.dragCurPx !== null) {
        const pw = Math.max(1, canvas.clientWidth - PAD.left - PAD.right);
        if (Math.abs(state.dragCurPx - state.dragStartPx) > 10) {
          const x1 = state.xMin + ((Math.min(state.dragStartPx, state.dragCurPx) - PAD.left) / pw) * (state.xMax - state.xMin);
          const x2 = state.xMin + ((Math.max(state.dragStartPx, state.dragCurPx) - PAD.left) / pw) * (state.xMax - state.xMin);
          if (x2 - x1 >= 2) { state.xMin = Math.max(state.wvMin, x1); state.xMax = Math.min(state.wvMax, x2); }
        }
        state.dragStartPx = null; state.dragCurPx = null;
        refresh();
      }
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const info = pxToWv(e.clientX);
      const factor = e.deltaY < 0 ? 0.8 : 1.25;
      const span = state.xMax - state.xMin;
      const newSpan = Math.max(4, Math.min(state.wvMax - state.wvMin, span * factor));
      const ratio = (info.wvVal - state.xMin) / Math.max(1e-9, span);
      state.xMin = Math.max(state.wvMin, info.wvVal - ratio * newSpan);
      state.xMax = Math.min(state.wvMax, state.xMin + newSpan);
      if (state.xMax - state.xMin < newSpan) state.xMin = Math.max(state.wvMin, state.xMax - newSpan);
      refresh();
    }, { passive: false });
    canvas.addEventListener("mousemove", (e) => {
      if (!wv.length) return;
      const info = pxToWv(e.clientX);
      let bestIdx = 0, bestDist = Infinity;
      for (let i = 0; i < wv.length; i++) {
        const d = Math.abs(wv[i] - info.wvVal);
        if (d < bestDist) { bestDist = d; bestIdx = i; }
      }
      const sMap = activeSeriesMap();
      const va = (sMap[state.colA] || [])[bestIdx];
      const vb = (sMap[state.colB] || [])[bestIdx];
      const fmtV = (v) => (v === null || v === undefined || !Number.isFinite(Number(v))) ? "NaN" : Number(v).toFixed(4);
      const diffTxt = (va !== null && vb !== null && Number.isFinite(Number(va)) && Number.isFinite(Number(vb)))
        ? (Number(va) - Number(vb)).toFixed(4) : "NaN";
      hoverTip.style.display = "block";
      hoverTip.style.left = Math.min(canvas.clientWidth - 190, Math.max(10, info.px + 12)) + "px";
      hoverTip.style.top = (canvas === cvSpec ? 14 : canvas.offsetTop + 14) + "px";
      hoverTip.innerHTML = "<strong>" + wv[bestIdx] + " nm</strong><br/>A: " + fmtV(va) + "<br/>B: " + fmtV(vb) + "<br/>A − B: " + diffTxt;
    });
    canvas.addEventListener("mouseleave", () => { hoverTip.style.display = "none"; });
  }

  function renderMatrix() {
    const matrices = DATA.matrices || {};
    const keys = Object.keys(matrices);
    const sec = document.getElementById("matrixSection");
    if (!keys.length) { sec.classList.add("hidden"); return; }
    if (!state.activeMatrixKey || !matrices[state.activeMatrixKey]) state.activeMatrixKey = keys[0];
    const tabs = document.getElementById("matrixTabs");
    tabs.innerHTML = "";
    keys.forEach((mk) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tab-btn" + (mk === state.activeMatrixKey ? " active" : "");
      btn.textContent = mk;
      btn.addEventListener("click", () => { state.activeMatrixKey = mk; renderMatrix(); });
      tabs.appendChild(btn);
    });

    const mat = matrices[state.activeMatrixKey];
    const mLabels = mat.labels || [];
    const colKeys = mat.col_keys || mLabels.map((lbl) => labelToKey[lbl] || lbl);
    const vals = mat.values || [];
    const flatFin = vals.flat().filter((v) => v !== null && v !== undefined && Number.isFinite(Number(v))).map(Number);
    const vmin = flatFin.length ? Math.min(...flatFin) : 0;
    const vmax = flatFin.length ? Math.max(...flatFin) : 1;
    const vspan = vmax > vmin ? (vmax - vmin) : 1;

    let html = "<table><thead><tr><th>Spektrum</th>";
    mLabels.forEach((lbl) => { html += "<th>" + lbl + "</th>"; });
    html += "</tr></thead><tbody>";
    for (let i = 0; i < mLabels.length; i++) {
      html += "<tr><td>" + mLabels[i] + "</td>";
      for (let j = 0; j < mLabels.length; j++) {
        const v = (vals[i] || [])[j];
        const keyI = colKeys[i], keyJ = colKeys[j];
        const isSel = (keyI === state.colA && keyJ === state.colB) || (keyI === state.colB && keyJ === state.colA);
        if (v === null || v === undefined || !Number.isFinite(Number(v))) {
          html += '<td class="matrix-cell">—</td>';
        } else {
          const fv = Number(v);
          const t = (fv - vmin) / vspan;
          const alpha = (0.08 + 0.55 * t).toFixed(2);
          const bg = "rgba(29, 78, 216, " + alpha + ")";
          const fg = t > 0.62 ? "#ffffff" : "#0f172a";
          html += '<td class="matrix-cell' + (isSel ? " matrix-selected" : "") + '" data-i="' + i + '" data-j="' + j + '" style="background:' + bg + ';color:' + fg + ';">' + (Math.abs(fv) < 10 ? fv.toFixed(3) : fv.toFixed(2)) + "</td>";
        }
      }
      html += "</tr>";
    }
    html += "</tbody></table>";
    const container = document.getElementById("matrixContainer");
    container.innerHTML = html;
    container.querySelectorAll("td.matrix-cell[data-i]").forEach((td) => {
      td.addEventListener("click", () => {
        const i = Number(td.getAttribute("data-i")), j = Number(td.getAttribute("data-j"));
        const ka = colKeys[i], kb = colKeys[j];
        if (allCurveKeys.includes(ka) && allCurveKeys.includes(kb)) {
          state.colA = ka; state.colB = kb;
          state.visible.add(ka); state.visible.add(kb);
          selA.value = ka; selB.value = kb;
          syncCheckboxes(); refresh();
        }
      });
    });
  }

  function renderRecordsTable(containerId, records) {
    const el = document.getElementById(containerId);
    if (!records || !records.length) { el.innerHTML = '<p class="hint" style="padding:10px;">Kayıt bulunamadı.</p>'; return; }
    const cols = Object.keys(records[0]);
    let html = "<table><thead><tr>";
    cols.forEach((c) => { html += "<th>" + c + "</th>"; });
    html += "</tr></thead><tbody>";
    records.forEach((row) => {
      html += "<tr>";
      cols.forEach((c) => {
        const v = row[c];
        const txt = (typeof v === "number") ? (Number.isInteger(v) ? String(v) : v.toFixed(4)) : (v === null || v === undefined ? "" : String(v));
        html += "<td>" + txt.replace(/&/g, "&amp;").replace(/</g, "&lt;") + "</td>";
      });
      html += "</tr>";
    });
    html += "</tbody></table>";
    el.innerHTML = html;
  }

  function refresh(updateMat = true) {
    inpMinWv.value = Math.round(state.xMin);
    inpMaxWv.value = Math.round(state.xMax);
    renderCanvases();
    updateMetricPanels();
    if (updateMat) renderMatrix();
  }

  document.getElementById("btnResetZoom").addEventListener("click", () => { state.xMin = state.wvMin; state.xMax = state.wvMax; refresh(); });
  document.getElementById("btnApplyRange").addEventListener("click", () => {
    const a = Number(inpMinWv.value), b = Number(inpMaxWv.value);
    if (Number.isFinite(a) && Number.isFinite(b) && Math.abs(b - a) >= 2) {
      state.xMin = Math.max(state.wvMin, Math.min(a, b));
      state.xMax = Math.min(state.wvMax, Math.max(a, b));
      refresh();
    }
  });
  document.getElementById("btnShowAll").addEventListener("click", () => { allCurveKeys.forEach((k) => state.visible.add(k)); syncCheckboxes(); refresh(false); });
  document.getElementById("btnHideOthers").addEventListener("click", () => { state.visible = new Set([state.colA, state.colB]); syncCheckboxes(); refresh(false); });
  btnModeProc.addEventListener("click", () => { state.mode = "proc"; btnModeProc.classList.add("primary"); btnModeRaw.classList.remove("primary"); refresh(); });
  btnModeRaw.addEventListener("click", () => { state.mode = "raw"; btnModeRaw.classList.add("primary"); btnModeProc.classList.remove("primary"); refresh(); });

  document.querySelectorAll("[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.getAttribute("data-tab");
      document.getElementById("tabPair").classList.toggle("hidden", target !== "pair");
      document.getElementById("tabRegional").classList.toggle("hidden", target !== "regional");
      document.getElementById("tabSplice").classList.toggle("hidden", target !== "splice");
    });
  });

  if (!hasRaw) btnModeRaw.disabled = true;
  if (!hasProc) { btnModeProc.disabled = true; btnModeRaw.classList.add("primary"); btnModeProc.classList.remove("primary"); }

  populateSelects();
  buildCurveCheckboxes();
  buildMetricCheckboxes();
  attachPlotEvents(cvSpec);
  attachPlotEvents(cvDiff);
  renderRecordsTable("tabPair", DATA.pair_table || []);
  renderRecordsTable("tabRegional", DATA.regional_table || []);
  const spliceData = Array.isArray(DATA.splice_summary) ? DATA.splice_summary : (DATA.splice_summary ? [DATA.splice_summary] : []);
  renderRecordsTable("tabSplice", spliceData);
  window.addEventListener("resize", () => renderCanvases());
  refresh();
})();
</script>
</body>
</html>
"""


def _coalesce_json_field(value: Any, default: Any) -> Any:
    """DataFrame/ndarray için truthiness hatası vermeden varsayılan değer döndürür."""
    if value is None:
        return default
    if isinstance(value, pd.DataFrame):
        return _df_to_records(value)
    return sanitize_metrics_for_json(value)


def export_interactive_html(
    payload: Mapping[str, Any],
    output_path: str | Path | None = None,
) -> bytes:
    """Harici CDN bağlantısı içermeyen, tek dosyalık çevrimdışı etkileşimli HTML raporu üretir."""
    metadata = _coalesce_json_field(payload.get("metadata"), {})
    if not isinstance(metadata, Mapping):
        metadata = {}
    page_title = str(metadata.get("title") or "Spektral Benzerlik Analizi — Etkileşimli Rapor")

    raw_metrics = _coalesce_json_field(payload.get("selected_metrics"), ["SAM"])
    selected_metrics = list(raw_metrics) if raw_metrics else ["SAM"]

    embedded_data = {
        "wavelengths": _coalesce_json_field(payload.get("wavelengths"), []),
        "raw_series": _coalesce_json_field(payload.get("raw_series"), {}),
        "proc_series": _coalesce_json_field(payload.get("proc_series"), {}),
        "labels": _coalesce_json_field(payload.get("labels"), {}),
        "excluded_ranges_nm": _coalesce_json_field(payload.get("excluded_ranges_nm"), []),
        "selected_metrics": selected_metrics,
        "col_a": payload.get("col_a"),
        "col_b": payload.get("col_b"),
        "pair_table": _df_to_records(payload.get("pair_table")),
        "regional_table": _df_to_records(payload.get("regional_table")),
        "matrices": _normalize_matrices_for_html(payload.get("matrices")),
        "splice_summary": _coalesce_json_field(payload.get("splice_summary"), []),
        "metadata": metadata,
    }
    json_str = json.dumps(embedded_data, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")

    html_text = _HTML_TEMPLATE.replace("__PAGE_TITLE__", html_lib.escape(page_title)).replace(
        "__EMBEDDED_JSON__", json_str
    )
    data = html_text.encode("utf-8")
    _write_optional_bytes(data, output_path)
    return data
