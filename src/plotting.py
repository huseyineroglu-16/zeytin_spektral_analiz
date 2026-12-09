"""Yayın kalitesinde (300 DPI, Türkçe etiketli) spektral analiz görselleştirme modülü."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.io_utils import WATER_VAPOR_RANGES, parse_sample_column
from src.metrics import DEFAULT_SID_EPS, SPECTRAL_REGIONS, TostConfig
from src.preprocess import SPLICE_JUNCTION_NM, SPLICE_JUMP_THRESHOLD
from src.scenarios import Scenario1Result, Scenario2Result, Scenario3Result

DPI_PUBLICATION: int = 300

KNOWN_FIGURE_FILES: frozenset[str] = frozenset(
    {
        "01_splice_duzeltme_kontrol.png",
        "02_s1_spektral_egriler.png",
        "03_s1_isi_haritasi_sam.png",
        "04_s1_isi_haritasi_medyan_fark.png",
        "05_s1_isi_haritasi_sid.png",
        "06_s1_isi_haritasi_scm.png",
        "07_s2_mekansal_tutarlilik.png",
        "08_s3_zamansal_kayma.png",
        "09_spektral_fark_grafigi.png",
        "10_kumulatif_spektrum_ve_cvm_ks.png",
        "11_tost_esdegerlik_ozeti.png",
    }
)


def _configure_style() -> None:
    """Tüm grafikler için tutarlı yayın stilini ve Türkçe font desteğini ayarlar."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
            "grid.color": "#D5D8DC",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "savefig.dpi": DPI_PUBLICATION,
            "savefig.facecolor": "white",
        }
    )


def _shade_water_vapor(ax: plt.Axes, add_legend_label: bool = True) -> None:
    """Atmosferik su buharı NaN aralıklarını açık gri şeritlerle işaretler."""
    for idx, (start_nm, end_nm) in enumerate(WATER_VAPOR_RANGES):
        label = "Su Buharı Bandı (NaN)" if (add_legend_label and idx == 0) else None
        ax.axvspan(start_nm, end_nm, color="#E2E8F0", alpha=0.75, zorder=0, label=label)


def _annotate_spectral_regions(ax: plt.Axes, y_frac: float = 0.96) -> None:
    """Spektral alt bölge isimlerini eksenin üst kenarına temiz biçimde yerleştirir."""
    region_display = [
        ("VIS", 400, 700),
        ("RE", 680, 750),
        ("NIR", 750, 1349),
        ("SWIR1", 1461, 1789),
        ("SWIR2", 1961, 2364),
    ]
    trans = ax.get_xaxis_transform()
    for name, s_nm, e_nm in region_display:
        mid = (s_nm + e_nm) / 2.0
        if name == "RE":
            y_pos = y_frac - 0.065
        else:
            y_pos = y_frac
        ax.text(
            mid,
            y_pos,
            name,
            transform=trans,
            ha="center",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.88),
        )


def _clean_axes(ax: plt.Axes) -> None:
    """Üst ve sağ kenar çizgilerini gizler, hafif ızgara ekler."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.5)


def _build_fallback_s1_splice_val(
    raw_df_s1: pd.DataFrame,
    corr_df_s1: pd.DataFrame,
    junction_nm: int = SPLICE_JUNCTION_NM,
) -> pd.DataFrame:
    """`splice_val_df` boş geldiğinde S1 ham/işlenmiş eğrilerden doğrudan sıçrama tanısı üretir."""
    wv = raw_df_s1.index.to_numpy(dtype=np.float64)
    idx0 = np.where(wv == junction_nm)[0]
    idx1 = np.where(wv == junction_nm + 1)[0]
    if len(idx0) != 1 or len(idx1) != 1:
        raise ValueError(
            f"Splice kontrol grafiği için {junction_nm} ve {junction_nm + 1} nm bantları bulunamadı."
        )
    i0, i1 = int(idx0[0]), int(idx1[0])
    rows: list[dict[str, object]] = []
    for col in raw_df_s1.columns:
        r0 = float(raw_df_s1[col].iloc[i0])
        r1 = float(raw_df_s1[col].iloc[i1])
        c0 = float(corr_df_s1[col].iloc[i0])
        c1 = float(corr_df_s1[col].iloc[i1])
        jump_before = r1 - r0
        jump_after = c1 - c0
        ratio = (c0 / r0) if r0 != 0.0 else 1.0
        rows.append(
            {
                "senaryo_sekmesi": "S1_Cesitler_Arasi",
                "ornek_adi": col,
                "deadband_esigi": 0.0,
                "splice_uygulandi": not np.isclose(ratio, 1.0, atol=1e-12),
                "duzeltme_katsayisi": ratio,
                "sicrama_once": jump_before,
                "abs_sicrama_once": abs(jump_before),
                "sicrama_sonra": jump_after,
                "abs_sicrama_sonra": abs(jump_after),
            }
        )
    return pd.DataFrame(rows)


def plot_splice_control(
    raw_df_s1: pd.DataFrame,
    corr_df_s1: pd.DataFrame,
    splice_val_df: pd.DataFrame | None,
    output_path: str | Path,
    sample_col: str = "enstitu_erkence_d2",
    *,
    junction_nm: int = SPLICE_JUNCTION_NM,
) -> Path:
    """1. Splice düzeltmesi öncesi/sonrası kontrol grafiği (özellikle enstitu_erkence_d2)."""
    _configure_style()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    has_valid_table = (
        splice_val_df is not None
        and not splice_val_df.empty
        and {"senaryo_sekmesi", "ornek_adi", "abs_sicrama_once", "abs_sicrama_sonra"}.issubset(
            splice_val_df.columns
        )
    )
    if has_valid_table:
        s1_val = splice_val_df[splice_val_df["senaryo_sekmesi"] == "S1_Cesitler_Arasi"].copy()
    else:
        s1_val = pd.DataFrame()

    if s1_val.empty:
        s1_val = _build_fallback_s1_splice_val(raw_df_s1, corr_df_s1, junction_nm)

    s1_val = s1_val.sort_values("abs_sicrama_once", ascending=False)
    if sample_col not in raw_df_s1.columns or sample_col not in set(s1_val["ornek_adi"]):
        sample_col = str(s1_val["ornek_adi"].iloc[0])

    wv = raw_df_s1.index.to_numpy()
    raw_spec = raw_df_s1[sample_col].to_numpy()
    corr_spec = corr_df_s1[sample_col].to_numpy()
    meta = parse_sample_column(sample_col)
    next_nm = junction_nm + 1
    reference_nm = junction_nm + 2
    transition_nm = junction_nm + 0.5
    zoom_min, zoom_max = junction_nm - 35, junction_nm + 35

    sample_row = s1_val[s1_val["ornek_adi"] == sample_col].iloc[0]
    splice_any_applied = (
        bool(s1_val["splice_uygulandi"].any()) if "splice_uygulandi" in s1_val.columns else True
    )

    fig = plt.figure(figsize=(14.5, 9.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.22)

    # Panel A: Tam spektrum (öncesi vs sonrası, NaN aralıkları kopuk)
    ax0 = fig.add_subplot(gs[0, 0])
    _shade_water_vapor(ax0, add_legend_label=True)
    ax0.plot(wv, raw_spec, color="#C0392B", lw=1.4, ls="--", label="Düzeltme Öncesi (Ham)", zorder=3)
    ax0.plot(wv, corr_spec, color="#1B4F72", lw=1.6, ls="-", label="Splice Düzeltmesi Sonrası", zorder=4)
    ax0.axvline(
        transition_nm,
        color="#D97706",
        lw=1.1,
        ls=":",
        label=f"VNIR → SWIR1 Geçişi ({junction_nm}/{next_nm} nm)",
    )
    ax0.set_xlim(350, 2500)
    ax0.set_xlabel("Dalga Boyu (nm)")
    ax0.set_ylabel("Reflektans (0–1)")
    ax0.set_title(f"(a) Tam Spektrum: {meta.location_label} - {meta.cultivar_label} ({sample_col})")
    _clean_axes(ax0)
    ax0.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)

    # Panel B: Dedektör sınırının çevresini yakınlaştır
    ax1 = fig.add_subplot(gs[0, 1])
    zoom_mask = (wv >= zoom_min) & (wv <= zoom_max)
    wv_z = wv[zoom_mask]
    ax1.plot(wv_z, raw_spec[zoom_mask], color="#C0392B", lw=1.8, ls="--", label="Düzeltme Öncesi")
    ax1.plot(wv_z, corr_spec[zoom_mask], color="#1B4F72", lw=2.0, ls="-", label="Düzeltme Sonrası")

    # Sınır bandını ve iki referans bandını vurgula
    for nm, lbl in (
        (junction_nm, None),
        (next_nm, f"Referans {next_nm}–{reference_nm} nm"),
        (reference_nm, None),
    ):
        idx_nm = int(np.where(wv == nm)[0][0])
        if nm == junction_nm:
            ax1.scatter([nm], [raw_spec[idx_nm]], color="#C0392B", s=45, zorder=5)
            ax1.scatter([nm], [corr_spec[idx_nm]], color="#1B4F72", s=48, zorder=6)
        else:
            ax1.scatter([nm], [corr_spec[idx_nm]], color="#047857", s=48, zorder=6, label=lbl)

    ax1.axvline(transition_nm, color="#D97706", lw=1.1, ls=":")
    splice_modu = str(sample_row.get("splice_modu", "multiplicative")).strip().lower()
    if splice_modu == "additive":
        offset_val = float(sample_row.get("duzeltme_degeri", 0.0))
        mod_satiri = f"Toplamsal Ofset (ΔR): {offset_val:+.5f}"
    elif splice_modu == "none":
        mod_satiri = "Splice Modu: Düzeltmesiz (kapalı)"
    else:
        ratio_val = (
            float(sample_row["duzeltme_katsayisi"])
            if "duzeltme_katsayisi" in sample_row.index and pd.notna(sample_row["duzeltme_katsayisi"])
            else float(sample_row.get("duzeltme_degeri", 1.0))
        )
        mod_satiri = f"Çarpan Oranı (ratio): {ratio_val:.5f}"

    info_text = (
        f"Önce Δ({next_nm}−{junction_nm}): {sample_row['sicrama_once']:+.5f}\n"
        f"Sonra Δ({next_nm}−{junction_nm}): {sample_row['sicrama_sonra']:+.5f}\n"
        f"{mod_satiri}"
    )
    ax1.text(
        0.52,
        0.06,
        info_text,
        transform=ax1.transAxes,
        fontsize=8.6,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFFBEB", edgecolor="#D97706", alpha=0.95),
    )
    ax1.set_xlim(zoom_min, zoom_max)
    ax1.set_xlabel("Dalga Boyu (nm)")
    ax1.set_ylabel("Reflektans (0–1)")
    ax1.set_title(f"(b) {junction_nm} → {next_nm} nm Dedektör Geçiş Bölgesi Yakınlaştırması")
    _clean_axes(ax1)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)

    # Panel C: S1 örneklerinin düzeltme öncesi ve sonrası sıçramaları
    ax2 = fig.add_subplot(gs[1, :])
    labels = [parse_sample_column(c).cultivar_label for c in s1_val["ornek_adi"]]
    x = np.arange(len(labels))
    width = 0.38

    bars_before = ax2.bar(
        x - width / 2,
        s1_val["abs_sicrama_once"],
        width=width,
        color="#E74C3C",
        alpha=0.88,
        label=f"|Δ({junction_nm}→{next_nm} nm)| Düzeltme Öncesi",
    )
    ax2.bar(
        x + width / 2,
        s1_val["abs_sicrama_sonra"],
        width=width,
        color="#1B4F72",
        alpha=0.92,
        label=f"|Δ({junction_nm}→{next_nm} nm)| Düzeltme Sonrası",
    )
    ax2.axhline(
        SPLICE_JUMP_THRESHOLD,
        color="#047857",
        lw=1.2,
        ls=":",
        label=f"Doğrulama Eşiği ({SPLICE_JUMP_THRESHOLD:g})",
    )
    if "deadband_esigi" in s1_val.columns:
        db_val = float(s1_val["deadband_esigi"].iloc[0])
        if db_val > 0.0:
            ax2.axhline(
                db_val,
                color="#D97706",
                lw=1.3,
                ls="--",
                label=f"Koşullu Splice Eşiği / Deadband ({db_val:.3f})",
            )

    # Eşik üstündeki en yüksek 3 sıçramayı etiketle
    for bar in bars_before[:3]:
        h = bar.get_height()
        if h >= SPLICE_JUMP_THRESHOLD:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + max(float(s1_val["abs_sicrama_once"].max()) * 0.018, 0.0005),
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color="#922B21",
                fontweight="bold",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right")
    ax2.set_ylabel(f"Mutlak Sıçrama |r[{next_nm}] − r[{junction_nm}]|")
    ax2.set_title("(c) Senaryo 1 Çeşitlerinde Splice Düzeltmesi Öncesi ve Sonrası Sıçrama Büyüklükleri")
    _clean_axes(ax2)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    suptitle_txt = (
        "ASD VNIR → SWIR1 Çarpımsal Splice Düzeltmesi Doğrulama ve Kontrol Grafiği"
        if splice_any_applied
        else "ASD VNIR → SWIR1 Dedektör Geçişi Kontrol Grafiği (Splice Düzeltmesi Kapalı)"
    )
    fig.suptitle(suptitle_txt, y=0.985)
    fig.savefig(out_file, dpi=DPI_PUBLICATION, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_s1_spectral_curves(
    corr_df_s1: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """2a. Senaryo 1: 14 Enstitü içi çeşidin ortalama spektral eğrileri + genel ortalama ± SS zarfı."""
    _configure_style()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    wv = corr_df_s1.index.to_numpy()
    cols = list(corr_df_s1.columns)
    n_samples = len(cols)

    palette = sns.color_palette("tab20", n_colors=n_samples)
    linestyles = ["-", "--", "-.", ":"]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(13.5, 9.2), sharex=True, gridspec_kw={"height_ratios": [1.35, 0.9], "hspace": 0.14}
    )

    # Üst panel: S1 örneklerinin ayrı eğrileri
    _shade_water_vapor(ax_top, add_legend_label=True)
    for i, col in enumerate(cols):
        lbl = parse_sample_column(col).cultivar_label
        ax_top.plot(
            wv,
            corr_df_s1[col].to_numpy(),
            color=palette[i],
            lw=1.45,
            ls=linestyles[i % len(linestyles)],
            label=lbl,
            zorder=3,
        )

    ax_top.set_xlim(350, 2500)
    ax_top.set_ylim(0.0, float(np.nanmax(corr_df_s1.to_numpy())) * 1.14)
    ax_top.set_ylabel("Reflektans (0–1)")
    ax_top.set_title(f"(a) {n_samples} Çeşit / Örnek İçin Splice-Düzeltilmiş Spektral Reflektans Eğrileri (Enstitü, Dönem II)")
    _clean_axes(ax_top)
    _annotate_spectral_regions(ax_top, y_frac=0.97)
    ax_top.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        ncol=1,
        title="Çeşit / Örnek",
        title_fontsize=9.5,
    )

    # Alt panel: ortalama ± 1 SS ve Min–Maks zarfı (NaN bantlarda kopuk)
    _shade_water_vapor(ax_bot, add_legend_label=False)
    vals = corr_df_s1.to_numpy(dtype=np.float64)
    valid_row_mask = np.isfinite(vals[:, 0])

    mean_curve = np.full(len(wv), np.nan, dtype=np.float64)
    std_curve = np.full(len(wv), np.nan, dtype=np.float64)
    min_curve = np.full(len(wv), np.nan, dtype=np.float64)
    max_curve = np.full(len(wv), np.nan, dtype=np.float64)

    mean_curve[valid_row_mask] = np.mean(vals[valid_row_mask], axis=1)
    std_curve[valid_row_mask] = np.std(vals[valid_row_mask], axis=1, ddof=1)
    min_curve[valid_row_mask] = np.min(vals[valid_row_mask], axis=1)
    max_curve[valid_row_mask] = np.max(vals[valid_row_mask], axis=1)

    ax_bot.fill_between(
        wv,
        min_curve,
        max_curve,
        where=valid_row_mask,
        color="#93C5FD",
        alpha=0.35,
        label=f"Min–Maks Aralığı ({n_samples} Örnek)",
    )
    ax_bot.fill_between(
        wv,
        mean_curve - std_curve,
        mean_curve + std_curve,
        where=valid_row_mask,
        color="#2563EB",
        alpha=0.32,
        label="Ortalama ± 1 SS",
    )
    ax_bot.plot(wv, mean_curve, color="#1E3A8A", lw=2.0, label=f"{n_samples} Örnek Genel Ortalaması")

    ax_bot.set_xlim(350, 2500)
    ax_bot.set_ylim(0.0, float(np.nanmax(max_curve)) * 1.12)
    ax_bot.set_xlabel("Dalga Boyu (nm)")
    ax_bot.set_ylabel("Reflektans (0–1)")
    ax_bot.set_title("(b) Çeşitler Arası Spektral Yayılım Özeti (Ortalama, ±1 Standart Sapma ve Min–Maks)")
    _clean_axes(ax_bot)
    ax_bot.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
    )

    fig.suptitle(f"Senaryo 1: Enstitü İçi {n_samples} Çeşit / Örnek Spektral İmzaları", y=0.985)
    fig.savefig(out_file, dpi=DPI_PUBLICATION, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_s1_heatmap(
    matrix_df: pd.DataFrame,
    metric_title: str,
    cbar_label: str,
    fmt: str,
    cmap: str,
    output_path: str | Path,
) -> Path:
    """2b. Senaryo 1 için 14×14 hücre değerleri yazılı yayın kalitesinde ısı haritası."""
    _configure_style()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    n_dim = len(matrix_df)
    fig_w = 9.6 if n_dim <= 10 else 11.8
    fig_h = 8.0 if n_dim <= 10 else 9.8
    annot_size = 9.4 if n_dim <= 10 else 8.0

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        matrix_df,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        linewidths=0.6,
        linecolor="#FFFFFF",
        square=True,
        cbar_kws={"label": cbar_label, "shrink": 0.84, "pad": 0.025},
        annot_kws={"size": annot_size, "weight": "normal"},
        ax=ax,
    )
    ax.set_title(metric_title, pad=14, fontsize=13.0, fontweight="bold")
    ax.set_xlabel("Zeytin Çeşidi", labelpad=10)
    ax.set_ylabel("Zeytin Çeşidi", labelpad=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=9.2)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9.2)

    fig.savefig(out_file, dpi=DPI_PUBLICATION, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_s2_spatial_consistency(
    s2_d2: Scenario2Result,
    s2_d1: Scenario2Result,
    corr_df_s2_d2: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """3. Senaryo 2: D2 ve D1 mekânsal tutarlılık karşılaştırma grafiği."""
    _configure_style()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # İzole D2 ve D1 verilerini yalnızca görselleştirme ekseninde ayrı etiketlerle grupla
    d2_plot = s2_d2.full_df.copy()
    d2_plot["grup_etiket"] = d2_plot["cesit_etiket"] + "\n(D2)"
    d2_plot["donem_etiket"] = "Dönem II (S2_D2)"

    d1_plot = s2_d1.full_df.copy()
    d1_plot["grup_etiket"] = d1_plot["cesit_etiket"] + "\n(D1)"
    d1_plot["donem_etiket"] = "Dönem I (S2_D1)"

    combined = pd.concat([d2_plot, d1_plot], ignore_index=True)

    # Sıralama: D2 alt grupları | D1 alt grupları
    d2_order = [f"{lbl}\n(D2)" for lbl in s2_d2.summary_df["cesit_etiket"].tolist()]
    d1_order = [f"{lbl}\n(D1)" for lbl in s2_d1.summary_df["cesit_etiket"].tolist()]
    group_order = d2_order + d1_order
    divider_x = len(d2_order) - 0.5

    # Grup çift sayılarını eksen etiketine ekle
    counts = combined.groupby("grup_etiket").size().to_dict()
    pretty_labels = [f"{g}\n(n={counts[g]})" for g in group_order]
    period_palette = {"Dönem II (S2_D2)": "#2563EB", "Dönem I (S2_D1)": "#EA580C"}

    fig = plt.figure(figsize=(20.5, 11.0))
    gs = gridspec.GridSpec(2, 8, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.52)

    metric_specs = [
        ("sam_deg", "SAM (Derece, °)", "(a) Mekânsal SAM Karşılaştırması", gs[0, 0:2]),
        ("medyan_mutlak_fark", "Medyan |ΔR| (Reflektans)", "(b) Mekânsal Medyan |ΔR| Karşılaştırması", gs[0, 2:4]),
        ("sid", "SID (Simetrik KL Iraksaması)", "(c) Mekânsal SID Karşılaştırması", gs[0, 4:6]),
        ("scm", "SCM (Pearson r)", "(d) Mekânsal SCM Karşılaştırması", gs[0, 6:8]),
    ]

    for col_name, y_label, title, spec in metric_specs:
        ax = fig.add_subplot(spec)
        sns.boxplot(
            data=combined,
            x="grup_etiket",
            y=col_name,
            hue="donem_etiket",
            order=group_order,
            palette=period_palette,
            dodge=False,
            width=0.52,
            boxprops={"alpha": 0.42},
            showfliers=False,
            ax=ax,
        )
        sns.stripplot(
            data=combined,
            x="grup_etiket",
            y=col_name,
            hue="donem_etiket",
            order=group_order,
            palette=period_palette,
            dodge=False,
            size=6.2,
            jitter=0.14,
            edgecolor="#111827",
            linewidth=0.6,
            ax=ax,
        )

        # Ortalama değerleri elmas işaretiyle vurgula
        means = combined.groupby("grup_etiket")[col_name].mean()
        ax.scatter(
            np.arange(len(group_order)),
            [means[g] for g in group_order],
            marker="D",
            s=42,
            color="#111827",
            zorder=6,
            label="Grup Ortalaması",
        )

        ax.axvline(divider_x, color="#475569", lw=1.2, ls="--")
        ax.set_xticks(np.arange(len(group_order)))
        ax.set_xticklabels(pretty_labels, fontsize=8.4)
        ax.set_xlabel("")
        ax.set_ylabel(y_label)
        ax.set_title(title, pad=8)
        _clean_axes(ax)

        leg = ax.get_legend()
        if leg is not None:
            leg.remove()

    top_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2563EB", markersize=7.5, label="Dönem II (S2_Mekansal_D2)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#EA580C", markersize=7.5, label="Dönem I (S2_Mekansal_D1)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#111827", markersize=6.8, label="Alt Grup Ortalaması"),
    ]
    fig.legend(
        handles=top_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=9.2,
    )

    # Alt satır: D2 içindeki ilk 2 çeşidin lokasyon bazlı spektral eğrileri (dinamik lokasyon sayısı)
    wv = corr_df_s2_d2.index.to_numpy()
    loc_colors = {
        "kemalpasa": "#DC2626",
        "enstitu": "#1D4ED8",
        "bozcaada": "#059669",
        "geyikli": "#D97706",
        "balikesir": "#7C3AED",
        "bursa": "#0891B2",
    }

    d2_cultivars = list(s2_d2.summary_df["cesit"].tolist())[:2]
    bottom_specs = [gs[1, 0:4], gs[1, 4:8]]
    panel_letters = ["(e)", "(f)"]

    for panel_idx, cultivar_key in enumerate(d2_cultivars):
        ax = fig.add_subplot(bottom_specs[panel_idx])
        _shade_water_vapor(ax, add_legend_label=(panel_idx == 0))
        sub_cols = [c for c in corr_df_s2_d2.columns if parse_sample_column(c).cultivar == cultivar_key]
        cv_label = parse_sample_column(sub_cols[0]).cultivar_label if sub_cols else cultivar_key.title()
        for col in sub_cols:
            meta = parse_sample_column(col)
            ax.plot(
                wv,
                corr_df_s2_d2[col].to_numpy(),
                lw=1.65,
                color=loc_colors.get(meta.location, "#334155"),
                label=meta.location_label,
                zorder=3,
            )
        ax.set_xlim(350, 2500)
        ax.set_xlabel("Dalga Boyu (nm)")
        ax.set_ylabel("Reflektans (0–1)")
        ax.set_title(
            f"{panel_letters[panel_idx]} {cv_label} Lokasyon Spektrumları (Dönem II, {len(sub_cols)} Lokasyon)",
            fontsize=10.8,
            pad=8,
        )
        _clean_axes(ax)
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.6)

    fig.subplots_adjust(top=0.875)
    fig.suptitle("Senaryo 2: Çeşit İçi Mekânsal Tutarlılık Analizi (Dönem II ve Dönem I)", y=0.985)
    fig.savefig(out_file, dpi=DPI_PUBLICATION, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_s3_temporal_shift(
    s3: Scenario3Result,
    corr_df_s3: pd.DataFrame,
    output_path: str | Path,
    include_stat_tests: bool = False,
) -> Path:
    """Senaryo 3: Dönem I vs Dönem II zamansal spektral kayma özeti ve eğri karşılaştırması."""
    _configure_style()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    df_s3 = s3.full_df.copy()
    wv = corr_df_s3.index.to_numpy()
    labels = df_s3["cift_etiket"].tolist()
    n_pairs = len(labels)
    y_pos = np.arange(n_pairs)
    n_curve_rows = max(1, math.ceil(n_pairs / 3))
    total_rows = 1 + n_curve_rows
    fig_height = 8.8 if n_curve_rows == 1 else 4.2 * total_rows

    fig = plt.figure(figsize=(20.5, fig_height))
    height_ratios = [1.0] + [1.05] * n_curve_rows
    gs = fig.add_gridspec(total_rows, 1, height_ratios=height_ratios, hspace=0.48)

    # Wilcoxon p-değerleri spektral eğri panellerindeki bilgi kutularında gösterilir.
    show_exploratory_p = include_stat_tests and ("p_fdr" in df_s3.columns)
    bar_colors = ["#1D4ED8"] * n_pairs

    bar_specs = [
        ("sam_deg", "SAM (Derece, °)", "(a) Zamansal SAM Kayması", "{:.2f}°"),
        ("medyan_mutlak_fark", "Medyan |ΔR| (Reflektans)", "(b) Zamansal Medyan |ΔR|", "{:.4f}"),
        ("sid", "SID (Simetrik KL Iraksaması)", "(c) Zamansal SID Karşılaştırması", "{:.5f}"),
        ("scm", "SCM (Pearson r)", "(d) Zamansal SCM Korelasyonu", "{:.4f}"),
    ]
    bar_grid = gs[0].subgridspec(1, len(bar_specs), wspace=0.28)

    for col_idx, (col_name, x_label, title, fmt_str) in enumerate(bar_specs):
        ax = fig.add_subplot(bar_grid[0, col_idx])
        vals = df_s3[col_name].to_numpy(dtype=np.float64)
        bars = ax.barh(y_pos, vals, color=bar_colors, edgecolor="#1E293B", linewidth=0.7, height=0.58)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels if col_idx == 0 else [""] * n_pairs, fontsize=9.2)
        ax.invert_yaxis()
        ax.set_xlabel(x_label)
        ax.set_title(title, pad=8)
        _clean_axes(ax)

        if col_name == "scm":
            min_scm = float(np.min(vals))
            span = max(1.0 - min_scm, 0.01)
            left_lim = max(0.0, min_scm - span * 0.25) if min_scm < 0.90 else max(0.90, min_scm - span * 0.35)
            right_lim = 1.0 + (1.0 - left_lim) * 0.38
            ax.set_xlim(left_lim, right_lim)
            pad = (right_lim - left_lim) * 0.02
        else:
            max_v = max(float(np.max(vals)), 1e-4)
            ax.set_xlim(0.0, max_v * 1.38)
            pad = max_v * 0.025

        for bar, val in zip(bars, vals):
            ax.text(
                val + pad,
                bar.get_y() + bar.get_height() / 2.0,
                fmt_str.format(val),
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="normal",
                color="#0F172A",
            )

    # Üst lejand (yalnızca dönem eğrileri ve su buharı bandı)
    combined_handles = [
        plt.Line2D([0], [0], color="#EA580C", lw=1.8, ls="--", label="Dönem I (d1)"),
        plt.Line2D([0], [0], color="#1D4ED8", lw=1.8, ls="-", label="Dönem II (d2)"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#E2E8F0", edgecolor="#CBD5E1", label="Su Buharı Bandı (NaN)"),
    ]
    legend_y = 0.935 if n_curve_rows == 1 else 0.948
    fig.legend(
        handles=combined_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=len(combined_handles),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.8,
    )

    # Alt eğri ızgarası: Her lokasyon-çeşit çifti için Dönem I vs Dönem II spektral eğrileri
    curve_grid = gs[1:].subgridspec(n_curve_rows, 3, hspace=0.48, wspace=0.28)
    for idx, row in df_s3.iterrows():
        r_idx, c_idx = divmod(idx, 3)
        ax = fig.add_subplot(curve_grid[r_idx, c_idx])
        _shade_water_vapor(ax, add_legend_label=False)

        col_d1 = str(row["ornek_a"])
        col_d2 = str(row["ornek_b"])
        ax.plot(wv, corr_df_s3[col_d1].to_numpy(), color="#EA580C", lw=1.55, ls="--", zorder=3)
        ax.plot(wv, corr_df_s3[col_d2].to_numpy(), color="#1D4ED8", lw=1.65, ls="-", zorder=4)

        annot = (
            f"SAM: {row['sam_deg']:.2f}° | Med|ΔR|: {row['medyan_mutlak_fark']:.4f}\n"
            f"SID: {row['sid']:.4f} | SCM: {row['scm']:.4f}"
        )
        if show_exploratory_p:
            p_txt = f"{row['p_fdr']:.2e}" if row["p_fdr"] < 0.001 else f"{row['p_fdr']:.3f}"
            annot += f"\nWilcoxon p_fdr (keşifsel): {p_txt}"
        ax.text(
            0.97,
            0.95,
            annot,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.8,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFFFF", edgecolor="#94A3B8", alpha=0.94),
        )
        ax.set_xlim(350, 2500)
        ymax = max(float(np.nanmax(corr_df_s3[col_d1])), float(np.nanmax(corr_df_s3[col_d2])))
        # Üç satırlı Wilcoxon kutusu spektral eğrinin tepesini örtmesin.
        ax.set_ylim(0.0, ymax * (1.4 if show_exploratory_p else 1.18))
        ax.set_title(str(row["cift_etiket"]), fontsize=10.5, pad=6)
        if r_idx == n_curve_rows - 1:
            ax.set_xlabel("Dalga Boyu (nm)")
        if c_idx == 0:
            ax.set_ylabel("Reflektans (0–1)")
        _clean_axes(ax)

    top_margin = 0.855 if n_curve_rows == 1 else 0.885
    fig.subplots_adjust(top=top_margin)
    fig.suptitle(
        f"Senaryo 3: Dönem I → Dönem II Zamansal Spektral Kayma Analizi ({n_pairs} Eşleştirilmiş Çift)",
        y=0.985,
    )
    fig.savefig(out_file, dpi=DPI_PUBLICATION, bbox_inches="tight")
    plt.close(fig)
    return out_file


def _collect_all_scenario_pairs(
    s1: Scenario1Result,
    s2_d2: Scenario2Result,
    s2_d1: Scenario2Result,
    s3: Scenario3Result,
) -> pd.DataFrame:
    """Tüm senaryoların tam spektrum ikili sonuçlarını ortak görselleştirme tablosunda toplar."""
    frames: list[pd.DataFrame] = []

    f1 = s1.full_df.copy()
    f1["kisa_etiket"] = f1["cesit_a_etiket"] + " – " + f1["cesit_b_etiket"]
    f1["senaryo_etiket"] = "S1 (Çeşitler Arası)"
    f1["kaynak_sekme"] = "S1_Cesitler_Arasi"
    frames.append(f1)

    for res, lbl, sheet in (
        (s2_d2, "S2 (Mekânsal D2)", "S2_Mekansal_D2"),
        (s2_d1, "S2 (Mekânsal D1)", "S2_Mekansal_D1"),
    ):
        f2 = res.full_df.copy()
        f2["kisa_etiket"] = (
            f2["cesit_etiket"] + ": " + f2["lokasyon_a_etiket"] + "–" + f2["lokasyon_b_etiket"]
        )
        f2["senaryo_etiket"] = lbl
        f2["kaynak_sekme"] = sheet
        frames.append(f2)

    f3 = s3.full_df.copy()
    f3["kisa_etiket"] = f3["cift_etiket"] + " (d1–d2)"
    f3["senaryo_etiket"] = "S3 (Zamansal)"
    f3["kaynak_sekme"] = "S3_Zamansal"
    frames.append(f3)

    keep_cols = [
        "senaryo",
        "senaryo_etiket",
        "kaynak_sekme",
        "ornek_a",
        "ornek_b",
        "kisa_etiket",
        "sam_deg",
        "sid",
        "scm",
        "p_raw",
        "p_fdr",
        "anlamli_fdr_005",
        "cdf_ks_stat",
        "cdf_ks_max_wv_nm",
        "cdf_cvm_stat",
        "ks_norm_p_fdr",
        "ks_anlamli_fdr_005",
        "cvm_norm_p_fdr",
        "cvm_anlamli_fdr_005",
        "medyan_mutlak_fark",
        "medyan_goreli_fark",
        "tost_genlik_p",
        "esdeger_genlik_005",
        "tost_sekil_p",
        "esdeger_sekil_005",
    ]
    return pd.concat([f[keep_cols] for f in frames], ignore_index=True)


def _compute_cdf_on_grid(
    wv: np.ndarray,
    vec: np.ndarray,
    eps: float = DEFAULT_SID_EPS,
) -> np.ndarray:
    """Dalga boyu ızgarasında su buharı NaN boşluklarını koruyarak kümülatif enerji dağılımı P(λ) üretir."""
    out = np.full(wv.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(vec)
    p = np.clip(vec[valid], eps, None)
    p = p / np.sum(p)
    out[valid] = np.cumsum(p)
    return out


def plot_cumulative_spectrum_cvm_ks(
    corr_sheets: Mapping[str, pd.DataFrame],
    s1: Scenario1Result,
    s2_d2: Scenario2Result,
    s2_d1: Scenario2Result,
    s3: Scenario3Result,
    output_path: str | Path,
) -> Path:
    """8. Kümülatif normalize spektrum P(λ), kesişen eğri ayrışması ve CvM/K-S özet grafiği."""
    _configure_style()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    all_pairs = _collect_all_scenario_pairs(s1, s2_d2, s2_d1, s3)

    # Kesişen eğri / Wilcoxon paradoksu çiftlerini tespit et:
    # Wilcoxon anlamsız (p_fdr >= 0.05), fakat K-S veya CvM anlamlı (p_fdr < 0.05)
    paradox_mask = (~all_pairs["anlamli_fdr_005"]) & (
        all_pairs["ks_anlamli_fdr_005"] | all_pairs["cvm_anlamli_fdr_005"]
    )
    both_sig_mask = all_pairs["anlamli_fdr_005"] & (
        all_pairs["ks_anlamli_fdr_005"] | all_pairs["cvm_anlamli_fdr_005"]
    )
    wilcoxon_only_mask = all_pairs["anlamli_fdr_005"] & (
        (~all_pairs["ks_anlamli_fdr_005"]) & (~all_pairs["cvm_anlamli_fdr_005"])
    )
    neither_sig_mask = (~all_pairs["anlamli_fdr_005"]) & (
        (~all_pairs["ks_anlamli_fdr_005"]) & (~all_pairs["cvm_anlamli_fdr_005"])
    )

    # Odak çifti seç: öncelik en yüksek CDF-KS değerine sahip Wilcoxon-paradoksu çifti (varsa ref öncelikli)
    if paradox_mask.any():
        cand = all_pairs[paradox_mask].copy()
        cand["_is_ref"] = cand["ornek_a"].str.contains("_ref_") | cand["ornek_b"].str.contains("_ref_")
        focal = cand.sort_values(
            by=["_is_ref", "cdf_ks_stat", "sam_deg"], ascending=[False, False, False]
        ).iloc[0]
        focal_subtitle = "Keşifsel: Wilcoxon p_fdr ≥ 0.05, K–S / CvM p_fdr < 0.05"
    else:
        focal = all_pairs.sort_values(by="cdf_ks_stat", ascending=False).iloc[0]
        focal_subtitle = "En Yüksek Kümülatif Ayrışma Çifti"

    df_focal = corr_sheets[str(focal["kaynak_sekme"])]
    wv = df_focal.index.to_numpy(dtype=np.float64)
    col_a, col_b = str(focal["ornek_a"]), str(focal["ornek_b"])
    meta_a, meta_b = parse_sample_column(col_a), parse_sample_column(col_b)
    cdf_a = _compute_cdf_on_grid(wv, df_focal[col_a].to_numpy(dtype=np.float64))
    cdf_b = _compute_cdf_on_grid(wv, df_focal[col_b].to_numpy(dtype=np.float64))
    cdf_diff = np.abs(cdf_a - cdf_b)

    max_wv = int(focal["cdf_ks_max_wv_nm"])
    max_idx = int(np.where(wv == max_wv)[0][0])

    fig = plt.figure(figsize=(15.5, 10.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.24)

    # Panel (a): Kümülatif normalize spektrum P(λ)
    ax0 = fig.add_subplot(gs[0, 0])
    _shade_water_vapor(ax0, add_legend_label=True)
    lbl_a = f"{meta_a.location_label} - {meta_a.cultivar_label} ({meta_a.period})"
    lbl_b = f"{meta_b.location_label} - {meta_b.cultivar_label} ({meta_b.period})"
    ax0.plot(wv, cdf_a, color="#1D4ED8", lw=2.0, label=lbl_a, zorder=3)
    ax0.plot(wv, cdf_b, color="#DC2626", lw=2.0, ls="--", label=lbl_b, zorder=4)
    ax0.axvline(
        max_wv,
        color="#D97706",
        lw=1.4,
        ls=":",
        label=f"Maks. Ayrışma λ = {max_wv} nm",
        zorder=2,
    )
    ax0.annotate(
        "",
        xy=(max_wv, cdf_a[max_idx]),
        xytext=(max_wv, cdf_b[max_idx]),
        arrowprops=dict(arrowstyle="<->", color="#111827", lw=1.6),
        zorder=6,
    )
    p_w_txt = f"{focal['p_fdr']:.3f}" if focal["p_fdr"] >= 0.001 else f"{focal['p_fdr']:.2e}"
    p_ks_txt = f"{focal['ks_norm_p_fdr']:.2e}" if focal["ks_norm_p_fdr"] < 0.001 else f"{focal['ks_norm_p_fdr']:.3f}"
    p_cvm_txt = f"{focal['cvm_norm_p_fdr']:.2e}" if focal["cvm_norm_p_fdr"] < 0.001 else f"{focal['cvm_norm_p_fdr']:.3f}"
    info_box = (
        f"CDF-KS (D) : {focal['cdf_ks_stat']:.4f} @ {max_wv} nm\n"
        f"CDF-CvM    : {focal['cdf_cvm_stat']:.2e}\n"
        f"SAM        : {focal['sam_deg']:.2f}°\n"
        f"Wilcoxon p : {p_w_txt}\n"
        f"K-S p_fdr  : {p_ks_txt}\n"
        f"CvM p_fdr  : {p_cvm_txt}"
    )
    ax0.text(
        0.97,
        0.05,
        info_box,
        transform=ax0.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFFBEB", edgecolor="#D97706", alpha=0.95),
    )
    ax0.set_xlim(350, 2500)
    ax0.set_ylim(0.0, 1.04)
    ax0.set_xlabel("Dalga Boyu (nm)")
    ax0.set_ylabel("Kümülatif Normalize Enerji P(λ)")
    ax0.set_title(f"(a) Kümülatif Spektrum P(λ): {focal['kisa_etiket']}\n[{focal_subtitle}]", fontsize=10.6)
    _clean_axes(ax0)
    ax0.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

    # Panel (b): Noktasal kümülatif enerji farkı |P_a(λ) - P_b(λ)| karşılaştırması
    ax1 = fig.add_subplot(gs[0, 1])
    _shade_water_vapor(ax1, add_legend_label=False)
    ax1.plot(
        wv,
        cdf_diff,
        color="#DC2626",
        lw=2.1,
        label=f"Odak Çift: {focal['kisa_etiket']} (D={focal['cdf_ks_stat']:.4f})",
        zorder=4,
    )
    ax1.axvline(max_wv, color="#D97706", lw=1.4, ls=":", zorder=2)
    ax1.scatter([max_wv], [cdf_diff[max_idx]], color="#DC2626", edgecolor="#111827", s=58, zorder=6)

    # Karşılaştırma için S1'den en yüksek ve en düşük (ölçekli/benzer) birer örnek eğri ekle
    s1_only = all_pairs[all_pairs["senaryo"] == "S1_Cesitler_Arasi"]
    ref_candidates = s1_only[
        (s1_only["ornek_a"] != col_a) | (s1_only["ornek_b"] != col_b)
    ]
    if not ref_candidates.empty:
        max_row = ref_candidates.sort_values("cdf_ks_stat", ascending=False).iloc[0]
        min_row = ref_candidates.sort_values("cdf_ks_stat", ascending=True).iloc[0]
        df_s1 = corr_sheets["S1_Cesitler_Arasi"]
        for comp_row, color, ls, tag in (
            (max_row, "#1E3A8A", "-.", "En Yüksek Ayrışma"),
            (min_row, "#059669", "--", "En Benzer / Ölçekli"),
        ):
            ca = _compute_cdf_on_grid(wv, df_s1[str(comp_row["ornek_a"])].to_numpy(dtype=np.float64))
            cb = _compute_cdf_on_grid(wv, df_s1[str(comp_row["ornek_b"])].to_numpy(dtype=np.float64))
            ax1.plot(
                wv,
                np.abs(ca - cb),
                color=color,
                lw=1.55,
                ls=ls,
                label=f"{tag}: {comp_row['kisa_etiket']} (D={comp_row['cdf_ks_stat']:.4f})",
                zorder=3,
            )

    ax1.set_xlim(350, 2500)
    cur_ymax = ax1.get_ylim()[1]
    ax1.set_ylim(0.0, cur_ymax * 1.24)
    ax1.set_xlabel("Dalga Boyu (nm)")
    ax1.set_ylabel("|P_a(λ) − P_b(λ)|")
    ax1.set_title("(b) Dalga Boyu Bazlı Kümülatif Enerji Ayrışma Profili", fontsize=10.8)
    _clean_axes(ax1)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0)

    # Panel (c): Tüm senaryolar genelinde SAM (°) vs CDF-KS (D) keşifsel bant-bazlı tanı diyagramı
    ax2 = fig.add_subplot(gs[1, :])
    groups_plot = [
        (neither_sig_mask, "#059669", "s", 62, "Keşifsel: Wilcoxon ve K–S/CvM p_fdr ≥ 0.05"),
        (wilcoxon_only_mask, "#EA580C", "^", 72, "Keşifsel: Yalnızca Wilcoxon p_fdr < 0.05"),
        (both_sig_mask, "#2563EB", "o", 56, "Keşifsel: Hem Wilcoxon Hem K–S/CvM p_fdr < 0.05"),
        (paradox_mask, "#DC2626", "*", 180, "Keşifsel: Wilcoxon p_fdr ≥ 0.05, K–S/CvM p_fdr < 0.05"),
    ]
    for mask, color, marker, sz, lbl in groups_plot:
        sub = all_pairs[mask]
        if sub.empty:
            continue
        ax2.scatter(
            sub["sam_deg"],
            sub["cdf_ks_stat"],
            c=color,
            marker=marker,
            s=sz,
            alpha=0.90,
            edgecolors="#111827",
            linewidths=0.75,
            label=f"{lbl} (n={len(sub)})",
            zorder=5 if marker == "*" else 4,
        )

    # En önemli kesişen eğri çiftlerinden en fazla 4 tanesini çakışmadan etiketle
    if paradox_mask.any():
        annotated_coords: list[tuple[float, float]] = []
        paradox_df = all_pairs[paradox_mask].sort_values("cdf_ks_stat", ascending=False)
        for _, prow in paradox_df.iterrows():
            px, py = float(prow["sam_deg"]), float(prow["cdf_ks_stat"])
            # Aynı/çok yakın koordinatları üst üste etiketleme
            if any(abs(px - ax_x) < 0.8 and abs(py - ax_y) < 0.015 for ax_x, ax_y in annotated_coords):
                continue
            annotated_coords.append((px, py))
            ax2.annotate(
                f"{prow['kisa_etiket']}\n(λ={int(prow['cdf_ks_max_wv_nm'])} nm)",
                xy=(px, py),
                xytext=(14, 14 if len(annotated_coords) % 2 == 1 else -24),
                textcoords="offset points",
                fontsize=8.1,
                fontweight="bold",
                color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#DC2626", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.0),
                zorder=7,
            )
            if len(annotated_coords) >= 4:
                break

    ax2.set_xlabel("SAM (Derece, °)")
    ax2.set_ylabel("Kümülatif Spektral KS İstatistiği (D)")
    ax2.set_title(
        "(c) Keşifsel Bant-Bazlı Karşılaştırma: SAM (°) vs Kümülatif KS (D) — Bağımlı Bantlar",
        fontsize=10.8,
    )
    _clean_axes(ax2)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.4)

    fig.suptitle(
        "Kümülatif Spektrum (CDF) ve Keşifsel Bant-Bazlı CvM / K–S Analizi (Bağımlı Dalga Boyları)",
        y=0.985,
    )
    fig.savefig(out_file, dpi=DPI_PUBLICATION, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_tost_equivalence_summary(
    s1: Scenario1Result,
    s2_d2: Scenario2Result,
    s2_d1: Scenario2Result,
    s3: Scenario3Result,
    tost_config: TostConfig | None,
    output_path: str | Path,
) -> Path:
    """9. TOST eşdeğerlik özeti: SAM (°) vs Medyan Mutlak/Göreli Fark ve senaryo dağılımı."""
    _configure_style()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    tost_cfg = tost_config or TostConfig()
    all_pairs = _collect_all_scenario_pairs(s1, s2_d2, s2_d1, s3)

    def _classify_tost(row: pd.Series) -> str:
        g = bool(row["esdeger_genlik_005"])
        s = bool(row["esdeger_sekil_005"])
        if g and s:
            return "Genlik ve Şekil Eşdeğer"
        if (not g) and s:
            return "Yalnızca Şekil Eşdeğer"
        if g and (not s):
            return "Yalnızca Genlik Eşdeğer"
        return "Eşdeğer Değil (Farklı)"

    all_pairs["tost_sinif"] = all_pairs.apply(_classify_tost, axis=1)

    class_order = [
        "Genlik ve Şekil Eşdeğer",
        "Yalnızca Şekil Eşdeğer",
        "Eşdeğer Değil (Farklı)",
    ]
    if (all_pairs["tost_sinif"] == "Yalnızca Genlik Eşdeğer").any():
        class_order.insert(2, "Yalnızca Genlik Eşdeğer")

    class_colors = {
        "Genlik ve Şekil Eşdeğer": "#059669",
        "Yalnızca Şekil Eşdeğer": "#2563EB",
        "Yalnızca Genlik Eşdeğer": "#D97706",
        "Eşdeğer Değil (Farklı)": "#DC2626",
    }
    scenario_markers = {
        "S1_Cesitler_Arasi": ("o", "S1 (Çeşitler Arası)"),
        "S2_Mekansal_D2": ("s", "S2 (Mekânsal D2)"),
        "S2_Mekansal_D1": ("^", "S2 (Mekânsal D1)"),
        "S3_Zamansal": ("D", "S3 (Zamansal)"),
    }

    fig = plt.figure(figsize=(15.5, 10.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 0.85], hspace=0.40, wspace=0.25)

    # Panel (a): SAM vs Medyan Mutlak Fark (Genlik Eşdeğerliği)
    # Panel (b): SAM vs Medyan Göreli Fark (Şekil Eşdeğerliği)
    scatter_specs = [
        (
            gs[0, 0],
            "medyan_mutlak_fark",
            "Medyan Mutlak Fark |a − b| (Reflektans)",
            tost_cfg.delta_abs,
            f"Genlik Toleransı (δ_abs = {tost_cfg.delta_abs:.3f})",
            "(a) SAM (°) vs Medyan Mutlak Fark (Genlik Eşdeğerliği)",
        ),
        (
            gs[0, 1],
            "medyan_goreli_fark",
            "Medyan Göreli Fark |a_norm − b_norm|",
            tost_cfg.delta_rel,
            f"Şekil Toleransı (δ_rel = {tost_cfg.delta_rel:.2f})",
            "(b) SAM (°) vs Medyan Göreli Fark (Şekil Eşdeğerliği)",
        ),
    ]

    for spec, y_col, y_label, tol_val, tol_label, title in scatter_specs:
        ax = fig.add_subplot(spec)
        ax.axhline(tol_val, color="#334155", lw=1.4, ls="--", zorder=2, label=tol_label)

        for scen_key, (marker, _) in scenario_markers.items():
            sub_s = all_pairs[all_pairs["senaryo"] == scen_key]
            for cls in class_order:
                sub = sub_s[sub_s["tost_sinif"] == cls]
                if sub.empty:
                    continue
                ax.scatter(
                    sub["sam_deg"],
                    sub[y_col],
                    c=class_colors[cls],
                    marker=marker,
                    s=66,
                    alpha=0.88,
                    edgecolors="#111827",
                    linewidths=0.65,
                    zorder=4,
                )

        ax.set_xlabel("SAM (Derece, °)")
        ax.set_ylabel(y_label)
        ax.set_title(title, fontsize=10.8, pad=8)
        ax.set_ylim(-0.005 * max(float(all_pairs[y_col].max()), tol_val), None)
        _clean_axes(ax)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)

    # Üst ortak lejand: 3 TOST sınıfı + 4 senaryo işaretçisi
    class_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=class_colors[c],
            markeredgecolor="#111827",
            markersize=8.2,
            label=f"{c} (n={int((all_pairs['tost_sinif'] == c).sum())})",
        )
        for c in class_order
    ]
    scen_handles = [
        plt.Line2D(
            [0],
            [0],
            marker=m,
            color="w",
            markerfacecolor="#64748B",
            markeredgecolor="#111827",
            markersize=7.2,
            label=lbl,
        )
        for m, lbl in scenario_markers.values()
    ]
    fig.legend(
        handles=class_handles + scen_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.946),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.4,
    )

    # Panel (c): Senaryo bazında TOST sınıf dağılımı (yatay yığılmış çubuk)
    ax2 = fig.add_subplot(gs[1, :])
    scen_keys = list(scenario_markers.keys())
    scen_labels = [scenario_markers[k][1] for k in scen_keys]
    y_pos = np.arange(len(scen_keys))
    left_pct = np.zeros(len(scen_keys), dtype=np.float64)

    for cls in class_order:
        counts = np.array(
            [
                int(((all_pairs["senaryo"] == sk) & (all_pairs["tost_sinif"] == cls)).sum())
                for sk in scen_keys
            ],
            dtype=np.float64,
        )
        totals = np.array(
            [max(int((all_pairs["senaryo"] == sk).sum()), 1) for sk in scen_keys],
            dtype=np.float64,
        )
        pcts = (counts / totals) * 100.0
        ax2.barh(
            y_pos,
            pcts,
            left=left_pct,
            height=0.56,
            color=class_colors[cls],
            edgecolor="#FFFFFF",
            linewidth=1.0,
            label=cls,
        )
        for idx_s, (cnt, pct, lft) in enumerate(zip(counts, pcts, left_pct)):
            if pct >= 8.0:
                ax2.text(
                    lft + pct / 2.0,
                    y_pos[idx_s],
                    f"{int(cnt)} ({pct:.0f}%)",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.8,
                    fontweight="bold",
                )
        left_pct += pcts

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(
        [
            f"{lbl}\n(n={int((all_pairs['senaryo'] == sk).sum())})"
            for sk, lbl in zip(scen_keys, scen_labels)
        ],
        fontsize=9.2,
    )
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Çift Oranı (%)")
    ax2.set_title(
        "(c) Senaryo Bazında Keşifsel Bant-Bazlı TOST Sınıflandırma Dağılımı",
        fontsize=10.8,
    )
    _clean_axes(ax2)

    fig.subplots_adjust(top=0.865)
    fig.suptitle(
        f"Keşifsel Bant-Bazlı TOST Özeti (δ_abs = ±{tost_cfg.delta_abs:.3f}, "
        f"δ_rel = %{tost_cfg.delta_rel * 100:g}, azami aşım = %{tost_cfg.max_exceed_frac * 100:g}, "
        f"BH-FDR α={tost_cfg.alpha:g} — Bağımlı Bantlar)",
        y=0.985,
    )
    fig.savefig(out_file, dpi=DPI_PUBLICATION, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_spectral_difference_profiles(
    corr_sheets: Mapping[str, pd.DataFrame],
    s1: Scenario1Result,
    s2_d2: Scenario2Result,
    s3: Scenario3Result,
    output_path: str | Path,
) -> Path:
    """10. Dalga boyu bazlı spektral fark grafiği: ΔR(λ) = R_a(λ) − R_b(λ) (seviye ve kesişme profili)."""
    _configure_style()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(15.5, 10.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.24)

    # Panel (a): Senaryo 1 (Çeşitler Arası) — en yakın şekil, en farklı şekil ve en yüksek seviye farkı
    ax0 = fig.add_subplot(gs[0, 0])
    df_s1 = corr_sheets["S1_Cesitler_Arasi"]
    wv = df_s1.index.to_numpy(dtype=np.float64)
    _shade_water_vapor(ax0, add_legend_label=True)
    ax0.axhline(0.0, color="#111827", lw=1.1, ls="-", alpha=0.75, zorder=2)

    s1_df = s1.full_df
    picked_s1: list[tuple[pd.Series, str, str, str]] = []
    seen_s1: set[tuple[str, str]] = set()
    for row_cand, tag, color, ls in (
        (s1_df.loc[s1_df["sam_deg"].idxmax()], "Maks. SAM", "#DC2626", "-"),
        (s1_df.loc[s1_df["medyan_mutlak_fark"].idxmax()], "Maks. Med|ΔR|", "#7C3AED", "-."),
        (s1_df.loc[s1_df["sam_deg"].idxmin()], "Min. SAM (Benzer Şekil)", "#059669", "--"),
    ):
        key = (str(row_cand["ornek_a"]), str(row_cand["ornek_b"]))
        if key not in seen_s1:
            seen_s1.add(key)
            picked_s1.append((row_cand, tag, color, ls))

    for row_cand, tag, color, ls in picked_s1:
        diff_curve = (
            df_s1[str(row_cand["ornek_a"])].to_numpy(dtype=np.float64)
            - df_s1[str(row_cand["ornek_b"])].to_numpy(dtype=np.float64)
        )
        lbl = (
            f"{tag}: {row_cand['cesit_a_etiket']} − {row_cand['cesit_b_etiket']} "
            f"(SAM={row_cand['sam_deg']:.2f}°, Med|ΔR|={row_cand['medyan_mutlak_fark']:.4f})"
        )
        ax0.plot(wv, diff_curve, color=color, lw=1.8, ls=ls, label=lbl, zorder=4)

    ax0.set_xlim(350, 2500)
    y0_min, y0_max = ax0.get_ylim()
    y0_span = max(y0_max - y0_min, 0.05)
    ax0.set_ylim(y0_min - y0_span * 0.34, y0_max + y0_span * 0.22)
    ax0.set_xlabel("Dalga Boyu (nm)")
    ax0.set_ylabel("Reflektans Farkı ΔR(λ) = R_a − R_b")
    ax0.set_title("(a) Senaryo 1 (Çeşitler Arası) — Şekil vs Seviye Fark Profilleri", fontsize=10.6)
    _clean_axes(ax0)
    _annotate_spectral_regions(ax0, y_frac=0.98)
    ax0.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.5)

    # Panel (b): Senaryo 2 (Mekânsal D2) — kesişen lokasyon çifti vs saf parlaklık ötelemesi
    ax1 = fig.add_subplot(gs[0, 1])
    df_s2 = corr_sheets["S2_Mekansal_D2"]
    _shade_water_vapor(ax1, add_legend_label=False)
    ax1.axhline(0.0, color="#111827", lw=1.1, ls="-", alpha=0.75, zorder=2)

    s2_df = s2_d2.full_df
    picked_s2: list[tuple[pd.Series, str, str, str]] = []
    seen_s2: set[tuple[str, str]] = set()

    # 1. En yüksek SAM'a sahip kesişen mekânsal çift (tamamen fiziksel: ΔR(λ) işaret değiştiriyor)
    crossing_indices: list[int] = []
    for idx_r, r_cand in s2_df.iterrows():
        diff_v = (
            df_s2[str(r_cand["ornek_a"])].to_numpy(dtype=np.float64)
            - df_s2[str(r_cand["ornek_b"])].to_numpy(dtype=np.float64)
        )
        diff_v = diff_v[np.isfinite(diff_v)]
        if np.any(diff_v > 0.01) and np.any(diff_v < -0.01):
            crossing_indices.append(int(idx_r))
    if crossing_indices:
        r_cross = s2_df.loc[crossing_indices].sort_values("sam_deg", ascending=False).iloc[0]
    else:
        r_cross = s2_df.loc[s2_df["sam_deg"].idxmax()]

    # 2. Benzer şekilli (düşük SAM < 2.5°) ama belirgin seviye farkı olan çift (parlaklık ötelemesi)
    low_sam_s2 = s2_df[s2_df["sam_deg"] < 2.5]
    r_shift = (
        low_sam_s2.sort_values("medyan_mutlak_fark", ascending=False).iloc[0]
        if not low_sam_s2.empty
        else s2_df.loc[s2_df["sam_deg"].idxmin()]
    )
    # 3. En düşük medyan fark (en yakın lokasyon çifti)
    r_close = s2_df.loc[s2_df["medyan_mutlak_fark"].idxmin()]

    for row_cand, tag, color, ls in (
        (r_cross, "Kesişen / Yüksek SAM", "#DC2626", "-"),
        (r_shift, "Seviye Kayması (Düşük SAM)", "#2563EB", "-."),
        (r_close, "En Yakın Lokasyon Çifti", "#059669", "--"),
    ):
        key = (str(row_cand["ornek_a"]), str(row_cand["ornek_b"]))
        if key not in seen_s2:
            seen_s2.add(key)
            picked_s2.append((row_cand, tag, color, ls))

    for row_cand, tag, color, ls in picked_s2:
        diff_curve = (
            df_s2[str(row_cand["ornek_a"])].to_numpy(dtype=np.float64)
            - df_s2[str(row_cand["ornek_b"])].to_numpy(dtype=np.float64)
        )
        lbl = (
            f"{tag}: {row_cand['cesit_etiket']} ({row_cand['lokasyon_a_etiket']} − {row_cand['lokasyon_b_etiket']}) "
            f"[SAM={row_cand['sam_deg']:.2f}°, Med|ΔR|={row_cand['medyan_mutlak_fark']:.4f}]"
        )
        ax1.plot(wv, diff_curve, color=color, lw=1.8, ls=ls, label=lbl, zorder=4)

    ax1.set_xlim(350, 2500)
    y1_min, y1_max = ax1.get_ylim()
    y1_span = max(y1_max - y1_min, 0.05)
    ax1.set_ylim(y1_min - y1_span * 0.36, y1_max + y1_span * 0.24)
    ax1.set_xlabel("Dalga Boyu (nm)")
    ax1.set_ylabel("Reflektans Farkı ΔR(λ) = R_a − R_b")
    ax1.set_title("(b) Senaryo 2 (Mekânsal D2) — Kesişme ve Parlaklık Ötelemesi Profilleri", fontsize=10.6)
    _clean_axes(ax1)
    _annotate_spectral_regions(ax1, y_frac=0.98)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.3)

    # Panel (c): Senaryo 3 (Zamansal) — Tüm çiftler için ΔR(λ) = Dönem II − Dönem I
    ax2 = fig.add_subplot(gs[1, :])
    df_s3 = corr_sheets["S3_Zamansal"]
    _shade_water_vapor(ax2, add_legend_label=False)
    ax2.axhline(0.0, color="#111827", lw=1.2, ls="-", alpha=0.8, zorder=2)

    s3_df = s3.full_df
    s3_palette = sns.color_palette("tab10", n_colors=max(len(s3_df), 3))
    s3_styles = ["-", "--", "-.", ":", "-", "--"]
    for idx, row in s3_df.iterrows():
        diff_t = (
            df_s3[str(row["ornek_b"])].to_numpy(dtype=np.float64)
            - df_s3[str(row["ornek_a"])].to_numpy(dtype=np.float64)
        )
        lbl = (
            f"{row['cift_etiket']} "
            f"(SAM={row['sam_deg']:.2f}°, Med|ΔR|={row['medyan_mutlak_fark']:.4f})"
        )
        ax2.plot(
            wv,
            diff_t,
            color=s3_palette[idx % len(s3_palette)],
            lw=1.85,
            ls=s3_styles[idx % len(s3_styles)],
            label=lbl,
            zorder=4,
        )

    ax2.set_xlim(350, 2500)
    y2_min, y2_max = ax2.get_ylim()
    y2_pad = max(abs(y2_min), abs(y2_max)) * 0.22
    ax2.set_ylim(y2_min - y2_pad * 0.35, y2_max + y2_pad)
    ax2.set_xlabel("Dalga Boyu (nm)")
    ax2.set_ylabel("Zamansal Fark ΔR(λ) = R(Dönem II) − R(Dönem I)")
    ax2.set_title("(c) Senaryo 3 (Zamansal): Dönem II − Dönem I Spektral Fark ve Kesişme Profilleri", fontsize=11.0)
    _clean_axes(ax2)
    _annotate_spectral_regions(ax2, y_frac=0.98)
    ax2.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.3,
        title="Zamansal Çiftler (d2 − d1)",
        title_fontsize=9.0,
    )

    fig.suptitle("Dalga Boyu Bazlı Spektral Reflektans Fark Grafiği ΔR(λ) — Seviye ve Bölgesel Ayrışma Analizi", y=0.985)
    fig.savefig(out_file, dpi=DPI_PUBLICATION, bbox_inches="tight")
    plt.close(fig)
    return out_file


def generate_all_figures(
    raw_sheets: Mapping[str, pd.DataFrame],
    corr_sheets: Mapping[str, pd.DataFrame],
    splice_val_df: pd.DataFrame | None,
    s1: Scenario1Result,
    s2_d2: Scenario2Result,
    s2_d1: Scenario2Result,
    s3: Scenario3Result,
    figures_dir: str | Path,
    tost_config: TostConfig | None = None,
    include_stat_tests: bool = False,
    spliced_sheets: Mapping[str, pd.DataFrame] | None = None,
    *,
    include_wilcoxon: bool = False,
    junction_nm: int = SPLICE_JUNCTION_NM,
) -> list[Path]:
    """İstenen tüm 300 DPI yayın kalitesindeki grafikleri üretir ve dosya yollarını döndürür.

    Eski moddan kalma grafikler temizlenirken yalnızca bu programın ürettiği bilinen
    dosya adları (`KNOWN_FIGURE_FILES`) silinir; klasördeki ilgisiz PNG'lere dokunulmaz.
    """
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splice_corr_sheets = spliced_sheets if spliced_sheets is not None else corr_sheets
    has_splice_val = (
        splice_val_df is not None
        and not splice_val_df.empty
        and "senaryo_sekmesi" in splice_val_df.columns
        and not splice_val_df[splice_val_df["senaryo_sekmesi"] == "S1_Cesitler_Arasi"].empty
    )

    generated: list[Path] = []
    if has_splice_val:
        generated.append(
            plot_splice_control(
                raw_df_s1=raw_sheets["S1_Cesitler_Arasi"],
                corr_df_s1=splice_corr_sheets["S1_Cesitler_Arasi"],
                splice_val_df=splice_val_df,
                output_path=out_dir / "01_splice_duzeltme_kontrol.png",
                sample_col="enstitu_erkence_d2",
                junction_nm=junction_nm,
            )
        )
    generated.append(
        plot_s1_spectral_curves(
            corr_df_s1=corr_sheets["S1_Cesitler_Arasi"],
            output_path=out_dir / "02_s1_spektral_egriler.png",
        )
    )
    n_s1 = len(s1.matrices["SAM_deg"])
    generated.append(
        plot_s1_heatmap(
            matrix_df=s1.matrices["SAM_deg"],
            metric_title=f"Senaryo 1: {n_s1} Çeşit / Örnek — SAM (Derece, °) Benzerlik Matrisi",
            cbar_label="SAM (Derece, °) — Düşük = Daha Benzer",
            fmt=".2f",
            cmap="YlOrRd",
            output_path=out_dir / "03_s1_isi_haritasi_sam.png",
        )
    )
    generated.append(
        plot_s1_heatmap(
            matrix_df=s1.matrices["Medyan_Mutlak_Fark"],
            metric_title=f"Senaryo 1: {n_s1} Çeşit / Örnek — Medyan Mutlak Yansıma Farkı |ΔR| Matrisi",
            cbar_label="Medyan |ΔR| (Reflektans) — Düşük = Seviye Daha Benzer",
            fmt=".4f",
            cmap="YlOrBr",
            output_path=out_dir / "04_s1_isi_haritasi_medyan_fark.png",
        )
    )
    generated.append(
        plot_s1_heatmap(
            matrix_df=s1.matrices["SID"],
            metric_title=f"Senaryo 1: {n_s1} Çeşit / Örnek — SID (Simetrik KL Iraksaması) Matrisi",
            cbar_label="SID — Düşük = Daha Benzer",
            fmt=".4f",
            cmap="YlGnBu",
            output_path=out_dir / "05_s1_isi_haritasi_sid.png",
        )
    )
    generated.append(
        plot_s1_heatmap(
            matrix_df=s1.matrices["SCM"],
            metric_title=f"Senaryo 1: {n_s1} Çeşit / Örnek — SCM (Pearson r) Korelasyon Matrisi",
            cbar_label="SCM (Pearson r) — Yüksek = Daha Benzer",
            fmt=".4f",
            cmap="viridis",
            output_path=out_dir / "06_s1_isi_haritasi_scm.png",
        )
    )
    generated.append(
        plot_s2_spatial_consistency(
            s2_d2=s2_d2,
            s2_d1=s2_d1,
            corr_df_s2_d2=corr_sheets["S2_Mekansal_D2"],
            output_path=out_dir / "07_s2_mekansal_tutarlilik.png",
        )
    )
    generated.append(
        plot_s3_temporal_shift(
            s3=s3,
            corr_df_s3=corr_sheets["S3_Zamansal"],
            output_path=out_dir / "08_s3_zamansal_kayma.png",
            include_stat_tests=include_wilcoxon or include_stat_tests,
        )
    )
    generated.append(
        plot_spectral_difference_profiles(
            corr_sheets=corr_sheets,
            s1=s1,
            s2_d2=s2_d2,
            s3=s3,
            output_path=out_dir / "09_spektral_fark_grafigi.png",
        )
    )
    if include_stat_tests:
        generated.append(
            plot_cumulative_spectrum_cvm_ks(
                corr_sheets=corr_sheets,
                s1=s1,
                s2_d2=s2_d2,
                s2_d1=s2_d1,
                s3=s3,
                output_path=out_dir / "10_kumulatif_spektrum_ve_cvm_ks.png",
            )
        )
        generated.append(
            plot_tost_equivalence_summary(
                s1=s1,
                s2_d2=s2_d2,
                s2_d1=s2_d1,
                s3=s3,
                tost_config=tost_config,
                output_path=out_dir / "11_tost_esdegerlik_ozeti.png",
            )
        )

    # Yalnızca bu programın ürettiği ve bu çalıştırmada üretilmeyen eski PNG'leri temizle
    generated_names = {p.name for p in generated}
    for stale_name in KNOWN_FIGURE_FILES - generated_names:
        stale_png = out_dir / stale_name
        if stale_png.is_file():
            stale_png.unlink()

    return generated
