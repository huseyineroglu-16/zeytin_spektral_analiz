"""Üç izole spektral benzerlik senaryosu ve alt bölge analiz motoru.

Senaryolar kesin sınırlarla izole edilmiştir:
1. S1_Cesitler_Arasi: 14 Enstitü İçi çeşidin kendi arasındaki 91 ikili çifti + 14x14 matrisler.
2. S2_Mekansal_D2 ve S2_Mekansal_D1: Yalnızca aynı çeşit içindeki farklı lokasyon çiftleri
   (D2=18 çift, D1=6 çift); farklı çeşitler asla çaprazlanmaz.
3. S3_Zamansal: Yalnızca aynı lokasyon ve aynı çeşidin _d1 ile _d2 çiftleri (6 çift).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from src.io_utils import SampleMeta, parse_sample_column
from src.metrics import (
    SPECTRAL_REGION_LABELS,
    SPECTRAL_REGIONS,
    TostConfig,
    apply_bh_fdr,
    compute_amplitude_difference_metrics,
    compute_friedman,
    compute_sam,
    compute_subregion_metrics,
)

ALPHA_FDR: float = 0.05


@dataclass
class Scenario1Result:
    """Senaryo 1 (Çeşitler Arası) analiz çıktıları."""

    full_df: pd.DataFrame
    subregions_df: pd.DataFrame
    matrices: dict[str, pd.DataFrame]
    cultivar_order: list[str]


@dataclass
class Scenario2Result:
    """Senaryo 2 (Mekânsal Tutarlılık - D2 veya D1) analiz çıktıları."""

    scenario_name: str
    period: str
    full_df: pd.DataFrame
    subregions_df: pd.DataFrame
    summary_df: pd.DataFrame


@dataclass
class Scenario3Result:
    """Senaryo 3 (Zamansal Kayma - Dönem I vs Dönem II) analiz çıktıları."""

    full_df: pd.DataFrame
    subregions_df: pd.DataFrame


def _safe_std(values: pd.Series) -> float:
    """Tek gözlemli gruplarda NaN üretmeden standart sapma döndürür."""
    if len(values) <= 1:
        return 0.0
    val = float(values.std(ddof=1))
    return 0.0 if not np.isfinite(val) else val


def _apply_region_fdr(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    p_col: str = "p_raw",
    out_col: str = "p_fdr",
) -> pd.DataFrame:
    """Belirtilen grup sütunları içinde Benjamini-Hochberg FDR uygular."""
    result = df.copy()
    result[out_col] = np.nan
    by_arg = group_cols[0] if len(group_cols) == 1 else list(group_cols)
    for _, idx in result.groupby(by=by_arg, sort=False).groups.items():
        p_vals = result.loc[idx, p_col].to_numpy(dtype=np.float64)
        result.loc[idx, out_col] = apply_bh_fdr(p_vals)
    return result


def _apply_all_fdr_columns(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    *,
    include_stat_tests: bool = True,
    tost_alpha: float = ALPHA_FDR,
) -> pd.DataFrame:
    """Wilcoxon ve etkin olan diğer testlere grup içi BH-FDR uygular."""
    result = _apply_region_fdr(df, group_cols=group_cols, p_col="p_raw", out_col="p_fdr")
    result["anlamli_fdr_005"] = result["p_fdr"] < ALPHA_FDR
    if not include_stat_tests:
        return result

    result = _apply_region_fdr(
        result, group_cols=group_cols, p_col="ks_norm_p_raw", out_col="ks_norm_p_fdr"
    )
    result = _apply_region_fdr(
        result, group_cols=group_cols, p_col="cvm_norm_p_raw", out_col="cvm_norm_p_fdr"
    )
    result["ks_anlamli_fdr_005"] = result["ks_norm_p_fdr"] < ALPHA_FDR
    result["cvm_anlamli_fdr_005"] = result["cvm_norm_p_fdr"] < ALPHA_FDR

    result = _apply_region_fdr(
        result, group_cols=group_cols, p_col="tost_genlik_p", out_col="tost_genlik_p_fdr"
    )
    result = _apply_region_fdr(
        result, group_cols=group_cols, p_col="tost_sekil_p", out_col="tost_sekil_p_fdr"
    )
    # TOST eşdeğerlik karar bayraklarını grup içi BH-FDR ile tutarlı biçimde güncelle
    result["esdeger_genlik_005"] = result["tost_genlik_p_fdr"] < tost_alpha
    result["esdeger_sekil_005"] = result["tost_sekil_p_fdr"] < tost_alpha
    return result


def _build_symmetric_matrix(
    labels: Sequence[str],
    pair_values: Mapping[tuple[str, str], float],
    diagonal_value: float,
    index_name: str = "Cesit",
) -> pd.DataFrame:
    """İkili değerlerden simetrik N×N DataFrame matrisi oluşturur."""
    n = len(labels)
    mat = np.full((n, n), diagonal_value, dtype=np.float64)
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}

    for (lbl_a, lbl_b), val in pair_values.items():
        i = label_to_idx[lbl_a]
        j = label_to_idx[lbl_b]
        mat[i, j] = float(val)
        mat[j, i] = float(val)

    df_mat = pd.DataFrame(mat, index=list(labels), columns=list(labels))
    df_mat.index.name = index_name
    return df_mat


def run_scenario_1(
    df_s1: pd.DataFrame,
    regions: Mapping[str, tuple[int, int]] = SPECTRAL_REGIONS,
    tost_config: TostConfig | None = None,
    include_stat_tests: bool = False,
    *,
    include_wilcoxon: bool = False,
) -> Scenario1Result:
    """Senaryo 1: Enstitü içi çeşitlerin kendi arasındaki tüm ikili karşılaştırmalarını çalıştırır."""
    tost_cfg = tost_config or TostConfig()
    wilcoxon_enabled = include_wilcoxon or include_stat_tests
    wavelengths = df_s1.index.to_numpy(dtype=np.float64)
    metas: dict[str, SampleMeta] = {col: parse_sample_column(col) for col in df_s1.columns}

    locations = {m.location for m in metas.values()}
    periods = {m.period for m in metas.values()}
    if len(locations) != 1 or len(periods) != 1:
        raise ValueError(
            f"Senaryo 1 tek bir lokasyon ve dönem içermelidir; bulunan lokasyon={locations}, dönem={periods}."
        )

    cultivar_labels = [metas[col].cultivar_label for col in df_s1.columns]
    if len(set(cultivar_labels)) != len(cultivar_labels):
        raise ValueError("Senaryo 1 içinde yinelenen çeşit adı tespit edildi.")

    records: list[dict[str, object]] = []
    for col_a, col_b in combinations(df_s1.columns, 2):
        meta_a, meta_b = metas[col_a], metas[col_b]
        sub_metrics = compute_subregion_metrics(
            df_s1[col_a].to_numpy(dtype=np.float64),
            df_s1[col_b].to_numpy(dtype=np.float64),
            wavelengths=wavelengths,
            regions=regions,
            delta_abs=tost_cfg.delta_abs,
            delta_rel=tost_cfg.delta_rel,
            max_exceed_frac=tost_cfg.max_exceed_frac,
            include_stat_tests=include_stat_tests,
            include_wilcoxon=wilcoxon_enabled,
            tost_alpha=tost_cfg.alpha,
        )
        for region_name, m_dict in sub_metrics.items():
            records.append(
                {
                    "senaryo": "S1_Cesitler_Arasi",
                    "alt_grup": "Enstitu_Ici_Cesitler",
                    "ornek_a": col_a,
                    "ornek_b": col_b,
                    "cesit_a": meta_a.cultivar,
                    "cesit_b": meta_b.cultivar,
                    "cesit_a_etiket": meta_a.cultivar_label,
                    "cesit_b_etiket": meta_b.cultivar_label,
                    "spektral_bolge": region_name,
                    "spektral_bolge_etiket": SPECTRAL_REGION_LABELS.get(region_name, region_name),
                    **m_dict,
                }
            )

    subregions_df = pd.DataFrame(records)
    if wilcoxon_enabled:
        subregions_df = _apply_all_fdr_columns(
            subregions_df,
            group_cols=("spektral_bolge",),
            include_stat_tests=include_stat_tests,
            tost_alpha=tost_cfg.alpha,
        )

    full_df = (
        subregions_df[subregions_df["spektral_bolge"] == "Tum_Spektrum"]
        .reset_index(drop=True)
        .copy()
    )

    sam_pairs = {
        (row["cesit_a_etiket"], row["cesit_b_etiket"]): float(row["sam_deg"])
        for _, row in full_df.iterrows()
    }
    med_diff_pairs = {
        (row["cesit_a_etiket"], row["cesit_b_etiket"]): float(row["medyan_mutlak_fark"])
        for _, row in full_df.iterrows()
    }
    sid_pairs = {
        (row["cesit_a_etiket"], row["cesit_b_etiket"]): float(row["sid"])
        for _, row in full_df.iterrows()
    }
    scm_pairs = {
        (row["cesit_a_etiket"], row["cesit_b_etiket"]): float(row["scm"])
        for _, row in full_df.iterrows()
    }
    cdf_ks_pairs = {
        (row["cesit_a_etiket"], row["cesit_b_etiket"]): float(row["cdf_ks_stat"])
        for _, row in full_df.iterrows()
    }

    matrices: dict[str, pd.DataFrame] = {
        "SAM_deg": _build_symmetric_matrix(cultivar_labels, sam_pairs, diagonal_value=0.0),
        "Medyan_Mutlak_Fark": _build_symmetric_matrix(cultivar_labels, med_diff_pairs, diagonal_value=0.0),
        "SID": _build_symmetric_matrix(cultivar_labels, sid_pairs, diagonal_value=0.0),
        "SCM": _build_symmetric_matrix(cultivar_labels, scm_pairs, diagonal_value=1.0),
        "CDF_KS": _build_symmetric_matrix(cultivar_labels, cdf_ks_pairs, diagonal_value=0.0),
    }

    if wilcoxon_enabled:
        pfdr_pairs = {
            (row["cesit_a_etiket"], row["cesit_b_etiket"]): float(row["p_fdr"])
            for _, row in full_df.iterrows()
        }
        matrices["p_fdr"] = _build_symmetric_matrix(cultivar_labels, pfdr_pairs, diagonal_value=1.0)

    if include_stat_tests:
        tost_sekil_pairs = {
            (row["cesit_a_etiket"], row["cesit_b_etiket"]): float(row["tost_sekil_p_fdr"])
            for _, row in full_df.iterrows()
        }
        matrices["TOST_Sekil"] = _build_symmetric_matrix(
            cultivar_labels, tost_sekil_pairs, diagonal_value=0.0
        )

    return Scenario1Result(
        full_df=full_df,
        subregions_df=subregions_df,
        matrices=matrices,
        cultivar_order=cultivar_labels,
    )


def run_scenario_2(
    df_s2: pd.DataFrame,
    scenario_name: str,
    expected_period: str,
    regions: Mapping[str, tuple[int, int]] = SPECTRAL_REGIONS,
    tost_config: TostConfig | None = None,
    include_stat_tests: bool = False,
    *,
    include_wilcoxon: bool = False,
) -> Scenario2Result:
    """Senaryo 2 (Mekânsal Tutarlılık): Yalnızca aynı çeşit içindeki lokasyon çiftlerini karşılaştırır."""
    tost_cfg = tost_config or TostConfig()
    wilcoxon_enabled = include_wilcoxon or include_stat_tests
    wavelengths = df_s2.index.to_numpy(dtype=np.float64)
    metas: dict[str, SampleMeta] = {col: parse_sample_column(col) for col in df_s2.columns}

    for col, meta in metas.items():
        if meta.period != expected_period:
            raise ValueError(
                f"[{scenario_name}] '{col}' sütunu '{meta.period}' dönemine ait; "
                f"beklenen izole dönem: '{expected_period}'."
            )

    cultivar_groups: dict[str, list[str]] = {}
    for col in df_s2.columns:
        cv = metas[col].cultivar
        cultivar_groups.setdefault(cv, []).append(col)

    records: list[dict[str, object]] = []
    cultivar_loc_counts: dict[str, int] = {}

    for cultivar, cols in cultivar_groups.items():
        cultivar_loc_counts[cultivar] = len(cols)
        if len(cols) < 2:
            raise ValueError(
                f"[{scenario_name}] '{cultivar}' çeşidi için en az 2 lokasyon gereklidir."
            )
        for col_a, col_b in combinations(cols, 2):
            meta_a, meta_b = metas[col_a], metas[col_b]
            if meta_a.cultivar != meta_b.cultivar:
                raise AssertionError("Senaryo 2 izolasyon ihlali: farklı çeşitler eşleştirilemez!")
            if meta_a.location == meta_b.location:
                raise ValueError(
                    f"[{scenario_name}] Aynı lokasyon kendisiyle karşılaştırılamaz: {col_a} vs {col_b}"
                )

            sub_metrics = compute_subregion_metrics(
                df_s2[col_a].to_numpy(dtype=np.float64),
                df_s2[col_b].to_numpy(dtype=np.float64),
                wavelengths=wavelengths,
                regions=regions,
                delta_abs=tost_cfg.delta_abs,
                delta_rel=tost_cfg.delta_rel,
                max_exceed_frac=tost_cfg.max_exceed_frac,
                include_stat_tests=include_stat_tests,
                include_wilcoxon=wilcoxon_enabled,
                tost_alpha=tost_cfg.alpha,
            )
            for region_name, m_dict in sub_metrics.items():
                records.append(
                    {
                        "senaryo": scenario_name,
                        "donem": expected_period,
                        "alt_grup": cultivar,
                        "cesit": cultivar,
                        "cesit_etiket": meta_a.cultivar_label,
                        "ornek_a": col_a,
                        "ornek_b": col_b,
                        "lokasyon_a": meta_a.location,
                        "lokasyon_b": meta_b.location,
                        "lokasyon_a_etiket": meta_a.location_label,
                        "lokasyon_b_etiket": meta_b.location_label,
                        "spektral_bolge": region_name,
                        "spektral_bolge_etiket": SPECTRAL_REGION_LABELS.get(region_name, region_name),
                        **m_dict,
                    }
                )

    subregions_df = pd.DataFrame(records)
    if wilcoxon_enabled:
        subregions_df = _apply_all_fdr_columns(
            subregions_df,
            group_cols=("spektral_bolge", "cesit"),
            include_stat_tests=include_stat_tests,
            tost_alpha=tost_cfg.alpha,
        )
        subregions_df = _apply_region_fdr(
            subregions_df, group_cols=("spektral_bolge",), p_col="p_raw", out_col="p_fdr_senaryo"
        )

    full_df = (
        subregions_df[subregions_df["spektral_bolge"] == "Tum_Spektrum"]
        .reset_index(drop=True)
        .copy()
    )

    summary_rows: list[dict[str, object]] = []
    for cultivar, grp in full_df.groupby("cesit", sort=False):
        row_dict: dict[str, object] = {
            "senaryo": scenario_name,
            "donem": expected_period,
            "cesit": cultivar,
            "cesit_etiket": grp["cesit_etiket"].iloc[0],
            "lokasyon_sayisi": cultivar_loc_counts[cultivar],
            "cift_sayisi": int(len(grp)),
            "sam_deg_ort": float(grp["sam_deg"].mean()),
            "sam_deg_ss": _safe_std(grp["sam_deg"]),
            "sam_deg_min": float(grp["sam_deg"].min()),
            "sam_deg_maks": float(grp["sam_deg"].max()),
            "medyan_mutlak_fark_ort": float(grp["medyan_mutlak_fark"].mean()),
            "medyan_mutlak_fark_ss": _safe_std(grp["medyan_mutlak_fark"]),
            "medyan_mutlak_fark_min": float(grp["medyan_mutlak_fark"].min()),
            "medyan_mutlak_fark_maks": float(grp["medyan_mutlak_fark"].max()),
            "sid_ort": float(grp["sid"].mean()),
            "sid_ss": _safe_std(grp["sid"]),
            "sid_min": float(grp["sid"].min()),
            "sid_maks": float(grp["sid"].max()),
            "scm_ort": float(grp["scm"].mean()),
            "scm_ss": _safe_std(grp["scm"]),
            "scm_min": float(grp["scm"].min()),
            "scm_maks": float(grp["scm"].max()),
            "cdf_ks_ort": float(grp["cdf_ks_stat"].mean()),
        }
        if wilcoxon_enabled:
            row_dict["anlamli_cift_sayisi"] = int(grp["anlamli_fdr_005"].sum())
        if include_stat_tests:
            row_dict.update(
                {
                    "ks_anlamli_cift_sayisi": int(grp["ks_anlamli_fdr_005"].sum()),
                    "cvm_anlamli_cift_sayisi": int(grp["cvm_anlamli_fdr_005"].sum()),
                    "esdeger_genlik_sayisi": int(grp["esdeger_genlik_005"].sum()),
                    "esdeger_sekil_sayisi": int(grp["esdeger_sekil_005"].sum()),
                }
            )
        summary_rows.append(row_dict)

    summary_df = pd.DataFrame(summary_rows)
    return Scenario2Result(
        scenario_name=scenario_name,
        period=expected_period,
        full_df=full_df,
        subregions_df=subregions_df,
        summary_df=summary_df,
    )


def run_scenario_3(
    df_s3: pd.DataFrame,
    regions: Mapping[str, tuple[int, int]] = SPECTRAL_REGIONS,
    tost_config: TostConfig | None = None,
    include_stat_tests: bool = False,
    *,
    include_wilcoxon: bool = False,
) -> Scenario3Result:
    """Senaryo 3 (Zamansal Kayma): Yalnızca aynı lokasyon ve çeşidin _d1 ile _d2 sütunlarını eşleştirir."""
    tost_cfg = tost_config or TostConfig()
    wilcoxon_enabled = include_wilcoxon or include_stat_tests
    wavelengths = df_s3.index.to_numpy(dtype=np.float64)
    metas: dict[str, SampleMeta] = {col: parse_sample_column(col) for col in df_s3.columns}

    grouped: dict[str, dict[str, str]] = {}
    for col in df_s3.columns:
        meta = metas[col]
        bucket = grouped.setdefault(meta.pair_key, {})
        if meta.period in bucket:
            raise ValueError(
                f"[S3_Zamansal] '{meta.pair_key}' için yinelenen '{meta.period}' sütunu: {col}"
            )
        bucket[meta.period] = col

    records: list[dict[str, object]] = []
    for pair_key, period_cols in grouped.items():
        if set(period_cols.keys()) != {"d1", "d2"}:
            raise ValueError(
                f"[S3_Zamansal] '{pair_key}' için d1 ve d2 eşleşmesi eksik: {period_cols}"
            )
        col_d1 = period_cols["d1"]
        col_d2 = period_cols["d2"]
        meta_d1 = metas[col_d1]
        meta_d2 = metas[col_d2]
        if meta_d1.location != meta_d2.location or meta_d1.cultivar != meta_d2.cultivar:
            raise AssertionError("Senaryo 3 izolasyon ihlali: lokasyon/çeşit eşleşmiyor!")

        sub_metrics = compute_subregion_metrics(
            df_s3[col_d1].to_numpy(dtype=np.float64),
            df_s3[col_d2].to_numpy(dtype=np.float64),
            wavelengths=wavelengths,
            regions=regions,
            delta_abs=tost_cfg.delta_abs,
            delta_rel=tost_cfg.delta_rel,
            max_exceed_frac=tost_cfg.max_exceed_frac,
            include_stat_tests=include_stat_tests,
            include_wilcoxon=wilcoxon_enabled,
            tost_alpha=tost_cfg.alpha,
        )
        for region_name, m_dict in sub_metrics.items():
            records.append(
                {
                    "senaryo": "S3_Zamansal",
                    "alt_grup": "Donem1_vs_Donem2",
                    "lokasyon": meta_d1.location,
                    "cesit": meta_d1.cultivar,
                    "lokasyon_etiket": meta_d1.location_label,
                    "cesit_etiket": meta_d1.cultivar_label,
                    "cift_etiket": meta_d1.location_cultivar_label,
                    "ornek_a": col_d1,
                    "ornek_b": col_d2,
                    "spektral_bolge": region_name,
                    "spektral_bolge_etiket": SPECTRAL_REGION_LABELS.get(region_name, region_name),
                    **m_dict,
                }
            )

    subregions_df = pd.DataFrame(records)
    if wilcoxon_enabled:
        subregions_df = _apply_all_fdr_columns(
            subregions_df,
            group_cols=("spektral_bolge",),
            include_stat_tests=include_stat_tests,
            tost_alpha=tost_cfg.alpha,
        )

    full_df = (
        subregions_df[subregions_df["spektral_bolge"] == "Tum_Spektrum"]
        .reset_index(drop=True)
        .copy()
    )

    return Scenario3Result(full_df=full_df, subregions_df=subregions_df)


def run_friedman_tests(
    df_s1: pd.DataFrame,
    df_s2_d2: pd.DataFrame,
    df_s2_d1: pd.DataFrame,
    regions: Mapping[str, tuple[int, int]] = SPECTRAL_REGIONS,
) -> pd.DataFrame:
    """S1 ve S2 (D2, D1) içindeki çoklu gruplar için tüm spektrum ve 5 alt bölgede Friedman ön testi uygular."""
    rows: list[dict[str, object]] = []

    def _evaluate_group(
        senaryo: str,
        alt_grup: str,
        alt_grup_etiket: str,
        df: pd.DataFrame,
        cols: Sequence[str],
    ) -> None:
        wv = df.index.to_numpy(dtype=np.float64)
        vecs = [df[c].to_numpy(dtype=np.float64) for c in cols]
        for region_name, band_range in regions.items():
            f_res = compute_friedman(vecs, wavelengths=wv, band_range=band_range)
            rows.append(
                {
                    "senaryo": senaryo,
                    "alt_grup": alt_grup,
                    "alt_grup_etiket": alt_grup_etiket,
                    "spektral_bolge": region_name,
                    "spektral_bolge_etiket": SPECTRAL_REGION_LABELS.get(region_name, region_name),
                    **f_res,
                }
            )

    # 1. Senaryo 1: tüm çeşitler bir bütün olarak
    _evaluate_group(
        senaryo="S1_Cesitler_Arasi",
        alt_grup="Enstitu_Ici_Cesitler",
        alt_grup_etiket="Enstitü İçi Çeşitler",
        df=df_s1,
        cols=list(df_s1.columns),
    )

    # 2. Senaryo 2 (D2 ve D1): çeşit alt grupları (k >= 3 uygulanır, k < 3 atlanır)
    for senaryo_name, df_s2 in (("S2_Mekansal_D2", df_s2_d2), ("S2_Mekansal_D1", df_s2_d1)):
        metas = {col: parse_sample_column(col) for col in df_s2.columns}
        groups: dict[str, list[str]] = {}
        for col in df_s2.columns:
            groups.setdefault(metas[col].cultivar, []).append(col)
        for cultivar, cols in groups.items():
            label = metas[cols[0]].cultivar_label
            _evaluate_group(
                senaryo=senaryo_name,
                alt_grup=cultivar,
                alt_grup_etiket=label,
                df=df_s2,
                cols=cols,
            )

    return pd.DataFrame(rows)


def build_raw_vs_splice_sam_table(
    raw_sheets: Mapping[str, pd.DataFrame],
    corr_sheets: Mapping[str, pd.DataFrame],
    s1: Scenario1Result,
    s2_d2: Scenario2Result,
    s2_d1: Scenario2Result,
    s3: Scenario3Result,
) -> pd.DataFrame:
    """Tüm senaryo çiftleri için ham vs yalnızca splice-düzeltilmiş SAM ve Medyan |ΔR| tablosu.

    Not: `corr_sheets` parametresine Savitzky-Golay öncesi (yalnızca splice uygulanmış)
    ara çıktı verilmelidir; böylece splice etkisi yumuşatma etkisinden tam izole ölçülür.
    """
    rows: list[dict[str, object]] = []
    full_range = SPECTRAL_REGIONS["Tum_Spektrum"]

    scenario_sources = (
        ("S1_Cesitler_Arasi", s1.full_df),
        ("S2_Mekansal_D2", s2_d2.full_df),
        ("S2_Mekansal_D1", s2_d1.full_df),
        ("S3_Zamansal", s3.full_df),
    )

    for sheet_name, df_pairs in scenario_sources:
        df_raw = raw_sheets[sheet_name]
        df_corr = corr_sheets[sheet_name]
        wv = df_raw.index.to_numpy(dtype=np.float64)

        scen_rows: list[dict[str, object]] = []
        for _, row in df_pairs.iterrows():
            col_a = str(row["ornek_a"])
            col_b = str(row["ornek_b"])
            if sheet_name == "S1_Cesitler_Arasi":
                pair_lbl = f"{row['cesit_a_etiket']} – {row['cesit_b_etiket']}"
            elif sheet_name.startswith("S2_"):
                pair_lbl = (
                    f"{row['cesit_etiket']}: "
                    f"{row['lokasyon_a_etiket']} – {row['lokasyon_b_etiket']}"
                )
            else:
                pair_lbl = f"{row['cift_etiket']} (d1–d2)"

            _, sam_ham = compute_sam(
                df_raw[col_a].to_numpy(dtype=np.float64),
                df_raw[col_b].to_numpy(dtype=np.float64),
                wavelengths=wv,
                band_range=full_range,
            )
            _, sam_spl = compute_sam(
                df_corr[col_a].to_numpy(dtype=np.float64),
                df_corr[col_b].to_numpy(dtype=np.float64),
                wavelengths=wv,
                band_range=full_range,
            )
            med_ham = compute_amplitude_difference_metrics(
                df_raw[col_a].to_numpy(dtype=np.float64),
                df_raw[col_b].to_numpy(dtype=np.float64),
                wavelengths=wv,
                band_range=full_range,
            )["medyan_mutlak_fark"]
            med_spl = compute_amplitude_difference_metrics(
                df_corr[col_a].to_numpy(dtype=np.float64),
                df_corr[col_b].to_numpy(dtype=np.float64),
                wavelengths=wv,
                band_range=full_range,
            )["medyan_mutlak_fark"]

            sam_diff = sam_spl - sam_ham
            scen_rows.append(
                {
                    "senaryo": sheet_name,
                    "alt_grup": str(row["alt_grup"]),
                    "ornek_a": col_a,
                    "ornek_b": col_b,
                    "cift_etiket": pair_lbl,
                    "sam_deg_ham": sam_ham,
                    "sam_deg_splice": sam_spl,
                    "sam_deg_fark": sam_diff,
                    "abs_sam_deg_fark": abs(sam_diff),
                    "medyan_fark_ham": med_ham,
                    "medyan_fark_splice": med_spl,
                    "medyan_fark_degisim": med_spl - med_ham,
                }
            )

        df_sc = pd.DataFrame(scen_rows)
        df_sc["sira_ham"] = df_sc["sam_deg_ham"].rank(method="min").astype(int)
        df_sc["sira_splice"] = df_sc["sam_deg_splice"].rank(method="min").astype(int)
        df_sc["sira_degisimi"] = (df_sc["sira_ham"] - df_sc["sira_splice"]).astype(int)
        rows.extend(df_sc.to_dict(orient="records"))

    return pd.DataFrame(rows)


def build_subregion_tables(
    s1: Scenario1Result,
    s2_d2: Scenario2Result,
    s2_d1: Scenario2Result,
    s3: Scenario3Result,
    include_stat_tests: bool = False,
    *,
    include_wilcoxon: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tüm senaryolar için birleştirilmiş spektral alt bölge detay ve özet tablolarını üretir."""
    common_cols = [
        "senaryo",
        "alt_grup",
        "ornek_a",
        "ornek_b",
        "spektral_bolge",
        "spektral_bolge_etiket",
        "gecerli_bant_sayisi",
        "sam_rad",
        "sam_deg",
        "medyan_mutlak_fark",
        "medyan_goreli_fark",
        "sid",
        "scm",
        "cdf_ks_stat",
        "cdf_ks_max_wv_nm",
        "cdf_cvm_stat",
    ]
    wilcoxon_enabled = include_wilcoxon or include_stat_tests
    if wilcoxon_enabled:
        common_cols.extend(["wilcoxon_stat", "p_raw", "p_fdr", "anlamli_fdr_005"])
    if include_stat_tests:
        common_cols.extend(
            [
                "ks_norm_stat",
                "ks_norm_p_raw",
                "ks_norm_p_fdr",
                "ks_anlamli_fdr_005",
                "cvm_norm_stat",
                "cvm_norm_p_raw",
                "cvm_norm_p_fdr",
                "cvm_anlamli_fdr_005",
                "tost_alpha",
                "q95_mutlak_fark",
                "tost_signed_p",
                "tost_abs_p",
                "tost_tail_abs_p",
                "tost_genlik_p",
                "tost_genlik_p_fdr",
                "esdeger_genlik_raw_005",
                "esdeger_genlik_005",
                "q95_goreli_fark",
                "tost_tail_rel_p",
                "tost_sekil_p",
                "tost_sekil_p_fdr",
                "esdeger_sekil_raw_005",
                "esdeger_sekil_005",
            ]
        )

    detail_df = pd.concat(
        [
            s1.subregions_df[common_cols],
            s2_d2.subregions_df[common_cols],
            s2_d1.subregions_df[common_cols],
            s3.subregions_df[common_cols],
        ],
        ignore_index=True,
    )

    summary_rows: list[dict[str, object]] = []
    group_keys = ["senaryo", "alt_grup", "spektral_bolge", "spektral_bolge_etiket"]
    for (senaryo, alt_grup, bolge, bolge_etiket), grp in detail_df.groupby(group_keys, sort=False):
        row_dict: dict[str, object] = {
            "senaryo": senaryo,
            "alt_grup": alt_grup,
            "spektral_bolge": bolge,
            "spektral_bolge_etiket": bolge_etiket,
            "gecerli_bant_sayisi": int(grp["gecerli_bant_sayisi"].iloc[0]),
            "cift_sayisi": int(len(grp)),
            "sam_deg_ort": float(grp["sam_deg"].mean()),
            "sam_deg_ss": _safe_std(grp["sam_deg"]),
            "sam_deg_min": float(grp["sam_deg"].min()),
            "sam_deg_maks": float(grp["sam_deg"].max()),
            "medyan_mutlak_fark_ort": float(grp["medyan_mutlak_fark"].mean()),
            "medyan_mutlak_fark_ss": _safe_std(grp["medyan_mutlak_fark"]),
            "medyan_mutlak_fark_min": float(grp["medyan_mutlak_fark"].min()),
            "medyan_mutlak_fark_maks": float(grp["medyan_mutlak_fark"].max()),
            "sid_ort": float(grp["sid"].mean()),
            "sid_ss": _safe_std(grp["sid"]),
            "sid_min": float(grp["sid"].min()),
            "sid_maks": float(grp["sid"].max()),
            "scm_ort": float(grp["scm"].mean()),
            "scm_ss": _safe_std(grp["scm"]),
            "scm_min": float(grp["scm"].min()),
            "scm_maks": float(grp["scm"].max()),
            "cdf_ks_ort": float(grp["cdf_ks_stat"].mean()),
            "cdf_cvm_ort": float(grp["cdf_cvm_stat"].mean()),
        }
        if wilcoxon_enabled:
            row_dict["anlamli_cift_sayisi"] = int(grp["anlamli_fdr_005"].sum())
        if include_stat_tests:
            row_dict.update(
                {
                    "ks_anlamli_cift_sayisi": int(grp["ks_anlamli_fdr_005"].sum()),
                    "cvm_anlamli_cift_sayisi": int(grp["cvm_anlamli_fdr_005"].sum()),
                    "esdeger_genlik_sayisi": int(grp["esdeger_genlik_005"].sum()),
                    "esdeger_sekil_sayisi": int(grp["esdeger_sekil_005"].sum()),
                }
            )
        summary_rows.append(row_dict)

    summary_df = pd.DataFrame(summary_rows)
    return detail_df, summary_df
