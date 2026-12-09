"""Genel amaçlı, sensörden ve deney tasarımından bağımsız spektral benzerlik analiz motoru.

Seçilebilir metrikler (SAM, MdAD, SID, SCM), iki bölgeli ve detektör düzeyli
spektral bölge çözümleme, yakınlaştırmadan bağımsız alt aralık yeniden hesaplama,
üç araştırma sorusu karşılaştırma modu (`pair`, `all_pairs`, `matched_conditions`),
en yakın eşleşme splice duyarlılık denetimi ve geriye dönük uyumlu zeytin profili
analizini tek bir tutarlı katmanda toplar.
"""

from __future__ import annotations

import math
from itertools import combinations, product
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from src.flexible_io import summarize_sampling_and_sessions
from src.io_utils import (
    EXPECTED_SHEETS,
    SampleMeta,
    load_all_sheets,
    normalize_column_name,
    parse_sample_column,
)
from src.metrics import (
    DEFAULT_SID_EPS,
    SPECTRAL_REGION_LABELS,
    SPECTRAL_REGIONS,
    TostConfig,
    compute_amplitude_difference_metrics,
    compute_cumulative_and_distribution_tests,
    compute_sam,
    compute_scm,
    compute_sid,
    compute_tost_equivalence,
    compute_wilcoxon,
)
from src.models import AnalizProfili, OlcumOturumu, SpektrumKaydi
from src.preprocess import (
    SPLICE_VALIDATION_COLUMNS,
    PreprocessConfig,
    apply_arbitrary_savgol_df,
    apply_configurable_splice_df,
    preprocess_dataframe_with_steps,
)
from src.scenarios import (
    Scenario1Result,
    Scenario2Result,
    Scenario3Result,
    build_raw_vs_splice_sam_table,
    build_subregion_tables,
    run_friedman_tests,
    run_scenario_1,
    run_scenario_2,
    run_scenario_3,
)

SUPPORTED_METRICS: tuple[str, ...] = ("SAM", "MdAD", "SID", "SCM")
SUPPORTED_REGION_MODES: tuple[str, ...] = (
    "iki_bolgeli",
    "dedektor_ayrintili",
    "tum_spektrum",
    "biyofiziksel_alt_bolgeler",
)
SUPPORTED_COMPARISON_MODES: tuple[str, ...] = ("pair", "all_pairs", "matched_conditions")

_METRIC_CANONICAL_MAP: dict[str, str] = {m.upper(): m for m in SUPPORTED_METRICS}

_METRIC_MATRIX_INFO: dict[str, tuple[str, float]] = {
    "SAM": ("sam_deg", 0.0),
    "MdAD": ("medyan_mutlak_fark", 0.0),
    "SID": ("sid", 0.0),
    "SCM": ("scm", 1.0),
}

METRIC_DISPLAY_LABELS: dict[str, str] = {
    "SAM": "SAM (°)",
    "MdAD": "MdAD (Medyan |ΔR|)",
    "SID": "SID",
    "SCM": "SCM (r)",
}

REGION_DISPLAY_LABELS: dict[str, str] = {
    "Tum_Gecerli_Bantlar": "Tüm Geçerli Bantlar",
    "Bolge_1_VNIR": "Bölge 1: VNIR (350–1000 nm)",
    "Bolge_2_SWIR": "Bölge 2: SWIR (1001–2364 nm)",
    "VNIR_350_1000": "VNIR Detektörü (350–1000 nm)",
    "SWIR1_1001_1789": "SWIR1 Detektörü (1001–1789 nm)",
    "SWIR2_1961_2364": "SWIR2 Detektörü (1961–2364 nm)",
    "SWIR_Birlesik_1001_2364": "SWIR Birleşik (1001–2364 nm)",
    **SPECTRAL_REGION_LABELS,
}

SPLICE_SENSITIVE_LABEL: str = "Splice düzeltmesine duyarlı"

METHODOLOGICAL_NOTE_TEXT: str = (
    "Metodolojik Not: Bölgesel ve tüm-spektrum SAM, SID ve SCM metrikleri spektral şekil "
    "benzerliğini mutlak yansıtım ölçeğinden bağımsız olarak ölçer; bu nedenle farklı bölgelerde "
    "veya örneklerde şekil benzerliği yüksek görünse dahi mutlak parlaklık farkı bulunabilir. "
    "Bölgesel SAM/SID/SCM değerleri mutlaka fiziksel genlik farkını ölçen MdAD (Medyan Mutlak Fark) "
    "ve bölgeler arası parlaklık farklarıyla birlikte yorumlanmalıdır."
)

_CONDITION_ALIASES: dict[str, str] = {
    "d1": "donem_i",
    "donem_1": "donem_i",
    "donem_i": "donem_i",
    "d2": "donem_ii",
    "donem_2": "donem_ii",
    "donem_ii": "donem_ii",
}


def normalize_selected_metrics(selected_metrics: Sequence[str]) -> tuple[str, ...]:
    """Seçilen metrik listesini doğrular, tekilleştirir ve kanonik adlarına çevirir."""
    if isinstance(selected_metrics, str):
        raw_items: Sequence[str] = [selected_metrics]
    else:
        raw_items = list(selected_metrics)

    normalized: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        key = str(item).strip().upper()
        if not key:
            continue
        canonical = _METRIC_CANONICAL_MAP.get(key)
        if canonical is None:
            raise ValueError(
                f"Desteklenmeyen metrik: {item!r}. Desteklenen metrikler: {SUPPORTED_METRICS}"
            )
        if canonical not in seen:
            seen.add(canonical)
            normalized.append(canonical)

    if not normalized:
        raise ValueError(
            f"En az bir geçerli metrik seçilmelidir. Desteklenen metrikler: {SUPPORTED_METRICS}"
        )
    return tuple(normalized)


def _format_nm_short(val: float) -> str:
    """Dalga boyu değerini okunaklı kısa metne çevirir."""
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def get_region_display_label(
    region_name: str,
    band_range: tuple[float, float] | None = None,
) -> str:
    """Bölge adı için temiz Türkçe görünüm etiketi döndürür."""
    base = REGION_DISPLAY_LABELS.get(region_name, region_name)
    if band_range is None:
        return base
    low_nm, high_nm = float(band_range[0]), float(band_range[1])
    if region_name == "Tum_Gecerli_Bantlar":
        return f"Tüm Geçerli Bantlar ({_format_nm_short(low_nm)}–{_format_nm_short(high_nm)} nm)"
    return base


def _insufficient_band_warning(selected_metrics: Sequence[str]) -> str:
    """Yetersiz bant uyarısını seçili metriklere göre biçimlendirir."""
    if tuple(selected_metrics) == ("SAM",):
        return "Bu bölgede SAM için yeterli bant yok (en az 2 geçerli bant gerekir)"
    if "SAM" in selected_metrics:
        return "Bu bölgede SAM için yeterli bant yok (en az 2 geçerli bant gerekir)"
    metrics_str = ", ".join(selected_metrics)
    return f"Bu bölgede {metrics_str} için yeterli bant yok (en az 2 geçerli bant gerekir)"


def resolve_analysis_regions(
    wavelengths: np.ndarray,
    bolge_modu: str = "iki_bolgeli",
    junction_nm: float = 1000.0,
) -> dict[str, tuple[float, float]]:
    """Dalga boyu ekseni ve bölge moduna göre geçerli analiz bölgelerini çözümler."""
    if bolge_modu not in SUPPORTED_REGION_MODES:
        raise ValueError(
            f"Geçersiz bölge modu: {bolge_modu!r}. Desteklenen modlar: {SUPPORTED_REGION_MODES}"
        )

    wv = np.asarray(wavelengths, dtype=np.float64)
    if wv.ndim != 1 or wv.size == 0:
        raise ValueError("wavelengths boş olmayan 1 boyutlu bir dizi olmalıdır.")
    finite_wv = wv[np.isfinite(wv)]
    if finite_wv.size == 0:
        raise ValueError("Dalga boyu dizisinde sonlu (geçerli) değer bulunamadı.")

    wv_min = float(np.nanmin(finite_wv))
    wv_max = float(np.nanmax(finite_wv))
    junc = float(junction_nm)

    if bolge_modu == "tum_spektrum":
        return {"Tum_Gecerli_Bantlar": (wv_min, wv_max)}

    if bolge_modu == "iki_bolgeli":
        if wv_min <= junc < wv_max and np.any(finite_wv > junc):
            return {
                "Bolge_1_VNIR": (wv_min, junc),
                "Bolge_2_SWIR": (junc + 1e-6, wv_max),
                "Tum_Gecerli_Bantlar": (wv_min, wv_max),
            }
        return {"Tum_Gecerli_Bantlar": (wv_min, wv_max)}

    if bolge_modu == "dedektor_ayrintili":
        regions: dict[str, tuple[float, float]] = {}
        if wv_min <= junc:
            regions["VNIR_350_1000"] = (wv_min, min(junc, wv_max))
        if (
            wv_max > junc
            and junc + 1e-6 <= min(1789.0, wv_max)
            and np.any((finite_wv > junc) & (finite_wv <= min(1789.0, wv_max)))
        ):
            regions["SWIR1_1001_1789"] = (junc + 1e-6, min(1789.0, wv_max))
        if (
            wv_max >= 1961.0
            and wv_min <= 2364.0
            and np.any((finite_wv >= 1961.0) & (finite_wv <= min(2364.0, wv_max)))
        ):
            regions["SWIR2_1961_2364"] = (1961.0, min(2364.0, wv_max))
        if wv_max > junc and np.any(finite_wv > junc):
            regions["SWIR_Birlesik_1001_2364"] = (junc + 1e-6, wv_max)
        regions["Tum_Gecerli_Bantlar"] = (wv_min, wv_max)
        return regions

    # "biyofiziksel_alt_bolgeler"
    bio_regions: dict[str, tuple[float, float]] = {}
    for region_name, (r_low, r_high) in SPECTRAL_REGIONS.items():
        low_f, high_f = float(r_low), float(r_high)
        if high_f >= wv_min and low_f <= wv_max:
            bio_regions[region_name] = (low_f, high_f)
    if not bio_regions:
        bio_regions["Tum_Gecerli_Bantlar"] = (wv_min, wv_max)
    return bio_regions


def sanitize_metrics_for_json(value: Any) -> Any:
    """NaN/Inf ve NumPy/Pandas nesnelerini JSON serileştirilebilir Python türlerine dönüştürür."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [sanitize_metrics_for_json(x) for x in value.tolist()]
    if isinstance(value, pd.DataFrame):
        clean_df = value.copy()
        return [sanitize_metrics_for_json(rec) for rec in clean_df.to_dict(orient="records")]
    if isinstance(value, pd.Series):
        return [sanitize_metrics_for_json(x) for x in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): sanitize_metrics_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_metrics_for_json(x) for x in value]
    return str(value)


def _ensure_no_null_strings(df: pd.DataFrame) -> pd.DataFrame:
    """DataFrame içindeki metin sütunlarında None/NaN yerine `""` kullanılmasını sağlar (Pandas 3.1.1 uyumlu)."""
    out = df.copy()
    for col in out.columns:
        series = out[col]
        if pd.api.types.is_string_dtype(series.dtype) or series.dtype == object:
            has_non_str = any(
                val is not None and not isinstance(val, str) and not (isinstance(val, float) and math.isnan(val))
                for val in series
            )
            if not has_non_str:
                out[col] = series.fillna("").astype(str)
    return out


def prepare_table_for_export(df: pd.DataFrame) -> pd.DataFrame:
    """DataFrame'i Excel/CSV dışa aktarımı ve `assert_no_nans` için NaN'sız hale getirir.

    Eksik/tanımsız sayısal metrikler sahte `0.0` ile doldurulmaz; bunun yerine Excel/CSV
    hücresinde boş (`""`) bırakılır. Metin sütunlarındaki olası boş değerler de `""` olur.
    """
    out = df.copy()
    for col in out.columns:
        series = out[col]
        if not series.isna().any():
            continue
        if pd.api.types.is_bool_dtype(series.dtype):
            out[col] = series.fillna(False)
        elif pd.api.types.is_numeric_dtype(series.dtype):
            obj_vals = [
                "" if pd.isna(v) else (int(v) if isinstance(v, (int, np.integer)) else float(v))
                for v in series.tolist()
            ]
            out[col] = pd.Series(obj_vals, index=out.index, dtype=object)
        else:
            obj_vals = ["" if pd.isna(v) else str(v) for v in series.tolist()]
            out[col] = pd.Series(obj_vals, index=out.index, dtype=object)
    return out


def prepare_tables_for_export(
    tables: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Tablo sözlüğündeki tüm DataFrame'leri Excel/CSV dışa aktarımı için hazırlar."""
    return {name: prepare_table_for_export(df) for name, df in tables.items()}


def compute_selected_metrics(
    a: ArrayLike,
    b: ArrayLike,
    wavelengths: ArrayLike | None = None,
    band_range: tuple[float, float] | None = None,
    selected_metrics: Sequence[str] = ("SAM",),
    include_wilcoxon: bool = False,
    include_stat_tests: bool = False,
    *,
    eps: float = DEFAULT_SID_EPS,
    tost_config: TostConfig | None = None,
) -> dict[str, Any]:
    """İki spektrum çifti için yalnızca seçili metrikleri hesaplar (yetersiz bant korumalı).

    `n_valid < 2` durumunda hata fırlatmaz ve sahte `0.0°` üretmez; `yeterli_bant=False`,
    açıklayıcı `uyari` ve tanımsız metrik alanları için `np.nan` döndürür.
    """
    metrics = normalize_selected_metrics(selected_metrics)
    tost_cfg = tost_config or TostConfig()

    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1:
        raise ValueError("Spektral vektörler 1 boyutlu olmalıdır.")
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"Spektral vektör uzunlukları eşit olmalıdır: {arr_a.shape[0]} != {arr_b.shape[0]}"
        )

    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    wv_arr: np.ndarray | None = None
    if wavelengths is not None:
        wv_arr = np.asarray(wavelengths, dtype=np.float64)
        if wv_arr.ndim != 1 or wv_arr.shape != arr_a.shape:
            raise ValueError("wavelengths vektörü spektral vektörlerle aynı uzunlukta olmalıdır.")
        mask &= np.isfinite(wv_arr)

    if band_range is not None:
        if wv_arr is None:
            raise ValueError("band_range kullanıldığında wavelengths parametresi zorunludur.")
        low_nm, high_nm = float(band_range[0]), float(band_range[1])
        mask &= (wv_arr >= low_nm) & (wv_arr <= high_nm)

    va = arr_a[mask]
    vb = arr_b[mask]
    wv_valid = wv_arr[mask] if wv_arr is not None else None
    n_valid = int(va.size)

    result: dict[str, Any] = {
        "gecerli_bant_sayisi": n_valid,
        "yeterli_bant": n_valid >= 2,
        "uyari": "",
    }

    if n_valid < 2:
        result["uyari"] = _insufficient_band_warning(metrics)
        if "SAM" in metrics:
            result["sam_deg"] = float("nan")
            result["sam_rad"] = float("nan")
        if "MdAD" in metrics:
            result["medyan_mutlak_fark"] = float("nan")
            result["medyan_goreli_fark"] = float("nan")
        if "SID" in metrics:
            result["sid"] = float("nan")
        if "SCM" in metrics:
            result["scm"] = float("nan")
        if include_wilcoxon or include_stat_tests:
            result["wilcoxon_stat"] = float("nan")
            result["p_raw"] = float("nan")
        if include_stat_tests:
            result.update(
                {
                    "cdf_ks_stat": float("nan"),
                    "cdf_ks_max_wv_nm": float("nan"),
                    "cdf_cvm_stat": float("nan"),
                    "ks_norm_stat": float("nan"),
                    "ks_norm_p_raw": float("nan"),
                    "cvm_norm_stat": float("nan"),
                    "cvm_norm_p_raw": float("nan"),
                    "tost_alpha": float(tost_cfg.alpha),
                    "q95_mutlak_fark": float("nan"),
                    "tost_signed_p": float("nan"),
                    "tost_abs_p": float("nan"),
                    "tost_tail_abs_p": float("nan"),
                    "tost_genlik_p": float("nan"),
                    "esdeger_genlik_raw_005": False,
                    "esdeger_genlik_005": False,
                    "q95_goreli_fark": float("nan"),
                    "tost_tail_rel_p": float("nan"),
                    "tost_sekil_p": float("nan"),
                    "esdeger_sekil_raw_005": False,
                    "esdeger_sekil_005": False,
                }
            )
        return result

    warnings: list[str] = []

    if "SAM" in metrics:
        try:
            sam_rad, sam_deg = compute_sam(va, vb)
            result["sam_deg"] = sam_deg
            result["sam_rad"] = sam_rad
        except ValueError as exc:
            result["sam_deg"] = float("nan")
            result["sam_rad"] = float("nan")
            warnings.append(str(exc))

    if "MdAD" in metrics:
        try:
            amp = compute_amplitude_difference_metrics(va, vb)
            result["medyan_mutlak_fark"] = amp["medyan_mutlak_fark"]
            result["medyan_goreli_fark"] = amp["medyan_goreli_fark"]
        except ValueError as exc:
            result["medyan_mutlak_fark"] = float(np.median(np.abs(va - vb)))
            result["medyan_goreli_fark"] = float("nan")
            warnings.append(str(exc))

    if "SID" in metrics:
        try:
            result["sid"] = compute_sid(va, vb, eps=eps)
        except ValueError as exc:
            result["sid"] = float("nan")
            warnings.append(str(exc))

    if "SCM" in metrics:
        try:
            result["scm"] = compute_scm(va, vb)
        except ValueError as exc:
            result["scm"] = float("nan")
            warnings.append(str(exc))

    if include_wilcoxon or include_stat_tests:
        try:
            w_stat, p_raw = compute_wilcoxon(va, vb)
            result["wilcoxon_stat"] = w_stat
            result["p_raw"] = p_raw
        except ValueError as exc:
            result["wilcoxon_stat"] = float("nan")
            result["p_raw"] = float("nan")
            warnings.append(str(exc))

    if include_stat_tests:
        try:
            dist_metrics = compute_cumulative_and_distribution_tests(
                va, vb, wavelengths=wv_valid, eps=eps
            )
            result.update(dist_metrics)
        except ValueError as exc:
            result.update(
                {
                    "cdf_ks_stat": float("nan"),
                    "cdf_ks_max_wv_nm": float("nan"),
                    "cdf_cvm_stat": float("nan"),
                    "ks_norm_stat": float("nan"),
                    "ks_norm_p_raw": float("nan"),
                    "cvm_norm_stat": float("nan"),
                    "cvm_norm_p_raw": float("nan"),
                }
            )
            warnings.append(str(exc))

        try:
            tost_metrics = compute_tost_equivalence(
                va,
                vb,
                delta_abs=tost_cfg.delta_abs,
                delta_rel=tost_cfg.delta_rel,
                alpha=tost_cfg.alpha,
                max_exceed_frac=tost_cfg.max_exceed_frac,
            )
            if "MdAD" not in metrics:
                tost_metrics.pop("medyan_mutlak_fark", None)
                tost_metrics.pop("medyan_goreli_fark", None)
            result.update(tost_metrics)
        except ValueError as exc:
            result.update(
                {
                    "tost_alpha": float(tost_cfg.alpha),
                    "q95_mutlak_fark": float("nan"),
                    "tost_signed_p": float("nan"),
                    "tost_abs_p": float("nan"),
                    "tost_tail_abs_p": float("nan"),
                    "tost_genlik_p": float("nan"),
                    "esdeger_genlik_raw_005": False,
                    "esdeger_genlik_005": False,
                    "q95_goreli_fark": float("nan"),
                    "tost_tail_rel_p": float("nan"),
                    "tost_sekil_p": float("nan"),
                    "esdeger_sekil_raw_005": False,
                    "esdeger_sekil_005": False,
                }
            )
            warnings.append(str(exc))

    result["uyari"] = "; ".join(dict.fromkeys(w for w in warnings if w))
    return result


def compute_subrange_comparison(
    df_proc: pd.DataFrame,
    col_a: str,
    col_b: str,
    low_nm: float,
    high_nm: float,
    selected_metrics: Sequence[str] = ("SAM",),
) -> dict[str, Any]:
    """Grafik yakınlaştırmasından bağımsız olarak tüm spektrum ile seçili alt aralığı yan yana hesaplar."""
    if col_a not in df_proc.columns:
        raise KeyError(f"Spektrum sütunu bulunamadı: '{col_a}'")
    if col_b not in df_proc.columns:
        raise KeyError(f"Spektrum sütunu bulunamadı: '{col_b}'")

    metrics = normalize_selected_metrics(selected_metrics)
    low = float(min(low_nm, high_nm))
    high = float(max(low_nm, high_nm))

    wv = df_proc.index.to_numpy(dtype=np.float64)
    vec_a = df_proc[col_a].to_numpy(dtype=np.float64)
    vec_b = df_proc[col_b].to_numpy(dtype=np.float64)

    tam_metrikler = compute_selected_metrics(
        vec_a,
        vec_b,
        wavelengths=wv,
        band_range=None,
        selected_metrics=metrics,
    )
    secili_metrikler = compute_selected_metrics(
        vec_a,
        vec_b,
        wavelengths=wv,
        band_range=(low, high),
        selected_metrics=metrics,
    )

    warnings = [w for w in (tam_metrikler.get("uyari", ""), secili_metrikler.get("uyari", "")) if w]
    return {
        "col_a": str(col_a),
        "col_b": str(col_b),
        "secili_metrikler": list(metrics),
        "aralik_nm": [low, high],
        "tam_bant_sayisi": int(tam_metrikler["gecerli_bant_sayisi"]),
        "secili_aralik_bant_sayisi": int(secili_metrikler["gecerli_bant_sayisi"]),
        "tam_spektrum": tam_metrikler,
        "secili_aralik": secili_metrikler,
        "uyari": "; ".join(dict.fromkeys(warnings)),
    }


def _apply_excluded_ranges(
    df: pd.DataFrame,
    excluded_ranges_nm: Sequence[tuple[float, float]],
) -> pd.DataFrame:
    """Belirtilen dalga boyu aralıklarını NaN olarak maskeler (orijinal veriyi bozmadan)."""
    out = df.copy()
    if not excluded_ranges_nm:
        return out
    wv = out.index.to_numpy(dtype=np.float64)
    mask = np.zeros(wv.shape, dtype=bool)
    for start_nm, end_nm in excluded_ranges_nm:
        low = float(min(start_nm, end_nm))
        high = float(max(start_nm, end_nm))
        mask |= (wv >= low) & (wv <= high)
    if np.any(mask):
        out.iloc[mask, :] = np.nan
    return out


def _build_record_map(
    columns: Sequence[str],
    records: Sequence[SpektrumKaydi],
) -> dict[str, SpektrumKaydi]:
    """Sütun adlarından 3. seviye `SpektrumKaydi` eşlemesini oluşturur."""
    by_col: dict[str, SpektrumKaydi] = {}
    for rec in records:
        if rec.kaynak_sutun:
            by_col[rec.kaynak_sutun] = rec
        if rec.spektrum_id and rec.spektrum_id not in by_col:
            by_col[rec.spektrum_id] = rec

    rec_map: dict[str, SpektrumKaydi] = {}
    for col in columns:
        col_str = str(col)
        if col_str in by_col:
            rec_map[col_str] = by_col[col_str]
        else:
            rec_map[col_str] = SpektrumKaydi(
                spektrum_id=col_str,
                kaynak_sutun=col_str,
                etiket=col_str,
            )
    return rec_map


def _canonical_condition_key(value: str) -> str:
    """Koşul metnini eşleştirme için kanonik forma dönüştürür (`d1` <-> `Dönem I` uyumlu)."""
    norm = normalize_column_name(value)
    return _CONDITION_ALIASES.get(norm, norm)


def _extract_attr_str(rec: SpektrumKaydi, attr_name: str) -> str:
    """`SpektrumKaydi` üzerinden metin özniteliğini güvenli şekilde okur."""
    val = getattr(rec, attr_name, "")
    return "" if val is None else str(val).strip()


def _resolve_comparison_pairs(
    columns: Sequence[str],
    rec_map: Mapping[str, SpektrumKaydi],
    profile: AnalizProfili,
    pair_cols: tuple[str, str] | None,
) -> tuple[list[tuple[str, str, str, str, str]], list[str]]:
    """Karşılaştırma moduna göre `(alt_grup, col_a, col_b, kosul_a, kosul_b)` listesi üretir."""
    mode = profile.karsilastirma_modu
    if mode not in SUPPORTED_COMPARISON_MODES:
        raise ValueError(
            f"Geçersiz karşılaştırma modu: {mode!r}. "
            f"Desteklenen modlar: {SUPPORTED_COMPARISON_MODES}"
        )

    warnings: list[str] = []
    cols = [str(c) for c in columns]

    if mode == "pair":
        if pair_cols is not None:
            if len(pair_cols) != 2:
                raise ValueError("pair_cols tam olarak 2 sütun adı içermelidir.")
            col_a, col_b = str(pair_cols[0]), str(pair_cols[1])
            if col_a not in rec_map or col_b not in rec_map:
                raise ValueError(
                    f"Seçilen pair_cols sütunları veri kümesinde bulunamadı: {pair_cols}"
                )
        else:
            col_a, col_b = cols[0], cols[1]
        return [("Secili_Cift", col_a, col_b, "", "")], warnings

    if mode == "all_pairs":
        group_keys = [k.strip() for k in profile.grup_anahtarlari if k.strip()]
        if not group_keys:
            pairs = [("Tum_Ciftler", col_a, col_b, "", "") for col_a, col_b in combinations(cols, 2)]
            return pairs, warnings

        grouped_cols: dict[tuple[str, ...], list[str]] = {}
        for col in cols:
            rec = rec_map[col]
            key_tuple = tuple(_extract_attr_str(rec, key) for key in group_keys)
            grouped_cols.setdefault(key_tuple, []).append(col)

        pairs: list[tuple[str, str, str, str, str]] = []
        for key_tuple, grp_cols in grouped_cols.items():
            if len(grp_cols) < 2:
                continue
            grp_label = " | ".join(v if v else "Belirtilmemis" for v in key_tuple)
            for col_a, col_b in combinations(grp_cols, 2):
                pairs.append((grp_label, col_a, col_b, "", ""))

        if not pairs:
            warnings.append(
                "Seçili grup anahtarları içinde en az 2 spektrum barındıran grup bulunamadı."
            )
        return pairs, warnings

    # mode == "matched_conditions"
    cond_field = (profile.kosul_alani or "").strip() or "fenolojik_donem"
    if profile.grup_anahtarlari:
        group_keys = [k.strip() for k in profile.grup_anahtarlari if k.strip() and k.strip() != cond_field]
    else:
        candidate_keys = ("lokasyon_bahce_parsel", "tur_cesit", "agac_id")
        group_keys = [
            key
            for key in candidate_keys
            if key != cond_field and any(_extract_attr_str(rec_map[c], key) for c in cols)
        ]

    grouped_by_subject: dict[tuple[str, ...], list[str]] = {}
    for col in cols:
        rec = rec_map[col]
        key_tuple = tuple(_extract_attr_str(rec, key) for key in group_keys) if group_keys else ("Genel",)
        grouped_by_subject.setdefault(key_tuple, []).append(col)

    requested_conds = [str(v).strip() for v in profile.kosul_degerleri if str(v).strip()]
    req_canon = [_canonical_condition_key(v) for v in requested_conds]

    pairs = []
    for key_tuple, subj_cols in grouped_by_subject.items():
        if len(subj_cols) < 2:
            continue
        grp_label = " | ".join(v if v else "Belirtilmemis" for v in key_tuple)

        buckets: dict[str, tuple[str, list[str]]] = {}
        for col in subj_cols:
            raw_cond = _extract_attr_str(rec_map[col], cond_field)
            if not raw_cond:
                continue
            canon = _canonical_condition_key(raw_cond)
            if canon not in buckets:
                buckets[canon] = (raw_cond, [])
            buckets[canon][1].append(col)

        if len(buckets) < 2:
            continue

        if len(req_canon) >= 2:
            ordered_canons = [c for c in req_canon if c in buckets]
        else:
            ordered_canons = list(buckets.keys())

        if len(ordered_canons) < 2:
            continue

        for canon_a, canon_b in combinations(ordered_canons, 2):
            label_a, cols_a = buckets[canon_a]
            label_b, cols_b = buckets[canon_b]
            for col_a, col_b in product(cols_a, cols_b):
                if col_a != col_b:
                    pairs.append((grp_label, col_a, col_b, label_a, label_b))

    if not pairs:
        warnings.append(
            f"Eşleştirilmiş koşul modunda ('{cond_field}') grup içi çapraz koşul çifti bulunamadı."
        )
    return pairs, warnings


def _compute_region_pair_metrics_vectorized(
    mat_all: np.ndarray,
    wavelengths: np.ndarray,
    band_range: tuple[float, float],
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    selected_metrics: Sequence[str],
    eps: float = DEFAULT_SID_EPS,
) -> dict[str, Any] | None:
    """Ortak sonlu bant maskesi varsa bir bölgedeki tüm çift metriklerini vektörleştirilmiş NumPy ile hesaplar."""
    low_nm, high_nm = float(band_range[0]), float(band_range[1])
    reg_mask = np.isfinite(wavelengths) & (wavelengths >= low_nm) & (wavelengths <= high_nm)
    X = mat_all[reg_mask, :]
    m_count = int(idx_a.size)

    if X.shape[0] > 0:
        finite_mask = np.isfinite(X)
        common_col = finite_mask[:, 0]
        if not np.all(finite_mask == common_col[:, None]):
            return None
        V = X[common_col, :]
    else:
        V = X

    n_valid = int(V.shape[0])
    out: dict[str, Any] = {
        "gecerli_bant_sayisi": np.full(m_count, n_valid, dtype=int),
        "yeterli_bant": np.full(m_count, n_valid >= 2, dtype=bool),
    }

    if n_valid < 2:
        warn_msg = _insufficient_band_warning(selected_metrics)
        out["uyari"] = [warn_msg] * m_count
        if "SAM" in selected_metrics:
            out["sam_deg"] = np.full(m_count, float("nan"), dtype=np.float64)
            out["sam_rad"] = np.full(m_count, float("nan"), dtype=np.float64)
        if "MdAD" in selected_metrics:
            out["medyan_mutlak_fark"] = np.full(m_count, float("nan"), dtype=np.float64)
            out["medyan_goreli_fark"] = np.full(m_count, float("nan"), dtype=np.float64)
        if "SID" in selected_metrics:
            out["sid"] = np.full(m_count, float("nan"), dtype=np.float64)
        if "SCM" in selected_metrics:
            out["scm"] = np.full(m_count, float("nan"), dtype=np.float64)
        return out

    pair_warns: list[list[str]] = [[] for _ in range(m_count)]
    has_any_warn = False

    if "SAM" in selected_metrics:
        norms = np.linalg.norm(V, axis=0)
        zero_norm = norms == 0.0
        safe_norms = np.where(zero_norm, 1.0, norms)
        U = V / safe_norms[None, :]
        G = np.clip(U.T @ U, -1.0, 1.0)
        cos_vals = G[idx_a, idx_b]
        sam_rad = np.arccos(cos_vals)
        bad_sam = zero_norm[idx_a] | zero_norm[idx_b]

        small_idx = np.where((1.0 - cos_vals < 1e-12) & (~bad_sam))[0]
        if small_idx.size > 0:
            for k in small_idx.tolist():
                ia = int(idx_a[k])
                ib = int(idx_b[k])
                if np.array_equal(V[:, ia], V[:, ib]):
                    sam_rad[k] = 0.0
                else:
                    ua = U[:, ia]
                    ub = U[:, ib]
                    sam_rad[k] = float(
                        2.0 * np.arctan2(np.linalg.norm(ua - ub), np.linalg.norm(ua + ub))
                    )
        if np.any(bad_sam):
            has_any_warn = True
            sam_rad = sam_rad.copy()
            sam_rad[bad_sam] = float("nan")
            for k in np.where(bad_sam)[0].tolist():
                pair_warns[k].append("Sıfır normlu spektral vektör için SAM hesaplanamaz.")
        out["sam_rad"] = sam_rad
        out["sam_deg"] = np.degrees(sam_rad)

    if "MdAD" in selected_metrics:
        means = np.mean(V, axis=0)
        zero_mean = means == 0.0
        safe_means = np.where(zero_mean, 1.0, means)
        V_norm = V / safe_means[None, :]
        med_abs = np.empty(m_count, dtype=np.float64)
        med_rel = np.empty(m_count, dtype=np.float64)
        chunk = 2048
        for start in range(0, m_count, chunk):
            end = min(m_count, start + chunk)
            ia = idx_a[start:end]
            ib = idx_b[start:end]
            med_abs[start:end] = np.median(np.abs(V[:, ia] - V[:, ib]), axis=0)
            med_rel[start:end] = np.median(np.abs(V_norm[:, ia] - V_norm[:, ib]), axis=0)
        bad_mean = zero_mean[idx_a] | zero_mean[idx_b]
        if np.any(bad_mean):
            has_any_warn = True
            med_rel[bad_mean] = float("nan")
            for k in np.where(bad_mean)[0].tolist():
                pair_warns[k].append("Ortalama değeri sıfır olan spektrum normalize edilemez.")
        out["medyan_mutlak_fark"] = med_abs
        out["medyan_goreli_fark"] = med_rel

    if "SID" in selected_metrics:
        C = np.clip(V, eps, None)
        P = C / np.sum(C, axis=0, keepdims=True)
        logP = np.log(P)
        H = np.sum(P * logP, axis=0)
        cross = P.T @ logP
        sid_mat = np.maximum(0.0, (H[:, None] - cross) + (H[None, :] - cross.T))
        out["sid"] = sid_mat[idx_a, idx_b]

    if "SCM" in selected_metrics:
        const_col = np.all(V == V[0:1, :], axis=0)
        Vc = V - np.mean(V, axis=0, keepdims=True)
        c_norms = np.linalg.norm(Vc, axis=0)
        bad_col = const_col | (c_norms == 0.0)
        safe_cn = np.where(bad_col, 1.0, c_norms)
        Uc = Vc / safe_cn[None, :]
        scm_mat = np.clip(Uc.T @ Uc, -1.0, 1.0)
        scm = scm_mat[idx_a, idx_b]
        bad_scm = bad_col[idx_a] | bad_col[idx_b]
        if np.any(bad_scm):
            has_any_warn = True
            scm = scm.copy()
            scm[bad_scm] = float("nan")
            for k in np.where(bad_scm)[0].tolist():
                pair_warns[k].append("Sabit spektral vektör için Pearson korelasyonu (SCM) tanımsızdır.")
        out["scm"] = scm

    if has_any_warn:
        out["uyari"] = ["; ".join(dict.fromkeys(w)) if w else "" for w in pair_warns]
    else:
        out["uyari"] = [""] * m_count
    return out


def _compute_nearest_sam_neighbors(
    df: pd.DataFrame,
    wavelengths: np.ndarray,
) -> dict[str, tuple[str, float]]:
    """Her spektrum için tam spektrum SAM'e göre en yakın komşuyu hesaplar."""
    cols = [str(c) for c in df.columns]
    n = len(cols)
    if n == 0:
        return {}

    M = df.to_numpy(dtype=np.float64)
    fin_wv = np.isfinite(wavelengths)
    M_w = M[fin_wv, :]
    use_vectorized = True
    if M_w.shape[0] > 0:
        finite_mask = np.isfinite(M_w)
        common_col = finite_mask[:, 0]
        if np.all(finite_mask == common_col[:, None]):
            V = M_w[common_col, :]
        else:
            use_vectorized = False
            V = M_w
    else:
        V = M_w

    if use_vectorized:
        if V.shape[0] < 2:
            return {c: ("", float("nan")) for c in cols}
        norms = np.linalg.norm(V, axis=0)
        zero_norm = norms == 0.0
        safe_norms = np.where(zero_norm, 1.0, norms)
        U = V / safe_norms[None, :]
        G = np.clip(U.T @ U, -1.0, 1.0)
        sam_mat = np.degrees(np.arccos(G))
        np.fill_diagonal(sam_mat, float("nan"))
        if np.any(zero_norm):
            sam_mat[zero_norm, :] = float("nan")
            sam_mat[:, zero_norm] = float("nan")
        # Küçük açılar için kararlı hesabı koru
        small_r, small_c = np.where((1.0 - G < 1e-12) & np.isfinite(sam_mat))
        if small_r.size > 0:
            for r_i, c_j in zip(small_r.tolist(), small_c.tolist()):
                if r_i >= c_j:
                    continue
                if np.array_equal(V[:, r_i], V[:, c_j]):
                    val = 0.0
                else:
                    ua = U[:, r_i]
                    ub = U[:, c_j]
                    val = float(
                        np.degrees(
                            2.0 * np.arctan2(np.linalg.norm(ua - ub), np.linalg.norm(ua + ub))
                        )
                    )
                sam_mat[r_i, c_j] = val
                sam_mat[c_j, r_i] = val
    else:
        vecs = [M[:, i] for i in range(n)]
        sam_mat = np.full((n, n), np.nan, dtype=np.float64)
        for i, j in combinations(range(n), 2):
            res = compute_selected_metrics(
                vecs[i],
                vecs[j],
                wavelengths=wavelengths,
                band_range=None,
                selected_metrics=("SAM",),
            )
            val = float(res["sam_deg"])
            sam_mat[i, j] = val
            sam_mat[j, i] = val

    nearest: dict[str, tuple[str, float]] = {}
    for i, col_i in enumerate(cols):
        row = sam_mat[i]
        finite_idx = np.where(np.isfinite(row))[0]
        if finite_idx.size == 0:
            nearest[col_i] = ("", float("nan"))
        else:
            best_pos = int(finite_idx[int(np.argmin(row[finite_idx]))])
            nearest[col_i] = (cols[best_pos], float(row[best_pos]))
    return nearest


def _build_splice_sensitivity_summary(
    columns: Sequence[str],
    label_map: Mapping[str, str],
    df_ham: pd.DataFrame,
    df_spliced: pd.DataFrame,
    wavelengths: np.ndarray,
    splice_enabled: bool,
) -> tuple[pd.DataFrame, dict[str, tuple[str, str, bool]]]:
    """3+ spektrumda ham vs splice en yakın komşu değişimini analiz eder."""
    cols = [str(c) for c in columns]
    can_check = len(cols) >= 3 and splice_enabled

    if can_check:
        nn_ham = _compute_nearest_sam_neighbors(df_ham, wavelengths)
        nn_spl = _compute_nearest_sam_neighbors(df_spliced, wavelengths)
    else:
        nn_ham = {c: ("", float("nan")) for c in cols}
        nn_spl = {c: ("", float("nan")) for c in cols}

    rows: list[dict[str, Any]] = []
    switch_info: dict[str, tuple[str, str, bool]] = {}

    for col in cols:
        h_col, h_sam = nn_ham[col]
        s_col, s_sam = nn_spl[col]
        changed = bool(can_check and h_col and s_col and h_col != s_col)
        switch_info[col] = (h_col, s_col, changed)
        rows.append(
            {
                "ornek_adi": col,
                "etiket": label_map.get(col, col),
                "en_yakin_ham": h_col,
                "en_yakin_ham_etiket": label_map.get(h_col, h_col) if h_col else "",
                "en_yakin_ham_sam_deg": h_sam,
                "en_yakin_splice": s_col,
                "en_yakin_splice_etiket": label_map.get(s_col, s_col) if s_col else "",
                "en_yakin_splice_sam_deg": s_sam,
                "splice_duyarli": changed,
                "splice_duyarli_etiket": SPLICE_SENSITIVE_LABEL if changed else "",
            }
        )

    sensitivity_df = pd.DataFrame(rows)
    return _ensure_no_null_strings(sensitivity_df), switch_info


def _is_pair_splice_sensitive(
    col_a: str,
    col_b: str,
    switch_info: Mapping[str, tuple[str, str, bool]],
) -> bool:
    """İki spektrum çiftinin değişen bir en yakın eşleşmeyi içerip içermediğini döndürür."""
    h_a, s_a, ch_a = switch_info.get(col_a, ("", "", False))
    if ch_a and col_b in {h_a, s_a}:
        return True
    h_b, s_b, ch_b = switch_info.get(col_b, ("", "", False))
    if ch_b and col_a in {h_b, s_b}:
        return True
    return False


def _build_metric_matrices(
    columns: Sequence[str],
    label_map: Mapping[str, str],
    full_df: pd.DataFrame,
    selected_metrics: Sequence[str],
    karsilastirma_modu: str,
    pair_cols_used: tuple[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Seçili her metrik için simetrik N×N DataFrame matrisi oluşturur."""
    if karsilastirma_modu == "pair" and pair_cols_used is not None:
        matrix_cols = [pair_cols_used[0], pair_cols_used[1]]
    else:
        matrix_cols = [str(c) for c in columns]

    labels = [label_map.get(c, c) for c in matrix_cols]
    if len(set(labels)) != len(labels):
        labels = list(matrix_cols)
    col_to_label = dict(zip(matrix_cols, labels))
    n = len(labels)
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}

    matrices: dict[str, pd.DataFrame] = {}
    has_pairs = not full_df.empty
    if has_pairs:
        ornek_a_vals = full_df["ornek_a"].astype(str).tolist()
        ornek_b_vals = full_df["ornek_b"].astype(str).tolist()
        valid_pairs = [
            (label_to_idx[col_to_label[ca]], label_to_idx[col_to_label[cb]], idx)
            for idx, (ca, cb) in enumerate(zip(ornek_a_vals, ornek_b_vals))
            if ca in col_to_label and cb in col_to_label
        ]
        if valid_pairs:
            i_arr = np.array([x[0] for x in valid_pairs], dtype=int)
            j_arr = np.array([x[1] for x in valid_pairs], dtype=int)
            row_idx = np.array([x[2] for x in valid_pairs], dtype=int)
        else:
            i_arr = j_arr = row_idx = np.array([], dtype=int)
    else:
        i_arr = j_arr = row_idx = np.array([], dtype=int)

    for metric in selected_metrics:
        col_key, diag_val = _METRIC_MATRIX_INFO[metric]
        mat = np.full((n, n), float("nan"), dtype=np.float64)
        np.fill_diagonal(mat, diag_val)

        if has_pairs and col_key in full_df.columns and row_idx.size > 0:
            vals = full_df[col_key].to_numpy(dtype=np.float64)[row_idx]
            mat[i_arr, j_arr] = vals
            mat[j_arr, i_arr] = vals

        df_mat = pd.DataFrame(mat, index=labels, columns=labels)
        df_mat.index.name = "Spektrum"
        matrices[metric] = df_mat

    return matrices


def _build_general_ham_vs_splice_df(
    pairs: Sequence[tuple[str, str, str, str, str]],
    label_map: Mapping[str, str],
    df_ham: pd.DataFrame,
    df_spliced: pd.DataFrame,
    wavelengths: np.ndarray,
    switch_info: Mapping[str, tuple[str, str, bool]],
    splice_enabled: bool = True,
) -> pd.DataFrame:
    """Ham vs yalnızca splice-düzeltilmiş SAM ve Medyan |ΔR| duyarlılık tablosunu oluşturur."""
    columns = [
        "alt_grup",
        "ornek_a",
        "ornek_b",
        "etiket_a",
        "etiket_b",
        "cift_etiket",
        "gecerli_bant_sayisi",
        "sam_deg_ham",
        "sam_deg_splice",
        "sam_deg_fark",
        "abs_sam_deg_fark",
        "medyan_fark_ham",
        "medyan_fark_splice",
        "medyan_fark_degisim",
        "sira_ham",
        "sira_splice",
        "sira_degisimi",
        "splice_duyarli",
        "splice_duyarli_etiket",
        "uyari",
    ]
    if not pairs:
        return pd.DataFrame(columns=columns)

    wv_fin = wavelengths[np.isfinite(wavelengths)]
    full_range = (float(np.min(wv_fin)), float(np.max(wv_fin))) if wv_fin.size else (0.0, 0.0)
    cols = [str(c) for c in df_ham.columns]
    col_to_idx = {c: i for i, c in enumerate(cols)}
    idx_a = np.array([col_to_idx[p[1]] for p in pairs], dtype=int)
    idx_b = np.array([col_to_idx[p[2]] for p in pairs], dtype=int)

    mat_ham = df_ham[cols].to_numpy(dtype=np.float64)
    ham_vec = _compute_region_pair_metrics_vectorized(
        mat_ham, wavelengths, full_range, idx_a, idx_b, ("SAM", "MdAD")
    )
    if ham_vec is not None:
        if not splice_enabled:
            spl_vec = ham_vec
        else:
            mat_spl = df_spliced[cols].to_numpy(dtype=np.float64)
            spl_vec = _compute_region_pair_metrics_vectorized(
                mat_spl, wavelengths, full_range, idx_a, idx_b, ("SAM", "MdAD")
            )
    else:
        spl_vec = None

    if ham_vec is not None and spl_vec is not None:
        sam_ham = ham_vec["sam_deg"]
        sam_spl = spl_vec["sam_deg"]
        sam_diff = np.where(np.isfinite(sam_ham) & np.isfinite(sam_spl), sam_spl - sam_ham, float("nan"))
        abs_sam_diff = np.abs(sam_diff)

        med_ham = ham_vec["medyan_mutlak_fark"]
        med_spl = spl_vec["medyan_mutlak_fark"]
        med_diff = np.where(np.isfinite(med_ham) & np.isfinite(med_spl), med_spl - med_ham, float("nan"))

        alt_gruplar = [p[0] for p in pairs]
        ornek_a = [p[1] for p in pairs]
        ornek_b = [p[2] for p in pairs]
        etiket_a = [label_map.get(c, c) for c in ornek_a]
        etiket_b = [label_map.get(c, c) for c in ornek_b]
        cift_etiket = [f"{la} – {lb}" for la, lb in zip(etiket_a, etiket_b)]
        if not splice_enabled:
            sens_list = [False] * len(pairs)
            sens_labels = [""] * len(pairs)
        else:
            sens_list = [_is_pair_splice_sensitive(ca, cb, switch_info) for ca, cb in zip(ornek_a, ornek_b)]
            sens_labels = [SPLICE_SENSITIVE_LABEL if s else "" for s in sens_list]

        ham_warns = ham_vec["uyari"]
        spl_warns = spl_vec["uyari"]
        if any(ham_warns) or any(spl_warns):
            warns = [
                "; ".join(dict.fromkeys(w for w in (hw, sw) if w))
                for hw, sw in zip(ham_warns, spl_warns)
            ]
        else:
            warns = [""] * len(pairs)

        df_out = pd.DataFrame(
            {
                "alt_grup": alt_gruplar,
                "ornek_a": ornek_a,
                "ornek_b": ornek_b,
                "etiket_a": etiket_a,
                "etiket_b": etiket_b,
                "cift_etiket": cift_etiket,
                "gecerli_bant_sayisi": spl_vec["gecerli_bant_sayisi"],
                "sam_deg_ham": sam_ham,
                "sam_deg_splice": sam_spl,
                "sam_deg_fark": sam_diff,
                "abs_sam_deg_fark": abs_sam_diff,
                "medyan_fark_ham": med_ham,
                "medyan_fark_splice": med_spl,
                "medyan_fark_degisim": med_diff,
                "sira_ham": 0,
                "sira_splice": 0,
                "sira_degisimi": 0,
                "splice_duyarli": sens_list,
                "splice_duyarli_etiket": sens_labels,
                "uyari": warns,
            }
        )
    else:
        rows: list[dict[str, Any]] = []
        for alt_grup, col_a, col_b, _, _ in pairs:
            ham_m = compute_selected_metrics(
                df_ham[col_a].to_numpy(dtype=np.float64),
                df_ham[col_b].to_numpy(dtype=np.float64),
                wavelengths=wavelengths,
                band_range=None,
                selected_metrics=("SAM", "MdAD"),
            )
            spl_m = compute_selected_metrics(
                df_spliced[col_a].to_numpy(dtype=np.float64),
                df_spliced[col_b].to_numpy(dtype=np.float64),
                wavelengths=wavelengths,
                band_range=None,
                selected_metrics=("SAM", "MdAD"),
            )
            sam_ham = float(ham_m["sam_deg"])
            sam_spl = float(spl_m["sam_deg"])
            sam_diff = sam_spl - sam_ham if (math.isfinite(sam_ham) and math.isfinite(sam_spl)) else float("nan")
            abs_sam_diff = abs(sam_diff) if math.isfinite(sam_diff) else float("nan")

            med_ham = float(ham_m["medyan_mutlak_fark"])
            med_spl = float(spl_m["medyan_mutlak_fark"])
            med_diff = med_spl - med_ham if (math.isfinite(med_ham) and math.isfinite(med_spl)) else float("nan")

            lbl_a = label_map.get(col_a, col_a)
            lbl_b = label_map.get(col_b, col_b)
            sensitive = _is_pair_splice_sensitive(col_a, col_b, switch_info)
            pair_warns = [w for w in (ham_m.get("uyari", ""), spl_m.get("uyari", "")) if w]

            rows.append(
                {
                    "alt_grup": alt_grup,
                    "ornek_a": col_a,
                    "ornek_b": col_b,
                    "etiket_a": lbl_a,
                    "etiket_b": lbl_b,
                    "cift_etiket": f"{lbl_a} – {lbl_b}",
                    "gecerli_bant_sayisi": int(spl_m["gecerli_bant_sayisi"]),
                    "sam_deg_ham": sam_ham,
                    "sam_deg_splice": sam_spl,
                    "sam_deg_fark": sam_diff,
                    "abs_sam_deg_fark": abs_sam_diff,
                    "medyan_fark_ham": med_ham,
                    "medyan_fark_splice": med_spl,
                    "medyan_fark_degisim": med_diff,
                    "sira_ham": 0,
                    "sira_splice": 0,
                    "sira_degisimi": 0,
                    "splice_duyarli": sensitive,
                    "splice_duyarli_etiket": SPLICE_SENSITIVE_LABEL if sensitive else "",
                    "uyari": "; ".join(dict.fromkeys(pair_warns)),
                }
            )
        df_out = pd.DataFrame(rows)

    ham_valid = df_out["sam_deg_ham"].notna()
    spl_valid = df_out["sam_deg_splice"].notna()
    if ham_valid.all():
        df_out["sira_ham"] = df_out["sam_deg_ham"].rank(method="min").astype(int)
    elif ham_valid.any():
        df_out["sira_ham"] = df_out["sam_deg_ham"].where(ham_valid).rank(method="min")
    else:
        df_out["sira_ham"] = float("nan")

    if spl_valid.all():
        df_out["sira_splice"] = df_out["sam_deg_splice"].rank(method="min").astype(int)
    elif spl_valid.any():
        df_out["sira_splice"] = df_out["sam_deg_splice"].where(spl_valid).rank(method="min")
    else:
        df_out["sira_splice"] = float("nan")

    both_valid = ham_valid & spl_valid
    if both_valid.all():
        df_out["sira_degisimi"] = (df_out["sira_ham"] - df_out["sira_splice"]).astype(int)
    elif both_valid.any():
        df_out["sira_degisimi"] = np.where(
            both_valid,
            df_out["sira_ham"].astype(float) - df_out["sira_splice"].astype(float),
            float("nan"),
        )
    else:
        df_out["sira_degisimi"] = float("nan")

    return _ensure_no_null_strings(df_out)


def evaluate_leave_one_tree_out(
    df_proc: pd.DataFrame,
    records: Sequence[SpektrumKaydi],
    wavelengths: np.ndarray | None = None,
) -> dict[str, Any]:
    """Her ağacın tüm tekrarlarını dışarıda bırakarak bağımsız ağaç düzeyinde çeşit tanıma doğruluğunu ölçer."""
    cols = [str(c) for c in df_proc.columns]
    rec_map = _build_record_map(cols, records)
    wv = (
        np.asarray(wavelengths, dtype=np.float64)
        if wavelengths is not None
        else df_proc.index.to_numpy(dtype=np.float64)
    )

    tree_to_cols: dict[tuple[str, str, str], list[str]] = {}
    col_to_tree: dict[str, tuple[str, str, str]] = {}
    for col in cols:
        rec = rec_map[col]
        cesit = _extract_attr_str(rec, "tur_cesit")
        agac_id = _extract_attr_str(rec, "agac_id")
        lok = _extract_attr_str(rec, "lokasyon_bahce_parsel")
        if not cesit or not agac_id:
            continue
        t_key = (cesit, lok, agac_id)
        tree_to_cols.setdefault(t_key, []).append(col)
        col_to_tree[col] = t_key

    cesitler = sorted({tk[0] for tk in tree_to_cols})
    all_trees = list(tree_to_cols.keys())
    eval_trees = [
        tk
        for tk in all_trees
        if any(other[0] == tk[0] and other != tk for other in all_trees)
    ]

    if len(cesitler) < 2 or not eval_trees:
        return {
            "uygulanabilir": False,
            "mesaj": (
                "Bağımsız ağaç düzeyinde doğrulama için en az 2 farklı çeşit ve her çeşit için "
                "en az 2 bağımsız ağaç (`tur_cesit` ve `agac_id`) tanımlanmalıdır."
            ),
            "toplam_agac_sayisi": len(all_trees),
            "degerlendirilen_agac_sayisi": 0,
            "degerlendirilen_spektrum_sayisi": 0,
            "cesitler": cesitler,
            "agac_dogruluk_orani": float("nan"),
            "spektrum_dogruluk_orani": float("nan"),
            "karisiklik_matrisi": pd.DataFrame(),
            "karisan_ciftler": [],
            "agac_sonuclari_df": pd.DataFrame(),
        }

    eligible_cols = [c for tk in all_trees for c in tree_to_cols[tk]]
    n_elig = len(eligible_cols)
    elig_idx = {c: i for i, c in enumerate(eligible_cols)}
    mat_elig = df_proc[eligible_cols].to_numpy(dtype=np.float64)

    # Uygun olduğunda tüm uygun sütunlar arası SAM matrisini tek seferde vektörleştirilmiş hesapla
    sam_mat = np.full((n_elig, n_elig), float("nan"), dtype=np.float64)
    fin_wv = np.isfinite(wv)
    m_w = mat_elig[fin_wv, :]
    if m_w.shape[0] >= 2 and np.all(np.isfinite(m_w) == np.isfinite(m_w)[:, :1]):
        V = m_w[np.isfinite(m_w)[:, 0], :]
        if V.shape[0] >= 2:
            norms = np.linalg.norm(V, axis=0)
            zero_norm = norms == 0.0
            safe_norms = np.where(zero_norm, 1.0, norms)
            U = V / safe_norms[None, :]
            G = np.clip(U.T @ U, -1.0, 1.0)
            sam_mat = np.degrees(np.arccos(G))
            np.fill_diagonal(sam_mat, float("nan"))
            if np.any(zero_norm):
                sam_mat[zero_norm, :] = float("nan")
                sam_mat[:, zero_norm] = float("nan")
    else:
        for i in range(n_elig):
            for j in range(i + 1, n_elig):
                res = compute_selected_metrics(
                    mat_elig[:, i],
                    mat_elig[:, j],
                    wavelengths=wv,
                    selected_metrics=("SAM",),
                )
                val = float(res["sam_deg"])
                sam_mat[i, j] = val
                sam_mat[j, i] = val

    confusion = pd.DataFrame(0, index=cesitler, columns=cesitler, dtype=int)
    confusion.index.name = "Gercek_Cesit"

    spec_total = 0
    spec_correct = 0
    tree_total = 0
    tree_correct = 0
    tree_rows: list[dict[str, Any]] = []

    for tk in eval_trees:
        true_cesit, lok, agac_id = tk
        test_cols = tree_to_cols[tk]
        ref_cols = [c for other_tk in all_trees if other_tk != tk for c in tree_to_cols[other_tk]]
        ref_indices = np.array([elig_idx[c] for c in ref_cols], dtype=int)

        # 1. Spektrum (tekrar) düzeyi 1-NN
        spec_preds: list[str] = []
        for tc in test_cols:
            t_i = elig_idx[tc]
            dists = sam_mat[t_i, ref_indices]
            fin = np.where(np.isfinite(dists))[0]
            if fin.size > 0:
                best_pos = int(fin[int(np.argmin(dists[fin]))])
                pred_c = col_to_tree[ref_cols[best_pos]][0]
                spec_preds.append(pred_c)
                spec_total += 1
                if pred_c == true_cesit:
                    spec_correct += 1

        # 2. Ağaç düzeyi (ağacın tekrar ortalaması -> bağımsız ağaç referanslarına en yakın SAM)
        tree_mat = df_proc[test_cols].to_numpy(dtype=np.float64)
        valid_any = np.any(np.isfinite(tree_mat), axis=1)
        tree_mean = np.full(tree_mat.shape[0], float("nan"), dtype=np.float64)
        if np.any(valid_any):
            tree_mean[valid_any] = np.nanmean(tree_mat[valid_any, :], axis=1)

        best_ref_col = ""
        best_sam = float("nan")
        for rc in ref_cols:
            res = compute_selected_metrics(
                tree_mean,
                mat_elig[:, elig_idx[rc]],
                wavelengths=wv,
                selected_metrics=("SAM",),
            )
            sam_val = float(res["sam_deg"])
            if np.isfinite(sam_val) and (not np.isfinite(best_sam) or sam_val < best_sam):
                best_sam = sam_val
                best_ref_col = rc

        if best_ref_col:
            pred_tree_cesit = col_to_tree[best_ref_col][0]
            ref_tk = col_to_tree[best_ref_col]
            confusion.loc[true_cesit, pred_tree_cesit] += 1
            tree_total += 1
            is_correct = pred_tree_cesit == true_cesit
            if is_correct:
                tree_correct += 1
            tree_rows.append(
                {
                    "gercek_cesit": true_cesit,
                    "lokasyon": lok,
                    "agac_id": agac_id,
                    "tekrar_sayisi": len(test_cols),
                    "tahmin_cesit": pred_tree_cesit,
                    "dogru_mu": is_correct,
                    "en_yakin_referans_sutun": best_ref_col,
                    "en_yakin_referans_agac": f"{ref_tk[0]} | {ref_tk[2]}",
                    "en_yakin_sam_deg": best_sam,
                }
            )

    if tree_total == 0:
        return {
            "uygulanabilir": False,
            "mesaj": "Değerlendirilebilir ağaçlar için geçerli SAM karşılaştırması hesaplanamadı.",
            "toplam_agac_sayisi": len(all_trees),
            "degerlendirilen_agac_sayisi": 0,
            "degerlendirilen_spektrum_sayisi": spec_total,
            "cesitler": cesitler,
            "agac_dogruluk_orani": float("nan"),
            "spektrum_dogruluk_orani": float("nan"),
            "karisiklik_matrisi": pd.DataFrame(),
            "karisan_ciftler": [],
            "agac_sonuclari_df": pd.DataFrame(),
        }

    karisan_ciftler: list[dict[str, Any]] = []
    for t_c in cesitler:
        for p_c in cesitler:
            if t_c != p_c:
                cnt = int(confusion.loc[t_c, p_c])
                if cnt > 0:
                    karisan_ciftler.append({"gercek": t_c, "tahmin": p_c, "adet": cnt})
    karisan_ciftler.sort(key=lambda item: -item["adet"])

    tree_acc = float(tree_correct / tree_total)
    spec_acc = float(spec_correct / spec_total) if spec_total > 0 else float("nan")
    agac_df = _ensure_no_null_strings(pd.DataFrame(tree_rows))

    return {
        "uygulanabilir": True,
        "mesaj": (
            f"Bağımsız ağaç doğrulaması: {tree_total} ağaçta %{tree_acc * 100.0:.1f} "
            f"({tree_correct}/{tree_total}), spektrum düzeyinde %{spec_acc * 100.0:.1f} "
            f"({spec_correct}/{spec_total}) doğruluk."
        ),
        "toplam_agac_sayisi": len(all_trees),
        "degerlendirilen_agac_sayisi": tree_total,
        "degerlendirilen_spektrum_sayisi": spec_total,
        "cesitler": cesitler,
        "agac_dogruluk_orani": tree_acc,
        "spektrum_dogruluk_orani": spec_acc,
        "karisiklik_matrisi": confusion,
        "karisan_ciftler": karisan_ciftler,
        "agac_sonuclari_df": agac_df,
    }


def _regional_columns(selected_metrics: Sequence[str]) -> list[str]:
    """Seçili metriklere göre bölgesel sonuç tablosu sütun şemasını döndürür."""
    cols = [
        "alt_grup",
        "ornek_a",
        "ornek_b",
        "etiket_a",
        "etiket_b",
        "cift_etiket",
        "kosul_a",
        "kosul_b",
        "spektral_bolge",
        "spektral_bolge_etiket",
        "aralik_min_nm",
        "aralik_maks_nm",
        "gecerli_bant_sayisi",
        "yeterli_bant",
        "uyari",
    ]
    if "SAM" in selected_metrics:
        cols.extend(["sam_deg", "sam_rad"])
    if "MdAD" in selected_metrics:
        cols.extend(["medyan_mutlak_fark", "medyan_goreli_fark"])
    if "SID" in selected_metrics:
        cols.append("sid")
    if "SCM" in selected_metrics:
        cols.append("scm")
    return cols


def run_general_comparison(
    df_raw: pd.DataFrame,
    df_masked: pd.DataFrame,
    records: Sequence[SpektrumKaydi],
    profile: AnalizProfili,
    pair_cols: tuple[str, str] | None = None,
    sessions: Sequence[OlcumOturumu] = (),
) -> dict[str, Any]:
    """Esnek analiz profiline göre ön işleme, ikili/grup/koşul karşılaştırma ve duyarlılık analizi çalıştırır."""
    if len(df_masked.columns) < 2:
        raise ValueError("Spektral karşılaştırma için en az 2 spektrum sütunu gereklidir.")

    selected_metrics = normalize_selected_metrics(profile.secili_metrikler)
    work_masked = _apply_excluded_ranges(df_masked, profile.dislanan_araliklar_nm)
    columns = [str(c) for c in work_masked.columns]

    rec_map = _build_record_map(columns, records)
    rec_list = [rec_map[c] for c in columns]
    raw_labels = [rec_map[c].etiket or c for c in columns]
    if len(set(raw_labels)) == len(raw_labels):
        label_map = dict(zip(columns, raw_labels))
    else:
        label_map = {c: c for c in columns}

    # 1. Ön işleme: yapılandırılabilir splice + opsiyonel serbest Savitzky-Golay
    df_spliced, splice_validation_df = apply_configurable_splice_df(
        work_masked,
        sheet_name=profile.profil_adi or "Genel",
        mode=profile.splice_modu,
        junction_nm=profile.junction_nm,
        deadband=profile.splice_esigi,
    )
    splice_validation_df = _ensure_no_null_strings(splice_validation_df)

    if profile.apply_savgol:
        configured_junctions = [float(j) for j in profile.cihaz_profili.dedektor_gecisleri_nm]
        if float(profile.junction_nm) not in configured_junctions:
            configured_junctions.append(float(profile.junction_nm))
        df_proc = apply_arbitrary_savgol_df(
            df_spliced,
            window_length=profile.savgol_window,
            polyorder=profile.savgol_polyorder,
            junctions_nm=sorted(set(configured_junctions)),
        )
    else:
        df_proc = df_spliced.copy()

    # 2. Analiz bölgeleri ve karşılaştırma çiftleri
    wv = df_proc.index.to_numpy(dtype=np.float64)
    regions = resolve_analysis_regions(
        wv,
        bolge_modu=profile.bolge_modu,
        junction_nm=profile.junction_nm,
    )
    pairs, pair_warnings = _resolve_comparison_pairs(
        columns=columns,
        rec_map=rec_map,
        profile=profile,
        pair_cols=pair_cols,
    )

    # 3. Splice en yakın komşu duyarlılık denetimi (3+ spektrum ve splice != 'none')
    splice_enabled = profile.splice_modu != "none"
    splice_sensitivity_df, switch_info = _build_splice_sensitivity_summary(
        columns=columns,
        label_map=label_map,
        df_ham=work_masked,
        df_spliced=df_spliced,
        wavelengths=wv,
        splice_enabled=splice_enabled,
    )
    switched_cols = [c for c in columns if switch_info[c][2]]

    # 4. Bölgesel metrik hesaplaması (vektörleştirilmiş hızlı yol + karışık NaN yedeği)
    reg_cols = _regional_columns(selected_metrics)
    if pairs:
        col_to_idx = {c: i for i, c in enumerate(columns)}
        idx_a = np.array([col_to_idx[p[1]] for p in pairs], dtype=int)
        idx_b = np.array([col_to_idx[p[2]] for p in pairs], dtype=int)
        mat_proc = df_proc[columns].to_numpy(dtype=np.float64)

        alt_gruplar = [p[0] for p in pairs]
        ornek_a = [p[1] for p in pairs]
        ornek_b = [p[2] for p in pairs]
        etiket_a = [label_map[c] for c in ornek_a]
        etiket_b = [label_map[c] for c in ornek_b]
        cift_etiket = [f"{la} – {lb}" for la, lb in zip(etiket_a, etiket_b)]
        kosul_a = [p[3] for p in pairs]
        kosul_b = [p[4] for p in pairs]

        region_frames: list[pd.DataFrame] = []
        for region_name, band_range in regions.items():
            vec_res = _compute_region_pair_metrics_vectorized(
                mat_proc, wv, band_range, idx_a, idx_b, selected_metrics
            )
            reg_label = get_region_display_label(region_name, band_range)
            rmin = float(band_range[0])
            rmax = float(band_range[1])

            if vec_res is not None:
                reg_dict: dict[str, Any] = {
                    "alt_grup": alt_gruplar,
                    "ornek_a": ornek_a,
                    "ornek_b": ornek_b,
                    "etiket_a": etiket_a,
                    "etiket_b": etiket_b,
                    "cift_etiket": cift_etiket,
                    "kosul_a": kosul_a,
                    "kosul_b": kosul_b,
                    "spektral_bolge": region_name,
                    "spektral_bolge_etiket": reg_label,
                    "aralik_min_nm": rmin,
                    "aralik_maks_nm": rmax,
                    **vec_res,
                }
                region_frames.append(pd.DataFrame(reg_dict)[reg_cols])
            else:
                fallback_rows: list[dict[str, Any]] = []
                for p_i, (alt_grup, col_a, col_b, ka, kb) in enumerate(pairs):
                    m_dict = compute_selected_metrics(
                        mat_proc[:, idx_a[p_i]],
                        mat_proc[:, idx_b[p_i]],
                        wavelengths=wv,
                        band_range=band_range,
                        selected_metrics=selected_metrics,
                    )
                    fallback_rows.append(
                        {
                            "alt_grup": alt_grup,
                            "ornek_a": col_a,
                            "ornek_b": col_b,
                            "etiket_a": etiket_a[p_i],
                            "etiket_b": etiket_b[p_i],
                            "cift_etiket": cift_etiket[p_i],
                            "kosul_a": ka,
                            "kosul_b": kb,
                            "spektral_bolge": region_name,
                            "spektral_bolge_etiket": reg_label,
                            "aralik_min_nm": rmin,
                            "aralik_maks_nm": rmax,
                            **m_dict,
                        }
                    )
                region_frames.append(pd.DataFrame(fallback_rows)[reg_cols])

        regional_df = _ensure_no_null_strings(pd.concat(region_frames, ignore_index=True))
    else:
        regional_df = pd.DataFrame(columns=reg_cols)

    # 5. Tam spektrum tablosu + splice_duyarli bayrağı
    if "Tum_Gecerli_Bantlar" in regions:
        full_region_name = "Tum_Gecerli_Bantlar"
    elif "Tum_Spektrum" in regions:
        full_region_name = "Tum_Spektrum"
    else:
        full_region_name = next(iter(regions.keys()))

    full_df = regional_df[regional_df["spektral_bolge"] == full_region_name].reset_index(drop=True).copy()
    if full_df.empty:
        full_df["splice_duyarli"] = pd.Series(dtype=bool)
        full_df["splice_duyarli_etiket"] = pd.Series(dtype=str)
    else:
        if not splice_enabled:
            sens_flags = [False] * len(full_df)
            sens_labels = [""] * len(full_df)
        else:
            sens_flags = [
                _is_pair_splice_sensitive(str(ca), str(cb), switch_info)
                for ca, cb in zip(full_df["ornek_a"], full_df["ornek_b"])
            ]
            sens_labels = [SPLICE_SENSITIVE_LABEL if flag else "" for flag in sens_flags]
        full_df["splice_duyarli"] = sens_flags
        full_df["splice_duyarli_etiket"] = sens_labels
    full_df = _ensure_no_null_strings(full_df)

    # 6. Simetrik N×N metrik matrisleri
    pair_cols_used = (pairs[0][1], pairs[0][2]) if profile.karsilastirma_modu == "pair" and pairs else None
    matrices = _build_metric_matrices(
        columns=columns,
        label_map=label_map,
        full_df=full_df,
        selected_metrics=selected_metrics,
        karsilastirma_modu=profile.karsilastirma_modu,
        pair_cols_used=pair_cols_used,
    )

    # 7. Ham vs Splice duyarlılık tablosu
    ham_vs_splice_df = _build_general_ham_vs_splice_df(
        pairs=pairs,
        label_map=label_map,
        df_ham=work_masked,
        df_spliced=df_spliced,
        wavelengths=wv,
        switch_info=switch_info,
        splice_enabled=splice_enabled,
    )

    # 8. Örnekleme ve metodolojik uyarılar
    sampling_summary = summarize_sampling_and_sessions(rec_list, sessions=sessions)
    warnings = list(sampling_summary.get("warnings", []))
    warnings.extend(pair_warnings)
    if switched_cols:
        switched_labels = ", ".join(label_map[c] for c in switched_cols)
        warnings.append(
            f"Splice duyarlılığı: {len(switched_cols)} spektrumun en yakın SAM eşleşmesi "
            f"splice düzeltmesi sonrası değişti ({switched_labels})."
        )
    if not regional_df.empty:
        insuff_mask = ~regional_df["yeterli_bant"].astype(bool)
        if bool(insuff_mask.any()):
            insufficient_regions = sorted(
                regional_df.loc[insuff_mask, "spektral_bolge_etiket"].astype(str).unique().tolist()
            )
            warnings.append(
                f"Yetersiz bant uyarısı: {', '.join(insufficient_regions)} bölgesinde en az 2 geçerli bant bulunamadı."
            )

    # 9. Bağımsız ağaç düzeyinde çapraz doğrulama (Leave-One-Tree-Out)
    tree_cv = evaluate_leave_one_tree_out(df_proc, rec_list, wavelengths=wv)

    tables: dict[str, pd.DataFrame] = {
        "Tam_Spektrum_Sonuclar": full_df,
        "Bolgesel_Sonuclar": regional_df,
        "Splice_Dogrulama": splice_validation_df,
        "Ham_vs_Splice_SAM": ham_vs_splice_df,
        "Splice_Duyarlilik": splice_sensitivity_df,
    }
    if tree_cv.get("uygulanabilir"):
        tables["Agac_Capraz_Dogrulama"] = tree_cv["agac_sonuclari_df"]
        tables["Agac_Karisiklik_Matrisi"] = tree_cv["karisiklik_matrisi"]
    for metric, mat_df in matrices.items():
        tables[f"Matris_{metric}"] = mat_df

    return {
        "profile": profile,
        "selected_metrics": list(selected_metrics),
        "regions": regions,
        "df_raw": df_raw,
        "df_masked": work_masked,
        "df_spliced": df_spliced,
        "df_proc": df_proc,
        "full_df": full_df,
        "regional_df": regional_df,
        "matrices": matrices,
        "splice_validation_df": splice_validation_df,
        "ham_vs_splice_df": ham_vs_splice_df,
        "splice_sensitivity_df": splice_sensitivity_df,
        "tree_cv": tree_cv,
        "splice_duyarli_ornekler": switched_cols,
        "splice_duyarli_sayisi": len(switched_cols),
        "sampling_summary": sampling_summary,
        "warnings": list(dict.fromkeys(w for w in warnings if w)),
        "methodological_note": METHODOLOGICAL_NOTE_TEXT,
        "tables": tables,
    }


def _extract_scenario_pair_specs(
    s1: Scenario1Result,
    s2_d2: Scenario2Result,
    s2_d1: Scenario2Result,
    s3: Scenario3Result,
) -> list[tuple[str, str, str, str, str]]:
    """Dört senaryodan tüm izolasyonlu çift listesini `(senaryo, alt_grup, col_a, col_b, cift_etiket)` olarak çıkarır."""
    specs: list[tuple[str, str, str, str, str]] = []
    for _, row in s1.full_df.iterrows():
        specs.append(
            (
                "S1_Cesitler_Arasi",
                str(row["alt_grup"]),
                str(row["ornek_a"]),
                str(row["ornek_b"]),
                f"{row['cesit_a_etiket']} – {row['cesit_b_etiket']}",
            )
        )
    for scen_name, s2_res in (("S2_Mekansal_D2", s2_d2), ("S2_Mekansal_D1", s2_d1)):
        for _, row in s2_res.full_df.iterrows():
            specs.append(
                (
                    scen_name,
                    str(row["alt_grup"]),
                    str(row["ornek_a"]),
                    str(row["ornek_b"]),
                    f"{row['cesit_etiket']}: {row['lokasyon_a_etiket']} – {row['lokasyon_b_etiket']}",
                )
            )
    for _, row in s3.full_df.iterrows():
        specs.append(
            (
                "S3_Zamansal",
                str(row["alt_grup"]),
                str(row["ornek_a"]),
                str(row["ornek_b"]),
                f"{row['cift_etiket']} (d1–d2)",
            )
        )
    return specs


def _compute_olive_regions_table(
    corr_sheets: Mapping[str, pd.DataFrame],
    pair_specs: Sequence[tuple[str, str, str, str, str]],
    bolge_modu: str,
    selected_metrics: Sequence[str],
    junction_nm: float = 1000.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Zeytin senaryo çiftleri için belirtilen bölge modunda metrik detay ve özet tablolarını üretir."""
    rows: list[dict[str, Any]] = []
    region_cache: dict[str, dict[str, tuple[float, float]]] = {}

    for senaryo, alt_grup, col_a, col_b, cift_etiket in pair_specs:
        df_sc = corr_sheets[senaryo]
        wv = df_sc.index.to_numpy(dtype=np.float64)
        if senaryo not in region_cache:
            region_cache[senaryo] = resolve_analysis_regions(
                wv,
                bolge_modu=bolge_modu,
                junction_nm=junction_nm,
            )
        regions = region_cache[senaryo]
        vec_a = df_sc[col_a].to_numpy(dtype=np.float64)
        vec_b = df_sc[col_b].to_numpy(dtype=np.float64)

        for region_name, band_range in regions.items():
            m_dict = compute_selected_metrics(
                vec_a,
                vec_b,
                wavelengths=wv,
                band_range=band_range,
                selected_metrics=selected_metrics,
            )
            rows.append(
                {
                    "senaryo": senaryo,
                    "alt_grup": alt_grup,
                    "ornek_a": col_a,
                    "ornek_b": col_b,
                    "cift_etiket": cift_etiket,
                    "spektral_bolge": region_name,
                    "spektral_bolge_etiket": REGION_DISPLAY_LABELS.get(region_name, region_name),
                    **m_dict,
                }
            )

    detail_df = _ensure_no_null_strings(pd.DataFrame(rows))
    if detail_df.empty:
        return detail_df, pd.DataFrame()

    summary_rows: list[dict[str, Any]] = []
    group_keys = ["senaryo", "spektral_bolge", "spektral_bolge_etiket"]
    for (senaryo, bolge, bolge_etiket), grp in detail_df.groupby(group_keys, sort=False):
        s_row: dict[str, Any] = {
            "senaryo": senaryo,
            "spektral_bolge": bolge,
            "spektral_bolge_etiket": bolge_etiket,
            "gecerli_bant_sayisi": int(grp["gecerli_bant_sayisi"].iloc[0]),
            "cift_sayisi": int(len(grp)),
        }
        for metric in selected_metrics:
            col_key, _ = _METRIC_MATRIX_INFO[metric]
            vals = grp[col_key].dropna()
            if vals.empty:
                s_row[f"{col_key}_ort"] = float("nan")
                s_row[f"{col_key}_ss"] = float("nan")
                s_row[f"{col_key}_min"] = float("nan")
                s_row[f"{col_key}_maks"] = float("nan")
            else:
                std_val = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                s_row[f"{col_key}_ort"] = float(vals.mean())
                s_row[f"{col_key}_ss"] = 0.0 if not math.isfinite(std_val) else std_val
                s_row[f"{col_key}_min"] = float(vals.min())
                s_row[f"{col_key}_maks"] = float(vals.max())
        summary_rows.append(s_row)

    summary_df = _ensure_no_null_strings(pd.DataFrame(summary_rows))
    return detail_df, summary_df


def run_olive_profile_analysis(
    excel_path: str | Path,
    splice_modu: str = "multiplicative",
    splice_esigi: float = 0.002,
    selected_metrics: Sequence[str] = ("SAM", "MdAD", "SID", "SCM"),
    bolge_modu: str = "iki_bolgeli",
    apply_savgol: bool = False,
    *,
    include_wilcoxon: bool = True,
    include_stat_tests: bool = False,
    tost_config: TostConfig | None = None,
) -> dict[str, Any]:
    """Mevcut zeytin ASD profilini 4 sekmede tam geriye dönük uyumlu parity ile çalıştırır.

    - `run_scenario_1/2/3` ile birebir referans çıktılarını korur (`S1=91`, `S2_D2=18`, `S2_D1=6`, `S3=6`).
    - Ek olarak tüm senaryolar için iki bölgeli (`350–1000 nm` / `1001–2364 nm`) ve detektör düzeyli
      (`SWIR1`, `SWIR2`) seçili metrik tablolarını üretir.
    - S1 en yakın çeşit eşleşmelerinde ham vs splice `splice_duyarli` bayraklarını hesaplar.
    """
    metrics = normalize_selected_metrics(selected_metrics)
    if bolge_modu not in SUPPORTED_REGION_MODES:
        raise ValueError(
            f"Geçersiz bölge modu: {bolge_modu!r}. Desteklenen modlar: {SUPPORTED_REGION_MODES}"
        )

    cfg = PreprocessConfig(
        apply_splice=(splice_modu != "none"),
        splice_mode=splice_modu,
        splice_deadband=float(splice_esigi),
        apply_savgol=bool(apply_savgol),
    )
    tost_cfg = tost_config or TostConfig()
    wilcoxon_enabled = bool(include_wilcoxon or include_stat_tests)

    # 1. Veri yükleme ve ön işleme
    raw_sheets = load_all_sheets(excel_path, sheets=EXPECTED_SHEETS, validate=True)
    spliced_sheets: dict[str, pd.DataFrame] = {}
    corr_sheets: dict[str, pd.DataFrame] = {}
    splice_val_frames: list[pd.DataFrame] = []

    for sheet_name, df_raw in raw_sheets.items():
        df_spliced, df_proc, val_df = preprocess_dataframe_with_steps(
            df_raw, config=cfg, sheet_name=sheet_name
        )
        spliced_sheets[sheet_name] = df_spliced
        corr_sheets[sheet_name] = df_proc
        if not val_df.empty:
            splice_val_frames.append(val_df)

    splice_val_df = (
        pd.concat(splice_val_frames, ignore_index=True)
        if splice_val_frames
        else pd.DataFrame(columns=list(SPLICE_VALIDATION_COLUMNS))
    )
    splice_val_df = _ensure_no_null_strings(splice_val_df)

    # 2. Referans senaryolar (mevcut main.py ile birebir sayısal parity)
    friedman_df: pd.DataFrame | None = None
    if include_stat_tests:
        friedman_df = run_friedman_tests(
            df_s1=corr_sheets["S1_Cesitler_Arasi"],
            df_s2_d2=corr_sheets["S2_Mekansal_D2"],
            df_s2_d1=corr_sheets["S2_Mekansal_D1"],
        )

    s1 = run_scenario_1(
        corr_sheets["S1_Cesitler_Arasi"],
        tost_config=tost_cfg,
        include_stat_tests=include_stat_tests,
        include_wilcoxon=wilcoxon_enabled,
    )
    s2_d2 = run_scenario_2(
        corr_sheets["S2_Mekansal_D2"],
        scenario_name="S2_Mekansal_D2",
        expected_period="d2",
        tost_config=tost_cfg,
        include_stat_tests=include_stat_tests,
        include_wilcoxon=wilcoxon_enabled,
    )
    s2_d1 = run_scenario_2(
        corr_sheets["S2_Mekansal_D1"],
        scenario_name="S2_Mekansal_D1",
        expected_period="d1",
        tost_config=tost_cfg,
        include_stat_tests=include_stat_tests,
        include_wilcoxon=wilcoxon_enabled,
    )
    s3 = run_scenario_3(
        corr_sheets["S3_Zamansal"],
        tost_config=tost_cfg,
        include_stat_tests=include_stat_tests,
        include_wilcoxon=wilcoxon_enabled,
    )

    raw_vs_splice_df = build_raw_vs_splice_sam_table(
        raw_sheets=raw_sheets,
        corr_sheets=spliced_sheets,
        s1=s1,
        s2_d2=s2_d2,
        s2_d1=s2_d1,
        s3=s3,
    )
    s2_summary_all = pd.concat([s2_d2.summary_df, s2_d1.summary_df], ignore_index=True)
    alt_bolge_detay, alt_bolge_ozet = build_subregion_tables(
        s1,
        s2_d2,
        s2_d1,
        s3,
        include_stat_tests=include_stat_tests,
        include_wilcoxon=wilcoxon_enabled,
    )

    # 3. S1 en yakın çeşit eşleşmelerinde ham vs splice splice_duyarli bayrakları
    df_s1_raw = raw_sheets["S1_Cesitler_Arasi"]
    df_s1_spl = spliced_sheets["S1_Cesitler_Arasi"]
    s1_cols = [str(c) for c in df_s1_raw.columns]
    s1_metas: dict[str, SampleMeta] = {col: parse_sample_column(col) for col in s1_cols}
    s1_label_map = {col: s1_metas[col].cultivar_label for col in s1_cols}
    s1_wv = df_s1_raw.index.to_numpy(dtype=np.float64)

    s1_nearest_df, s1_switch_info = _build_splice_sensitivity_summary(
        columns=s1_cols,
        label_map=s1_label_map,
        df_ham=df_s1_raw,
        df_spliced=df_s1_spl,
        wavelengths=s1_wv,
        splice_enabled=(splice_modu != "none"),
    )
    s1_nearest_df.insert(1, "cesit", [s1_metas[c].cultivar for c in s1_cols])
    s1_nearest_df.insert(2, "cesit_etiket", [s1_metas[c].cultivar_label for c in s1_cols])
    s1_nearest_df = _ensure_no_null_strings(s1_nearest_df)

    # Ham_vs_Splice_SAM tablosuna S1 çiftleri için splice_duyarli bayraklarını ekle
    sens_flags: list[bool] = []
    sens_labels: list[str] = []
    for _, row in raw_vs_splice_df.iterrows():
        if str(row["senaryo"]) == "S1_Cesitler_Arasi":
            flag = _is_pair_splice_sensitive(
                str(row["ornek_a"]),
                str(row["ornek_b"]),
                s1_switch_info,
            )
        else:
            flag = False
        sens_flags.append(flag)
        sens_labels.append(SPLICE_SENSITIVE_LABEL if flag else "")
    raw_vs_splice_df["splice_duyarli"] = sens_flags
    raw_vs_splice_df["splice_duyarli_etiket"] = sens_labels
    raw_vs_splice_df = _ensure_no_null_strings(raw_vs_splice_df)

    # 4. İki bölgeli (350-1000 / 1001-2364) ve detektör düzeyli (SWIR1, SWIR2) metrik tabloları
    pair_specs = _extract_scenario_pair_specs(s1, s2_d2, s2_d1, s3)
    two_region_df, two_region_summary_df = _compute_olive_regions_table(
        corr_sheets=corr_sheets,
        pair_specs=pair_specs,
        bolge_modu="iki_bolgeli",
        selected_metrics=metrics,
        junction_nm=float(cfg.junction_nm),
    )
    detector_region_df, detector_region_summary_df = _compute_olive_regions_table(
        corr_sheets=corr_sheets,
        pair_specs=pair_specs,
        bolge_modu="dedektor_ayrintili",
        selected_metrics=metrics,
        junction_nm=float(cfg.junction_nm),
    )

    if bolge_modu == "iki_bolgeli":
        active_regional_df = two_region_df
    elif bolge_modu == "dedektor_ayrintili":
        active_regional_df = detector_region_df
    elif bolge_modu == "biyofiziksel_alt_bolgeler":
        active_regional_df = alt_bolge_detay
    else:
        active_regional_df, _ = _compute_olive_regions_table(
            corr_sheets=corr_sheets,
            pair_specs=pair_specs,
            bolge_modu=bolge_modu,
            selected_metrics=metrics,
            junction_nm=float(cfg.junction_nm),
        )

    s1_switched_cultivars = [
        str(row["cesit_etiket"])
        for _, row in s1_nearest_df.iterrows()
        if bool(row["splice_duyarli"])
    ]

    tables: dict[str, pd.DataFrame] = {
        "Splice_Dogrulama": splice_val_df,
        "Ham_vs_Splice_SAM": raw_vs_splice_df,
        "S1_En_Yakin_Eslesme": s1_nearest_df,
    }
    if include_stat_tests and friedman_df is not None:
        tables["Friedman_Ozet"] = friedman_df

    tables.update(
        {
            "S1_Ikili_Sonuclar": s1.full_df,
            "S1_Matris_SAM_Deg": s1.matrices["SAM_deg"],
            "S1_Matris_Medyan_Fark": s1.matrices["Medyan_Mutlak_Fark"],
            "S1_Matris_SID": s1.matrices["SID"],
            "S1_Matris_SCM": s1.matrices["SCM"],
            "S1_Matris_CDF_KS": s1.matrices["CDF_KS"],
        }
    )
    if wilcoxon_enabled:
        tables["S1_Matris_p_fdr"] = s1.matrices["p_fdr"]
    if include_stat_tests:
        tables["S1_Matris_TOST_Sekil"] = s1.matrices["TOST_Sekil"]

    tables.update(
        {
            "S2_Mekansal_D2": s2_d2.full_df,
            "S2_Mekansal_D1": s2_d1.full_df,
            "S2_AltGrup_Ozet": s2_summary_all,
            "S3_Zamansal": s3.full_df,
            "Iki_Bolge_Detay": two_region_df,
            "Iki_Bolge_Ozet": two_region_summary_df,
            "Dedektor_Bolge_Detay": detector_region_df,
            "Dedektor_Bolge_Ozet": detector_region_summary_df,
            "Alt_Bolge_Detay": alt_bolge_detay,
            "Alt_Bolge_Ozet": alt_bolge_ozet,
        }
    )

    return {
        "config": cfg,
        "splice_modu": splice_modu,
        "splice_esigi": float(splice_esigi),
        "bolge_modu": bolge_modu,
        "selected_metrics": list(metrics),
        "raw_sheets": raw_sheets,
        "spliced_sheets": spliced_sheets,
        "corr_sheets": corr_sheets,
        "splice_validation": splice_val_df,
        "raw_vs_splice_sam": raw_vs_splice_df,
        "friedman": friedman_df,
        "s1": s1,
        "s2_d2": s2_d2,
        "s2_d1": s2_d1,
        "s3": s3,
        "s1_nearest_matches_df": s1_nearest_df,
        "s1_splice_duyarli_cesitler": s1_switched_cultivars,
        "s1_splice_duyarli_sayisi": len(s1_switched_cultivars),
        "two_region_df": two_region_df,
        "two_region_summary_df": two_region_summary_df,
        "detector_region_df": detector_region_df,
        "detector_region_summary_df": detector_region_summary_df,
        "regional_df": active_regional_df,
        "alt_bolge_detay": alt_bolge_detay,
        "alt_bolge_ozet": alt_bolge_ozet,
        "methodological_note": METHODOLOGICAL_NOTE_TEXT,
        "tables": tables,
    }
