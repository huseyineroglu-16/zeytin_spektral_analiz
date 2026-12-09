"""Dedektör geçiş (splice) taraması, oturum/tekrar tanılaması ve üç yönlü önizleme modülü."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from src.io_utils import parse_sample_column
from src.metrics import (
    compute_amplitude_difference_metrics,
    compute_sam,
    compute_scm,
    compute_sid,
)
from src.models import OlcumOturumu, SpektrumKaydi
from src.preprocess import (
    DEFAULT_SPLICE_DEADBAND,
    SPLICE_JUNCTION_NM,
    apply_configurable_splice,
    apply_configurable_splice_df,
)

DEFAULT_JUNCTIONS_NM: tuple[float, ...] = (1000.0, 1800.0)
DEFAULT_SCAN_THRESHOLD: float = DEFAULT_SPLICE_DEADBAND
DEFAULT_SLOPE_BANDS: int = 10
MAX_JUNCTION_SEARCH_WINDOW_NM: float = 25.0

OUTLIER_CHECK_REGIONS: dict[str, tuple[float, float]] = {
    "VIS": (500.0, 680.0),
    "NIR": (760.0, 950.0),
    "SWIR1": (1500.0, 1750.0),
    "SWIR2": (2000.0, 2300.0),
}

SPLICE_MODE_ORDER: tuple[str, ...] = ("none", "additive", "multiplicative")
SPLICE_MODE_LABELS: dict[str, str] = {
    "none": "Düzeltmesiz",
    "additive": "Toplamsal",
    "multiplicative": "Çarpımsal",
}

YON_DEGISIMI_TANISI: str = (
    "Aynı ağacın tekrarlarında sıçrama yön değiştiriyor; prob açısı, rüzgâr veya "
    "dedektörlerin farklı oranlarda güneşli yaprak/gölge/toprak görmesi "
    "(görüş alanı farkı) olası. Otomatik düzeltme önerilmez."
)

KONTROLSUZ_DURUM_MESAJI: str = (
    "Düzeltme türü belirsiz — Bağımsız kontrol paneli verisi yoksa başlangıç seçeneği: Düzeltmesiz."
)


def _validate_1d_spectrum(
    wavelengths: ArrayLike,
    reflectance: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Dalga boyu ve yansıtım dizilerini 1B float64 biçiminde doğrular."""
    wv = np.asarray(wavelengths, dtype=np.float64)
    r = np.asarray(reflectance, dtype=np.float64)
    if wv.ndim != 1 or r.ndim != 1 or wv.shape != r.shape:
        raise ValueError("wavelengths ve reflectance aynı uzunlukta 1B diziler olmalıdır.")
    return wv, r


def _sorted_finite_spectrum(
    wavelengths: ArrayLike,
    reflectance: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Sonlu dalga boyu-yansıtım çiftlerini artan dalga boyuna göre sıralar."""
    wv, r = _validate_1d_spectrum(wavelengths, reflectance)
    finite_mask = np.isfinite(wv) & np.isfinite(r)
    wv_f = wv[finite_mask]
    r_f = r[finite_mask]
    if wv_f.size > 1 and np.any(np.diff(wv_f) < 0.0):
        order = np.argsort(wv_f, kind="mergesort")
        wv_f = wv_f[order]
        r_f = r_f[order]
    return wv_f, r_f


def _project_linear_edge(
    wv_seg: np.ndarray,
    r_seg: np.ndarray,
    target_wv: float,
) -> float:
    """Yerel bant penceresine doğrusal eğilim oturtarak `target_wv` değerini öngörür."""
    if wv_seg.size == 0:
        return 0.0
    if wv_seg.size == 1:
        return float(r_seg[0])

    x_mean = float(np.mean(wv_seg))
    y_mean = float(np.mean(r_seg))
    dx = wv_seg - x_mean
    denom = float(np.dot(dx, dx))
    if denom <= 1e-12:
        return y_mean

    slope = float(np.dot(dx, r_seg - y_mean) / denom)
    return float(y_mean + slope * (float(target_wv) - x_mean))


def _contiguous_second_diffs(wv_seg: np.ndarray, r_seg: np.ndarray) -> np.ndarray:
    """Büyük dalga boyu boşluklarını aşmadan ikinci fark mutlak değerlerini döndürür."""
    if wv_seg.size < 3:
        return np.array([], dtype=np.float64)
    dw = np.diff(wv_seg)
    valid = (dw[:-1] <= MAX_JUNCTION_SEARCH_WINDOW_NM) & (
        dw[1:] <= MAX_JUNCTION_SEARCH_WINDOW_NM
    )
    if not np.any(valid):
        return np.array([], dtype=np.float64)
    return np.abs(np.diff(r_seg, n=2))[valid]


def _estimate_local_noise(
    wv_left: np.ndarray,
    r_left: np.ndarray,
    wv_right: np.ndarray,
    r_right: np.ndarray,
    noise_bands: int,
) -> float:
    """Geçişin sol ve sağ komşu bantlarındaki ikinci farkların medyanıyla yerel gürültüyü kestirir."""
    d2_parts: list[np.ndarray] = []
    left_d2 = _contiguous_second_diffs(wv_left[-noise_bands:], r_left[-noise_bands:])
    if left_d2.size > 0:
        d2_parts.append(left_d2)
    right_d2 = _contiguous_second_diffs(wv_right[:noise_bands], r_right[:noise_bands])
    if right_d2.size > 0:
        d2_parts.append(right_d2)
    if not d2_parts:
        return 0.0
    combined = np.concatenate(d2_parts)
    return float(np.median(combined)) if combined.size > 0 else 0.0


def _scan_empty_junction_steps(
    wv_f: np.ndarray,
    r_f: np.ndarray,
    threshold: float,
    slope_bands: int,
) -> list[dict[str, Any]]:
    """Geçiş listesi boş olduğunda tüm spektrumu ani adım değişimleri için tarar."""
    if wv_f.size < 2:
        return []

    dw = np.diff(wv_f)
    dr = np.diff(r_f)
    d2_all = _contiguous_second_diffs(wv_f, r_f)
    med_d2 = float(np.median(d2_all)) if d2_all.size > 0 else 0.0
    cutoff = max(float(threshold), 8.0 * med_d2)

    findings: list[dict[str, Any]] = []
    for idx in range(dr.size):
        step_wv = float(dw[idx])
        if step_wv <= 0.0 or step_wv > MAX_JUNCTION_SEARCH_WINDOW_NM:
            continue

        direct_jump = float(dr[idx])
        if abs(direct_jump) <= cutoff:
            continue

        # Kırmızı kenar gibi sürekli eğimleri yanlışlıkla ani sıçrama saymamak için yerel komşu eğimi çıkarılır
        neighbor_slopes: list[float] = []
        if idx > 0 and 0.0 < dw[idx - 1] <= MAX_JUNCTION_SEARCH_WINDOW_NM:
            neighbor_slopes.append(float(dr[idx - 1] / dw[idx - 1]))
        if idx + 1 < dr.size and 0.0 < dw[idx + 1] <= MAX_JUNCTION_SEARCH_WINDOW_NM:
            neighbor_slopes.append(float(dr[idx + 1] / dw[idx + 1]))

        expected_step = float(np.mean(neighbor_slopes)) * step_wv if neighbor_slopes else 0.0
        slope_adj_jump = direct_jump - expected_step
        if abs(slope_adj_jump) <= cutoff:
            continue

        # Raporlama için geçişin sol/sağ yerel pencere gürültüsünü de hesapla
        l_start = max(0, idx + 1 - slope_bands)
        r_end = min(wv_f.size, idx + 1 + slope_bands)
        local_noise = _estimate_local_noise(
            wv_f[l_start : idx + 1],
            r_f[l_start : idx + 1],
            wv_f[idx + 1 : r_end],
            r_f[idx + 1 : r_end],
            max(slope_bands, 10),
        )
        if local_noise == 0.0:
            local_noise = med_d2

        left_wv = float(wv_f[idx])
        right_wv = float(wv_f[idx + 1])
        yon = "pozitif" if direct_jump >= 0.0 else "negatif"
        direction_word = "yükseliyor" if direct_jump >= 0.0 else "düşüyor"
        findings.append(
            {
                "gecis_nm": left_wv,
                "durum": "Ani değişim",
                "yon": yon,
                "dogrudan_sicrama": direct_jump,
                "egim_duzeltmeli_sicrama": float(slope_adj_jump),
                "abs_sicrama": float(abs(direct_jump)),
                "yerel_gurultu": float(local_noise),
                "esik_asildi": True,
                "aciklama": (
                    f"{left_wv:g}–{right_wv:g} nm arasında yansıtım {abs(direct_jump) * 100:.2f} "
                    f"yüzde puanı {direction_word} (doğrudan: {direct_jump:+.4f}, "
                    f"eğim düzeltmeli: {slope_adj_jump:+.4f}; kesim eşiği: {cutoff:.4f})."
                ),
            }
        )

    return findings


def scan_spectrum_junctions(
    wavelengths: ArrayLike,
    reflectance: ArrayLike,
    junctions_nm: Sequence[float] | None = DEFAULT_JUNCTIONS_NM,
    threshold: float = DEFAULT_SCAN_THRESHOLD,
    slope_bands: int = DEFAULT_SLOPE_BANDS,
) -> list[dict[str, Any]]:
    """Tek bir spektrumda tanımlı dedektör geçişlerini veya ani adım değişimlerini tarar."""
    if threshold < 0.0:
        raise ValueError(f"threshold negatif olamaz, verilen: {threshold}")
    if slope_bands < 1:
        raise ValueError(f"slope_bands >= 1 olmalıdır, verilen: {slope_bands}")

    wv_f, r_f = _sorted_finite_spectrum(wavelengths, reflectance)
    junction_list = [float(j) for j in junctions_nm] if junctions_nm else []

    if not junction_list:
        return _scan_empty_junction_steps(wv_f, r_f, threshold=threshold, slope_bands=slope_bands)

    results: list[dict[str, Any]] = []
    for j_nm in junction_list:
        left_mask = (wv_f <= j_nm) & ((j_nm - wv_f) <= MAX_JUNCTION_SEARCH_WINDOW_NM)
        right_mask = (wv_f > j_nm) & ((wv_f - j_nm) <= MAX_JUNCTION_SEARCH_WINDOW_NM)
        wv_left, r_left = wv_f[left_mask], r_f[left_mask]
        wv_right, r_right = wv_f[right_mask], r_f[right_mask]

        if wv_left.size == 0 or wv_right.size == 0:
            results.append(
                {
                    "gecis_nm": float(j_nm),
                    "durum": "Degerlendirilemedi",
                    "yon": "belirsiz",
                    "dogrudan_sicrama": 0.0,
                    "egim_duzeltmeli_sicrama": 0.0,
                    "abs_sicrama": 0.0,
                    "yerel_gurultu": 0.0,
                    "esik_asildi": False,
                    "aciklama": f"{j_nm:g} nm geçiş çevresindeki bantlar eksik veya dışlanmış; değerlendirilemedi.",
                }
            )
            continue

        r_left_wv = float(wv_left[-1])
        r_left_0 = float(r_left[-1])
        r_right_wv = float(wv_right[0])
        r_right_1 = float(r_right[0])

        direct_jump = float(r_right_1 - r_left_0)
        target_proj_wv = float(j_nm) + 0.5
        r_left_proj = _project_linear_edge(
            wv_left[-slope_bands:], r_left[-slope_bands:], target_proj_wv
        )
        r_right_proj = _project_linear_edge(
            wv_right[:slope_bands], r_right[:slope_bands], target_proj_wv
        )
        slope_adj_jump = float(r_right_proj - r_left_proj)
        local_noise = _estimate_local_noise(
            wv_left, r_left, wv_right, r_right, max(slope_bands, 10)
        )

        abs_jump = float(abs(direct_jump))
        esik_asildi = bool(abs_jump >= threshold)
        if direct_jump >= threshold:
            yon = "pozitif"
        elif direct_jump <= -threshold:
            yon = "negatif"
        else:
            yon = "esik_altinda"

        if esik_asildi:
            durum = "Sıçrama tespit edildi"
            direction_word = "yükseliyor" if direct_jump >= 0.0 else "düşüyor"
            aciklama = (
                f"{r_left_wv:g}–{r_right_wv:g} nm arasında yansıtım {abs_jump * 100:.2f} "
                f"yüzde puanı {direction_word} (eğim düzeltmeli: {slope_adj_jump:+.4f}). "
                f"Bu sıçrama {j_nm:g} nm dedektör geçişiyle örtüşüyor."
            )
        else:
            durum = "Eşik altında"
            aciklama = (
                f"{r_left_wv:g}–{r_right_wv:g} nm arasında yansıtım farkı {direct_jump:+.4f} "
                f"(eğim düzeltmeli: {slope_adj_jump:+.4f}) olup {threshold:g} eşiğinin altında; "
                f"{j_nm:g} nm geçişinde belirgin sıçrama yok."
            )

        results.append(
            {
                "gecis_nm": float(j_nm),
                "durum": durum,
                "yon": yon,
                "dogrudan_sicrama": direct_jump,
                "egim_duzeltmeli_sicrama": slope_adj_jump,
                "abs_sicrama": abs_jump,
                "yerel_gurultu": local_noise,
                "esik_asildi": esik_asildi,
                "aciklama": aciklama,
            }
        )

    return results


def _records_to_typed_df(
    records: Sequence[Mapping[str, Any]],
    schema: Sequence[tuple[str, str]],
) -> pd.DataFrame:
    """Kayıt listesini NaN/None içermeyen şema uyumlu DataFrame'e dönüştürür."""
    if not records:
        empty_cols: dict[str, pd.Series] = {}
        for col_name, kind in schema:
            if kind in {"float", "float_nullable"}:
                empty_cols[col_name] = pd.Series(dtype="float64")
            elif kind == "int":
                empty_cols[col_name] = pd.Series(dtype="int64")
            elif kind == "bool":
                empty_cols[col_name] = pd.Series(dtype="bool")
            else:
                empty_cols[col_name] = pd.Series(dtype="str")
        return pd.DataFrame(empty_cols)

    normalized_rows: list[dict[str, Any]] = []
    for row in records:
        clean_row: dict[str, Any] = {}
        for col_name, kind in schema:
            val = row.get(col_name)
            if kind == "str":
                clean_row[col_name] = "" if val is None else str(val)
            elif kind == "float_nullable":
                if val is None:
                    clean_row[col_name] = float("nan")
                else:
                    f_val = float(val)
                    clean_row[col_name] = f_val if np.isfinite(f_val) else float("nan")
            elif kind == "float":
                f_val = 0.0 if val is None else float(val)
                clean_row[col_name] = f_val if np.isfinite(f_val) else 0.0
            elif kind == "int":
                clean_row[col_name] = 0 if val is None else int(val)
            elif kind == "bool":
                clean_row[col_name] = bool(val)
            else:
                clean_row[col_name] = "" if val is None else val
        normalized_rows.append(clean_row)
    return pd.DataFrame(normalized_rows)


def _resolve_spectrum_record(
    col: Any,
    record_lookup: Mapping[str, SpektrumKaydi],
) -> SpektrumKaydi:
    """Sütun adına karşılık gelen `SpektrumKaydi` nesnesini bulur veya sütundan türetir."""
    col_str = str(col)
    if col_str in record_lookup:
        return record_lookup[col_str]

    try:
        meta = parse_sample_column(col_str)
        return SpektrumKaydi(
            spektrum_id=col_str,
            kaynak_sutun=col_str,
            etiket=f"{meta.location_label} - {meta.cultivar_label} ({meta.period_label})",
            tur_cesit=meta.cultivar,
            lokasyon_bahce_parsel=meta.location,
            fenolojik_donem=meta.period,
        )
    except ValueError:
        return SpektrumKaydi(
            spektrum_id=col_str,
            kaynak_sutun=col_str,
            etiket=col_str,
        )


def _build_replicate_group_key(
    rec: SpektrumKaydi,
    col_str: str,
) -> tuple[str, str]:
    """Tekrarlı ölçüm gruplaması için `(group_id, group_label)` üretir."""
    sess = rec.oturum_id.strip()
    tree = rec.agac_id.strip()
    cult = rec.tur_cesit.strip()
    loc = rec.lokasyon_bahce_parsel.strip()

    if tree:
        if sess:
            return f"session_tree::{sess}::{tree}", f"{sess} | {tree}"
        return f"tree::{tree}", tree

    if cult:
        if sess and loc:
            return f"session_loc_cult::{sess}::{loc}::{cult}", f"{sess} | {loc} | {cult}"
        if sess:
            return f"session_cult::{sess}::{cult}", f"{sess} | {cult}"
        if loc:
            return f"loc_cult::{loc}::{cult}", f"{loc} | {cult}"
        return f"cult::{cult}", cult

    if rec.tekrar_no.strip() and sess:
        return f"session_rep::{sess}", f"{sess} (Tekrarlar)"

    return f"single::{col_str}", col_str


def _build_outlier_group_key(rec: SpektrumKaydi) -> tuple[str, str] | None:
    """Aykırı/inceleme adayı taraması için `(group_id, group_label)` üretir."""
    tree = rec.agac_id.strip()
    loc = rec.lokasyon_bahce_parsel.strip()
    cult = rec.tur_cesit.strip()

    if tree:
        return f"agac::{tree}", tree
    if loc or cult:
        label = " | ".join(part for part in (loc, cult) if part)
        return f"lok_cesit::{loc}::{cult}", label
    return None


def _detect_outlier_candidates(
    df_raw: pd.DataFrame,
    col_by_str: Mapping[str, Any],
    records_by_col: Mapping[str, SpektrumKaydi],
    junction_nm: float,
) -> dict[str, tuple[bool, str]]:
    """En az 3 spektrumlu gruplarda geçiş dışı bölgelerde >=%10 düşük yansıtımı işaretler."""
    wv = df_raw.index.to_numpy(dtype=np.float64)
    groups: dict[str, list[str]] = {}
    for col_str, rec in records_by_col.items():
        if rec.olcum_hedefi.strip().lower() == "kontrol_paneli":
            continue
        group_info = _build_outlier_group_key(rec)
        if group_info is None:
            continue
        group_id, _ = group_info
        groups.setdefault(group_id, []).append(col_str)

    region_masks: dict[str, np.ndarray] = {}
    for reg_name, (low_nm, high_nm) in OUTLIER_CHECK_REGIONS.items():
        mask = np.isfinite(wv) & (wv >= low_nm) & (wv <= high_nm)
        # Eğer kullanıcı alışılmadık bir geçişi bölge içine koyarsa komşu ±5 nm bandını hariç tut
        mask &= np.abs(wv - float(junction_nm)) > 5.0
        region_masks[reg_name] = mask

    flags: dict[str, tuple[bool, str]] = {}
    for col_str, rec in records_by_col.items():
        flags[col_str] = (bool(rec.inceleme_adayi), str(rec.inceleme_nedeni))

    for members in groups.values():
        if len(members) < 3:
            continue

        member_means: dict[str, dict[str, float]] = {}
        for col_str in members:
            raw_col = col_by_str[col_str]
            r = df_raw[raw_col].to_numpy(dtype=np.float64)
            means: dict[str, float] = {}
            for reg_name, reg_mask in region_masks.items():
                valid_mask = reg_mask & np.isfinite(r)
                if np.any(valid_mask):
                    means[reg_name] = float(np.mean(r[valid_mask]))
            member_means[col_str] = means

        for col_str in members:
            low_regions: list[str] = []
            for reg_name in OUTLIER_CHECK_REGIONS:
                if reg_name not in member_means[col_str]:
                    continue
                neighbor_vals = [
                    member_means[other][reg_name]
                    for other in members
                    if other != col_str and reg_name in member_means[other]
                ]
                if len(neighbor_vals) < 2:
                    continue
                neighbor_med = float(np.median(neighbor_vals))
                col_mean = member_means[col_str][reg_name]
                if neighbor_med > 0.0 and col_mean <= 0.90 * neighbor_med:
                    pct_drop = (1.0 - (col_mean / neighbor_med)) * 100.0
                    low_regions.append(f"{reg_name} (-%{pct_drop:.1f})")

            if len(low_regions) >= 2:
                reason = (
                    f"Grup komşu medyanına göre >=%10 düşük yansıtım "
                    f"({', '.join(low_regions)}); gölge, toprak karışımı veya hedef "
                    f"kayması açısından inceleme adayı."
                )
                prev_flag, prev_reason = flags[col_str]
                if prev_flag and prev_reason and prev_reason not in reason:
                    reason = f"{prev_reason} | {reason}"
                flags[col_str] = (True, reason)

    return flags


def _extract_numeric_from_mapping(
    mapping: Mapping[str, Any],
    keys: Sequence[str],
) -> float | None:
    """Sözlükten verilen olası anahtarların ilk geçerli sonlu sayısal değerini döndürür."""
    for key in keys:
        if key in mapping and mapping[key] is not None and mapping[key] != "":
            try:
                val = float(mapping[key])
            except (TypeError, ValueError):
                continue
            if np.isfinite(val):
                return val
    return None


def _evaluate_control_panels(
    df_raw: pd.DataFrame,
    col_by_str: Mapping[str, Any],
    records_by_col: Mapping[str, SpektrumKaydi],
    sessions: Sequence[OlcumOturumu] | None,
    junction_nm: float,
    threshold: float,
) -> tuple[bool, str, str, dict[str, Any]]:
    """Kontrol paneli verilerini inceleyerek toplamsal vs çarpımsal düzeltme uygunluğunu değerlendirir."""
    wv = df_raw.index.to_numpy(dtype=np.float64)
    panel_columns: list[str] = [
        col_str
        for col_str, rec in records_by_col.items()
        if rec.olcum_hedefi.strip().lower() == "kontrol_paneli"
    ]
    seen_cols: set[str] = set(panel_columns)
    observations: list[dict[str, float]] = []

    if sessions:
        for sess in sessions:
            for panel in sess.kontrol_panelleri:
                if not isinstance(panel, Mapping):
                    continue
                ref_col = None
                for k in ("sutun", "kaynak_sutun", "spektrum_id", "column", "ornek_adi"):
                    raw_ref = panel.get(k)
                    if raw_ref is not None and str(raw_ref) in col_by_str:
                        ref_col = str(raw_ref)
                        break
                if ref_col is not None:
                    if ref_col not in seen_cols:
                        panel_columns.append(ref_col)
                        seen_cols.add(ref_col)
                    continue

                r_sol = _extract_numeric_from_mapping(
                    panel,
                    ("r_sol", "olculen_sol", "r_vnir", "olculen_vnir", "olculen", "measured", "r_1000"),
                )
                r_exp = _extract_numeric_from_mapping(
                    panel,
                    (
                        "expected_sol",
                        "beklenen_sol",
                        "referans_yansitim",
                        "referans",
                        "beklenen",
                        "r_sag",
                        "olculen_sag",
                        "r_swir",
                        "olculen_swir",
                        "r_1001",
                    ),
                )
                if r_sol is not None and r_exp is not None:
                    diff = float(r_exp - r_sol)
                    ratio = float(r_exp / r_sol) if r_sol > 0.0 else np.nan
                    observations.append({"r_sol": float(r_sol), "diff": diff, "ratio": ratio})
                    continue

                diff_val = _extract_numeric_from_mapping(
                    panel, ("fark", "sicrama", "eklenebilir_hata", "offset")
                )
                ratio_val = _extract_numeric_from_mapping(
                    panel, ("oran", "carpan_hatasi", "ratio")
                )
                level_val = _extract_numeric_from_mapping(
                    panel, ("yansitim", "referans_yansitim", "duzey")
                )
                if diff_val is not None and ratio_val is not None:
                    observations.append(
                        {
                            "r_sol": float(level_val) if level_val is not None else np.nan,
                            "diff": float(diff_val),
                            "ratio": float(ratio_val),
                        }
                    )

    for col_str in panel_columns:
        raw_col = col_by_str[col_str]
        _, stats = apply_configurable_splice(
            wv,
            df_raw[raw_col].to_numpy(dtype=np.float64),
            mode="additive",
            junction_nm=junction_nm,
            deadband=0.0,
        )
        r_sol = float(stats["r_sol_once"])
        r_exp = float(stats["expected_sol"])
        if np.isfinite(r_sol) and np.isfinite(r_exp):
            diff = float(r_exp - r_sol)
            ratio = float(r_exp / r_sol) if r_sol > 0.0 else np.nan
            observations.append({"r_sol": r_sol, "diff": diff, "ratio": ratio})

    if not observations:
        return (
            False,
            "none",
            KONTROLSUZ_DURUM_MESAJI,
            {"panel_gozlem_sayisi": 0, "add_cv": None, "mult_cv": None},
        )

    diffs = np.array([obs["diff"] for obs in observations], dtype=np.float64)
    ratios = np.array(
        [obs["ratio"] for obs in observations if np.isfinite(obs["ratio"]) and obs["ratio"] > 0.0],
        dtype=np.float64,
    )

    if np.all(np.abs(diffs) < threshold):
        return (
            True,
            "none",
            (
                f"Bağımsız kontrol paneli ölçümlerinde {junction_nm:g} nm sıçraması "
                f"eşik ({threshold:g}) altında; Düzeltmesiz önerilir."
            ),
            {"panel_gozlem_sayisi": len(observations), "add_cv": 0.0, "mult_cv": 0.0},
        )

    if len(observations) < 2 or ratios.size < 2:
        return (
            True,
            "none",
            (
                "Tek kontrol paneli ölçümünde sıçrama gözlendi, ancak toplamsal ve çarpımsal "
                "etkiyi ayırt etmek için farklı parlaklık veya oturumlarda en az 2 kontrol "
                "paneli gerekir; başlangıç seçeneği: Düzeltmesiz."
            ),
            {"panel_gozlem_sayisi": len(observations), "add_cv": None, "mult_cv": None},
        )

    add_mean = float(np.mean(np.abs(diffs)))
    add_cv = float(np.std(diffs) / max(add_mean, 1e-9))

    log_ratios = np.log(ratios)
    mult_mean = float(np.mean(np.abs(log_ratios)))
    mult_cv = float(np.std(log_ratios) / max(mult_mean, 1e-9))

    if add_cv < 0.85 * mult_cv and (mult_cv - add_cv) > 0.02:
        return (
            True,
            "additive",
            (
                f"Kontrol paneli analizinde toplamsal kayma daha kararlı "
                f"(CV_toplamsal={add_cv:.3f} < CV_çarpımsal={mult_cv:.3f}); "
                "Toplamsal (additive) düzeltme önerilir."
            ),
            {"panel_gozlem_sayisi": len(observations), "add_cv": add_cv, "mult_cv": mult_cv},
        )

    if mult_cv < 0.85 * add_cv and (add_cv - mult_cv) > 0.02:
        return (
            True,
            "multiplicative",
            (
                f"Kontrol paneli analizinde çarpımsal oran daha kararlı "
                f"(CV_çarpımsal={mult_cv:.3f} < CV_toplamsal={add_cv:.3f}); "
                "Çarpımsal (multiplicative) düzeltme önerilir."
            ),
            {"panel_gozlem_sayisi": len(observations), "add_cv": add_cv, "mult_cv": mult_cv},
        )

    return (
        True,
        "none",
        (
            "Kontrol paneli ölçümleri tek yansıtım düzeyinde veya belirsiz dağılımda; "
            "toplamsal/çarpımsal ayrımı kesinleştirilemediği için başlangıç seçeneği: Düzeltmesiz."
        ),
        {"panel_gozlem_sayisi": len(observations), "add_cv": add_cv, "mult_cv": mult_cv},
    )


def _find_nearest_valid_band(
    wv: np.ndarray,
    finite_mask: np.ndarray,
    target_nm: float,
    strict_after_nm: float | None = None,
) -> tuple[int, float] | None:
    """Sonlu maske içinde `target_nm` değerine en yakın dalga boyu indeksini döndürür."""
    cand_mask = np.isfinite(wv) & finite_mask
    if strict_after_nm is not None:
        after_mask = cand_mask & (wv > strict_after_nm)
        if np.any(after_mask):
            cand_mask = after_mask
    cand_idx = np.where(cand_mask)[0]
    if cand_idx.size == 0:
        return None
    best_pos = int(np.argmin(np.abs(wv[cand_idx] - float(target_nm))))
    idx = int(cand_idx[best_pos])
    return idx, float(wv[idx])


def analyze_session_and_replicates(
    df_raw: pd.DataFrame,
    records: Sequence[SpektrumKaydi] | None = None,
    sessions: Sequence[OlcumOturumu] | None = None,
    junction_nm: float = 1000.0,
    junctions_nm: Sequence[float] = (1000.0, 1800.0),
    threshold: float = 0.002,
) -> dict[str, Any]:
    """Oturum, tekrar yön tutarlılığı, aykırı aday ve kontrol paneli tanılamasını yürütür."""
    if threshold < 0.0:
        raise ValueError(f"threshold negatif olamaz, verilen: {threshold}")

    wv = df_raw.index.to_numpy(dtype=np.float64)
    col_by_str: dict[str, Any] = {str(col): col for col in df_raw.columns}

    record_lookup: dict[str, SpektrumKaydi] = {}
    if records:
        for rec in records:
            if rec.kaynak_sutun:
                record_lookup[str(rec.kaynak_sutun)] = rec
            if rec.spektrum_id and str(rec.spektrum_id) not in record_lookup:
                record_lookup[str(rec.spektrum_id)] = rec

    records_by_col: dict[str, SpektrumKaydi] = {
        col_str: _resolve_spectrum_record(raw_col, record_lookup)
        for col_str, raw_col in col_by_str.items()
    }

    scan_list = [float(j) for j in junctions_nm] if junctions_nm else [float(junction_nm)]
    if not any(np.isclose(j, float(junction_nm), atol=1e-6) for j in scan_list):
        scan_list.insert(0, float(junction_nm))

    scans_by_col: dict[str, list[dict[str, Any]]] = {}
    primary_scan_by_col: dict[str, dict[str, Any]] = {}
    for col_str, raw_col in col_by_str.items():
        r_arr = df_raw[raw_col].to_numpy(dtype=np.float64)
        scan_res = scan_spectrum_junctions(
            wv, r_arr, junctions_nm=scan_list, threshold=threshold
        )
        scans_by_col[col_str] = scan_res
        matched = next(
            (item for item in scan_res if np.isclose(item["gecis_nm"], float(junction_nm), atol=1e-6)),
            scan_res[0],
        )
        primary_scan_by_col[col_str] = matched

    # Her taranan geçiş için özet sayımlar
    junction_summaries: list[dict[str, Any]] = []
    for j_nm in scan_list:
        j_items = [
            next(
                (item for item in scans_by_col[col_str] if np.isclose(item["gecis_nm"], j_nm, atol=1e-6)),
                None,
            )
            for col_str in col_by_str
        ]
        valid_items = [item for item in j_items if item is not None]
        eval_abs = [
            item["abs_sicrama"]
            for item in valid_items
            if item["durum"] != "Degerlendirilemedi"
        ]
        junction_summaries.append(
            {
                "gecis_nm": float(j_nm),
                "toplam_spektrum": len(valid_items),
                "pozitif_sayisi": sum(1 for item in valid_items if item["yon"] == "pozitif"),
                "negatif_sayisi": sum(1 for item in valid_items if item["yon"] == "negatif"),
                "esik_altinda_sayisi": sum(1 for item in valid_items if item["yon"] == "esik_altinda"),
                "degerlendirilemedi_sayisi": sum(
                    1 for item in valid_items if item["durum"] == "Degerlendirilemedi"
                ),
                "medyan_abs_sicrama": float(np.median(eval_abs)) if eval_abs else 0.0,
            }
        )

    primary_summary = next(
        (s for s in junction_summaries if np.isclose(s["gecis_nm"], float(junction_nm), atol=1e-6)),
        {
            "gecis_nm": float(junction_nm),
            "toplam_spektrum": len(col_by_str),
            "pozitif_sayisi": 0,
            "negatif_sayisi": 0,
            "esik_altinda_sayisi": 0,
            "degerlendirilemedi_sayisi": 0,
            "medyan_abs_sicrama": 0.0,
        },
    )

    # Aykırı / inceleme adayı taraması
    outlier_flags = _detect_outlier_candidates(
        df_raw, col_by_str=col_by_str, records_by_col=records_by_col, junction_nm=junction_nm
    )

    # 800 nm (veya en yakın NIR bandı) tekrar %CV analizi (öncesi vs çarpımsal sonrası)
    finite_any_mask = np.isfinite(df_raw.to_numpy(dtype=np.float64)).any(axis=1) if df_raw.shape[1] > 0 else np.zeros_like(wv, dtype=bool)
    band_800_info = _find_nearest_valid_band(wv, finite_any_mask, 800.0)
    band_800_idx = band_800_info[0] if band_800_info is not None else None
    band_800_nm = band_800_info[1] if band_800_info is not None else 800.0

    if df_raw.shape[1] > 0:
        df_mult, _ = apply_configurable_splice_df(
            df_raw,
            sheet_name="TekrarCV",
            mode="multiplicative",
            junction_nm=junction_nm,
            deadband=threshold,
        )
    else:
        df_mult = df_raw.copy()

    # Tekrar grupları ve yön değişimi analizi
    rep_groups: dict[str, dict[str, Any]] = {}
    col_group_labels: dict[str, str] = {}
    for col_str, rec in records_by_col.items():
        if rec.olcum_hedefi.strip().lower() == "kontrol_paneli":
            col_group_labels[col_str] = "Kontrol Paneli"
            continue
        group_id, group_label = _build_replicate_group_key(rec, col_str)
        col_group_labels[col_str] = group_label
        entry = rep_groups.setdefault(
            group_id,
            {"grup_id": group_id, "grup_etiketi": group_label, "sutunlar": []},
        )
        entry["sutunlar"].append(col_str)

    replicate_group_summaries: list[dict[str, Any]] = []
    yon_degisimi_var = False
    cvs_before: list[float] = []
    cvs_after: list[float] = []

    for entry in rep_groups.values():
        cols = entry["sutunlar"]
        if len(cols) < 2:
            continue
        pos_cnt = sum(1 for c in cols if primary_scan_by_col[c]["yon"] == "pozitif")
        neg_cnt = sum(1 for c in cols if primary_scan_by_col[c]["yon"] == "negatif")
        below_cnt = sum(1 for c in cols if primary_scan_by_col[c]["yon"] == "esik_altinda")
        un_cnt = sum(1 for c in cols if primary_scan_by_col[c]["durum"] == "Degerlendirilemedi")
        flip = bool(pos_cnt > 0 and neg_cnt > 0)
        if flip:
            yon_degisimi_var = True

        cv_before_val = 0.0
        cv_after_val = 0.0
        cv_valid = False
        if band_800_idx is not None:
            raw_vals = np.array(
                [float(df_raw[col_by_str[c]].iloc[band_800_idx]) for c in cols],
                dtype=np.float64,
            )
            mult_vals = np.array(
                [float(df_mult[col_by_str[c]].iloc[band_800_idx]) for c in cols],
                dtype=np.float64,
            )
            valid_pair = np.isfinite(raw_vals) & np.isfinite(mult_vals)
            raw_v = raw_vals[valid_pair]
            mult_v = mult_vals[valid_pair]
            if raw_v.size >= 2:
                mean_b = float(np.mean(raw_v))
                mean_a = float(np.mean(mult_v))
                if abs(mean_b) > 1e-12 and abs(mean_a) > 1e-12:
                    cv_before_val = float(np.std(raw_v, ddof=1) / abs(mean_b) * 100.0)
                    cv_after_val = float(np.std(mult_v, ddof=1) / abs(mean_a) * 100.0)
                    cvs_before.append(cv_before_val)
                    cvs_after.append(cv_after_val)
                    cv_valid = True

        replicate_group_summaries.append(
            {
                "grup_id": entry["grup_id"],
                "grup_etiketi": entry["grup_etiketi"],
                "spektrum_sayisi": len(cols),
                "sutunlar": list(cols),
                "pozitif_sayisi": pos_cnt,
                "negatif_sayisi": neg_cnt,
                "esik_altinda_sayisi": below_cnt,
                "degerlendirilemedi_sayisi": un_cnt,
                "yon_degisimi_var": flip,
                "cv_800_hesaplandi": cv_valid,
                "cv_800_once_yuzde": cv_before_val,
                "cv_800_sonra_yuzde": cv_after_val,
            }
        )

    mean_cv_before = float(np.mean(cvs_before)) if cvs_before else 0.0
    mean_cv_after = float(np.mean(cvs_after)) if cvs_after else 0.0
    cv_diff = float(mean_cv_after - mean_cv_before)
    cv_artisi_var = bool(cvs_before and mean_cv_after > mean_cv_before + 1e-9)

    # Kontrol paneli değerlendirmesi
    kontrol_var, onerilen_mod, onerilen_mesaj, panel_metrics = _evaluate_control_panels(
        df_raw=df_raw,
        col_by_str=col_by_str,
        records_by_col=records_by_col,
        sessions=sessions,
        junction_nm=junction_nm,
        threshold=threshold,
    )

    tanilar: list[str] = []
    if yon_degisimi_var:
        tanilar.append(YON_DEGISIMI_TANISI)
    if cv_artisi_var:
        tanilar.append(
            f"Çarpımsal splice düzeltmesi ~{band_800_nm:g} nm'deki tekrar değişkenlik katsayısını "
            f"(%CV) artırıyor: %{mean_cv_before:.2f} -> %{mean_cv_after:.2f} "
            f"(fark: +{cv_diff:.2f} puan). Bu durum VNIR ölçeklemesinin gölge/FOV farkını büyüttüğünü gösterir."
        )
    inceleme_sayisi = sum(1 for flag, _ in outlier_flags.values() if flag)
    if inceleme_sayisi > 0:
        tanilar.append(
            f"Geçiş dışı bölgelerde (VIS/NIR/SWIR1/SWIR2) komşu medyanına göre >=%10 düşük "
            f"yansıtım gösteren {inceleme_sayisi} spektrum inceleme adayı olarak işaretlendi."
        )
    for j_sum in junction_summaries:
        if j_sum["degerlendirilemedi_sayisi"] > 0 and j_sum["gecis_nm"] != float(junction_nm):
            tanilar.append(
                f"{j_sum['gecis_nm']:g} nm geçişi {j_sum['degerlendirilemedi_sayisi']} spektrumda "
                "eksik/dışlanmış (su buharı boşluğu vb.) nedeniyle değerlendirilemedi."
            )
    tanilar.append(onerilen_mesaj)

    # Tekil spektrum tablosu (NaN/None olmadan)
    per_spectrum_rows: list[dict[str, Any]] = []
    for col_str in col_by_str:
        rec = records_by_col[col_str]
        p_scan = primary_scan_by_col[col_str]
        is_outlier, outlier_reason = outlier_flags[col_str]
        other_notes = [
            f"{item['gecis_nm']:g} nm: {item['durum']}"
            for item in scans_by_col[col_str]
            if not np.isclose(item["gecis_nm"], float(junction_nm), atol=1e-6)
        ]
        per_spectrum_rows.append(
            {
                "sutun_adi": col_str,
                "spektrum_id": rec.spektrum_id,
                "etiket": rec.etiket,
                "oturum_id": rec.oturum_id,
                "lokasyon_bahce_parsel": rec.lokasyon_bahce_parsel,
                "tur_cesit": rec.tur_cesit,
                "agac_id": rec.agac_id,
                "tekrar_no": rec.tekrar_no,
                "olcum_hedefi": rec.olcum_hedefi,
                "tekrar_grubu": col_group_labels.get(col_str, col_str),
                "gecis_nm": float(p_scan["gecis_nm"]),
                "durum": str(p_scan["durum"]),
                "yon": str(p_scan["yon"]),
                "dogrudan_sicrama": float(p_scan["dogrudan_sicrama"]),
                "egim_duzeltmeli_sicrama": float(p_scan["egim_duzeltmeli_sicrama"]),
                "abs_sicrama": float(p_scan["abs_sicrama"]),
                "yerel_gurultu": float(p_scan["yerel_gurultu"]),
                "esik_asildi": bool(p_scan["esik_asildi"]),
                "inceleme_adayi": bool(is_outlier),
                "inceleme_nedeni": str(outlier_reason or ""),
                "diger_gecisler": " | ".join(other_notes),
                "aciklama": str(p_scan["aciklama"]),
            }
        )

    per_spectrum_schema: tuple[tuple[str, str], ...] = (
        ("sutun_adi", "str"),
        ("spektrum_id", "str"),
        ("etiket", "str"),
        ("oturum_id", "str"),
        ("lokasyon_bahce_parsel", "str"),
        ("tur_cesit", "str"),
        ("agac_id", "str"),
        ("tekrar_no", "str"),
        ("olcum_hedefi", "str"),
        ("tekrar_grubu", "str"),
        ("gecis_nm", "float"),
        ("durum", "str"),
        ("yon", "str"),
        ("dogrudan_sicrama", "float"),
        ("egim_duzeltmeli_sicrama", "float"),
        ("abs_sicrama", "float"),
        ("yerel_gurultu", "float"),
        ("esik_asildi", "bool"),
        ("inceleme_adayi", "bool"),
        ("inceleme_nedeni", "str"),
        ("diger_gecisler", "str"),
        ("aciklama", "str"),
    )
    per_spectrum_df = _records_to_typed_df(per_spectrum_rows, per_spectrum_schema)

    return {
        "junction_nm": float(junction_nm),
        "junctions_nm": scan_list,
        "threshold": float(threshold),
        "toplam_spektrum": int(primary_summary["toplam_spektrum"]),
        "pozitif_sayisi": int(primary_summary["pozitif_sayisi"]),
        "negatif_sayisi": int(primary_summary["negatif_sayisi"]),
        "esik_altinda_sayisi": int(primary_summary["esik_altinda_sayisi"]),
        "degerlendirilemedi_sayisi": int(primary_summary["degerlendirilemedi_sayisi"]),
        "medyan_abs_sicrama": float(primary_summary["medyan_abs_sicrama"]),
        "yon_degisimi_var": bool(yon_degisimi_var),
        "inceleme_adayi_sayisi": int(inceleme_sayisi),
        "cv_800_bant_nm": float(band_800_nm),
        "tekrar_grubu_sayisi": len(replicate_group_summaries),
        "tekrar_cv_800_once_yuzde": mean_cv_before,
        "tekrar_cv_800_sonra_yuzde": mean_cv_after,
        "tekrar_cv_800_fark_yuzde": cv_diff,
        "cv_artisi_var": bool(cv_artisi_var),
        "kontrol_verisi_var": bool(kontrol_var),
        "onerilen_mod": onerilen_mod,
        "onerilen_durum_mesaji": onerilen_mesaj,
        "kontrol_paneli_detay": panel_metrics,
        "tanilar": tanilar,
        "tekrar_gruplari": replicate_group_summaries,
        "gecis_ozetleri": junction_summaries,
        "per_spectrum_df": per_spectrum_df,
    }


def _format_column_display_label(col_name: str) -> str:
    """Bilinen zeytin sütun adlarını okunaklı etikete çevirir; değilse ham adı döndürür."""
    try:
        meta = parse_sample_column(col_name)
        return f"{meta.location_label} - {meta.cultivar_label} ({meta.period_label})"
    except ValueError:
        return col_name


def _safe_pair_metrics_for_mode(
    a: np.ndarray,
    b: np.ndarray,
    wv: np.ndarray,
    band_800_idx: int | None,
) -> dict[str, Any]:
    """İki spektral vektör için SAM, MdAD, SID, SCM ve |ΔR(800)| değerlerini güvenle hesaplar."""
    valid_mask = np.isfinite(wv) & np.isfinite(a) & np.isfinite(b)
    valid_count = int(np.sum(valid_mask))

    abs_delta_800 = float("nan")
    if band_800_idx is not None and np.isfinite(a[band_800_idx]) and np.isfinite(b[band_800_idx]):
        abs_delta_800 = float(abs(float(a[band_800_idx]) - float(b[band_800_idx])))

    if valid_count < 2:
        return {
            "sam_deg": float("nan"),
            "mdad": float("nan"),
            "sid": float("nan"),
            "scm": float("nan"),
            "abs_delta_r_800": abs_delta_800,
            "gecerli_bant_sayisi": valid_count,
            "yeterli_bant": False,
            "durum": "Hesaplanamadı",
            "uyari": "Bu çift için yeterli ortak geçerli bant yok (en az 2 geçerli bant gerekir)",
        }

    warnings: list[str] = []
    try:
        _, sam_deg = compute_sam(a, b, wavelengths=wv)
    except ValueError as exc:
        sam_deg = float("nan")
        warnings.append(str(exc))
    try:
        amp = compute_amplitude_difference_metrics(a, b, wavelengths=wv)
        mdad = float(amp["medyan_mutlak_fark"])
    except ValueError:
        mdad = float(np.median(np.abs(a[valid_mask] - b[valid_mask])))
    try:
        sid = compute_sid(a, b, wavelengths=wv)
    except ValueError as exc:
        sid = float("nan")
        warnings.append(str(exc))
    try:
        scm = compute_scm(a, b, wavelengths=wv)
    except ValueError as exc:
        scm = float("nan")
        warnings.append(str(exc))

    return {
        "sam_deg": float(sam_deg) if np.isfinite(sam_deg) else float("nan"),
        "mdad": float(mdad) if np.isfinite(mdad) else float("nan"),
        "sid": float(sid) if np.isfinite(sid) else float("nan"),
        "scm": float(scm) if np.isfinite(scm) else float("nan"),
        "abs_delta_r_800": abs_delta_800,
        "gecerli_bant_sayisi": valid_count,
        "yeterli_bant": True,
        "durum": "Hesaplandı",
        "uyari": "; ".join(dict.fromkeys(w for w in warnings if w)),
    }


def _series_to_json_list(arr: np.ndarray) -> list[float | None]:
    """NumPy dizisini JSON uyumlu float/None listesine çevirir."""
    return [float(x) if np.isfinite(x) else None for x in arr]


def build_three_way_splice_preview(
    df_raw: pd.DataFrame,
    pair_cols: tuple[str, str] | None = None,
    sample_col: str | None = None,
    junction_nm: float = float(SPLICE_JUNCTION_NM),
    deadband: float = DEFAULT_SPLICE_DEADBAND,
    reference_cols: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Düzeltmesiz, toplamsal ve çarpımsal splice modlarını yan yana karşılaştıran önizleme üretir."""
    if df_raw.shape[1] == 0:
        raise ValueError("Üç yönlü splice önizlemesi için df_raw en az bir spektrum sütunu içermelidir.")
    if deadband < 0.0:
        raise ValueError(f"deadband negatif olamaz, verilen: {deadband}")

    col_by_str: dict[str, Any] = {str(col): col for col in df_raw.columns}
    if sample_col is None:
        target_col_key = df_raw.columns[0]
    else:
        sample_str = str(sample_col)
        if sample_col in df_raw.columns:
            target_col_key = sample_col
        elif sample_str in col_by_str:
            target_col_key = col_by_str[sample_str]
        else:
            raise ValueError(f"sample_col DataFrame içinde bulunamadı: {sample_col!r}")
    target_col_str = str(target_col_key)

    resolved_pair: tuple[Any, Any] | None = None
    if pair_cols is not None:
        if len(pair_cols) != 2:
            raise ValueError("pair_cols tam olarak 2 sütun adı içermelidir.")
        pair_a_raw = pair_cols[0] if pair_cols[0] in df_raw.columns else col_by_str.get(str(pair_cols[0]))
        pair_b_raw = pair_cols[1] if pair_cols[1] in df_raw.columns else col_by_str.get(str(pair_cols[1]))
        if pair_a_raw is None or pair_b_raw is None:
            raise ValueError(f"pair_cols içindeki sütun(lar) bulunamadı: {pair_cols!r}")
        resolved_pair = (pair_a_raw, pair_b_raw)
    elif len(df_raw.columns) >= 2:
        resolved_pair = (df_raw.columns[0], df_raw.columns[1])

    resolved_refs: list[Any] = []
    if reference_cols is not None:
        for rc in reference_cols:
            rc_key = rc if rc in df_raw.columns else col_by_str.get(str(rc))
            if rc_key is None:
                raise ValueError(f"reference_cols içindeki sütun bulunamadı: {rc!r}")
            if rc_key not in resolved_refs:
                resolved_refs.append(rc_key)

    wv = df_raw.index.to_numpy(dtype=np.float64)
    sample_raw = df_raw[target_col_key].to_numpy(dtype=np.float64)
    sample_finite = np.isfinite(sample_raw)

    band_670 = _find_nearest_valid_band(wv, sample_finite, 670.0)
    band_800 = _find_nearest_valid_band(wv, sample_finite, 800.0)
    band_j = _find_nearest_valid_band(wv, sample_finite, float(junction_nm))
    band_j_next = _find_nearest_valid_band(
        wv, sample_finite, float(junction_nm) + 1.0, strict_after_nm=float(junction_nm)
    )
    diag_band_map: dict[str, tuple[int, float] | None] = {
        "670": band_670,
        "800": band_800,
        "junction": band_j,
        "junction_next": band_j_next,
    }
    diagnostic_wavelengths: dict[str, float] = {
        key: info[1] for key, info in diag_band_map.items() if info is not None
    }

    mode_dfs: dict[str, pd.DataFrame] = {}
    val_dfs: dict[str, pd.DataFrame] = {}
    per_sample_rows: list[dict[str, Any]] = []
    method_summary_rows: list[dict[str, Any]] = []
    diagnostic_values: dict[str, dict[str, float]] = {}
    diagnostic_rows: list[dict[str, Any]] = []

    for mode in SPLICE_MODE_ORDER:
        mode_df, val_df = apply_configurable_splice_df(
            df_raw,
            sheet_name="Onizleme",
            mode=mode,
            junction_nm=junction_nm,
            deadband=deadband,
        )
        mode_dfs[mode] = mode_df
        val_dfs[mode] = val_df
        mode_label = SPLICE_MODE_LABELS[mode]

        for _, vrow in val_df.iterrows():
            per_sample_rows.append(
                {
                    "mod": mode,
                    "mod_etiketi": mode_label,
                    "ornek_adi": str(vrow["ornek_adi"]),
                    "durum": str(vrow["durum"]),
                    "splice_uygulandi": bool(vrow["splice_uygulandi"]),
                    "duzeltme_degeri": float(vrow["duzeltme_degeri"]),
                    "etkilenen_aralik_nm": str(vrow["etkilenen_aralik_nm"] or ""),
                    "sicrama_once": (
                        float(vrow["sicrama_once"]) if np.isfinite(vrow["sicrama_once"]) else 0.0
                    ),
                    "sicrama_sonra": (
                        float(vrow["sicrama_sonra"]) if np.isfinite(vrow["sicrama_sonra"]) else 0.0
                    ),
                    "abs_sicrama_once": (
                        float(vrow["abs_sicrama_once"])
                        if np.isfinite(vrow["abs_sicrama_once"])
                        else 0.0
                    ),
                    "abs_sicrama_sonra": (
                        float(vrow["abs_sicrama_sonra"])
                        if np.isfinite(vrow["abs_sicrama_sonra"])
                        else 0.0
                    ),
                    "negatif_bant_sayisi": int(vrow["negatif_bant_sayisi"]),
                    "negatif_aralik_nm": str(vrow["negatif_aralik_nm"] or ""),
                }
            )

        # Seçili örnek için tanısal dalga boyu değerleri
        mode_sample_arr = mode_df[target_col_key].to_numpy(dtype=np.float64)
        mode_diag: dict[str, float] = {}
        for key, band_info in diag_band_map.items():
            if band_info is not None:
                b_idx, b_wv = band_info
                val = float(mode_sample_arr[b_idx])
                val_clean = val if np.isfinite(val) else 0.0
                mode_diag[key] = val_clean
                diagnostic_rows.append(
                    {
                        "mod": mode,
                        "mod_etiketi": mode_label,
                        "ornek_adi": target_col_str,
                        "bant_etiketi": key,
                        "dalga_boyu_nm": b_wv,
                        "yansitim": val_clean,
                    }
                )
        diagnostic_values[mode] = mode_diag

        applied_mask = val_df["splice_uygulandi"].astype(bool)
        adj_vals = val_df.loc[applied_mask, "duzeltme_degeri"].to_numpy(dtype=np.float64)
        if adj_vals.size == 0:
            adj_vals = val_df["duzeltme_degeri"].to_numpy(dtype=np.float64)
        finite_adj = adj_vals[np.isfinite(adj_vals)]
        med_adj = float(np.median(finite_adj)) if finite_adj.size > 0 else (0.0 if mode == "additive" else 1.0)

        affected_ranges = list(
            dict.fromkeys(
                str(r)
                for r in val_df.loc[applied_mask, "etkilenen_aralik_nm"].tolist()
                if str(r).strip()
            )
        )
        neg_ranges = list(
            dict.fromkeys(
                str(r) for r in val_df["negatif_aralik_nm"].tolist() if str(r).strip()
            )
        )

        abs_before_arr = val_df["abs_sicrama_once"].to_numpy(dtype=np.float64)
        abs_before_fin = abs_before_arr[np.isfinite(abs_before_arr)]
        abs_after_arr = val_df["abs_sicrama_sonra"].to_numpy(dtype=np.float64)
        abs_after_fin = abs_after_arr[np.isfinite(abs_after_arr)]

        method_summary_rows.append(
            {
                "mod": mode,
                "mod_etiketi": mode_label,
                "toplam_ornek": int(len(val_df)),
                "splice_uygulanan_sayisi": int(applied_mask.sum()),
                "medyan_duzeltme_degeri": med_adj,
                "etkilenen_aralik_nm": ", ".join(affected_ranges),
                "medyan_abs_sicrama_once": (
                    float(np.median(abs_before_fin)) if abs_before_fin.size > 0 else 0.0
                ),
                "medyan_abs_sicrama_sonra": (
                    float(np.median(abs_after_fin)) if abs_after_fin.size > 0 else 0.0
                ),
                "maks_abs_sicrama_sonra": (
                    float(np.max(abs_after_fin)) if abs_after_fin.size > 0 else 0.0
                ),
                "negatif_bant_olan_ornek_sayisi": int((val_df["negatif_bant_sayisi"] > 0).sum()),
                "toplam_negatif_bant_sayisi": int(val_df["negatif_bant_sayisi"].sum()),
                "negatif_aralik_nm": ", ".join(neg_ranges),
                "ornek_670_nm": mode_diag.get("670", 0.0),
                "ornek_800_nm": mode_diag.get("800", 0.0),
                "ornek_gecis_sol_nm": mode_diag.get("junction", 0.0),
                "ornek_gecis_sag_nm": mode_diag.get("junction_next", 0.0),
            }
        )

    per_sample_df = _records_to_typed_df(
        per_sample_rows,
        (
            ("mod", "str"),
            ("mod_etiketi", "str"),
            ("ornek_adi", "str"),
            ("durum", "str"),
            ("splice_uygulandi", "bool"),
            ("duzeltme_degeri", "float"),
            ("etkilenen_aralik_nm", "str"),
            ("sicrama_once", "float"),
            ("sicrama_sonra", "float"),
            ("abs_sicrama_once", "float"),
            ("abs_sicrama_sonra", "float"),
            ("negatif_bant_sayisi", "int"),
            ("negatif_aralik_nm", "str"),
        ),
    )

    method_summary_df = _records_to_typed_df(
        method_summary_rows,
        (
            ("mod", "str"),
            ("mod_etiketi", "str"),
            ("toplam_ornek", "int"),
            ("splice_uygulanan_sayisi", "int"),
            ("medyan_duzeltme_degeri", "float"),
            ("etkilenen_aralik_nm", "str"),
            ("medyan_abs_sicrama_once", "float"),
            ("medyan_abs_sicrama_sonra", "float"),
            ("maks_abs_sicrama_sonra", "float"),
            ("negatif_bant_olan_ornek_sayisi", "int"),
            ("toplam_negatif_bant_sayisi", "int"),
            ("negatif_aralik_nm", "str"),
            ("ornek_670_nm", "float"),
            ("ornek_800_nm", "float"),
            ("ornek_gecis_sol_nm", "float"),
            ("ornek_gecis_sag_nm", "float"),
        ),
    )

    diagnostic_df = _records_to_typed_df(
        diagnostic_rows,
        (
            ("mod", "str"),
            ("mod_etiketi", "str"),
            ("ornek_adi", "str"),
            ("bant_etiketi", "str"),
            ("dalga_boyu_nm", "float"),
            ("yansitim", "float"),
        ),
    )

    # İkili metrik karşılaştırması (SAM, MdAD, SID, SCM, |ΔR(800)|)
    pair_metrics: dict[str, dict[str, Any]] = {}
    pair_rows: list[dict[str, Any]] = []
    pair_cols_str: tuple[str, str] | None = None
    if resolved_pair is not None:
        col_a, col_b = resolved_pair
        pair_cols_str = (str(col_a), str(col_b))
        common_finite = np.isfinite(df_raw[col_a].to_numpy(dtype=np.float64)) & np.isfinite(
            df_raw[col_b].to_numpy(dtype=np.float64)
        )
        pair_800 = _find_nearest_valid_band(wv, common_finite, 800.0)
        pair_800_idx = pair_800[0] if pair_800 is not None else None
        pair_800_nm = pair_800[1] if pair_800 is not None else 800.0

        for mode in SPLICE_MODE_ORDER:
            mdf = mode_dfs[mode]
            metrics_res = _safe_pair_metrics_for_mode(
                mdf[col_a].to_numpy(dtype=np.float64),
                mdf[col_b].to_numpy(dtype=np.float64),
                wv,
                pair_800_idx,
            )
            metrics_res["bant_800_nm"] = float(pair_800_nm)
            pair_metrics[mode] = metrics_res
            pair_rows.append(
                {
                    "mod": mode,
                    "mod_etiketi": SPLICE_MODE_LABELS[mode],
                    "sutun_a": pair_cols_str[0],
                    "sutun_b": pair_cols_str[1],
                    "sam_deg": metrics_res["sam_deg"],
                    "mdad": metrics_res["mdad"],
                    "sid": metrics_res["sid"],
                    "scm": metrics_res["scm"],
                    "abs_delta_r_800": metrics_res["abs_delta_r_800"],
                    "bant_800_nm": float(pair_800_nm),
                    "gecerli_bant_sayisi": metrics_res["gecerli_bant_sayisi"],
                    "yeterli_bant": metrics_res["yeterli_bant"],
                    "durum": metrics_res["durum"],
                    "uyari": metrics_res["uyari"],
                }
            )

    pair_metrics_df = _records_to_typed_df(
        pair_rows,
        (
            ("mod", "str"),
            ("mod_etiketi", "str"),
            ("sutun_a", "str"),
            ("sutun_b", "str"),
            ("sam_deg", "float_nullable"),
            ("mdad", "float_nullable"),
            ("sid", "float_nullable"),
            ("scm", "float_nullable"),
            ("abs_delta_r_800", "float_nullable"),
            ("bant_800_nm", "float"),
            ("gecerli_bant_sayisi", "int"),
            ("yeterli_bant", "bool"),
            ("durum", "str"),
            ("uyari", "str"),
        ),
    )

    # Referans eşleştirme duyarlılığı (en yakın SAM adayı modlar arasında değişiyor mu?)
    candidate_refs = [rc for rc in resolved_refs if rc != target_col_key]
    eslesme_sonuclari: dict[str, Any] = {}
    eslesme_rows: list[dict[str, Any]] = []
    splice_duyarli = False
    eslesme_mesaji = ""

    if len(candidate_refs) >= 2:
        for mode in SPLICE_MODE_ORDER:
            mdf = mode_dfs[mode]
            target_vec = mdf[target_col_key].to_numpy(dtype=np.float64)
            ranked: list[dict[str, Any]] = []
            for ref_key in candidate_refs:
                ref_str = str(ref_key)
                try:
                    _, sam_deg = compute_sam(
                        target_vec,
                        mdf[ref_key].to_numpy(dtype=np.float64),
                        wavelengths=wv,
                    )
                except ValueError:
                    sam_deg = float("inf")
                ranked.append(
                    {
                        "referans_sutun": ref_str,
                        "etiket": _format_column_display_label(ref_str),
                        "sam_deg": float(sam_deg) if np.isfinite(sam_deg) else 180.0,
                    }
                )
            ranked.sort(key=lambda item: item["sam_deg"])
            best = ranked[0]
            second = ranked[1]
            eslesme_sonuclari[mode] = {
                "en_yakin_eslesme": best["referans_sutun"],
                "en_yakin_etiket": best["etiket"],
                "en_yakin_sam_deg": best["sam_deg"],
                "ikinci_eslesme": second["referans_sutun"],
                "ikinci_sam_deg": second["sam_deg"],
                "sam_marji_deg": float(second["sam_deg"] - best["sam_deg"]),
                "sirali_eslesmeler": ranked,
            }

        best_none = eslesme_sonuclari["none"]["en_yakin_eslesme"]
        best_add = eslesme_sonuclari["additive"]["en_yakin_eslesme"]
        best_mult = eslesme_sonuclari["multiplicative"]["en_yakin_eslesme"]
        splice_duyarli = bool(best_add != best_none or best_mult != best_none)

        for mode in SPLICE_MODE_ORDER:
            info = eslesme_sonuclari[mode]
            eslesme_rows.append(
                {
                    "mod": mode,
                    "mod_etiketi": SPLICE_MODE_LABELS[mode],
                    "ornek_sutun": target_col_str,
                    "en_yakin_referans": info["en_yakin_eslesme"],
                    "en_yakin_etiket": info["en_yakin_etiket"],
                    "en_yakin_sam_deg": info["en_yakin_sam_deg"],
                    "none_ile_ayni_mi": bool(info["en_yakin_eslesme"] == best_none),
                    "ikinci_referans": info["ikinci_eslesme"],
                    "ikinci_sam_deg": info["ikinci_sam_deg"],
                    "sam_marji_deg": info["sam_marji_deg"],
                }
            )

        if splice_duyarli:
            eslesme_mesaji = (
                f"DİKKAT: '{target_col_str}' için en yakın SAM eşleşmesi splice moduna göre "
                f"değişiyor (Düzeltmesiz: {eslesme_sonuclari['none']['en_yakin_etiket']}, "
                f"Toplamsal: {eslesme_sonuclari['additive']['en_yakin_etiket']}, "
                f"Çarpımsal: {eslesme_sonuclari['multiplicative']['en_yakin_etiket']}). "
                f"Bu spektrum splice seçimine duyarlıdır."
            )
        else:
            eslesme_mesaji = (
                f"'{target_col_str}' için en yakın SAM eşleşmesi üç modda da aynı kalıyor "
                f"({eslesme_sonuclari['none']['en_yakin_etiket']}); eşleşme splice seçimine duyarlı değil."
            )

    eslesme_ozet_df = _records_to_typed_df(
        eslesme_rows,
        (
            ("mod", "str"),
            ("mod_etiketi", "str"),
            ("ornek_sutun", "str"),
            ("en_yakin_referans", "str"),
            ("en_yakin_etiket", "str"),
            ("en_yakin_sam_deg", "float"),
            ("none_ile_ayni_mi", "bool"),
            ("ikinci_referans", "str"),
            ("ikinci_sam_deg", "float"),
            ("sam_marji_deg", "float"),
        ),
    )

    # Yakınlaştırılmış [junction_nm - 35, junction_nm + 35] ve tam spektrum eğrileri
    full_curves_df = pd.DataFrame(
        {mode: mode_dfs[mode][target_col_key].to_numpy(dtype=np.float64) for mode in SPLICE_MODE_ORDER},
        index=df_raw.index.copy(),
    )
    full_curves_df.index.name = df_raw.index.name or "WV"
    if full_curves_df.shape[0] > 1 and np.any(np.diff(wv) < 0.0):
        full_curves_df = full_curves_df.sort_index()

    full_wv = full_curves_df.index.to_numpy(dtype=np.float64)
    zoom_low = float(junction_nm) - 35.0
    zoom_high = float(junction_nm) + 35.0
    zoom_mask = np.isfinite(full_wv) & (full_wv >= zoom_low) & (full_wv <= zoom_high)
    zoom_curves_df = full_curves_df.loc[zoom_mask].copy()

    curves: dict[str, dict[str, list[Any]]] = {
        "zoom": {
            "wv": _series_to_json_list(zoom_curves_df.index.to_numpy(dtype=np.float64)),
            "none": _series_to_json_list(zoom_curves_df["none"].to_numpy(dtype=np.float64)),
            "additive": _series_to_json_list(zoom_curves_df["additive"].to_numpy(dtype=np.float64)),
            "multiplicative": _series_to_json_list(
                zoom_curves_df["multiplicative"].to_numpy(dtype=np.float64)
            ),
        },
        "full": {
            "wv": _series_to_json_list(full_curves_df.index.to_numpy(dtype=np.float64)),
            "none": _series_to_json_list(full_curves_df["none"].to_numpy(dtype=np.float64)),
            "additive": _series_to_json_list(full_curves_df["additive"].to_numpy(dtype=np.float64)),
            "multiplicative": _series_to_json_list(
                full_curves_df["multiplicative"].to_numpy(dtype=np.float64)
            ),
        },
    }

    return {
        "sample_col": target_col_str,
        "pair_cols": pair_cols_str,
        "junction_nm": float(junction_nm),
        "deadband": float(deadband),
        "zoom_window_nm": (zoom_low, zoom_high),
        "method_summary_df": method_summary_df,
        "per_sample_df": per_sample_df,
        "diagnostic_wavelengths": diagnostic_wavelengths,
        "diagnostic_values": diagnostic_values,
        "diagnostic_df": diagnostic_df,
        "pair_metrics": pair_metrics,
        "pair_metrics_df": pair_metrics_df,
        "reference_cols": [str(rc) for rc in resolved_refs],
        "splice_duyarli": splice_duyarli,
        "eslesme_sonuclari": eslesme_sonuclari,
        "eslesme_ozet_df": eslesme_ozet_df,
        "eslesme_mesaji": eslesme_mesaji,
        "mode_dfs": mode_dfs,
        "zoom_curves_df": zoom_curves_df,
        "full_curves_df": full_curves_df,
        "curves": curves,
    }
