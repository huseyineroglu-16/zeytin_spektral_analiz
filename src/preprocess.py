"""Spektral ön işleme modülü: çarpımsal Splice Correction ve opsiyonel blok-bazlı Savitzky-Golay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

WATER_VAPOR_RANGES: tuple[tuple[int, int], ...] = (
    (1350, 1460),
    (1790, 1960),
    (2365, 2500),
)

_UNMASKED_BLOCKS: tuple[tuple[int, int], ...] = (
    (350, 1349),
    (1461, 1789),
    (1961, 2364),
)

SPLICE_JUNCTION_NM: int = 1000
SPLICE_JUMP_THRESHOLD: float = 0.001
DEFAULT_SPLICE_DEADBAND: float = 0.002
_VALID_SPLICE_MODES: frozenset[str] = frozenset({"none", "additive", "multiplicative"})

SPLICE_VALIDATION_COLUMNS: tuple[str, ...] = (
    "senaryo_sekmesi",
    "ornek_adi",
    "r_1000_once",
    "r_1001",
    "r_1002",
    "expected_1000",
    "deadband_esigi",
    "splice_uygulandi",
    "duzeltme_katsayisi",
    "sicrama_once",
    "abs_sicrama_once",
    "r_1000_sonra",
    "sicrama_sonra",
    "abs_sicrama_sonra",
    "esik_0001_altinda",
)

CONFIGURABLE_SPLICE_VALIDATION_COLUMNS: tuple[str, ...] = (
    "senaryo_sekmesi",
    "ornek_adi",
    "durum",
    "splice_modu",
    "deadband_esigi",
    "splice_uygulandi",
    "duzeltme_degeri",
    "etkilenen_aralik_nm",
    "r_sol_once",
    "r_sag_1",
    "r_sag_2",
    "expected_sol",
    "sicrama_once",
    "abs_sicrama_once",
    "r_sol_sonra",
    "sicrama_sonra",
    "abs_sicrama_sonra",
    "negatif_bant_sayisi",
    "negatif_aralik_nm",
)


def _split_blocks_at_junction(
    blocks: Sequence[tuple[int, int]],
    junction_nm: int,
) -> tuple[tuple[int, int], ...]:
    """Savitzky-Golay bloklarını VNIR/SWIR1 detektör sınırında (junction_nm / junction_nm+1) böler."""
    split_blocks: list[tuple[int, int]] = []
    for start_nm, end_nm in blocks:
        if start_nm <= junction_nm < end_nm:
            split_blocks.append((start_nm, junction_nm))
            split_blocks.append((junction_nm + 1, end_nm))
        else:
            split_blocks.append((start_nm, end_nm))
    return tuple(split_blocks)


CONTIGUOUS_BLOCKS = _split_blocks_at_junction(_UNMASKED_BLOCKS, SPLICE_JUNCTION_NM)


@dataclass(frozen=True)
class PreprocessConfig:
    """Ön işleme yapılandırması."""

    apply_splice: bool = True
    splice_deadband: float = DEFAULT_SPLICE_DEADBAND
    apply_savgol: bool = False
    savgol_window: int = 11
    savgol_polyorder: int = 2
    junction_nm: int = SPLICE_JUNCTION_NM
    splice_mode: str | None = None

    @property
    def effective_splice_mode(self) -> str:
        """Geriye dönük uyumlu etkin splice modunu döndürür (`none`, `additive`, `multiplicative`)."""
        if self.splice_mode is not None:
            if self.splice_mode not in _VALID_SPLICE_MODES:
                raise ValueError(
                    f"Geçersiz splice_mode: {self.splice_mode!r}. "
                    f"Desteklenen değerler: {sorted(_VALID_SPLICE_MODES)}"
                )
            return self.splice_mode
        return "multiplicative" if self.apply_splice else "none"


def _format_nm_value(val: float) -> str:
    """Dalga boyu değerini gereksiz ondalık sıfırlar olmadan metne çevirir."""
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _format_nm_range(wavelengths: np.ndarray, mask: np.ndarray) -> str:
    """Seçili maskenin kapsadığı min–max dalga boyu aralığını döndürür (boşsa `""`)."""
    if not np.any(mask):
        return ""
    valid_wvs = wavelengths[mask]
    finite_wvs = valid_wvs[np.isfinite(valid_wvs)]
    if finite_wvs.size == 0:
        return ""
    min_nm = float(np.min(finite_wvs))
    max_nm = float(np.max(finite_wvs))
    if np.isclose(min_nm, max_nm, atol=1e-9):
        return f"{_format_nm_value(min_nm)} nm"
    return f"{_format_nm_value(min_nm)}–{_format_nm_value(max_nm)} nm"


def multiplicative_splice_correction(
    wavelengths: np.ndarray,
    reflectance: np.ndarray,
    junction_nm: int = SPLICE_JUNCTION_NM,
    deadband: float = DEFAULT_SPLICE_DEADBAND,
) -> tuple[np.ndarray, dict[str, float | bool]]:
    """ASD VNIR (350-1000 nm) -> SWIR1 (1001-1789 nm) detektör sıçramasını düzeltir.

    Koşullu sıçrama eşiği (deadband): `|r[1001] - r[1000]| < deadband` ise sıçrama
    gürültü tabanı içinde kabul edilir, `ratio = 1.0` bırakılır ve eğriye dokunulmaz.
    Aksi halde SWIR1 bloğu referans alınarak 1001 ve 1002 nm eğiminden beklenen 1000 nm
    değeri (`expected_1000 = r[1001] - (r[1002] - r[1001])`) hesaplanır ve
    `ratio = expected_1000 / r[1000]` oranıyla `wavelengths <= junction_nm` bloğu çarpılır.
    """
    if deadband < 0.0:
        raise ValueError(f"deadband negatif olamaz, verilen: {deadband}")

    wv = np.asarray(wavelengths, dtype=np.float64)
    r = np.asarray(reflectance, dtype=np.float64)
    if wv.ndim != 1 or r.ndim != 1 or wv.shape != r.shape:
        raise ValueError("wavelengths ve reflectance aynı uzunlukta 1B diziler olmalıdır.")

    idx_j = np.where(wv == junction_nm)[0]
    idx_j1 = np.where(wv == junction_nm + 1)[0]
    idx_j2 = np.where(wv == junction_nm + 2)[0]
    if len(idx_j) != 1 or len(idx_j1) != 1 or len(idx_j2) != 1:
        raise ValueError(
            f"Splice düzeltmesi için {junction_nm}, {junction_nm + 1} ve {junction_nm + 2} nm "
            "bantlarının her biri tam olarak bir kez bulunmalıdır."
        )

    i0, i1, i2 = int(idx_j[0]), int(idx_j1[0]), int(idx_j2[0])
    r0, r1, r2 = float(r[i0]), float(r[i1]), float(r[i2])

    if not (np.isfinite(r0) and np.isfinite(r1) and np.isfinite(r2)):
        raise ValueError(f"{junction_nm}–{junction_nm + 2} nm splice bantlarında NaN veya sonsuz değer var.")
    if r0 == 0.0:
        raise ValueError(f"r[{junction_nm}] sıfır olduğu için çarpımsal splice oranı hesaplanamaz.")

    expected_at_junction = r1 - (r2 - r1)
    jump_before = r1 - r0
    corrected = r.copy()

    if abs(jump_before) < deadband:
        splice_applied = False
        ratio = 1.0
    else:
        splice_applied = True
        ratio = expected_at_junction / r0
        vnir_mask = wv <= junction_nm
        corrected[vnir_mask] = corrected[vnir_mask] * ratio

    r0_after = float(corrected[i0])
    jump_after = r1 - r0_after

    stats: dict[str, float | bool] = {
        f"r_{junction_nm}_once": r0,
        f"r_{junction_nm + 1}": r1,
        f"r_{junction_nm + 2}": r2,
        f"expected_{junction_nm}": expected_at_junction,
        "deadband_esigi": float(deadband),
        "splice_uygulandi": splice_applied,
        "duzeltme_katsayisi": ratio,
        "sicrama_once": jump_before,
        "abs_sicrama_once": abs(jump_before),
        f"r_{junction_nm}_sonra": r0_after,
        "sicrama_sonra": jump_after,
        "abs_sicrama_sonra": abs(jump_after),
        "esik_0001_altinda": abs(jump_after) < SPLICE_JUMP_THRESHOLD,
    }
    return corrected, stats


def apply_splice_correction_df(
    df: pd.DataFrame,
    sheet_name: str = "",
    junction_nm: int = SPLICE_JUNCTION_NM,
    deadband: float = DEFAULT_SPLICE_DEADBAND,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """DataFrame içindeki tüm reflektans sütunlarına koşullu çarpımsal splice düzeltmesi uygular."""
    wv = df.index.to_numpy(dtype=np.float64)
    corrected_data: dict[str, np.ndarray] = {}
    records: list[dict[str, object]] = []

    for col in df.columns:
        corrected_arr, stats = multiplicative_splice_correction(
            wv,
            df[col].to_numpy(dtype=np.float64),
            junction_nm=junction_nm,
            deadband=deadband,
        )
        corrected_data[col] = corrected_arr
        record: dict[str, object] = {
            "senaryo_sekmesi": sheet_name or "Genel",
            "ornek_adi": col,
        }
        record.update(stats)
        records.append(record)

    corrected_df = pd.DataFrame(corrected_data, index=df.index.copy())
    corrected_df.index.name = df.index.name
    validation_df = pd.DataFrame(records)
    return corrected_df, validation_df


def additive_splice_correction(
    wavelengths: np.ndarray,
    reflectance: np.ndarray,
    junction_nm: int = SPLICE_JUNCTION_NM,
    deadband: float = DEFAULT_SPLICE_DEADBAND,
) -> tuple[np.ndarray, dict[str, float | bool | int | str]]:
    """ASD VNIR -> SWIR1 detektör sıçramasını toplamsal (additive) kaydırma ile düzeltir.

    `|r[junction+1] - r[junction]| < deadband` ise eğriye dokunulmaz (`offset = 0.0`).
    Aksi halde `expected = r[junction+1] - (r[junction+2] - r[junction+1])` hesaplanır
    ve `offset = expected - r[junction]` değeri `wavelengths <= junction_nm` bloğuna eklenir.
    """
    if deadband < 0.0:
        raise ValueError(f"deadband negatif olamaz, verilen: {deadband}")

    wv = np.asarray(wavelengths, dtype=np.float64)
    r = np.asarray(reflectance, dtype=np.float64)
    if wv.ndim != 1 or r.ndim != 1 or wv.shape != r.shape:
        raise ValueError("wavelengths ve reflectance aynı uzunlukta 1B diziler olmalıdır.")

    idx_j = np.where(wv == junction_nm)[0]
    idx_j1 = np.where(wv == junction_nm + 1)[0]
    idx_j2 = np.where(wv == junction_nm + 2)[0]
    if len(idx_j) != 1 or len(idx_j1) != 1 or len(idx_j2) != 1:
        raise ValueError(
            f"Splice düzeltmesi için {junction_nm}, {junction_nm + 1} ve {junction_nm + 2} nm "
            "bantlarının her biri tam olarak bir kez bulunmalıdır."
        )

    i0, i1, i2 = int(idx_j[0]), int(idx_j1[0]), int(idx_j2[0])
    r0, r1, r2 = float(r[i0]), float(r[i1]), float(r[i2])
    if not (np.isfinite(r0) and np.isfinite(r1) and np.isfinite(r2)):
        raise ValueError(f"{junction_nm}–{junction_nm + 2} nm splice bantlarında NaN veya sonsuz değer var.")

    expected_at_junction = r1 - (r2 - r1)
    jump_before = r1 - r0
    corrected = r.copy()

    if abs(jump_before) < deadband:
        splice_applied = False
        offset = 0.0
    else:
        splice_applied = True
        offset = expected_at_junction - r0
        vnir_mask = wv <= junction_nm
        corrected[vnir_mask] = corrected[vnir_mask] + offset

    r0_after = float(corrected[i0])
    jump_after = r1 - r0_after
    neg_mask = np.isfinite(corrected) & (corrected < 0.0)
    neg_count = int(np.sum(neg_mask))
    neg_range = _format_nm_range(wv, neg_mask)

    stats: dict[str, float | bool | int | str] = {
        f"r_{junction_nm}_once": r0,
        f"r_{junction_nm + 1}": r1,
        f"r_{junction_nm + 2}": r2,
        f"expected_{junction_nm}": expected_at_junction,
        "deadband_esigi": float(deadband),
        "splice_uygulandi": splice_applied,
        "duzeltme_ofseti": offset,
        "duzeltme_degeri": offset,
        "sicrama_once": jump_before,
        "abs_sicrama_once": abs(jump_before),
        f"r_{junction_nm}_sonra": r0_after,
        "sicrama_sonra": jump_after,
        "abs_sicrama_sonra": abs(jump_after),
        "esik_0001_altinda": abs(jump_after) < SPLICE_JUMP_THRESHOLD,
        "negatif_bant_sayisi": neg_count,
        "negatif_aralik_nm": neg_range,
    }
    return corrected, stats


def apply_configurable_splice(
    wavelengths: np.ndarray,
    reflectance: np.ndarray,
    mode: str = "none",
    junction_nm: float = float(SPLICE_JUNCTION_NM),
    deadband: float = DEFAULT_SPLICE_DEADBAND,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Herhangi bir dalga boyu ızgarasında yapılandırılabilir (`none`/`additive`/`multiplicative`) splice uygular."""
    if mode not in _VALID_SPLICE_MODES:
        raise ValueError(
            f"Geçersiz splice modu: {mode!r}. Desteklenen değerler: {sorted(_VALID_SPLICE_MODES)}"
        )
    if deadband < 0.0:
        raise ValueError(f"deadband negatif olamaz, verilen: {deadband}")

    wv = np.asarray(wavelengths, dtype=np.float64)
    r = np.asarray(reflectance, dtype=np.float64)
    if wv.ndim != 1 or r.ndim != 1 or wv.shape != r.shape:
        raise ValueError("wavelengths ve reflectance aynı uzunlukta 1B diziler olmalıdır.")

    corrected = r.copy()
    default_adj = 0.0 if mode == "additive" else 1.0
    max_junction_gap_nm = 25.0

    finite_mask = np.isfinite(wv) & np.isfinite(r)
    left_idx = np.where(finite_mask & (wv <= junction_nm))[0]
    right_idx = np.where(finite_mask & (wv > junction_nm))[0]

    i0: int | None = None
    i1: int | None = None
    i2: int | None = None
    if left_idx.size >= 1 and right_idx.size >= 2:
        left_sorted = left_idx[np.argsort(wv[left_idx], kind="mergesort")]
        right_sorted = right_idx[np.argsort(wv[right_idx], kind="mergesort")]
        cand_i0 = int(left_sorted[-1])
        cand_i1 = int(right_sorted[0])
        cand_i2: int | None = None
        for idx in right_sorted[1:]:
            if float(wv[int(idx)]) > float(wv[cand_i1]):
                cand_i2 = int(idx)
                break

        if cand_i2 is not None:
            gap_left = float(junction_nm) - float(wv[cand_i0])
            gap_right_1 = float(wv[cand_i1]) - float(junction_nm)
            gap_right_2 = float(wv[cand_i2]) - float(wv[cand_i1])
            if (
                gap_left <= max_junction_gap_nm
                and gap_right_1 <= max_junction_gap_nm
                and gap_right_2 <= max_junction_gap_nm
            ):
                i0, i1, i2 = cand_i0, cand_i1, cand_i2

    if i0 is None or i1 is None or i2 is None:
        return corrected, {
            "durum": "degerlendirilemedi",
            "splice_modu": mode,
            "deadband_esigi": float(deadband),
            "splice_uygulandi": False,
            "duzeltme_degeri": default_adj,
            "etkilenen_aralik_nm": "",
            "r_sol_once": np.nan,
            "r_sag_1": np.nan,
            "r_sag_2": np.nan,
            "expected_sol": np.nan,
            "sicrama_once": np.nan,
            "abs_sicrama_once": np.nan,
            "r_sol_sonra": np.nan,
            "sicrama_sonra": np.nan,
            "abs_sicrama_sonra": np.nan,
            "negatif_bant_sayisi": 0,
            "negatif_aralik_nm": "",
        }

    wv0, wv1, wv2 = float(wv[i0]), float(wv[i1]), float(wv[i2])
    r0, r1, r2 = float(r[i0]), float(r[i1]), float(r[i2])
    expected_at_0 = r1 + ((r2 - r1) / (wv2 - wv1)) * (wv0 - wv1)
    jump_before = r1 - r0

    splice_applied = False
    adj_value = default_adj
    if mode == "none":
        durum = "kapali"
    elif abs(jump_before) < deadband:
        durum = "deadband_icinde"
    elif mode == "additive":
        adj_value = expected_at_0 - r0
        vnir_mask = np.isfinite(wv) & (wv <= junction_nm)
        corrected[vnir_mask] = corrected[vnir_mask] + adj_value
        splice_applied = True
        durum = "uygulandi"
    else:  # multiplicative
        if r0 <= 0.0:
            durum = "sifir_veya_negatif_sinir"
        else:
            adj_value = expected_at_0 / r0
            vnir_mask = np.isfinite(wv) & (wv <= junction_nm)
            corrected[vnir_mask] = corrected[vnir_mask] * adj_value
            splice_applied = True
            durum = "uygulandi"

    r0_after = float(corrected[i0])
    jump_after = r1 - r0_after
    neg_mask = np.isfinite(corrected) & (corrected < 0.0)
    neg_count = int(np.sum(neg_mask))
    neg_range = _format_nm_range(wv, neg_mask)
    affected_range = (
        _format_nm_range(wv, np.isfinite(wv) & np.isfinite(corrected) & (wv <= junction_nm))
        if splice_applied
        else ""
    )

    stats: dict[str, Any] = {
        "durum": durum,
        "splice_modu": mode,
        "deadband_esigi": float(deadband),
        "splice_uygulandi": splice_applied,
        "duzeltme_degeri": float(adj_value),
        "etkilenen_aralik_nm": affected_range,
        "r_sol_once": r0,
        "r_sag_1": r1,
        "r_sag_2": r2,
        "expected_sol": expected_at_0,
        "sicrama_once": jump_before,
        "abs_sicrama_once": abs(jump_before),
        "r_sol_sonra": r0_after,
        "sicrama_sonra": jump_after,
        "abs_sicrama_sonra": abs(jump_after),
        "negatif_bant_sayisi": neg_count,
        "negatif_aralik_nm": neg_range,
    }
    return corrected, stats


def apply_configurable_splice_df(
    df: pd.DataFrame,
    sheet_name: str = "",
    mode: str = "none",
    junction_nm: float = float(SPLICE_JUNCTION_NM),
    deadband: float = DEFAULT_SPLICE_DEADBAND,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """DataFrame içindeki tüm sütunlara yapılandırılabilir splice düzeltmesi uygular."""
    wv = df.index.to_numpy(dtype=np.float64)
    corrected_data: dict[object, np.ndarray] = {}
    records: list[dict[str, object]] = []

    for col in df.columns:
        corrected_arr, stats = apply_configurable_splice(
            wv,
            df[col].to_numpy(dtype=np.float64),
            mode=mode,
            junction_nm=junction_nm,
            deadband=deadband,
        )
        corrected_data[col] = corrected_arr
        record: dict[str, object] = {
            "senaryo_sekmesi": str(sheet_name or "Genel"),
            "ornek_adi": str(col),
        }
        record.update(stats)
        records.append(record)

    corrected_df = pd.DataFrame(corrected_data, index=df.index.copy())
    corrected_df.index.name = df.index.name
    if records:
        validation_df = pd.DataFrame(records)
    else:
        validation_df = pd.DataFrame(columns=list(CONFIGURABLE_SPLICE_VALIDATION_COLUMNS))
    return corrected_df, validation_df


def savgol_smooth_blocks(
    wavelengths: np.ndarray,
    reflectance: np.ndarray,
    window_length: int = 11,
    polyorder: int = 2,
    blocks: Sequence[tuple[int, int]] = CONTIGUOUS_BLOCKS,
) -> np.ndarray:
    """Savitzky-Golay yumuşatmasını NaN ve detektör sınırlarını bozmadan 4 kesintisiz bloğa uygular."""
    if window_length < 3 or window_length % 2 == 0:
        raise ValueError(f"window_length >= 3 ve tek sayı olmalıdır, verilen: {window_length}")
    if polyorder < 0 or polyorder >= window_length:
        raise ValueError(
            f"polyorder [0, window_length - 1] aralığında olmalıdır, verilen: {polyorder}"
        )

    wv = np.asarray(wavelengths, dtype=np.float64)
    r = np.asarray(reflectance, dtype=np.float64)
    if wv.ndim != 1 or r.ndim != 1 or wv.shape != r.shape:
        raise ValueError("wavelengths ve reflectance aynı uzunlukta 1B diziler olmalıdır.")

    smoothed = r.copy()
    for start_nm, end_nm in blocks:
        block_mask = (wv >= start_nm) & (wv <= end_nm)
        segment = r[block_mask]
        if segment.size == 0:
            continue
        if np.any(~np.isfinite(segment)):
            raise ValueError(
                f"{start_nm}-{end_nm} nm kesintisiz bloğu içinde beklenmeyen NaN değeri bulundu."
            )
        if segment.size < window_length:
            raise ValueError(
                f"{start_nm}-{end_nm} nm bloğu ({segment.size} bant) "
                f"window_length={window_length} değerinden kısa."
            )
        smoothed[block_mask] = savgol_filter(
            segment,
            window_length=window_length,
            polyorder=polyorder,
        )

    return smoothed


def apply_savgol_df(
    df: pd.DataFrame,
    window_length: int = 11,
    polyorder: int = 2,
    blocks: Sequence[tuple[int, int]] = CONTIGUOUS_BLOCKS,
) -> pd.DataFrame:
    """DataFrame içindeki tüm sütunlara detektör-izole kesintisiz bloklar üzerinden Savitzky-Golay uygular."""
    wv = df.index.to_numpy(dtype=np.float64)
    smoothed_data = {
        col: savgol_smooth_blocks(
            wv,
            df[col].to_numpy(dtype=np.float64),
            window_length=window_length,
            polyorder=polyorder,
            blocks=blocks,
        )
        for col in df.columns
    }
    smoothed_df = pd.DataFrame(smoothed_data, index=df.index.copy())
    smoothed_df.index.name = df.index.name
    return smoothed_df


def smooth_arbitrary_spectrum(
    wavelengths: np.ndarray,
    reflectance: np.ndarray,
    window_length: int = 11,
    polyorder: int = 2,
    junctions_nm: Sequence[float] = (1000.0, 1800.0),
) -> np.ndarray:
    """Herhangi bir dalga boyu ızgarasında NaN/boşluk ve detektör sınırlarını geçmeden Savitzky-Golay uygular."""
    if window_length < 3 or window_length % 2 == 0:
        raise ValueError(f"window_length >= 3 ve tek sayı olmalıdır, verilen: {window_length}")
    if polyorder < 0 or polyorder >= window_length:
        raise ValueError(
            f"polyorder [0, window_length - 1] aralığında olmalıdır, verilen: {polyorder}"
        )

    wv = np.asarray(wavelengths, dtype=np.float64)
    r = np.asarray(reflectance, dtype=np.float64)
    if wv.ndim != 1 or r.ndim != 1 or wv.shape != r.shape:
        raise ValueError("wavelengths ve reflectance aynı uzunlukta 1B diziler olmalıdır.")

    smoothed = r.copy()
    if wv.size == 0:
        return smoothed

    finite_mask = np.isfinite(wv) & np.isfinite(r)
    valid_indices = np.where(finite_mask)[0]
    if valid_indices.size < window_length:
        return smoothed

    sorted_junctions = np.array(sorted(float(j) for j in junctions_nm), dtype=np.float64)
    # Çıkarılmış su buharı bantları gibi açık NaN satırı olmayan büyük atlamaları da böl
    wv_diffs = np.abs(np.diff(wv[valid_indices]))
    pos_diffs = wv_diffs[wv_diffs > 0.0]
    med_step = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 1.0
    gap_threshold = max(4.0 * med_step, 30.0)

    segments: list[list[int]] = []
    current_seg: list[int] = [int(valid_indices[0])]
    prev_idx = int(valid_indices[0])
    prev_region = (
        int(np.searchsorted(sorted_junctions, wv[prev_idx], side="left"))
        if sorted_junctions.size > 0
        else 0
    )

    for raw_idx in valid_indices[1:]:
        idx = int(raw_idx)
        cur_region = (
            int(np.searchsorted(sorted_junctions, wv[idx], side="left"))
            if sorted_junctions.size > 0
            else 0
        )
        same_contiguous_run = idx == prev_idx + 1
        same_detector_region = cur_region == prev_region
        small_wv_step = abs(float(wv[idx]) - float(wv[prev_idx])) <= gap_threshold

        if same_contiguous_run and same_detector_region and small_wv_step:
            current_seg.append(idx)
        else:
            segments.append(current_seg)
            current_seg = [idx]

        prev_idx = idx
        prev_region = cur_region

    segments.append(current_seg)

    for seg in segments:
        if len(seg) >= window_length:
            seg_arr = np.asarray(seg, dtype=int)
            seg_wv = wv[seg_arr]
            seg_r = r[seg_arr]
            seg_diffs = np.diff(seg_wv)
            if seg_diffs.size == 0 or np.allclose(seg_diffs, seg_diffs[0], rtol=1e-6, atol=1e-9):
                smoothed[seg_arr] = savgol_filter(
                    seg_r,
                    window_length=window_length,
                    polyorder=polyorder,
                )
            else:
                half = window_length // 2
                n_seg = seg_arr.size
                for k in range(n_seg):
                    start = max(0, min(k - half, n_seg - window_length))
                    end = start + window_length
                    dx = seg_wv[start:end] - seg_wv[k]
                    scale = max(float(np.max(np.abs(dx))), 1e-12)
                    u = dx / scale
                    design = np.vander(u, N=polyorder + 1, increasing=True)
                    coef, *_ = np.linalg.lstsq(design, seg_r[start:end], rcond=None)
                    smoothed[seg_arr[k]] = float(coef[0])

    return smoothed


def apply_arbitrary_savgol_df(
    df: pd.DataFrame,
    window_length: int = 11,
    polyorder: int = 2,
    junctions_nm: Sequence[float] = (1000.0, 1800.0),
) -> pd.DataFrame:
    """DataFrame içindeki tüm sütunlara serbest ızgara ve detektör-izole Savitzky-Golay uygular."""
    wv = df.index.to_numpy(dtype=np.float64)
    smoothed_data = {
        col: smooth_arbitrary_spectrum(
            wv,
            df[col].to_numpy(dtype=np.float64),
            window_length=window_length,
            polyorder=polyorder,
            junctions_nm=junctions_nm,
        )
        for col in df.columns
    }
    smoothed_df = pd.DataFrame(smoothed_data, index=df.index.copy())
    smoothed_df.index.name = df.index.name
    return smoothed_df


def preprocess_dataframe_with_steps(
    df: pd.DataFrame,
    config: PreprocessConfig | None = None,
    sheet_name: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ön işleme adımlarını uygular ve ara (splice-sonrası) ile nihai DataFrame'leri ayrı döndürür.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        `(spliced_df, final_df, validation_df)`:
        - `spliced_df`: Yalnızca splice düzeltmesi uygulanmış (Savitzky-Golay öncesi) spektrumlar.
        - `final_df`: Opsiyonel Savitzky-Golay dahil tüm ön işlemlerden geçmiş nihai spektrumlar.
        - `validation_df`: Splice doğrulama tablosu (`apply_splice=False` ise şema uyumlu 0 satırlı tablo).
    """
    cfg = config or PreprocessConfig()
    spliced_df = df.copy()
    validation_df = pd.DataFrame(columns=list(SPLICE_VALIDATION_COLUMNS))

    splice_mode = cfg.effective_splice_mode
    if splice_mode == "multiplicative":
        spliced_df, validation_df = apply_splice_correction_df(
            spliced_df,
            sheet_name=sheet_name,
            junction_nm=cfg.junction_nm,
            deadband=cfg.splice_deadband,
        )
    elif splice_mode == "additive":
        spliced_df, validation_df = apply_configurable_splice_df(
            spliced_df,
            sheet_name=sheet_name,
            mode="additive",
            junction_nm=cfg.junction_nm,
            deadband=cfg.splice_deadband,
        )

    final_df = spliced_df
    if cfg.apply_savgol:
        sg_blocks = _split_blocks_at_junction(_UNMASKED_BLOCKS, cfg.junction_nm)
        final_df = apply_savgol_df(
            spliced_df,
            window_length=cfg.savgol_window,
            polyorder=cfg.savgol_polyorder,
            blocks=sg_blocks,
        )

    return spliced_df, final_df, validation_df


def preprocess_dataframe(
    df: pd.DataFrame,
    config: PreprocessConfig | None = None,
    sheet_name: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Yapılandırmaya göre splice correction ve opsiyonel detektör-izole Savitzky-Golay uygular."""
    _, final_df, validation_df = preprocess_dataframe_with_steps(
        df, config=config, sheet_name=sheet_name
    )
    return final_df, validation_df
