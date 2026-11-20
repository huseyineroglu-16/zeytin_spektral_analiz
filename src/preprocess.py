"""Spektral ön işleme modülü: çarpımsal Splice Correction ve opsiyonel blok-bazlı Savitzky-Golay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

WATER_VAPOR_RANGES: tuple[tuple[int, int], ...] = (
    (1350, 1460),
    (1790, 1960),
    (2365, 2500),
)

CONTIGUOUS_BLOCKS: tuple[tuple[int, int], ...] = (
    (350, 1349),
    (1461, 1789),
    (1961, 2364),
)

SPLICE_JUNCTION_NM: int = 1000
SPLICE_JUMP_THRESHOLD: float = 0.001
DEFAULT_SPLICE_DEADBAND: float = 0.002


@dataclass(frozen=True)
class PreprocessConfig:
    """Ön işleme yapılandırması."""

    apply_splice: bool = True
    splice_deadband: float = DEFAULT_SPLICE_DEADBAND
    apply_savgol: bool = False
    savgol_window: int = 11
    savgol_polyorder: int = 2
    junction_nm: int = SPLICE_JUNCTION_NM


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
        raise ValueError("Splice sınır bantlarında (1000/1001/1002 nm) NaN veya sonsuz değer var.")
    if r0 == 0.0:
        raise ValueError("r[1000] sıfır olduğu için çarpımsal splice oranı hesaplanamaz.")

    expected_1000 = r1 - (r2 - r1)
    jump_before = r1 - r0
    corrected = r.copy()

    if abs(jump_before) < deadband:
        splice_applied = False
        ratio = 1.0
    else:
        splice_applied = True
        ratio = expected_1000 / r0
        vnir_mask = wv <= junction_nm
        corrected[vnir_mask] = corrected[vnir_mask] * ratio

    r0_after = float(corrected[i0])
    jump_after = r1 - r0_after

    stats: dict[str, float | bool] = {
        "r_1000_once": r0,
        "r_1001": r1,
        "r_1002": r2,
        "expected_1000": expected_1000,
        "deadband_esigi": float(deadband),
        "splice_uygulandi": splice_applied,
        "duzeltme_katsayisi": ratio,
        "sicrama_once": jump_before,
        "abs_sicrama_once": abs(jump_before),
        "r_1000_sonra": r0_after,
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


def savgol_smooth_blocks(
    wavelengths: np.ndarray,
    reflectance: np.ndarray,
    window_length: int = 11,
    polyorder: int = 2,
    blocks: Sequence[tuple[int, int]] = CONTIGUOUS_BLOCKS,
) -> np.ndarray:
    """Savitzky-Golay yumuşatmasını NaN sınırlarını bozmadan 3 kesintisiz bloğa uygular."""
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
    """DataFrame içindeki tüm sütunlara 3 kesintisiz blok üzerinden Savitzky-Golay uygular."""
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


def preprocess_dataframe(
    df: pd.DataFrame,
    config: PreprocessConfig | None = None,
    sheet_name: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Yapılandırmaya göre zorunlu splice correction ve opsiyonel Savitzky-Golay uygular."""
    cfg = config or PreprocessConfig()
    result_df = df.copy()
    validation_df = pd.DataFrame()

    if cfg.apply_splice:
        result_df, validation_df = apply_splice_correction_df(
            result_df,
            sheet_name=sheet_name,
            junction_nm=cfg.junction_nm,
            deadband=cfg.splice_deadband,
        )

    if cfg.apply_savgol:
        result_df = apply_savgol_df(
            result_df,
            window_length=cfg.savgol_window,
            polyorder=cfg.savgol_polyorder,
        )

    return result_df, validation_df
