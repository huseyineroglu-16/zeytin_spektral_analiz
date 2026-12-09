"""Uydu sensörü spektral yanıt fonksiyonu (SRF) konvolüsyonu ve splice etki önizleme modülü."""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.special import erf

from src.metrics import compute_sam
from src.preprocess import (
    DEFAULT_SPLICE_DEADBAND,
    SPLICE_JUNCTION_NM,
    apply_configurable_splice_df,
)

_FOUR_LN2: float = 4.0 * float(np.log(2.0))
_TRUNCATED_GAUSSIAN_NORM: float = float(np.sqrt(np.pi / _FOUR_LN2)) * float(
    erf(1.5 * np.sqrt(_FOUR_LN2))
)

INSUFFICIENT_BANDS_MESSAGE: str = "Bu bölgede SAM için yeterli bant yok"
SENSITIVE_SPLICE_WARNING: str = "Splice düzeltmesine duyarlı"
OUT_OF_RANGE_STATUS: str = "Kapsam Dışı / Su Buharı"
VALID_STATUS: str = "Geçerli"


@dataclass(frozen=True)
class SensorBand:
    """Tek bir uydu/sensör spektral bandının Gaussian SRF tanımı."""

    band_id: str
    name: str
    center_nm: float
    fwhm_nm: float
    region_hint: str = ""


@dataclass(frozen=True)
class SatelliteSensor:
    """Uydu veya hava/uzay platformu sensör bant kümesi tanımı."""

    sensor_id: str
    sensor_name: str
    sensor_type: str
    bands: tuple[SensorBand, ...]


def _infer_region_hint(center_nm: float) -> str:
    """Merkez dalga boyuna göre spektral bölge ipucu döndürür."""
    if center_nm < 400.0:
        return "UV/VIS"
    if center_nm <= 700.0:
        return "VIS"
    if center_nm <= 750.0:
        return "Red-Edge"
    if center_nm <= 1349.0:
        return "NIR"
    if center_nm <= 1460.0:
        return "Su Buharı"
    if center_nm <= 1789.0:
        return "SWIR1"
    if center_nm <= 1960.0:
        return "Su Buharı"
    return "SWIR2"


def _build_enmap_prisma_bands() -> tuple[SensorBand, ...]:
    """Su buharı boşluklarına saygılı 15 nm aralıklı (~10 nm FWHM) temsili hiperspektral bantlar."""
    ranges = (
        (420, 990, 15),
        (1020, 1335, 15),
        (1480, 1775, 15),
        (1975, 2345, 15),
    )
    bands: list[SensorBand] = []
    idx = 1
    for start_nm, end_nm, step_nm in ranges:
        for center in range(start_nm, end_nm + 1, step_nm):
            center_f = float(center)
            bands.append(
                SensorBand(
                    band_id=f"HSI_{idx:03d}",
                    name=f"{center} nm",
                    center_nm=center_f,
                    fwhm_nm=10.0,
                    region_hint=_infer_region_hint(center_f),
                )
            )
            idx += 1
    return tuple(bands)


BUILTIN_SENSORS: dict[str, SatelliteSensor] = {
    "sentinel2_msi": SatelliteSensor(
        sensor_id="sentinel2_msi",
        sensor_name="Sentinel-2 MSI",
        sensor_type="Multispektral",
        bands=(
            SensorBand("B1", "Coastal Aerosol", 443.0, 20.0, "VIS"),
            SensorBand("B2", "Blue", 490.0, 65.0, "VIS"),
            SensorBand("B3", "Green", 560.0, 35.0, "VIS"),
            SensorBand("B4", "Red", 665.0, 30.0, "VIS"),
            SensorBand("B5", "Red Edge 1", 705.0, 15.0, "Red-Edge"),
            SensorBand("B6", "Red Edge 2", 740.0, 15.0, "Red-Edge"),
            SensorBand("B7", "Red Edge 3", 783.0, 20.0, "NIR"),
            SensorBand("B8", "NIR", 842.0, 115.0, "NIR"),
            SensorBand("B8A", "NIR Narrow", 865.0, 20.0, "NIR"),
            SensorBand("B9", "Water Vapour", 945.0, 20.0, "NIR"),
            SensorBand("B10", "SWIR - Cirrus", 1375.0, 30.0, "Su Buharı"),
            SensorBand("B11", "SWIR 1", 1610.0, 90.0, "SWIR1"),
            SensorBand("B12", "SWIR 2", 2190.0, 180.0, "SWIR2"),
        ),
    ),
    "landsat89_oli": SatelliteSensor(
        sensor_id="landsat89_oli",
        sensor_name="Landsat 8/9 OLI",
        sensor_type="Multispektral",
        bands=(
            SensorBand("B1", "Coastal / Aerosol", 443.0, 16.0, "VIS"),
            SensorBand("B2", "Blue", 482.0, 60.0, "VIS"),
            SensorBand("B3", "Green", 561.0, 57.0, "VIS"),
            SensorBand("B4", "Red", 655.0, 37.0, "VIS"),
            SensorBand("B5", "NIR", 865.0, 28.0, "NIR"),
            SensorBand("B6", "SWIR 1", 1609.0, 85.0, "SWIR1"),
            SensorBand("B7", "SWIR 2", 2201.0, 187.0, "SWIR2"),
        ),
    ),
    "planetscope_8b": SatelliteSensor(
        sensor_id="planetscope_8b",
        sensor_name="PlanetScope SuperDove 8-Band",
        sensor_type="Multispektral",
        bands=(
            SensorBand("Coastal Blue", "Coastal Blue", 443.0, 20.0, "VIS"),
            SensorBand("Blue", "Blue", 490.0, 50.0, "VIS"),
            SensorBand("Green I", "Green I", 531.0, 36.0, "VIS"),
            SensorBand("Green", "Green", 565.0, 36.0, "VIS"),
            SensorBand("Yellow", "Yellow", 610.0, 20.0, "VIS"),
            SensorBand("Red", "Red", 665.0, 31.0, "VIS"),
            SensorBand("Red Edge", "Red Edge", 705.0, 15.0, "Red-Edge"),
            SensorBand("NIR", "NIR", 865.0, 40.0, "NIR"),
        ),
    ),
    "enmap_prisma_hsi": SatelliteSensor(
        sensor_id="enmap_prisma_hsi",
        sensor_name="EnMAP / PRISMA Temsili Hiperspektral",
        sensor_type="Hiperspektral",
        bands=_build_enmap_prisma_bands(),
    ),
}


def list_builtin_sensors() -> list[dict[str, Any]]:
    """Yerleşik uydu sensörlerinin özet listesini döndürür."""
    items: list[dict[str, Any]] = []
    for sensor in BUILTIN_SENSORS.values():
        centers = [b.center_nm for b in sensor.bands]
        items.append(
            {
                "sensor_id": sensor.sensor_id,
                "sensor_name": sensor.sensor_name,
                "sensor_type": sensor.sensor_type,
                "band_count": len(sensor.bands),
                "min_nm": float(min(centers)) if centers else np.nan,
                "max_nm": float(max(centers)) if centers else np.nan,
                "vnir_band_count": sum(1 for c in centers if c <= float(SPLICE_JUNCTION_NM)),
                "swir_band_count": sum(1 for c in centers if c > float(SPLICE_JUNCTION_NM)),
            }
        )
    return items


def _normalize_header_token(token: str) -> str:
    """CSV başlık adını karşılaştırma için sadeleştirir."""
    tr_map = str.maketrans("ğüşıöçĞÜŞİÖÇ", "gusiocGUSIOC")
    cleaned = token.strip().lstrip("\ufeff").translate(tr_map).lower()
    for ch in (" ", "-", "/"):
        cleaned = cleaned.replace(ch, "_")
    return cleaned


def _parse_positive_float(raw_value: str, field_name: str, row_num: int) -> float:
    """Sayısal CSV hücresini (nokta veya virgül ondalıklı) pozitif float olarak ayrıştırır."""
    text = raw_value.strip()
    if not text:
        raise ValueError(f"Satır {row_num}: '{field_name}' alanı boş olamaz.")
    try:
        val = float(text)
    except ValueError:
        if "," in text and "." not in text:
            try:
                val = float(text.replace(",", "."))
            except ValueError as exc:
                raise ValueError(
                    f"Satır {row_num}: '{field_name}' geçerli sayı değil: {raw_value!r}"
                ) from exc
        else:
            raise ValueError(
                f"Satır {row_num}: '{field_name}' geçerli sayı değil: {raw_value!r}"
            )
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"Satır {row_num}: '{field_name}' sonlu ve pozitif olmalıdır, verilen: {val}"
        )
    return val


def parse_custom_sensor_csv(
    csv_text: str,
    sensor_name: str = "Özel Sensör (CSV)",
) -> SatelliteSensor:
    """`band_id,center_nm,fwhm_nm` (veya `band,wavelength_nm,fwhm_nm`) CSV metninden sensör oluşturur."""
    cleaned_text = (csv_text or "").lstrip("\ufeff").strip()
    if not cleaned_text:
        raise ValueError("Özel sensör CSV içeriği boş olamaz.")

    lines = [ln for ln in cleaned_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError("CSV içeriğinde başlık satırı ve en az bir bant satırı bulunmalıdır.")

    header_line = lines[0]
    if header_line.count(";") > header_line.count(","):
        delimiter = ";"
    elif "\t" in header_line and header_line.count(",") == 0:
        delimiter = "\t"
    else:
        delimiter = ","

    reader = csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter)
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise ValueError("CSV içeriğinde en az bir geçerli bant satırı bulunmalıdır.")

    headers = [_normalize_header_token(h) for h in rows[0]]

    band_aliases = {"band_id", "band", "bant", "bant_id", "id"}
    center_aliases = {
        "center_nm",
        "wavelength_nm",
        "wavelength",
        "center",
        "merkez_nm",
        "dalga_boyu_nm",
        "dalga_boyu",
    }
    fwhm_aliases = {"fwhm_nm", "fwhm", "bandwidth_nm", "bandwidth", "genislik_nm"}
    name_aliases = {"name", "band_name", "bant_adi", "ad"}
    region_aliases = {"region_hint", "region", "bolge"}

    def _find_col(aliases: set[str]) -> int | None:
        for idx, h in enumerate(headers):
            if h in aliases:
                return idx
        return None

    idx_band = _find_col(band_aliases)
    idx_center = _find_col(center_aliases)
    idx_fwhm = _find_col(fwhm_aliases)
    idx_name = _find_col(name_aliases)
    idx_region = _find_col(region_aliases)

    missing: list[str] = []
    if idx_band is None:
        missing.append("band_id/band")
    if idx_center is None:
        missing.append("center_nm/wavelength_nm")
    if idx_fwhm is None:
        missing.append("fwhm_nm")
    if missing:
        raise ValueError(
            "Özel sensör CSV başlıklarında zorunlu sütunlar eksik: " + ", ".join(missing)
        )

    bands: list[SensorBand] = []
    seen_ids: set[str] = set()
    for row_num, row in enumerate(rows[1:], start=2):
        max_required_idx = max(idx_band, idx_center, idx_fwhm)
        if len(row) <= max_required_idx:
            raise ValueError(f"Satır {row_num}: eksik sütun sayısı.")

        band_id = row[idx_band].strip()
        if not band_id:
            raise ValueError(f"Satır {row_num}: bant kimliği boş olamaz.")
        if band_id in seen_ids:
            raise ValueError(f"Satır {row_num}: yinelenen bant kimliği '{band_id}'.")
        seen_ids.add(band_id)

        center_nm = _parse_positive_float(row[idx_center], "center_nm", row_num)
        fwhm_nm = _parse_positive_float(row[idx_fwhm], "fwhm_nm", row_num)

        name = (
            row[idx_name].strip()
            if idx_name is not None and idx_name < len(row) and row[idx_name].strip()
            else band_id
        )
        region_hint = (
            row[idx_region].strip()
            if idx_region is not None and idx_region < len(row) and row[idx_region].strip()
            else _infer_region_hint(center_nm)
        )

        bands.append(
            SensorBand(
                band_id=band_id,
                name=name,
                center_nm=center_nm,
                fwhm_nm=fwhm_nm,
                region_hint=region_hint,
            )
        )

    return SatelliteSensor(
        sensor_id="custom_csv",
        sensor_name=sensor_name or "Özel Sensör (CSV)",
        sensor_type="Özel",
        bands=tuple(bands),
    )


def _gaussian_segment_integrals(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    center_nm: float,
    sigma: float,
) -> tuple[float, float]:
    """[x0, x1] aralığında parçalı doğrusal y(x) ile Gaussian S(x) çarpımının analitik integrallerini döndürür."""
    if x1 <= x0 or sigma <= 0.0:
        return 0.0, 0.0
    inv_root2_sig = 1.0 / (math.sqrt(2.0) * sigma)
    t0 = (x0 - center_nm) * inv_root2_sig
    t1 = (x1 - center_nm) * inv_root2_sig
    i0 = sigma * math.sqrt(math.pi / 2.0) * float(erf(t1) - erf(t0))
    i1 = -(sigma * sigma) * float(math.exp(-(t1 * t1)) - math.exp(-(t0 * t0)))
    slope = (y1 - y0) / (x1 - x0)
    intercept_at_center = y0 + slope * (center_nm - x0)
    weighted_refl = intercept_at_center * i0 + slope * i1
    return weighted_refl, i0


def convolve_to_sensor(
    wavelengths: np.ndarray | Sequence[float],
    reflectance: np.ndarray | Sequence[float],
    sensor: SatelliteSensor,
    min_weight_coverage: float = 0.50,
) -> pd.DataFrame:
    """Spektral eğriyi Gaussian SRF kullanarak hedef uydu sensör bantlarına konvole eder."""
    if not (0.0 < min_weight_coverage <= 1.0):
        raise ValueError(
            f"min_weight_coverage (0, 1] aralığında olmalıdır, verilen: {min_weight_coverage}"
        )
    if not sensor.bands:
        raise ValueError("Sensör tanımı en az bir bant içermelidir.")

    wv = np.asarray(wavelengths, dtype=np.float64)
    r = np.asarray(reflectance, dtype=np.float64)
    if wv.ndim != 1 or r.ndim != 1 or wv.shape != r.shape:
        raise ValueError("wavelengths ve reflectance aynı uzunlukta 1B diziler olmalıdır.")
    if wv.size == 0:
        raise ValueError("wavelengths ve reflectance boş olamaz.")

    # Yalnızca sonlu (NaN olmayan) ölçümleri kullan: dosyada NaN satırlarının
    # tutulması veya çıkarılması birebir aynı kapsam ve yansıtım sonucunu vermelidir.
    valid_all = np.isfinite(wv) & np.isfinite(r)
    wv_v = wv[valid_all]
    r_v = r[valid_all]
    if wv_v.size > 0:
        order = np.argsort(wv_v, kind="mergesort")
        wv_v = wv_v[order]
        r_v = r_v[order]
        if wv_v.size > 1 and np.any(np.diff(wv_v) == 0.0):
            uniq_wv, inv = np.unique(wv_v, return_inverse=True)
            sums = np.bincount(inv, weights=r_v)
            counts = np.bincount(inv)
            wv_v = uniq_wv
            r_v = sums / counts

    if wv_v.size >= 2:
        wv_diffs = np.diff(wv_v)
        pos_diffs = wv_diffs[wv_diffs > 0.0]
        global_med_step = float(np.median(pos_diffs)) if pos_diffs.size > 0 else np.inf
    else:
        global_med_step = np.inf

    records: list[dict[str, Any]] = []
    for band in sensor.bands:
        if band.fwhm_nm <= 0.0:
            raise ValueError(f"'{band.band_id}' bandı için FWHM pozitif olmalıdır.")

        half_window = 1.5 * band.fwhm_nm
        win_low = band.center_nm - half_window
        win_high = band.center_nm + half_window
        sigma = band.fwhm_nm / math.sqrt(2.0 * _FOUR_LN2)
        total_band_integral = band.fwhm_nm * _TRUNCATED_GAUSSIAN_NORM

        in_window = (wv_v >= win_low) & (wv_v <= win_high)
        n_used = int(np.sum(in_window))
        if n_used == 0 or total_band_integral <= 0.0:
            records.append(
                {
                    "band_id": str(band.band_id),
                    "name": str(band.name),
                    "center_nm": float(band.center_nm),
                    "fwhm_nm": float(band.fwhm_nm),
                    "region_hint": str(band.region_hint or _infer_region_hint(band.center_nm)),
                    "yansitim": np.nan,
                    "gecerli": False,
                    "agirlik_kapsami": 0.0,
                    "kullanilan_bant_sayisi": 0,
                    "durum": OUT_OF_RANGE_STATUS,
                }
            )
            continue

        x = wv_v[in_window]
        y = r_v[in_window]
        max_bridge_step = 0.85 * band.fwhm_nm

        weighted_refl_integral = 0.0
        covered_integral = 0.0

        # Sürekli ölçüm parçalarını belirle (büyük veri boşluklarını köprüleme)
        run_start = 0
        for idx in range(x.size):
            is_run_end = idx == x.size - 1 or float(x[idx + 1] - x[idx]) > max_bridge_step
            if not is_run_end:
                continue
            run_end = idx

            # İç aralıkları parçalı doğrusal olarak integre et (düzensiz adımlarda Δλ ağırlıklı)
            for k in range(run_start, run_end):
                seg_num, seg_i0 = _gaussian_segment_integrals(
                    float(x[k]),
                    float(x[k + 1]),
                    float(y[k]),
                    float(y[k + 1]),
                    band.center_nm,
                    sigma,
                )
                weighted_refl_integral += seg_num
                covered_integral += seg_i0

            # Uç noktalar için pencere sınırları içinde kalan yarım-adım kapakları ekle
            if run_end > run_start:
                left_step = float(x[run_start + 1] - x[run_start])
                right_step = float(x[run_end] - x[run_end - 1])
            else:
                fallback_step = (
                    global_med_step
                    if (np.isfinite(global_med_step) and global_med_step <= max_bridge_step)
                    else 0.1 * band.fwhm_nm
                )
                left_step = fallback_step
                right_step = fallback_step

            left_half = min(0.5 * left_step, 0.25 * band.fwhm_nm)
            right_half = min(0.5 * right_step, 0.25 * band.fwhm_nm)

            cap_l0 = max(win_low, float(x[run_start]) - left_half)
            cap_l1 = float(x[run_start])
            if cap_l1 > cap_l0:
                num_l, i0_l = _gaussian_segment_integrals(
                    cap_l0, cap_l1, float(y[run_start]), float(y[run_start]), band.center_nm, sigma
                )
                weighted_refl_integral += num_l
                covered_integral += i0_l

            cap_r0 = float(x[run_end])
            cap_r1 = min(win_high, float(x[run_end]) + right_half)
            if cap_r1 > cap_r0:
                num_r, i0_r = _gaussian_segment_integrals(
                    cap_r0, cap_r1, float(y[run_end]), float(y[run_end]), band.center_nm, sigma
                )
                weighted_refl_integral += num_r
                covered_integral += i0_r

            run_start = idx + 1

        coverage = float(np.clip(covered_integral / total_band_integral, 0.0, 1.0))
        is_valid = coverage >= min_weight_coverage and covered_integral > 0.0
        if is_valid:
            yansitim = float(weighted_refl_integral / covered_integral)
            durum = VALID_STATUS
        else:
            yansitim = np.nan
            durum = OUT_OF_RANGE_STATUS

        records.append(
            {
                "band_id": str(band.band_id),
                "name": str(band.name),
                "center_nm": float(band.center_nm),
                "fwhm_nm": float(band.fwhm_nm),
                "region_hint": str(band.region_hint or _infer_region_hint(band.center_nm)),
                "yansitim": yansitim,
                "gecerli": bool(is_valid),
                "agirlik_kapsami": coverage,
                "kullanilan_bant_sayisi": n_used,
                "durum": durum,
            }
        )

    return pd.DataFrame(records)


def _compute_region_sam_entry(
    region_key: str,
    raw_a: np.ndarray,
    raw_b: np.ndarray,
    corr_a: np.ndarray,
    corr_b: np.ndarray,
    region_mask: np.ndarray,
) -> dict[str, Any]:
    """Belirli bir uydu bant bölgesinde ham ve düzeltilmiş SAM özetini üretir."""
    valid_raw = region_mask & np.isfinite(raw_a) & np.isfinite(raw_b)
    valid_corr = region_mask & np.isfinite(corr_a) & np.isfinite(corr_b)
    n_raw = int(np.sum(valid_raw))
    n_corr = int(np.sum(valid_corr))

    if n_raw < 2 or n_corr < 2:
        return {
            "bolge": region_key,
            "gecerli_bant_sayisi_ham": n_raw,
            "gecerli_bant_sayisi_duzeltilmis": n_corr,
            "gecerli_bant_sayisi": min(n_raw, n_corr),
            "yeterli_bant": False,
            "sam_rad_ham": None,
            "sam_deg_ham": None,
            "sam_rad_duzeltilmis": None,
            "sam_deg_duzeltilmis": None,
            "sam_deg": None,
            "sam_deg_fark": None,
            "mesaj": INSUFFICIENT_BANDS_MESSAGE,
        }

    try:
        sam_rad_ham, sam_deg_ham = compute_sam(raw_a[valid_raw], raw_b[valid_raw])
        sam_rad_corr, sam_deg_corr = compute_sam(corr_a[valid_corr], corr_b[valid_corr])
    except ValueError:
        return {
            "bolge": region_key,
            "gecerli_bant_sayisi_ham": n_raw,
            "gecerli_bant_sayisi_duzeltilmis": n_corr,
            "gecerli_bant_sayisi": min(n_raw, n_corr),
            "yeterli_bant": False,
            "sam_rad_ham": None,
            "sam_deg_ham": None,
            "sam_rad_duzeltilmis": None,
            "sam_deg_duzeltilmis": None,
            "sam_deg": None,
            "sam_deg_fark": None,
            "mesaj": INSUFFICIENT_BANDS_MESSAGE,
        }

    return {
        "bolge": region_key,
        "gecerli_bant_sayisi_ham": n_raw,
        "gecerli_bant_sayisi_duzeltilmis": n_corr,
        "gecerli_bant_sayisi": min(n_raw, n_corr),
        "yeterli_bant": True,
        "sam_rad_ham": float(sam_rad_ham),
        "sam_deg_ham": float(sam_deg_ham),
        "sam_rad_duzeltilmis": float(sam_rad_corr),
        "sam_deg_duzeltilmis": float(sam_deg_corr),
        "sam_deg": float(sam_deg_corr),
        "sam_deg_fark": float(sam_deg_corr - sam_deg_ham),
        "mesaj": "",
    }


def preview_satellite_impact(
    df_raw: pd.DataFrame,
    df_corr: pd.DataFrame | None = None,
    sensor_id: str = "sentinel2_msi",
    custom_sensor: SatelliteSensor | None = None,
    col_a: str | None = None,
    col_b: str | None = None,
    junction_nm: float = float(SPLICE_JUNCTION_NM),
    reference_cols: Sequence[str] | None = None,
    replicate_cols: Sequence[str] | None = None,
    splice_mode: str = "multiplicative",
    deadband: float = DEFAULT_SPLICE_DEADBAND,
) -> dict[str, Any]:
    """Ham ve splice-düzeltilmiş spektrumların uydu sensörü bantlarındaki etkisini hesaplar."""
    if df_raw.empty or df_raw.shape[1] == 0:
        raise ValueError("df_raw en az bir reflektans sütunu içermelidir.")

    if custom_sensor is not None:
        if not isinstance(custom_sensor, SatelliteSensor):
            raise TypeError("custom_sensor bir SatelliteSensor örneği olmalıdır.")
        sensor = custom_sensor
    else:
        if sensor_id not in BUILTIN_SENSORS:
            raise ValueError(
                f"Bilinmeyen sensör kimliği: {sensor_id!r}. "
                f"Yerleşik sensörler: {list(BUILTIN_SENSORS)}"
            )
        sensor = BUILTIN_SENSORS[sensor_id]

    if df_corr is None:
        df_corr_eff, splice_val_df = apply_configurable_splice_df(
            df_raw,
            mode=splice_mode,
            junction_nm=junction_nm,
            deadband=deadband,
        )
    else:
        df_corr_eff = df_corr
        splice_val_df = pd.DataFrame()

    cols = list(df_raw.columns)
    resolved_col_a = cols[0] if col_a is None else col_a
    if resolved_col_a not in df_raw.columns or resolved_col_a not in df_corr_eff.columns:
        raise ValueError(f"col_a sütunu hem ham hem düzeltilmiş tabloda bulunmalıdır: {resolved_col_a!r}")

    if col_b is None:
        resolved_col_b = cols[1] if len(cols) >= 2 else cols[0]
    else:
        resolved_col_b = col_b
    if resolved_col_b not in df_raw.columns or resolved_col_b not in df_corr_eff.columns:
        raise ValueError(f"col_b sütunu hem ham hem düzeltilmiş tabloda bulunmalıdır: {resolved_col_b!r}")

    shared_cols = [c for c in df_raw.columns if c in df_corr_eff.columns]
    wv_raw = df_raw.index.to_numpy(dtype=np.float64)
    wv_corr = df_corr_eff.index.to_numpy(dtype=np.float64)

    band_ids = [b.band_id for b in sensor.bands]
    raw_conv_map: dict[Any, pd.DataFrame] = {}
    corr_conv_map: dict[Any, pd.DataFrame] = {}
    raw_vectors: dict[Any, np.ndarray] = {}
    corr_vectors: dict[Any, np.ndarray] = {}

    for col in shared_cols:
        conv_r = convolve_to_sensor(wv_raw, df_raw[col].to_numpy(dtype=np.float64), sensor)
        conv_c = convolve_to_sensor(wv_corr, df_corr_eff[col].to_numpy(dtype=np.float64), sensor)
        raw_conv_map[col] = conv_r
        corr_conv_map[col] = conv_c
        raw_vectors[col] = conv_r["yansitim"].to_numpy(dtype=np.float64)
        corr_vectors[col] = conv_c["yansitim"].to_numpy(dtype=np.float64)

    raw_sensor_df = pd.DataFrame(raw_vectors, index=band_ids)
    raw_sensor_df.index.name = "band_id"
    corr_sensor_df = pd.DataFrame(corr_vectors, index=band_ids)
    corr_sensor_df.index.name = "band_id"

    rep_cols = list(replicate_cols) if replicate_cols else []
    for rc in rep_cols:
        if rc not in raw_sensor_df.columns or rc not in corr_sensor_df.columns:
            raise ValueError(f"replicate_cols içindeki sütun bulunamadı: {rc!r}")

    conv_a_raw = raw_conv_map[resolved_col_a]
    conv_a_corr = corr_conv_map[resolved_col_a]
    conv_b_raw = raw_conv_map[resolved_col_b]
    conv_b_corr = corr_conv_map[resolved_col_b]

    raw_a = raw_vectors[resolved_col_a]
    corr_a = corr_vectors[resolved_col_a]
    raw_b = raw_vectors[resolved_col_b]
    corr_b = corr_vectors[resolved_col_b]

    band_rows: list[dict[str, Any]] = []
    for idx, band in enumerate(sensor.bands):
        is_valid = bool(
            conv_a_raw.at[idx, "gecerli"]
            and conv_a_corr.at[idx, "gecerli"]
            and conv_b_raw.at[idx, "gecerli"]
            and conv_b_corr.at[idx, "gecerli"]
        )
        ra = float(raw_a[idx])
        ca = float(corr_a[idx])
        rb = float(raw_b[idx])
        cb = float(corr_b[idx])

        gap_raw = float(abs(ra - rb)) if (np.isfinite(ra) and np.isfinite(rb)) else np.nan
        gap_corr = float(abs(ca - cb)) if (np.isfinite(ca) and np.isfinite(cb)) else np.nan

        row: dict[str, Any] = {
            "band_id": str(band.band_id),
            "name": str(band.name),
            "center_nm": float(band.center_nm),
            "fwhm_nm": float(band.fwhm_nm),
            "region_hint": str(band.region_hint or _infer_region_hint(band.center_nm)),
            "spektral_bolge": "Bolge_1_VNIR" if band.center_nm <= junction_nm else "Bolge_2_SWIR",
            "gecerli": is_valid,
            "durum": VALID_STATUS if is_valid else OUT_OF_RANGE_STATUS,
            "a_ham": ra,
            "a_duzeltilmis": ca,
            "delta_r_a": float(ca - ra) if (np.isfinite(ca) and np.isfinite(ra)) else np.nan,
            "b_ham": rb,
            "b_duzeltilmis": cb,
            "delta_r_b": float(cb - rb) if (np.isfinite(cb) and np.isfinite(rb)) else np.nan,
            "fark_ab_ham": gap_raw,
            "fark_ab_duzeltilmis": gap_corr,
            "fark_ab_degisim": (
                float(gap_corr - gap_raw)
                if (np.isfinite(gap_corr) and np.isfinite(gap_raw))
                else np.nan
            ),
        }

        if rep_cols:
            rep_raw_vals = np.array(
                [raw_sensor_df.at[band.band_id, c] for c in rep_cols], dtype=np.float64
            )
            rep_corr_vals = np.array(
                [corr_sensor_df.at[band.band_id, c] for c in rep_cols], dtype=np.float64
            )
            rep_raw_fin = rep_raw_vals[np.isfinite(rep_raw_vals)]
            rep_corr_fin = rep_corr_vals[np.isfinite(rep_corr_vals)]

            row["tekrar_std_ham"] = (
                float(np.std(rep_raw_fin, ddof=1))
                if rep_raw_fin.size >= 2
                else (0.0 if rep_raw_fin.size == 1 else np.nan)
            )
            row["tekrar_std_duzeltilmis"] = (
                float(np.std(rep_corr_fin, ddof=1))
                if rep_corr_fin.size >= 2
                else (0.0 if rep_corr_fin.size == 1 else np.nan)
            )
            row["tekrar_aralik_ham"] = (
                float(np.max(rep_raw_fin) - np.min(rep_raw_fin))
                if rep_raw_fin.size >= 1
                else np.nan
            )
            row["tekrar_aralik_duzeltilmis"] = (
                float(np.max(rep_corr_fin) - np.min(rep_corr_fin))
                if rep_corr_fin.size >= 1
                else np.nan
            )

        band_rows.append(row)

    band_table = pd.DataFrame(band_rows)

    centers = np.array([b.center_nm for b in sensor.bands], dtype=np.float64)
    region_masks = {
        "Tum_Uydu_Bantlari": np.ones(len(sensor.bands), dtype=bool),
        "Bolge_1_VNIR": centers <= float(junction_nm),
        "Bolge_2_SWIR": centers > float(junction_nm),
    }

    sam_summary: dict[str, dict[str, Any]] = {}
    sam_table_rows: list[dict[str, Any]] = []
    for region_key, mask in region_masks.items():
        entry = _compute_region_sam_entry(
            region_key=region_key,
            raw_a=raw_a,
            raw_b=raw_b,
            corr_a=corr_a,
            corr_b=corr_b,
            region_mask=mask,
        )
        sam_summary[region_key] = entry
        sam_table_rows.append(
            {
                "bolge": str(entry["bolge"]),
                "gecerli_bant_sayisi": int(entry["gecerli_bant_sayisi"]),
                "yeterli_bant": bool(entry["yeterli_bant"]),
                "sam_deg_ham": np.nan if entry["sam_deg_ham"] is None else float(entry["sam_deg_ham"]),
                "sam_deg_duzeltilmis": (
                    np.nan
                    if entry["sam_deg_duzeltilmis"] is None
                    else float(entry["sam_deg_duzeltilmis"])
                ),
                "sam_deg_fark": (
                    np.nan if entry["sam_deg_fark"] is None else float(entry["sam_deg_fark"])
                ),
                "mesaj": str(entry["mesaj"]),
            }
        )
    sam_table = pd.DataFrame(sam_table_rows)

    replicate_summary: dict[str, Any] | None = None
    if rep_cols:
        std_ham = band_table["tekrar_std_ham"].dropna()
        std_corr = band_table["tekrar_std_duzeltilmis"].dropna()
        rng_ham = band_table["tekrar_aralik_ham"].dropna()
        rng_corr = band_table["tekrar_aralik_duzeltilmis"].dropna()
        replicate_summary = {
            "replicate_cols": rep_cols,
            "mean_std_ham": float(std_ham.mean()) if not std_ham.empty else np.nan,
            "mean_std_duzeltilmis": float(std_corr.mean()) if not std_corr.empty else np.nan,
            "max_std_ham": float(std_ham.max()) if not std_ham.empty else np.nan,
            "max_std_duzeltilmis": float(std_corr.max()) if not std_corr.empty else np.nan,
            "mean_aralik_ham": float(rng_ham.mean()) if not rng_ham.empty else np.nan,
            "mean_aralik_duzeltilmis": float(rng_corr.mean()) if not rng_corr.empty else np.nan,
            "max_aralik_ham": float(rng_ham.max()) if not rng_ham.empty else np.nan,
            "max_aralik_duzeltilmis": float(rng_corr.max()) if not rng_corr.empty else np.nan,
        }

    uyarilar: list[str] = []
    splice_duyarli = False
    reference_matching: dict[str, Any] | None = None
    if reference_cols:
        for ref_col in reference_cols:
            if ref_col not in raw_sensor_df.columns or ref_col not in corr_sensor_df.columns:
                raise ValueError(f"reference_cols içindeki sütun bulunamadı: {ref_col!r}")

        ref_list = [rc for rc in reference_cols if str(rc) != str(resolved_col_a)]
        if not ref_list:
            reference_matching = {
                "hedef_ornek": str(resolved_col_a),
                "en_yakin_ham": "",
                "en_yakin_duzeltilmis": "",
                "splice_duyarli": False,
                "aday_yok": True,
                "mesaj": "Hedef spektrum dışında geçerli referans adayı bulunamadı.",
                "adaylar": [],
            }
        else:
            ref_rows: list[dict[str, Any]] = []
            for ref_col in ref_list:
                raw_ref = raw_vectors[ref_col]
                corr_ref = corr_vectors[ref_col]
                valid_raw_ref = np.isfinite(raw_a) & np.isfinite(raw_ref)
                valid_corr_ref = np.isfinite(corr_a) & np.isfinite(corr_ref)

                sam_deg_raw_ref: float | None = None
                sam_deg_corr_ref: float | None = None
                if int(np.sum(valid_raw_ref)) >= 2:
                    try:
                        _, sam_deg_raw_ref = compute_sam(raw_a[valid_raw_ref], raw_ref[valid_raw_ref])
                    except ValueError:
                        sam_deg_raw_ref = None
                if int(np.sum(valid_corr_ref)) >= 2:
                    try:
                        _, sam_deg_corr_ref = compute_sam(
                            corr_a[valid_corr_ref], corr_ref[valid_corr_ref]
                        )
                    except ValueError:
                        sam_deg_corr_ref = None

                ref_rows.append(
                    {
                        "referans": str(ref_col),
                        "sam_deg_ham": sam_deg_raw_ref,
                        "sam_deg_duzeltilmis": sam_deg_corr_ref,
                    }
                )

            valid_raw_matches = [r for r in ref_rows if r["sam_deg_ham"] is not None]
            valid_corr_matches = [r for r in ref_rows if r["sam_deg_duzeltilmis"] is not None]
            closest_raw = (
                min(valid_raw_matches, key=lambda item: float(item["sam_deg_ham"]))["referans"]
                if valid_raw_matches
                else ""
            )
            closest_corr = (
                min(valid_corr_matches, key=lambda item: float(item["sam_deg_duzeltilmis"]))["referans"]
                if valid_corr_matches
                else ""
            )
            no_valid_match = not closest_raw and not closest_corr
            if closest_raw and closest_corr and closest_raw != closest_corr:
                splice_duyarli = True
                uyarilar.append(SENSITIVE_SPLICE_WARNING)

            reference_matching = {
                "hedef_ornek": str(resolved_col_a),
                "en_yakin_ham": closest_raw,
                "en_yakin_duzeltilmis": closest_corr,
                "splice_duyarli": splice_duyarli,
                "aday_yok": no_valid_match,
                "mesaj": (
                    "Hedef spektrum dışında geçerli referans adayı bulunamadı."
                    if no_valid_match
                    else ""
                ),
                "adaylar": ref_rows,
            }

    return {
        "sensor": sensor,
        "sensor_id": sensor.sensor_id,
        "sensor_name": sensor.sensor_name,
        "sensor_type": sensor.sensor_type,
        "col_a": str(resolved_col_a),
        "col_b": str(resolved_col_b),
        "junction_nm": float(junction_nm),
        "splice_mode": str(splice_mode),
        "band_table": band_table,
        "raw_sensor_df": raw_sensor_df,
        "corr_sensor_df": corr_sensor_df,
        "sam_summary": sam_summary,
        "sam_table": sam_table,
        "replicate_summary": replicate_summary,
        "reference_matching": reference_matching,
        "splice_duyarli": splice_duyarli,
        "uyarilar": uyarilar,
        "splice_validation_df": splice_val_df,
    }
