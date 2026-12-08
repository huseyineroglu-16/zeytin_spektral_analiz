"""Saf Python/NumPy/SciPy spektral benzerlik metrik çekirdeği.

QGIS Processing araçlarına ve harici arayüzlere doğrudan bağlanabilmesi için
dosya yollarından, DataFrame yapılarından ve görselleştirme kütüphanelerinden
tamamen bağımsız olarak tasarlanmıştır.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import (
    binomtest,
    cramervonmises_2samp,
    false_discovery_control,
    friedmanchisquare,
    ks_2samp,
    pearsonr,
    wilcoxon,
)

SPECTRAL_REGIONS: dict[str, tuple[int, int]] = {
    "Tum_Spektrum": (350, 2364),
    "VIS": (400, 700),
    "Red_Edge": (680, 750),
    "NIR": (750, 1349),
    "SWIR1": (1461, 1789),
    "SWIR2": (1961, 2364),
}

SPECTRAL_REGION_LABELS: dict[str, str] = {
    "Tum_Spektrum": "Tüm Spektrum (350–2364 nm)",
    "VIS": "VIS (400–700 nm)",
    "Red_Edge": "Red-Edge (680–750 nm)",
    "NIR": "NIR (750–1349 nm)",
    "SWIR1": "SWIR1 (1461–1789 nm)",
    "SWIR2": "SWIR2 (1961–2364 nm)",
}

DEFAULT_SID_EPS: float = 1e-10
DEFAULT_TOST_DELTA_ABS: float = 0.01
DEFAULT_TOST_DELTA_REL: float = 0.05
DEFAULT_TOST_MAX_EXCEED_FRAC: float = 0.05


@dataclass(frozen=True)
class TostConfig:
    """Keşifsel bant-bazlı TOST eşdeğerlik testi tolerans yapılandırması."""

    delta_abs: float = DEFAULT_TOST_DELTA_ABS
    delta_rel: float = DEFAULT_TOST_DELTA_REL
    alpha: float = 0.05
    max_exceed_frac: float = DEFAULT_TOST_MAX_EXCEED_FRAC


def extract_valid_pair_with_wavelengths(
    a: ArrayLike,
    b: ArrayLike,
    wavelengths: ArrayLike | None = None,
    band_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """İki spektral vektörü ve (varsa) dalga boylarını NaN düşürerek hizalar."""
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
        low_nm, high_nm = band_range
        mask &= (wv_arr >= low_nm) & (wv_arr <= high_nm)

    va = arr_a[mask]
    vb = arr_b[mask]
    wv_valid = wv_arr[mask] if wv_arr is not None else None
    if va.size < 2:
        raise ValueError(f"Metrik hesaplaması için yeterli geçerli bant yok (n={va.size}).")
    return va, vb, wv_valid


def extract_valid_pair(
    a: ArrayLike,
    b: ArrayLike,
    wavelengths: ArrayLike | None = None,
    band_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """İki spektral vektörü (isteğe bağlı bant aralığında) NaN değerleri düşürerek hizalar.

    Atmosferik su buharı bantları kesinlikle interpolasyonla doldurulmaz; yalnızca
    her iki vektörde de sonlu (NaN olmayan) bantlar seçilir.
    """
    va, vb, _ = extract_valid_pair_with_wavelengths(
        a, b, wavelengths=wavelengths, band_range=band_range
    )
    return va, vb


def compute_sam(
    a: ArrayLike,
    b: ArrayLike,
    wavelengths: ArrayLike | None = None,
    band_range: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Spectral Angle Mapper (SAM) metriğini radyan ve derece cinsinden hesaplar."""
    va, vb = extract_valid_pair(a, b, wavelengths=wavelengths, band_range=band_range)
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Sıfır normlu spektral vektör için SAM hesaplanamaz.")

    if np.array_equal(va, vb):
        return 0.0, 0.0

    cos_theta = float(np.clip(np.dot(va, vb) / (norm_a * norm_b), -1.0, 1.0))
    if 1.0 - cos_theta < 1e-12:
        # Çok küçük açılarda arccos(1 - eps) ~ sqrt(2*eps) hassasiyet kaybını önler
        unit_a = va / norm_a
        unit_b = vb / norm_b
        sam_rad = float(
            2.0 * np.arctan2(np.linalg.norm(unit_a - unit_b), np.linalg.norm(unit_a + unit_b))
        )
    else:
        sam_rad = float(np.arccos(cos_theta))
    sam_deg = float(np.degrees(sam_rad))
    return sam_rad, sam_deg


def compute_sid(
    a: ArrayLike,
    b: ArrayLike,
    eps: float = DEFAULT_SID_EPS,
    wavelengths: ArrayLike | None = None,
    band_range: tuple[float, float] | None = None,
) -> float:
    """Simetrik Kullback-Leibler tabanlı Spectral Information Divergence (SID) hesaplar."""
    if eps <= 0.0:
        raise ValueError("eps pozitif bir sayı olmalıdır.")
    va, vb = extract_valid_pair(a, b, wavelengths=wavelengths, band_range=band_range)

    a_clipped = np.clip(va, eps, None)
    b_clipped = np.clip(vb, eps, None)

    p = a_clipped / np.sum(a_clipped)
    q = b_clipped / np.sum(b_clipped)

    kl_pq = float(np.sum(p * np.log(p / q)))
    kl_qp = float(np.sum(q * np.log(q / p)))
    return float(max(0.0, kl_pq + kl_qp))


def compute_scm(
    a: ArrayLike,
    b: ArrayLike,
    wavelengths: ArrayLike | None = None,
    band_range: tuple[float, float] | None = None,
) -> float:
    """Pearson korelasyon katsayısına dayalı Spectral Correlation Mapper (SCM) hesaplar."""
    va, vb = extract_valid_pair(a, b, wavelengths=wavelengths, band_range=band_range)
    if np.all(va == va[0]) or np.all(vb == vb[0]):
        raise ValueError("Sabit spektral vektör için Pearson korelasyonu (SCM) tanımsızdır.")
    r_val = float(pearsonr(va, vb).statistic)
    return float(np.clip(r_val, -1.0, 1.0))


def compute_wilcoxon(
    a: ArrayLike,
    b: ArrayLike,
    wavelengths: ArrayLike | None = None,
    band_range: tuple[float, float] | None = None,
    zero_tol: float = 1e-12,
) -> tuple[float, float]:
    """Eşleştirilmiş Wilcoxon Signed-Rank test istatistiği ve ham p-değerini döndürür.

    Kayan nokta yuvarlama artıklarını (`|a - b| <= zero_tol`, örn. splice düzeltmesi
    sonrası ~1e-16 artıklar) gerçek fark olarak yorumlamamak için sıfıra bastırır.
    """
    va, vb = extract_valid_pair(a, b, wavelengths=wavelengths, band_range=band_range)
    diff = va - vb
    diff[np.abs(diff) <= zero_tol] = 0.0
    if np.all(diff == 0.0):
        return 0.0, 1.0
    res = wilcoxon(diff)
    return float(res.statistic), float(res.pvalue)


def apply_bh_fdr(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR düzeltmesini (`scipy.stats.false_discovery_control`) uygular."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    if p_arr.ndim != 1:
        raise ValueError("p_values 1 boyutlu bir dizi olmalıdır.")
    if p_arr.size == 0:
        return np.array([], dtype=np.float64)
    if np.any(~np.isfinite(p_arr)):
        raise ValueError("p_values içinde NaN veya sonsuz değer bulunamaz.")
    p_arr = np.clip(p_arr, 0.0, 1.0)
    return np.asarray(false_discovery_control(p_arr, method="bh"), dtype=np.float64)


def compute_friedman(
    vectors: Sequence[ArrayLike],
    wavelengths: ArrayLike | None = None,
    band_range: tuple[float, float] | None = None,
    alpha: float = 0.05,
    zero_tol: float = 1e-12,
) -> dict[str, object]:
    """3 veya daha fazla spektrum için parametrik olmayan Friedman ön testi ve Kendall's W hesaplar.

    k < 3 olduğunda hata fırlatmaz; `uygulanabilir = False` ve açıklayıcı not döndürür.
    """
    k = len(vectors)
    if k == 0:
        raise ValueError("Friedman testi için en az bir spektrum vektörü verilmelidir.")

    arrs = [np.asarray(v, dtype=np.float64) for v in vectors]
    first_shape = arrs[0].shape
    if arrs[0].ndim != 1 or any(a.ndim != 1 or a.shape != first_shape for a in arrs):
        raise ValueError("Tüm spektral vektörler eşit uzunlukta 1 boyutlu diziler olmalıdır.")

    mask = np.ones(first_shape, dtype=bool)
    for arr in arrs:
        mask &= np.isfinite(arr)

    if band_range is not None:
        if wavelengths is None:
            raise ValueError("band_range kullanıldığında wavelengths parametresi zorunludur.")
        wv = np.asarray(wavelengths, dtype=np.float64)
        if wv.ndim != 1 or wv.shape != first_shape:
            raise ValueError("wavelengths vektörü spektral vektörlerle aynı uzunlukta olmalıdır.")
        low_nm, high_nm = band_range
        mask &= np.isfinite(wv) & (wv >= low_nm) & (wv <= high_nm)

    n = int(np.sum(mask))
    if n < 2:
        raise ValueError(f"Friedman testi için yeterli geçerli bant yok (n={n}).")

    if k < 3:
        return {
            "k_grup": int(k),
            "gecerli_bant_sayisi": n,
            "uygulanabilir": False,
            "friedman_stat": 0.0,
            "p_value": 1.0,
            "kendalls_w": 0.0,
            "anlamli_005": False,
            "not": "k < 3 (ikili Wilcoxon yeterli)",
        }

    aligned = [a[mask] for a in arrs]
    mat = np.vstack(aligned)  # (k, n)
    # Tüm vektörler her bantta özdeşse bağ düzeltmesi 0/0 (NaN) üretir; güvenle 0 ve p=1 döndür
    if np.all((np.max(mat, axis=0) - np.min(mat, axis=0)) <= zero_tol):
        return {
            "k_grup": int(k),
            "gecerli_bant_sayisi": n,
            "uygulanabilir": True,
            "friedman_stat": 0.0,
            "p_value": 1.0,
            "kendalls_w": 0.0,
            "anlamli_005": False,
            "not": "Uygulandı (özdeş gruplar)",
        }

    res = friedmanchisquare(*aligned)
    stat = float(res.statistic)
    pval = float(res.pvalue)
    if not (np.isfinite(stat) and np.isfinite(pval)):
        stat, pval, kendalls_w = 0.0, 1.0, 0.0
    else:
        kendalls_w = float(np.clip(stat / (n * (k - 1)), 0.0, 1.0))

    return {
        "k_grup": int(k),
        "gecerli_bant_sayisi": n,
        "uygulanabilir": True,
        "friedman_stat": stat,
        "p_value": pval,
        "kendalls_w": kendalls_w,
        "anlamli_005": bool(pval < alpha),
        "not": "Uygulandı",
    }


def compute_cumulative_cdf_metrics(
    a: ArrayLike,
    b: ArrayLike,
    wavelengths: ArrayLike | None = None,
    band_range: tuple[float, float] | None = None,
    eps: float = DEFAULT_SID_EPS,
    zero_tol: float = 1e-12,
) -> dict[str, float | int]:
    """Dalga boyu sırasını koruyan p-değersiz kümülatif enerji dağılımı (Spektral CDF) farklarını hesaplar."""
    if eps <= 0.0:
        raise ValueError("eps pozitif bir sayı olmalıdır.")
    va, vb, wv_valid = extract_valid_pair_with_wavelengths(
        a, b, wavelengths=wavelengths, band_range=band_range
    )

    pa = np.clip(va, eps, None)
    pa = pa / np.sum(pa)
    pb = np.clip(vb, eps, None)
    pb = pb / np.sum(pb)

    cdf_a = np.cumsum(pa)
    cdf_b = np.cumsum(pb)
    cdf_diff = np.abs(cdf_a - cdf_b)

    if np.allclose(pa, pb, rtol=1e-12, atol=zero_tol):
        max_idx = 0
        cdf_ks_stat = 0.0
        cdf_cvm_stat = 0.0
    else:
        max_idx = int(np.argmax(cdf_diff))
        cdf_ks_stat = float(cdf_diff[max_idx])
        cdf_cvm_stat = float(np.mean((cdf_a - cdf_b) ** 2))

    cdf_ks_max_wv_nm = (
        int(round(float(wv_valid[max_idx]))) if wv_valid is not None else int(max_idx)
    )
    return {
        "cdf_ks_stat": cdf_ks_stat,
        "cdf_ks_max_wv_nm": cdf_ks_max_wv_nm,
        "cdf_cvm_stat": cdf_cvm_stat,
    }


def compute_amplitude_difference_metrics(
    a: ArrayLike,
    b: ArrayLike,
    wavelengths: ArrayLike | None = None,
    band_range: tuple[float, float] | None = None,
) -> dict[str, float]:
    """P-değersiz fiziksel seviye ve ölçekten bağımsız göreli sapma medyanlarını hesaplar."""
    va, vb = extract_valid_pair(a, b, wavelengths=wavelengths, band_range=band_range)
    medyan_mutlak_fark = float(np.median(np.abs(va - vb)))

    mean_a = float(np.mean(va))
    mean_b = float(np.mean(vb))
    if mean_a == 0.0 or mean_b == 0.0:
        raise ValueError("Ortalama değeri sıfır olan spektrum normalize edilemez.")
    medyan_goreli_fark = float(np.median(np.abs(va / mean_a - vb / mean_b)))
    return {
        "medyan_mutlak_fark": medyan_mutlak_fark,
        "medyan_goreli_fark": medyan_goreli_fark,
    }


def compute_cumulative_and_distribution_tests(
    a: ArrayLike,
    b: ArrayLike,
    wavelengths: ArrayLike | None = None,
    band_range: tuple[float, float] | None = None,
    eps: float = DEFAULT_SID_EPS,
    zero_tol: float = 1e-12,
) -> dict[str, float | int]:
    """Kümülatif spektral enerji (CDF) farkı ile ölçekten bağımsız 2-örneklemli K-S ve CvM hesaplar."""
    va, vb, wv_valid = extract_valid_pair_with_wavelengths(
        a, b, wavelengths=wavelengths, band_range=band_range
    )

    # 1. Dalga boyu sıralı kümülatif enerji dağılımı (Spektral CDF)
    cdf_metrics = compute_cumulative_cdf_metrics(
        va, vb, wavelengths=wv_valid, eps=eps, zero_tol=zero_tol
    )

    # 2. Ölçekten bağımsız 2-örneklemli K-S ve Cramér-von Mises hipotez testleri
    mean_a = float(np.mean(va))
    mean_b = float(np.mean(vb))
    if mean_a == 0.0 or mean_b == 0.0:
        raise ValueError("Ortalama değeri sıfır olan spektrum normalize edilemez.")

    a_norm = va / mean_a
    b_norm = vb / mean_b

    if np.allclose(a_norm, b_norm, rtol=1e-12, atol=zero_tol):
        ks_norm_stat, ks_norm_p_raw = 0.0, 1.0
        cvm_norm_stat, cvm_norm_p_raw = 0.0, 1.0
    else:
        ks_res = ks_2samp(a_norm, b_norm)
        cvm_res = cramervonmises_2samp(a_norm, b_norm)
        ks_norm_stat = float(ks_res.statistic)
        ks_norm_p_raw = float(np.clip(ks_res.pvalue, 0.0, 1.0))
        cvm_norm_stat = float(cvm_res.statistic)
        cvm_norm_p_raw = float(np.clip(cvm_res.pvalue, 0.0, 1.0))

    return {
        **cdf_metrics,
        "ks_norm_stat": ks_norm_stat,
        "ks_norm_p_raw": ks_norm_p_raw,
        "cvm_norm_stat": cvm_norm_stat,
        "cvm_norm_p_raw": cvm_norm_p_raw,
    }


def _wilcoxon_one_sided(
    values: np.ndarray,
    alternative: str,
    zero_tol: float = 1e-12,
) -> float:
    """Sıfır fark uç durumlarına karşı güvenli tek yönlü Wilcoxon p-değeri hesaplar."""
    arr = np.asarray(values, dtype=np.float64).copy()
    arr[np.abs(arr) <= zero_tol] = 0.0
    if np.all(arr == 0.0):
        return 1.0
    try:
        res = wilcoxon(arr, alternative=alternative, zero_method="wilcox")
        pval = float(res.pvalue)
        return 1.0 if not np.isfinite(pval) else float(np.clip(pval, 0.0, 1.0))
    except ValueError:
        return 1.0


def compute_tost_equivalence(
    a: ArrayLike,
    b: ArrayLike,
    wavelengths: ArrayLike | None = None,
    band_range: tuple[float, float] | None = None,
    delta_abs: float = DEFAULT_TOST_DELTA_ABS,
    delta_rel: float = DEFAULT_TOST_DELTA_REL,
    alpha: float = 0.05,
    max_exceed_frac: float = DEFAULT_TOST_MAX_EXCEED_FRAC,
    zero_tol: float = 1e-12,
) -> dict[str, float | bool]:
    """Keşifsel bant-bazlı iki seviyeli (genlik + şekil) TOST eşdeğerlik testi.

    Kesişen eğri ve yerel bant ayrışması koruması (Intersection–Union Test):
    Yalnızca medyan/pseudomedyanı sınayan Wilcoxon testine ek olarak, toleransı aşan
    bant oranının `max_exceed_frac` (varsayılan %5, yani 95. yüzdelik <= δ) altında
    kaldığı tek yönlü kesin binom testiyle (`tost_tail_abs_p`, `tost_tail_rel_p`)
    denetlenir. Böylece örneğin 200 bantta ±0.03 ayrışan iki eğri eşdeğer sayılmaz.

    Not: Ardışık dalga boyları yüksek otokorelasyonlu olduğundan bu çıktı bağımsız
    örnek/çeşit düzeyi çıkarım yerine geçmez; keşifsel bant-bazlı tanı ölçüsüdür.
    """
    if not (np.isfinite(delta_abs) and np.isfinite(delta_rel) and delta_abs > 0 and delta_rel > 0):
        raise ValueError("TOST toleransları (delta_abs, delta_rel) sonlu ve pozitif olmalıdır.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("TOST alpha (0, 1) açık aralığında olmalıdır.")
    if not (0.0 < max_exceed_frac < 1.0):
        raise ValueError("max_exceed_frac (0, 1) açık aralığında olmalıdır.")

    va, vb = extract_valid_pair(a, b, wavelengths=wavelengths, band_range=band_range)
    n_bands = int(va.size)

    # 1. Genlik Eşdeğerliği (işaretli TOST + mutlak sapma Wilcoxon + %95 üst kuyruk koruması)
    d = va - vb
    abs_d = np.abs(d)
    medyan_mutlak_fark = float(np.median(abs_d))
    q95_mutlak_fark = float(np.quantile(abs_d, 0.95))

    p_low = _wilcoxon_one_sided(d + delta_abs, alternative="greater", zero_tol=zero_tol)
    p_high = _wilcoxon_one_sided(d - delta_abs, alternative="less", zero_tol=zero_tol)
    tost_signed_p = float(max(p_low, p_high))

    tost_abs_p = _wilcoxon_one_sided(abs_d - delta_abs, alternative="less", zero_tol=zero_tol)
    k_abs_exceed = int(np.count_nonzero(abs_d >= delta_abs))
    tost_tail_abs_p = float(
        binomtest(k_abs_exceed, n_bands, p=max_exceed_frac, alternative="less").pvalue
    )

    tost_genlik_p = float(max(tost_signed_p, tost_abs_p, tost_tail_abs_p))
    esdeger_genlik_raw_005 = bool(tost_genlik_p < alpha)

    # 2. Şekil Eşdeğerliği (ölçekten bağımsız mutlak sapma + %95 üst kuyruk koruması)
    mean_a = float(np.mean(va))
    mean_b = float(np.mean(vb))
    if mean_a == 0.0 or mean_b == 0.0:
        raise ValueError("Ortalama değeri sıfır olan spektrum için şekil eşdeğerliği hesaplanamaz.")

    a_norm = va / mean_a
    b_norm = vb / mean_b
    abs_dn = np.abs(a_norm - b_norm)
    medyan_goreli_fark = float(np.median(abs_dn))
    q95_goreli_fark = float(np.quantile(abs_dn, 0.95))

    tost_sekil_wilc_p = _wilcoxon_one_sided(
        abs_dn - delta_rel, alternative="less", zero_tol=zero_tol
    )
    k_rel_exceed = int(np.count_nonzero(abs_dn >= delta_rel))
    tost_tail_rel_p = float(
        binomtest(k_rel_exceed, n_bands, p=max_exceed_frac, alternative="less").pvalue
    )

    tost_sekil_p = float(max(tost_sekil_wilc_p, tost_tail_rel_p))
    esdeger_sekil_raw_005 = bool(tost_sekil_p < alpha)

    return {
        "tost_alpha": alpha,
        "medyan_mutlak_fark": medyan_mutlak_fark,
        "q95_mutlak_fark": q95_mutlak_fark,
        "tost_signed_p": tost_signed_p,
        "tost_abs_p": tost_abs_p,
        "tost_tail_abs_p": tost_tail_abs_p,
        "tost_genlik_p": tost_genlik_p,
        "esdeger_genlik_raw_005": esdeger_genlik_raw_005,
        "esdeger_genlik_005": esdeger_genlik_raw_005,
        "medyan_goreli_fark": medyan_goreli_fark,
        "q95_goreli_fark": q95_goreli_fark,
        "tost_tail_rel_p": tost_tail_rel_p,
        "tost_sekil_p": tost_sekil_p,
        "esdeger_sekil_raw_005": esdeger_sekil_raw_005,
        "esdeger_sekil_005": esdeger_sekil_raw_005,
    }


def compute_pair_metrics(
    a: ArrayLike,
    b: ArrayLike,
    wavelengths: ArrayLike | None = None,
    band_range: tuple[float, float] | None = None,
    eps: float = DEFAULT_SID_EPS,
    delta_abs: float = DEFAULT_TOST_DELTA_ABS,
    delta_rel: float = DEFAULT_TOST_DELTA_REL,
    max_exceed_frac: float = DEFAULT_TOST_MAX_EXCEED_FRAC,
    include_stat_tests: bool = False,
    *,
    include_wilcoxon: bool = False,
    tost_alpha: float = 0.05,
) -> dict[str, float | int | bool]:
    """İkili spektrum çifti `(a, b)` için fiziksel metrikleri (ve opsiyonel keşifsel testleri) hesaplar.

    `include_wilcoxon=True` ile eşleştirilmiş bant farklarından Wilcoxon istatistiği ve
    ham p-değeri eklenir. `include_stat_tests=True` bütün keşifsel testleri etkinleştirir.
    """
    va, vb, wv_valid = extract_valid_pair_with_wavelengths(
        a, b, wavelengths=wavelengths, band_range=band_range
    )
    sam_rad, sam_deg = compute_sam(va, vb)
    amp_metrics = compute_amplitude_difference_metrics(va, vb)
    sid = compute_sid(va, vb, eps=eps)
    scm = compute_scm(va, vb)

    result: dict[str, float | int | bool] = {
        "gecerli_bant_sayisi": int(va.size),
        "sam_rad": sam_rad,
        "sam_deg": sam_deg,
        "medyan_mutlak_fark": amp_metrics["medyan_mutlak_fark"],
        "medyan_goreli_fark": amp_metrics["medyan_goreli_fark"],
        "sid": sid,
        "scm": scm,
    }

    if include_wilcoxon or include_stat_tests:
        w_stat, p_raw = compute_wilcoxon(va, vb)
        result.update(wilcoxon_stat=w_stat, p_raw=p_raw)

    if include_stat_tests:
        dist_metrics = compute_cumulative_and_distribution_tests(
            va, vb, wavelengths=wv_valid, eps=eps
        )
        tost_metrics = compute_tost_equivalence(
            va,
            vb,
            delta_abs=delta_abs,
            delta_rel=delta_rel,
            alpha=tost_alpha,
            max_exceed_frac=max_exceed_frac,
        )
        result.update(dist_metrics)
        result.update(tost_metrics)
    else:
        cdf_metrics = compute_cumulative_cdf_metrics(va, vb, wavelengths=wv_valid, eps=eps)
        result.update(cdf_metrics)

    return result


def compute_subregion_metrics(
    a: ArrayLike,
    b: ArrayLike,
    wavelengths: ArrayLike,
    regions: Mapping[str, tuple[int, int]] = SPECTRAL_REGIONS,
    eps: float = DEFAULT_SID_EPS,
    delta_abs: float = DEFAULT_TOST_DELTA_ABS,
    delta_rel: float = DEFAULT_TOST_DELTA_REL,
    max_exceed_frac: float = DEFAULT_TOST_MAX_EXCEED_FRAC,
    include_stat_tests: bool = False,
    *,
    include_wilcoxon: bool = False,
    tost_alpha: float = 0.05,
) -> dict[str, dict[str, float | int | bool]]:
    """Tüm spektrum ve tanımlı spektral alt bölgeler için ikili metrikleri ayrı ayrı hesaplar."""
    return {
        region_name: compute_pair_metrics(
            a,
            b,
            wavelengths=wavelengths,
            band_range=band_range,
            eps=eps,
            delta_abs=delta_abs,
            delta_rel=delta_rel,
            include_stat_tests=include_stat_tests,
            include_wilcoxon=include_wilcoxon,
            tost_alpha=tost_alpha,
            max_exceed_frac=max_exceed_frac,
        )
        for region_name, band_range in regions.items()
    }
