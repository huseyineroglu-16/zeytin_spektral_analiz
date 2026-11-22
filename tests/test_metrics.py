"""Spektral metrik çekirdeği, ön işleme, senaryo izolasyonu ve çıktı doğrulama testleri."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from main import _print_summary, run_pipeline
from src.io_utils import (
    EXPECTED_SHEETS,
    EXPECTED_VALID_BAND_COUNT,
    EXPECTED_WATER_VAPOR_NAN_COUNT,
    get_water_vapor_mask,
    load_all_sheets,
    normalize_column_name,
    normalize_turkish_chars,
    parse_sample_column,
    save_tables_excel_and_csv,
)
from src.metrics import (
    SPECTRAL_REGIONS,
    TostConfig,
    apply_bh_fdr,
    compute_cumulative_and_distribution_tests,
    compute_friedman,
    compute_pair_metrics,
    compute_sam,
    compute_scm,
    compute_sid,
    compute_subregion_metrics,
    compute_tost_equivalence,
    compute_wilcoxon,
)
from src.plotting import plot_splice_control
from src.preprocess import (
    PreprocessConfig,
    apply_savgol_df,
    apply_splice_correction_df,
    multiplicative_splice_correction,
    savgol_smooth_blocks,
)
from src.scenarios import _apply_all_fdr_columns, run_scenario_1, run_scenario_2, run_scenario_3

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_PATH = DATA_DIR / "Spektroradyometre_Verileri.xlsx"
SYNTHETIC_DATA_PATH = DATA_DIR / "yapay_spektral_test_verileri.xlsx"


# ---------------------------------------------------------------------------
# 1. Metrik Çekirdeği Birim Testleri (Saf Python / NumPy / SciPy)
# ---------------------------------------------------------------------------


def test_identical_vectors_metrics() -> None:
    """Özdeş vektörlerde SAM=0, SID=0, SCM=1 ve Wilcoxon p_raw=1 olmalıdır."""
    rng = np.random.default_rng(42)
    vec = rng.uniform(0.05, 0.55, size=500)

    sam_rad, sam_deg = compute_sam(vec, vec)
    sid = compute_sid(vec, vec)
    scm = compute_scm(vec, vec)
    w_stat, p_raw = compute_wilcoxon(vec, vec)

    assert sam_rad == pytest.approx(0.0, abs=1e-12)
    assert sam_deg == pytest.approx(0.0, abs=1e-12)
    assert sid == pytest.approx(0.0, abs=1e-12)
    assert scm == pytest.approx(1.0, abs=1e-12)
    assert w_stat == pytest.approx(0.0, abs=1e-12)
    assert p_raw == pytest.approx(1.0, abs=1e-12)


def test_metrics_scale_invariance_and_symmetry() -> None:
    """SAM ve SID pozitif skaler çarpmaya duyarsız, SID ve SCM simetrik olmalıdır."""
    wv = np.arange(350, 2501, dtype=np.float64)
    a = 0.2 + 0.15 * np.sin(wv / 200.0)
    b = 0.25 + 0.12 * np.cos(wv / 250.0)

    # Pozitif sabit ölçekleme: SAM=0, SID=0, SCM=1
    sam_rad_scaled, sam_deg_scaled = compute_sam(a, 2.5 * a)
    assert sam_rad_scaled == pytest.approx(0.0, abs=1e-12)
    assert sam_deg_scaled == pytest.approx(0.0, abs=1e-12)
    assert compute_sid(a, 2.5 * a) == pytest.approx(0.0, abs=1e-12)
    assert compute_scm(a, 2.5 * a) == pytest.approx(1.0, abs=1e-12)

    # Simetri kontrolleri
    assert compute_sam(a, b)[1] == pytest.approx(compute_sam(b, a)[1], rel=1e-12)
    assert compute_sid(a, b) == pytest.approx(compute_sid(b, a), rel=1e-12)
    assert compute_scm(a, b) == pytest.approx(compute_scm(b, a), rel=1e-12)
    assert compute_sid(a, b) > 0.0


def test_metrics_drop_nan_without_interpolation() -> None:
    """NaN bantları interpolasyonsuz düşürerek doğru geçerli bant sayısını kullanmalıdır."""
    wv = np.arange(350, 2501, dtype=np.float64)
    a = 0.15 + 0.20 * np.sin(wv / 300.0)
    b = 0.18 + 0.18 * np.sin(wv / 310.0)

    wv_mask = get_water_vapor_mask(wv)
    a[wv_mask] = np.nan
    b[wv_mask] = np.nan

    m = compute_pair_metrics(a, b, wavelengths=wv, band_range=SPECTRAL_REGIONS["Tum_Spektrum"])
    assert m["gecerli_bant_sayisi"] == EXPECTED_VALID_BAND_COUNT
    assert np.isfinite(m["sam_rad"]) and np.isfinite(m["sam_deg"])
    assert np.isfinite(m["medyan_mutlak_fark"]) and np.isfinite(m["cdf_ks_stat"])
    assert np.isfinite(m["sid"]) and np.isfinite(m["scm"])
    assert "p_raw" not in m

    m_stat = compute_pair_metrics(
        a, b, wavelengths=wv, band_range=SPECTRAL_REGIONS["Tum_Spektrum"], include_stat_tests=True
    )
    assert np.isfinite(m_stat["p_raw"])

    sub = compute_subregion_metrics(a, b, wavelengths=wv)
    assert set(sub.keys()) == set(SPECTRAL_REGIONS.keys())
    assert sub["VIS"]["gecerli_bant_sayisi"] == 301
    assert sub["Red_Edge"]["gecerli_bant_sayisi"] == 71
    assert sub["NIR"]["gecerli_bant_sayisi"] == 600
    assert sub["SWIR1"]["gecerli_bant_sayisi"] == 329
    assert sub["SWIR2"]["gecerli_bant_sayisi"] == 404


def test_bh_fdr_monotonic_and_bounded() -> None:
    """BH FDR düzeltmesi [0, 1] aralığında ve p_fdr >= p_raw olmalıdır."""
    p_raw = np.array([0.001, 0.01, 0.04, 0.20, 0.80])
    p_fdr = apply_bh_fdr(p_raw)
    assert p_fdr.shape == p_raw.shape
    assert np.all((p_fdr >= 0.0) & (p_fdr <= 1.0))
    assert np.all(p_fdr >= p_raw - 1e-15)


# ---------------------------------------------------------------------------
# 2. Türkçe Normalizasyon ve Sütun Ayrıştırma Testleri
# ---------------------------------------------------------------------------


def test_turkish_normalization_and_column_parsing() -> None:
    """Türkçe karakter normalizasyonu ve çok kelimeli çeşit adı ayrıştırması doğru çalışmalıdır."""
    assert normalize_turkish_chars("Enstitü_Sarı_Ulak_Çekişte_ĞÜŞÖÇİ") == "Enstitu_Sari_Ulak_Cekiste_GUSOCI"
    assert normalize_column_name("WV") == "WV"
    assert normalize_column_name("Enstitü_Kilis_Yağlık_D2") == "enstitu_kilis_yaglik_d2"
    assert normalize_column_name("Kemalpaşa_Edremit_d2") == "kemalpasa_edremit_d2"

    meta = parse_sample_column("Enstitü_Nizip_Yağlık_d2")
    assert meta.location == "enstitu"
    assert meta.cultivar == "nizip_yaglik"
    assert meta.period == "d2"
    assert meta.cultivar_label == "Nizip Yağlık"
    assert meta.location_label == "Enstitü"


# ---------------------------------------------------------------------------
# 3. Ön İşleme (Splice Correction & Opsiyonel Savitzky-Golay) Testleri
# ---------------------------------------------------------------------------


def test_splice_correction_synthetic_exact() -> None:
    """Sentetik VNIR sıçraması çarpımsal splice correction ile tam düzeltilmelidir."""
    wv = np.arange(350, 2501, dtype=np.float64)
    true_curve = 0.25 + 0.0001 * (wv - 1000.0)
    corrupted = true_curve.copy()
    corrupted[wv <= 1000] *= 0.88  # %12 VNIR düşüşü (|Δ| ~ 0.03 >> deadband 0.002)
    corrupted[get_water_vapor_mask(wv)] = np.nan

    corrected, stats = multiplicative_splice_correction(wv, corrupted)
    assert stats["splice_uygulandi"] is True
    assert stats["abs_sicrama_sonra"] < 0.001
    assert np.all(np.isnan(corrected[get_water_vapor_mask(wv)]))
    np.testing.assert_allclose(corrected[wv <= 1000], true_curve[wv <= 1000], rtol=1e-10)


def test_splice_deadband_skips_noise_and_preserves_curve() -> None:
    """|Δ| < 0.002 (deadband) altında eğriye dokunulmamalı ve ratio = 1.0 kalmalıdır."""
    wv = np.arange(350, 2501, dtype=np.float64)
    rng = np.random.default_rng(7)
    base = 0.30 + 0.0001 * (wv - 1000.0)
    noisy = base + rng.normal(0.0, 0.0005, size=wv.size)
    # 1000->1001 nm sıçramasını deadband (0.002) içinde olacak şekilde sabitle
    noisy[wv == 1000] = noisy[wv == 1001] - 0.0008
    noisy[get_water_vapor_mask(wv)] = np.nan

    corrected, stats = multiplicative_splice_correction(wv, noisy, deadband=0.002)
    assert stats["splice_uygulandi"] is False
    assert stats["duzeltme_katsayisi"] == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_array_equal(corrected[np.isfinite(noisy)], noisy[np.isfinite(noisy)])
    assert np.all(np.isnan(corrected[get_water_vapor_mask(wv)]))


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Gerçek veri dosyası (Spektroradyometre_Verileri.xlsx) mevcut değil.")
def test_real_dataset_splice_jumps_below_threshold_and_nan_preserved() -> None:
    """Gerçek veri setindeki tüm 4 sekmede splice sonrası sıçrama ve 418 NaN kuralları doğrulanmalı."""
    raw_sheets = load_all_sheets(DATA_PATH, sheets=EXPECTED_SHEETS, validate=True)

    for sheet_name, df_raw in raw_sheets.items():
        corr_df, val_df = apply_splice_correction_df(df_raw, sheet_name=sheet_name)

        # Splice uygulanan örneklerde |Δ| < 0.001, deadband içinde atlananlarda |Δ| < 0.002 olmalı
        applied = val_df[val_df["splice_uygulandi"]]
        skipped = val_df[~val_df["splice_uygulandi"]]
        if not applied.empty:
            assert (applied["abs_sicrama_sonra"] < 0.001).all()
        if not skipped.empty:
            assert (skipped["abs_sicrama_sonra"] < 0.002).all()
            np.testing.assert_allclose(skipped["duzeltme_katsayisi"], 1.0, atol=1e-15)

        # 418 su buharı bandı kesinlikle NaN olarak kalmalı (asla interpolasyon yok)
        for col in corr_df.columns:
            assert int(corr_df[col].isna().sum()) == EXPECTED_WATER_VAPOR_NAN_COUNT
            assert int(corr_df[col].notna().sum()) == EXPECTED_VALID_BAND_COUNT

        # Opsiyonel Savitzky-Golay 3 kesintisiz blokta çalışıp 418 NaN sınırını bozmamalı
        sg_df = apply_savgol_df(corr_df, window_length=11, polyorder=2)
        for col in sg_df.columns:
            assert np.array_equal(sg_df[col].isna().to_numpy(), corr_df[col].isna().to_numpy())
            assert int(sg_df[col].isna().sum()) == EXPECTED_WATER_VAPOR_NAN_COUNT


# ---------------------------------------------------------------------------
# 4. Senaryo İzolasyonu, Beklenen Çift Sayıları ve Sıfır-NaN Çıktı Testleri
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Gerçek veri dosyası (Spektroradyometre_Verileri.xlsx) mevcut değil.")
def test_scenario_pair_counts_and_isolation_rules() -> None:
    """S1=91, S2_D2=18, S2_D1=6, S3=6 çift sayıları ve kesin izolasyon kuralları doğrulanmalıdır."""
    raw_sheets = load_all_sheets(DATA_PATH, sheets=EXPECTED_SHEETS, validate=True)
    corr_sheets = {
        name: apply_splice_correction_df(df, sheet_name=name)[0]
        for name, df in raw_sheets.items()
    }

    s1 = run_scenario_1(corr_sheets["S1_Cesitler_Arasi"])
    s2_d2 = run_scenario_2(corr_sheets["S2_Mekansal_D2"], "S2_Mekansal_D2", expected_period="d2")
    s2_d1 = run_scenario_2(corr_sheets["S2_Mekansal_D1"], "S2_Mekansal_D1", expected_period="d1")
    s3 = run_scenario_3(corr_sheets["S3_Zamansal"])

    # Beklenen çift sayıları
    assert len(s1.full_df) == 91
    assert len(s2_d2.full_df) == 18
    assert len(s2_d1.full_df) == 6
    assert len(s3.full_df) == 6

    # S1 matris boyutları ve simetri
    for mat_name, mat in s1.matrices.items():
        assert mat.shape == (14, 14), f"{mat_name} boyutu 14x14 olmalıdır."
        np.testing.assert_allclose(mat.to_numpy(), mat.to_numpy().T, atol=1e-12)
        assert not mat.isna().any().any()

    # S2 alt grup çift sayıları ve çeşit çaprazlamaması kontrolü
    d2_counts = s2_d2.full_df.groupby("cesit").size().to_dict()
    assert d2_counts == {"edremit": 10, "gemlik": 6, "memecik": 1, "domat": 1}
    for _, row in s2_d2.full_df.iterrows():
        ma = parse_sample_column(row["ornek_a"])
        mb = parse_sample_column(row["ornek_b"])
        assert ma.cultivar == mb.cultivar
        assert ma.location != mb.location
        assert ma.period == "d2" and mb.period == "d2"

    d1_counts = s2_d1.full_df.groupby("cesit").size().to_dict()
    assert d1_counts == {"edremit": 3, "gemlik": 3}
    for _, row in s2_d1.full_df.iterrows():
        ma = parse_sample_column(row["ornek_a"])
        mb = parse_sample_column(row["ornek_b"])
        assert ma.cultivar == mb.cultivar
        assert ma.location != mb.location
        assert ma.period == "d1" and mb.period == "d1"

    # S3 yalnızca aynı lokasyon & aynı çeşit için _d1 vs _d2 eşleşmesi
    for _, row in s3.full_df.iterrows():
        ma = parse_sample_column(row["ornek_a"])
        mb = parse_sample_column(row["ornek_b"])
        assert ma.location == mb.location
        assert ma.cultivar == mb.cultivar
        assert ma.period == "d1" and mb.period == "d2"


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Gerçek veri dosyası (Spektroradyometre_Verileri.xlsx) mevcut değil.")
def test_full_pipeline_outputs_have_zero_nans(tmp_path: Path) -> None:
    """Varsayılan akış fiziksel metrikleri ve yalnızca Wilcoxon testini raporlar."""
    results = run_pipeline(
        input_path=DATA_PATH,
        output_dir=tmp_path,
        preprocess_config=PreprocessConfig(apply_splice=True, apply_savgol=False),
        generate_plots=False,
    )

    assert results["excel_path"].exists()
    assert results["friedman"] is None
    assert results["include_wilcoxon"] is True
    assert len(results["csv_paths"]) == len(results["tables"])

    forbidden_sheets = {"Friedman_Ozet", "S1_Matris_TOST_Sekil"}
    assert forbidden_sheets.isdisjoint(set(results["tables"].keys()))

    forbidden_tokens = ("tost_", "esdeger_", "ks_norm", "cvm_norm")
    for table_name, df in results["tables"].items():
        assert not df.isna().any().any(), f"Bellek tablosunda NaN bulundu: {table_name}"
        for col in df.columns:
            assert not any(tok in str(col) for tok in forbidden_tokens), (
                f"Varsayılan modda beklenmeyen test sütunu: {table_name}.{col}"
            )

    for name in ("S1_Ikili_Sonuclar", "S2_Mekansal_D2", "S2_Mekansal_D1", "S3_Zamansal", "Alt_Bolge_Detay"):
        tbl = results["tables"][name]
        assert {"wilcoxon_stat", "p_raw", "p_fdr", "anlamli_fdr_005"}.issubset(tbl.columns)
        assert (tbl["anlamli_fdr_005"] == (tbl["p_fdr"] < 0.05)).all()

    detail = results["tables"]["Alt_Bolge_Detay"]
    for _, group in detail.groupby(["senaryo", "alt_grup", "spektral_bolge"]):
        np.testing.assert_allclose(group["p_fdr"], apply_bh_fdr(group["p_raw"]), atol=0.0)

    # Ham vs Splice SAM duyarlılık tablosu ve 14x14 Medyan Fark matrisi doğrulaması
    ham_vs_spl = results["tables"]["Ham_vs_Splice_SAM"]
    assert len(ham_vs_spl) == 91 + 18 + 6 + 6
    assert {"sam_deg_ham", "sam_deg_splice", "sira_ham", "sira_splice"}.issubset(ham_vs_spl.columns)

    med_mat = results["tables"]["S1_Matris_Medyan_Fark"]
    wilcoxon_mat = results["tables"]["S1_Matris_p_fdr"]
    for _, row in results["s1"].full_df.iterrows():
        ca, cb = str(row["cesit_a_etiket"]), str(row["cesit_b_etiket"])
        assert med_mat.loc[ca, cb] == pytest.approx(float(row["medyan_mutlak_fark"]), abs=1e-12)
        assert wilcoxon_mat.loc[ca, cb] == row["p_fdr"]

    assert "medyan_mutlak_fark_ort" in results["tables"]["S2_AltGrup_Ozet"].columns
    assert "medyan_mutlak_fark_ort" in results["tables"]["Alt_Bolge_Ozet"].columns

    xl = pd.ExcelFile(results["excel_path"], engine="openpyxl")
    assert set(xl.sheet_names) == set(results["tables"].keys())
    for expected_sheet in ("Ham_vs_Splice_SAM", "S1_Matris_Medyan_Fark", "S1_Matris_CDF_KS", "S1_Matris_p_fdr"):
        assert expected_sheet in xl.sheet_names
    for sheet in xl.sheet_names:
        df_disk = pd.read_excel(results["excel_path"], sheet_name=sheet, engine="openpyxl")
        assert not df_disk.isna().any().any(), f"Excel sekmesinde NaN bulundu: {sheet}"


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Gerçek veri dosyası (Spektroradyometre_Verileri.xlsx) mevcut değil.")
def test_full_pipeline_optional_stat_tests_mode(tmp_path: Path) -> None:
    """Opsiyonel modda TOST kararları seçilen ham ve BH-FDR eşik değerini kullanır."""
    alpha = 0.001
    results = run_pipeline(
        input_path=DATA_PATH,
        output_dir=tmp_path,
        preprocess_config=PreprocessConfig(apply_splice=True, apply_savgol=False),
        tost_config=TostConfig(alpha=alpha),
        include_stat_tests=True,
        include_wilcoxon=False,
        generate_plots=False,
    )

    assert results["friedman"] is not None
    assert results["include_wilcoxon"] is True
    for tbl_key in ("S1_Ikili_Sonuclar", "S2_Mekansal_D2", "S2_Mekansal_D1", "S3_Zamansal", "Alt_Bolge_Detay"):
        tbl = results["tables"][tbl_key]
        assert (tbl["tost_alpha"] == alpha).all()
        for kind in ("genlik", "sekil"):
            assert (tbl[f"esdeger_{kind}_raw_005"] == (tbl[f"tost_{kind}_p"] < alpha)).all()
            assert (tbl[f"esdeger_{kind}_005"] == (tbl[f"tost_{kind}_p_fdr"] < alpha)).all()

    tost_mat = results["tables"]["S1_Matris_TOST_Sekil"]
    for _, row in results["s1"].full_df.iterrows():
        ca, cb = str(row["cesit_a_etiket"]), str(row["cesit_b_etiket"])
        assert tost_mat.loc[ca, cb] == pytest.approx(float(row["tost_sekil_p_fdr"]), abs=1e-12)

    xl = pd.ExcelFile(results["excel_path"], engine="openpyxl")
    for expected_sheet in ("Friedman_Ozet", "Ham_vs_Splice_SAM", "S1_Matris_p_fdr", "S1_Matris_TOST_Sekil"):
        assert expected_sheet in xl.sheet_names
    for sheet in xl.sheet_names:
        df_disk = pd.read_excel(results["excel_path"], sheet_name=sheet, engine="openpyxl")
        assert not df_disk.isna().any().any(), f"Excel sekmesinde NaN bulundu: {sheet}"


# ---------------------------------------------------------------------------
# 5. Yapay Test Verileri (Test_Rehberi) Altın Standart Doğrulaması
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not SYNTHETIC_DATA_PATH.exists(),
    reason="Yapay test veri dosyası (yapay_spektral_test_verileri.xlsx) mevcut değil.",
)
def test_synthetic_dataset_matches_test_rehberi_and_zero_nans(tmp_path: Path) -> None:
    """yapay_spektral_test_verileri.xlsx üzerindeki tüm Test_Rehberi kriterleri birebir tutmalıdır."""
    guide_df = pd.read_excel(SYNTHETIC_DATA_PATH, sheet_name="Test_Rehberi", engine="openpyxl")
    raw_sheets = load_all_sheets(SYNTHETIC_DATA_PATH, sheets=EXPECTED_SHEETS, validate=True)

    # 1. Splice ÖNCESİ: Ref_A vs A_Splice doğrulaması
    raw_s1 = raw_sheets["S1_Cesitler_Arasi"]
    raw_splice_metrics = compute_pair_metrics(
        raw_s1["enstitu_ref_d2"], raw_s1["enstitu_splice_d2"], include_stat_tests=True
    )
    row_pre = guide_df[guide_df["Test Çifti"].str.contains("Düzeltme ÖNCESİ", regex=False)].iloc[0]
    assert raw_splice_metrics["sam_deg"] == pytest.approx(float(row_pre["Beklenen SAM (°)"]), abs=1e-3)
    assert raw_splice_metrics["sid"] == pytest.approx(float(row_pre["Beklenen SID"]), abs=1e-5)
    assert raw_splice_metrics["scm"] == pytest.approx(float(row_pre["Beklenen SCM"]), abs=1e-5)
    assert raw_splice_metrics["p_raw"] == pytest.approx(float(row_pre["Beklenen Wilcoxon p (ham)"]), rel=1e-3)

    # 2. Tam boru hattı çalıştırma (opsiyonel hipotez testleri açık, koşullu splice deadband=0.002)
    results = run_pipeline(
        input_path=SYNTHETIC_DATA_PATH,
        output_dir=tmp_path,
        preprocess_config=PreprocessConfig(apply_splice=True, splice_deadband=0.002, apply_savgol=False),
        include_stat_tests=True,
        generate_plots=False,
    )

    # Deadband doğrulaması: yalnızca kırık enstitu_splice_d2 düzeltilmeli, gürültülü eğrilere dokunulmamalı
    splice_val = results["splice_validation"]
    assert (splice_val["abs_sicrama_sonra"] < 0.001).all()
    assert int(splice_val["splice_uygulandi"].sum()) == 1
    broken_row = splice_val[splice_val["ornek_adi"] == "enstitu_splice_d2"].iloc[0]
    assert bool(broken_row["splice_uygulandi"]) is True
    assert broken_row["abs_sicrama_once"] > 0.039
    assert broken_row["abs_sicrama_sonra"] < 0.001

    noisy_row = splice_val[splice_val["ornek_adi"] == "enstitu_gurultulu_d2"].iloc[0]
    assert bool(noisy_row["splice_uygulandi"]) is False
    assert noisy_row["duzeltme_katsayisi"] == pytest.approx(1.0, abs=1e-15)

    for df_corr in results["corr_sheets"].values():
        for col in df_corr.columns:
            assert int(df_corr[col].isna().sum()) == EXPECTED_WATER_VAPOR_NAN_COUNT

    # Çift sayıları: S1=28, S2_D2=4, S2_D1=2, S3=3
    assert len(results["s1"].full_df) == 28
    assert len(results["s2_d2"].full_df) == 4
    assert len(results["s2_d1"].full_df) == 2
    assert len(results["s3"].full_df) == 3

    s1_df = results["s1"].full_df

    # Deadband korumasıyla A_Gurultulu ölçeklenmediği için Wilcoxon anlamsız (p ≈ 0.803) kalmalıdır
    gurultulu = s1_df[
        (s1_df["ornek_a"] == "enstitu_ref_d2") & (s1_df["ornek_b"] == "enstitu_gurultulu_d2")
    ].iloc[0]
    assert gurultulu["sam_deg"] == pytest.approx(0.4872, abs=1e-3)
    assert gurultulu["scm"] > 0.999
    assert gurultulu["p_raw"] == pytest.approx(0.8029, abs=1e-3)
    assert gurultulu["p_raw"] > 0.05

    # A_Splice düzeltme sonrası Ref_A'ya geri dönmelidir (SAM < 0.001°, SID ~ 0, SCM = 1.0)
    spliced = s1_df[
        (s1_df["ornek_a"] == "enstitu_ref_d2") & (s1_df["ornek_b"] == "enstitu_splice_d2")
    ].iloc[0]
    assert spliced["sam_deg"] < 0.001
    assert spliced["sid"] < 1e-8
    assert spliced["scm"] == pytest.approx(1.0, abs=1e-6)

    # Kalan 5 çift (Ozdes, Olcekli, Kesisen, Stresli, Toprak) Test_Rehberi ile eşleşmelidir
    exact_pair_map = {
        "Ref_A vs A_Ozdes": "enstitu_ozdes_d2",
        "Ref_A vs A_Olcekli (1.25x)": "enstitu_olcekli_d2",
        "Ref_A vs B_Kesisen": "enstitu_kesisen_d2",
        "Ref_A vs C_Stresli": "enstitu_stresli_d2",
        "Ref_A vs D_Toprak": "enstitu_toprak_d2",
    }
    for guide_name, col_b in exact_pair_map.items():
        expected = guide_df[guide_df["Test Çifti"] == guide_name].iloc[0]
        actual = s1_df[
            (s1_df["ornek_a"] == "enstitu_ref_d2") & (s1_df["ornek_b"] == col_b)
        ].iloc[0]
        assert actual["sam_deg"] == pytest.approx(float(expected["Beklenen SAM (°)"]), abs=1e-3)
        assert actual["sid"] == pytest.approx(float(expected["Beklenen SID"]), abs=1e-4)
        assert actual["scm"] == pytest.approx(float(expected["Beklenen SCM"]), abs=1e-4)
        exp_p = float(expected["Beklenen Wilcoxon p (ham)"])
        if exp_p == 1.0:
            assert actual["p_raw"] == pytest.approx(1.0, abs=1e-12)
        else:
            assert actual["p_raw"] == pytest.approx(exp_p, rel=2e-2)

    # 5. Yeni istatistiksel modüllerin birim testleri (Friedman, CvM/K-S, TOST)
    # -----------------------------------------------------------------------
    # Friedman: S1 (k=8) ve S2_D2 Edremit (k=3) uygulanabilir & anlamlı; k=2 alt gruplar atlanmalı
    friedman_df = results["friedman"]
    f_s1 = friedman_df[
        (friedman_df["senaryo"] == "S1_Cesitler_Arasi")
        & (friedman_df["spektral_bolge"] == "Tum_Spektrum")
    ].iloc[0]
    assert bool(f_s1["uygulanabilir"]) is True
    assert int(f_s1["k_grup"]) == 8
    assert f_s1["p_value"] < 0.05
    assert 0.0 < f_s1["kendalls_w"] <= 1.0

    f_d2_edr = friedman_df[
        (friedman_df["senaryo"] == "S2_Mekansal_D2")
        & (friedman_df["alt_grup"] == "edremit")
        & (friedman_df["spektral_bolge"] == "Tum_Spektrum")
    ].iloc[0]
    assert bool(f_d2_edr["uygulanabilir"]) is True
    assert int(f_d2_edr["k_grup"]) == 3
    assert f_d2_edr["p_value"] < 0.05
    assert 0.0 < f_d2_edr["kendalls_w"] <= 1.0

    f_d2_gem = friedman_df[
        (friedman_df["senaryo"] == "S2_Mekansal_D2")
        & (friedman_df["alt_grup"] == "gemlik")
        & (friedman_df["spektral_bolge"] == "Tum_Spektrum")
    ].iloc[0]
    assert bool(f_d2_gem["uygulanabilir"]) is False
    assert f_d2_gem["not"] == "k < 3 (ikili Wilcoxon yeterli)"

    def _s1_pair(col_b: str) -> pd.Series:
        return s1_df[(s1_df["ornek_a"] == "enstitu_ref_d2") & (s1_df["ornek_b"] == col_b)].iloc[0]

    # CvM / K-S: Özdeş ve Ölçekli (1.25x) ölçekten bağımsız olarak sıfır ayrışma vermeli
    for col_same_shape in ("enstitu_ozdes_d2", "enstitu_olcekli_d2"):
        row = _s1_pair(col_same_shape)
        assert row["cdf_ks_stat"] == pytest.approx(0.0, abs=1e-10)
        assert row["cdf_cvm_stat"] == pytest.approx(0.0, abs=1e-12)
        assert row["ks_norm_p_raw"] > 0.99
        assert row["cvm_norm_p_raw"] > 0.99

    # CvM / K-S: Kesişen eğri (Wilcoxon p > 0.05) kesin yakalanmalı
    kesisen = _s1_pair("enstitu_kesisen_d2")
    assert kesisen["p_raw"] > 0.05
    assert kesisen["cdf_ks_stat"] > 0.04
    assert kesisen["ks_norm_p_fdr"] < 0.001
    assert kesisen["cvm_norm_p_fdr"] < 0.001

    # TOST Eşdeğerlik doğrulaması:
    # Ref vs Özdeş & Gürültülü -> hem genlik hem şekil eşdeğer
    for col_eq_both in ("enstitu_ozdes_d2", "enstitu_gurultulu_d2"):
        row = _s1_pair(col_eq_both)
        assert bool(row["esdeger_genlik_005"]) is True
        assert bool(row["esdeger_sekil_005"]) is True

    # Ref vs Ölçekli (1.25x) -> genlik eşdeğer DEĞİL, fakat şekil eşdeğer
    olcekli = _s1_pair("enstitu_olcekli_d2")
    assert bool(olcekli["esdeger_genlik_005"]) is False
    assert bool(olcekli["esdeger_sekil_005"]) is True

    # Ref vs Kesişen, Stresli, Toprak -> ne genlik ne şekil eşdeğer (kesişen eğri koruması!)
    for col_diff in ("enstitu_kesisen_d2", "enstitu_stresli_d2", "enstitu_toprak_d2"):
        row = _s1_pair(col_diff)
        assert bool(row["esdeger_genlik_005"]) is False
        assert bool(row["esdeger_sekil_005"]) is False

    # Yeni sekmelerin varlığı ve tüm Excel/CSV tablolarında sıfır NaN
    xl = pd.ExcelFile(results["excel_path"], engine="openpyxl")
    for expected_sheet in ("Friedman_Ozet", "S1_Matris_CDF_KS", "S1_Matris_TOST_Sekil"):
        assert expected_sheet in xl.sheet_names
    for sheet in xl.sheet_names:
        df_disk = pd.read_excel(results["excel_path"], sheet_name=sheet, engine="openpyxl")
        assert not df_disk.isna().any().any(), f"Excel sekmesinde NaN bulundu: {sheet}"


# ---------------------------------------------------------------------------
# 6. Friedman, CvM/K-S ve TOST Bağımsız Birim Testleri (Saf Python Çekirdeği)
# ---------------------------------------------------------------------------


def test_friedman_identical_different_and_k_lt_3() -> None:
    """Friedman: özdeş 3 vektörde p≈1, W≈0; farklılarda p<0.05, 0<W<=1; k=2'de çökmeden atlama."""
    rng = np.random.default_rng(123)
    base = np.linspace(0.05, 0.45, 300) + rng.normal(0.0, 0.005, 300)

    res_same = compute_friedman([base, base.copy(), base.copy()])
    assert res_same["uygulanabilir"] is True
    assert res_same["p_value"] == pytest.approx(1.0, abs=1e-12)
    assert res_same["kendalls_w"] == pytest.approx(0.0, abs=1e-12)
    assert res_same["anlamli_005"] is False

    res_diff = compute_friedman([base, base + 0.03, base + 0.07])
    assert res_diff["uygulanabilir"] is True
    assert res_diff["p_value"] < 0.05
    assert 0.0 < float(res_diff["kendalls_w"]) <= 1.0
    assert res_diff["anlamli_005"] is True

    res_k2 = compute_friedman([base, base + 0.03])
    assert res_k2["uygulanabilir"] is False
    assert res_k2["not"] == "k < 3 (ikili Wilcoxon yeterli)"
    assert np.isfinite(float(res_k2["friedman_stat"]))
    assert np.isfinite(float(res_k2["p_value"]))


def test_cvm_ks_unit_identical_scaled_and_crossing() -> None:
    """CvM/K-S: özdeş/ölçeklide D≈0 & p>0.99; kesişen eğride yüksek D & p<0.001."""
    wv = np.arange(350, 2350, dtype=np.float64)
    a = 0.25 + 0.10 * np.sin((wv - 350.0) / 300.0)
    # İlk yarıda aşağıda, ikinci yarıda yukarıda dengeli kesişen eğri
    shift = np.where(wv < 1350.0, -0.06, 0.06)
    b_cross = a + shift

    res_id = compute_cumulative_and_distribution_tests(a, a, wavelengths=wv)
    assert res_id["cdf_ks_stat"] == pytest.approx(0.0, abs=1e-12)
    assert res_id["cdf_cvm_stat"] == pytest.approx(0.0, abs=1e-12)
    assert res_id["ks_norm_p_raw"] > 0.99
    assert res_id["cvm_norm_p_raw"] > 0.99

    res_sc = compute_cumulative_and_distribution_tests(a, 1.25 * a, wavelengths=wv)
    assert res_sc["cdf_ks_stat"] == pytest.approx(0.0, abs=1e-12)
    assert res_sc["cdf_cvm_stat"] == pytest.approx(0.0, abs=1e-12)
    assert res_sc["ks_norm_p_raw"] > 0.99
    assert res_sc["cvm_norm_p_raw"] > 0.99

    res_cr = compute_cumulative_and_distribution_tests(a, b_cross, wavelengths=wv)
    assert res_cr["cdf_ks_stat"] > 0.04
    assert res_cr["ks_norm_p_raw"] < 0.001
    assert res_cr["cvm_norm_p_raw"] < 0.001


def test_tost_unit_equivalence_and_crossing_guard() -> None:
    """TOST: özdeş/gürültüde tam eşdeğer, 1.25x ölçekte yalnızca şekil eşdeğer, kesişende eşdeğer DEĞİL."""
    rng = np.random.default_rng(99)
    wv = np.arange(350, 2350, dtype=np.float64)
    a = 0.25 + 0.12 * np.sin((wv - 350.0) / 280.0)
    b_noisy = a + rng.normal(0.0, 0.002, size=wv.size)
    b_scaled = 1.25 * a
    # İşaretli ortalaması sıfır ama mutlak sapması 0.05 olan kesişen eğri
    b_cross = a + np.where(wv < 1350.0, -0.05, 0.05)

    t_id = compute_tost_equivalence(a, a)
    assert t_id["esdeger_genlik_005"] is True
    assert t_id["esdeger_sekil_005"] is True

    t_ns = compute_tost_equivalence(a, b_noisy)
    assert t_ns["esdeger_genlik_005"] is True
    assert t_ns["esdeger_sekil_005"] is True

    t_sc = compute_tost_equivalence(a, b_scaled)
    assert t_sc["esdeger_genlik_005"] is False
    assert t_sc["esdeger_sekil_005"] is True

    t_cr = compute_tost_equivalence(a, b_cross)
    assert t_cr["esdeger_genlik_005"] is False
    assert t_cr["esdeger_sekil_005"] is False


def test_tost_decision_flags_follow_bh_fdr() -> None:
    """Ham p < 0.05 olup BH-FDR sonrası >= 0.05 olan çiftte TOST karar bayrağı False olmalıdır."""
    df_mock = pd.DataFrame(
        {
            "spektral_bolge": ["Tum_Spektrum"] * 4,
            "p_raw": [0.001, 0.03, 0.40, 0.80],
            "ks_norm_p_raw": [0.001, 0.03, 0.40, 0.80],
            "cvm_norm_p_raw": [0.001, 0.03, 0.40, 0.80],
            "tost_genlik_p": [0.001, 0.03, 0.40, 0.80],
            "esdeger_genlik_raw_005": [True, True, False, False],
            "esdeger_genlik_005": [True, True, False, False],
            "tost_sekil_p": [0.001, 0.03, 0.40, 0.80],
            "esdeger_sekil_raw_005": [True, True, False, False],
            "esdeger_sekil_005": [True, True, False, False],
        }
    )
    out = _apply_all_fdr_columns(df_mock, group_cols=("spektral_bolge",))
    # 0.03 -> BH-FDR: 0.03 * 4 / 2 = 0.06 >= 0.05
    assert out.loc[1, "tost_genlik_p_fdr"] == pytest.approx(0.06, abs=1e-12)
    assert bool(out.loc[1, "esdeger_genlik_raw_005"]) is True
    assert bool(out.loc[1, "esdeger_genlik_005"]) is False
    assert bool(out.loc[1, "esdeger_sekil_raw_005"]) is True
    assert bool(out.loc[1, "esdeger_sekil_005"]) is False
    assert (out["esdeger_genlik_005"] == (out["tost_genlik_p_fdr"] < 0.05)).all()
    assert (out["esdeger_sekil_005"] == (out["tost_sekil_p_fdr"] < 0.05)).all()


# ---------------------------------------------------------------------------
# 7. Regresyon Testleri (Güvenli Temizlik, Detektör-İzole SavGol,
#    apply_splice=False, TOST Yerel Ayrışma Koruması, Eski Konumsal İmza)
# ---------------------------------------------------------------------------


def test_tost_rejects_localized_200_band_divergence() -> None:
    """200 bantta ±0.03 ayrışan iki eğri ne genlik ne şekil açısından eşdeğer sayılmamalıdır."""
    wv = np.arange(350, 2501, dtype=np.float64)
    a = 0.25 + 0.10 * np.sin((wv - 350.0) / 300.0)
    b = a.copy()
    # 200 geçerli bantta (450–649 nm) dengeli ±0.03 yerel ayrışma
    b[(wv >= 450) & (wv < 550)] += 0.03
    b[(wv >= 550) & (wv < 650)] -= 0.03

    wv_mask = get_water_vapor_mask(wv)
    a[wv_mask] = np.nan
    b[wv_mask] = np.nan

    res = compute_tost_equivalence(a, b, wavelengths=wv, delta_abs=0.01, delta_rel=0.05)
    assert res["q95_mutlak_fark"] == pytest.approx(0.03, abs=1e-6)
    assert res["q95_goreli_fark"] > 0.05
    assert res["tost_tail_abs_p"] > 0.05
    assert res["tost_tail_rel_p"] > 0.05
    assert res["tost_genlik_p"] > 0.05
    assert res["tost_sekil_p"] > 0.05
    assert res["esdeger_genlik_005"] is False
    assert res["esdeger_sekil_005"] is False


def test_tost_uses_same_tail_test_at_zero_exceedances() -> None:
    a = np.linspace(0.2, 0.4, 58)
    expected_tail_p = 0.95 ** len(a)
    for b in (a, a + 1e-8 * np.sin(np.arange(len(a)))):
        result = compute_tost_equivalence(a, b)
        assert result["tost_tail_abs_p"] == pytest.approx(expected_tail_p)
        assert result["tost_tail_rel_p"] == pytest.approx(expected_tail_p)
        assert result["esdeger_genlik_005"] is False
        assert result["esdeger_sekil_005"] is False


def test_savgol_splits_at_detector_boundary_no_smearing() -> None:
    """Savitzky-Golay filtresi 1000–1001 nm VNIR/SWIR1 detektör sınırını çapraz yumuşatmamalıdır."""
    wv = np.arange(350, 2501, dtype=np.float64)
    r = np.where(wv <= 1000, 0.20, 0.40).astype(np.float64)
    wv_mask = get_water_vapor_mask(wv)
    r[wv_mask] = np.nan

    smoothed = savgol_smooth_blocks(wv, r, window_length=11, polyorder=2)
    assert smoothed[wv == 1000][0] == pytest.approx(0.20, abs=1e-12)
    assert smoothed[wv == 1001][0] == pytest.approx(0.40, abs=1e-12)
    assert np.all(np.isnan(smoothed[wv_mask]))


def test_splice_control_labels_configured_junction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wv = np.arange(950, 1040)
    raw = pd.DataFrame({"enstitu_erkence_d2": np.where(wv <= 990, 0.25, 0.30)}, index=wv)
    spliced, validation = apply_splice_correction_df(raw, "S1_Cesitler_Arasi", junction_nm=990)
    assert validation.at[0, "r_990_once"] == pytest.approx(0.25)
    assert validation.at[0, "r_991"] == pytest.approx(0.30)

    def check_figure(figure, *args, **kwargs):
        spectrum, zoom, jumps = figure.axes
        np.testing.assert_array_equal(spectrum.lines[2].get_xdata(), [990.5, 990.5])
        assert "990 → 991 nm" in zoom.get_title()
        assert zoom.get_xlim() == (955, 1025)
        assert "r[991] − r[990]" in jumps.get_ylabel()

    monkeypatch.setattr("matplotlib.figure.Figure.savefig", check_figure)
    plot_splice_control(raw, spliced, validation, tmp_path / "splice.png", junction_nm=990)


def test_run_pipeline_legacy_positional_signature() -> None:
    """5. konumsal parametre `generate_plots`, `include_stat_tests` ise yalnızca anahtar sözcük olmalıdır."""
    sig = inspect.signature(run_pipeline)
    params = list(sig.parameters.values())
    assert params[4].name == "generate_plots"
    assert params[4].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert sig.parameters["include_stat_tests"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["include_stat_tests"].default is False


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Gerçek veri dosyası (Spektroradyometre_Verileri.xlsx) mevcut değil.")
def test_legacy_positional_call_disables_plots_without_enabling_stats(tmp_path: Path) -> None:
    """5 konumsal argümanla `False` verildiğinde grafikler kapanmalı, istatistik modu kapalı kalmalıdır."""
    results = run_pipeline(
        DATA_PATH,
        tmp_path,
        PreprocessConfig(apply_splice=True, apply_savgol=False),
        None,
        False,
    )
    assert results["include_stat_tests"] is False
    assert results["include_wilcoxon"] is True
    assert results["friedman"] is None
    assert results["figure_paths"] == []


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Gerçek veri dosyası (Spektroradyometre_Verileri.xlsx) mevcut değil.")
def test_unrelated_csv_and_png_files_preserved_on_cleanup(tmp_path: Path) -> None:
    """Çıktı temizliği yalnızca programın bilinen dosyalarını silmeli, ilgisiz CSV/PNG'leri korumalıdır."""
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    user_csv = tables_dir / "kullanici_notlari.csv"
    user_csv.write_text("col\n123\n", encoding="utf-8")
    stale_csv = tables_dir / "Friedman_Ozet.csv"
    stale_csv.write_text("stale\n1\n", encoding="utf-8")

    user_png = figures_dir / "kullanici_grafigi.png"
    user_png.write_bytes(b"NOT_A_MANAGED_FIGURE")
    stale_png = figures_dir / "11_tost_esdegerlik_ozeti.png"
    stale_png.write_bytes(b"STALE_FIGURE")

    run_pipeline(
        input_path=DATA_PATH,
        output_dir=tmp_path,
        preprocess_config=PreprocessConfig(apply_splice=True, apply_savgol=False),
        generate_plots=True,
        include_stat_tests=False,
    )

    assert user_csv.exists() and user_csv.read_text(encoding="utf-8") == "col\n123\n"
    assert user_png.exists() and user_png.read_bytes() == b"NOT_A_MANAGED_FIGURE"
    assert not stale_csv.exists()
    assert not stale_png.exists()


@pytest.mark.parametrize("locked_name", ["tum_senaryolar_ozet.xlsx", "S1_Ikili_Sonuclar.csv"])
def test_failed_table_publish_preserves_previous_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, locked_name: str
) -> None:
    previous = {
        "tum_senaryolar_ozet.xlsx": b"previous workbook",
        "S1_Ikili_Sonuclar.csv": b"previous table",
        "Friedman_Ozet.csv": b"previous optional table",
    }
    for name, content in previous.items():
        (tmp_path / name).write_bytes(content)

    replace = Path.replace

    def replace_unless_locked(source: Path, destination: Path) -> Path:
        if destination == tmp_path / locked_name:
            raise PermissionError("Kilitli çıktı")
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", replace_unless_locked)
    with pytest.raises(PermissionError, match="Kilitli çıktı"):
        save_tables_excel_and_csv({"S1_Ikili_Sonuclar": pd.DataFrame({"sam_deg": [1.0]})}, tmp_path)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == previous


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Gerçek veri dosyası (Spektroradyometre_Verileri.xlsx) mevcut değil.")
def test_raw_vs_splice_isolated_from_savgol(tmp_path: Path) -> None:
    """Ham_vs_Splice_SAM tablosu yalnızca splice etkisini ölçmeli, Savitzky-Golay etkisini karıştırmamalıdır."""
    res_sg_only = run_pipeline(
        input_path=DATA_PATH,
        output_dir=tmp_path / "sg_only",
        preprocess_config=PreprocessConfig(apply_splice=False, apply_savgol=True),
        generate_plots=False,
        include_wilcoxon=False,
    )
    assert "p_fdr" not in res_sg_only["s1"].full_df.columns
    assert "S1_Matris_p_fdr" not in res_sg_only["tables"]
    tbl_sg_only = res_sg_only["tables"]["Ham_vs_Splice_SAM"]
    assert float(tbl_sg_only["abs_sam_deg_fark"].max()) == pytest.approx(0.0, abs=1e-12)
    assert (tbl_sg_only["sira_degisimi"] == 0).all()

    res_spl_no_sg = run_pipeline(
        input_path=DATA_PATH,
        output_dir=tmp_path / "spl_no_sg",
        preprocess_config=PreprocessConfig(apply_splice=True, apply_savgol=False),
        generate_plots=False,
    )
    res_spl_with_sg = run_pipeline(
        input_path=DATA_PATH,
        output_dir=tmp_path / "spl_with_sg",
        preprocess_config=PreprocessConfig(apply_splice=True, apply_savgol=True),
        generate_plots=False,
    )
    np.testing.assert_allclose(
        res_spl_no_sg["tables"]["Ham_vs_Splice_SAM"]["sam_deg_splice"].to_numpy(),
        res_spl_with_sg["tables"]["Ham_vs_Splice_SAM"]["sam_deg_splice"].to_numpy(),
        atol=1e-12,
    )


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Gerçek veri dosyası (Spektroradyometre_Verileri.xlsx) mevcut değil.")
def test_apply_splice_false_plots_and_summary_do_not_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """apply_splice=False ile grafik üretimi ve konsol özeti KeyError vermeden tamamlanmalıdır."""
    results = run_pipeline(
        input_path=DATA_PATH,
        output_dir=tmp_path,
        preprocess_config=PreprocessConfig(apply_splice=False, apply_savgol=False),
        generate_plots=True,
    )
    _print_summary(results)
    captured = capsys.readouterr().out
    assert "Splice Doğrulama: Kapalı" in captured
    assert "Wilcoxon (p_fdr < 0,05)" in captured

    fig_names = {p.name for p in results["figure_paths"]}
    assert "01_splice_duzeltme_kontrol.png" not in fig_names
    assert len(results["figure_paths"]) == 8

    # Doğrudan plot_splice_control çağrısı boş DataFrame ile de KeyError fırlatmamalı
    fallback_png = plot_splice_control(
        raw_df_s1=results["raw_sheets"]["S1_Cesitler_Arasi"],
        corr_df_s1=results["corr_sheets"]["S1_Cesitler_Arasi"],
        splice_val_df=pd.DataFrame(),
        output_path=tmp_path / "direct_fallback.png",
    )
    assert fallback_png.exists()
