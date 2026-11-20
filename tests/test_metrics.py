"""Spektral metrik çekirdeği, ön işleme, senaryo izolasyonu ve çıktı doğrulama testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from main import run_pipeline
from src.io_utils import (
    EXPECTED_SHEETS,
    EXPECTED_VALID_BAND_COUNT,
    EXPECTED_WATER_VAPOR_NAN_COUNT,
    get_water_vapor_mask,
    load_all_sheets,
    normalize_column_name,
    normalize_turkish_chars,
    parse_sample_column,
)
from src.metrics import (
    SPECTRAL_REGIONS,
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
from src.preprocess import (
    PreprocessConfig,
    apply_savgol_df,
    apply_splice_correction_df,
    multiplicative_splice_correction,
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
    """Varsayılan fiziksel mod (p-değersiz) sıfır NaN, sıfır hipotez sütunu ve Ham vs Splice SAM üretmeli."""
    results = run_pipeline(
        input_path=DATA_PATH,
        output_dir=tmp_path,
        preprocess_config=PreprocessConfig(apply_splice=True, apply_savgol=False),
        include_stat_tests=False,
        generate_plots=False,
    )

    assert results["excel_path"].exists()
    assert results["friedman"] is None
    assert len(results["csv_paths"]) == len(results["tables"])

    # Varsayılan modda hiçbir p-değeri / FDR / hipotez testi sekmesi veya sütunu bulunmamalı
    forbidden_sheets = {"Friedman_Ozet", "S1_Matris_p_fdr", "S1_Matris_TOST_Sekil"}
    assert forbidden_sheets.isdisjoint(set(results["tables"].keys()))

    forbidden_tokens = ("p_raw", "p_fdr", "wilcoxon", "anlamli", "tost_", "esdeger_", "ks_norm", "cvm_norm")
    for table_name, df in results["tables"].items():
        assert not df.isna().any().any(), f"Bellek tablosunda NaN bulundu: {table_name}"
        for col in df.columns:
            assert not any(tok in str(col) for tok in forbidden_tokens), (
                f"Varsayılan p-değersiz modda beklenmeyen test sütunu: {table_name}.{col}"
            )

    # Ham vs Splice SAM duyarlılık tablosu ve 14x14 Medyan Fark matrisi doğrulaması
    ham_vs_spl = results["tables"]["Ham_vs_Splice_SAM"]
    assert len(ham_vs_spl) == 91 + 18 + 6 + 6
    assert {"sam_deg_ham", "sam_deg_splice", "sira_ham", "sira_splice"}.issubset(ham_vs_spl.columns)

    med_mat = results["tables"]["S1_Matris_Medyan_Fark"]
    for _, row in results["s1"].full_df.iterrows():
        ca, cb = str(row["cesit_a_etiket"]), str(row["cesit_b_etiket"])
        assert med_mat.loc[ca, cb] == pytest.approx(float(row["medyan_mutlak_fark"]), abs=1e-12)

    assert "medyan_mutlak_fark_ort" in results["tables"]["S2_AltGrup_Ozet"].columns
    assert "medyan_mutlak_fark_ort" in results["tables"]["Alt_Bolge_Ozet"].columns

    xl = pd.ExcelFile(results["excel_path"], engine="openpyxl")
    assert set(xl.sheet_names) == set(results["tables"].keys())
    for expected_sheet in ("Ham_vs_Splice_SAM", "S1_Matris_Medyan_Fark", "S1_Matris_CDF_KS"):
        assert expected_sheet in xl.sheet_names
    for sheet in xl.sheet_names:
        df_disk = pd.read_excel(results["excel_path"], sheet_name=sheet, engine="openpyxl")
        assert not df_disk.isna().any().any(), f"Excel sekmesinde NaN bulundu: {sheet}"


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Gerçek veri dosyası (Spektroradyometre_Verileri.xlsx) mevcut değil.")
def test_full_pipeline_optional_stat_tests_mode(tmp_path: Path) -> None:
    """Opsiyonel --include-stat-tests modu açıldığında Friedman/CvM-KS/TOST BH-FDR tutarlı ve sıfır NaN olmalı."""
    results = run_pipeline(
        input_path=DATA_PATH,
        output_dir=tmp_path,
        preprocess_config=PreprocessConfig(apply_splice=True, apply_savgol=False),
        include_stat_tests=True,
        generate_plots=False,
    )

    assert results["friedman"] is not None
    for tbl_key in ("S1_Ikili_Sonuclar", "S2_Mekansal_D2", "S2_Mekansal_D1", "S3_Zamansal", "Alt_Bolge_Detay"):
        tbl = results["tables"][tbl_key]
        assert (tbl["esdeger_genlik_005"] == (tbl["tost_genlik_p_fdr"] < 0.05)).all()
        assert (tbl["esdeger_sekil_005"] == (tbl["tost_sekil_p_fdr"] < 0.05)).all()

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
