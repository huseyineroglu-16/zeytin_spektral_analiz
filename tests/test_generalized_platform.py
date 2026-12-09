"""Genelleştirilmiş spektral analiz platformu kapsamlı kabul ve entegrasyon testleri."""

from __future__ import annotations

import base64
import io
import json
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import pytest

from main import run_pipeline
from src.export_utils import (
    export_analysis_excel_and_csv,
    export_figure_png_or_pdf,
    export_interactive_html,
)
from src.flexible_io import (
    inspect_tabular_file,
    load_flexible_spectral_dataset,
    summarize_sampling_and_sessions,
)
from src.general_analysis import (
    compute_selected_metrics,
    compute_subrange_comparison,
    resolve_analysis_regions,
    run_general_comparison,
    run_olive_profile_analysis,
)
from src.io_utils import EXPECTED_SHEETS, WATER_VAPOR_RANGES, get_water_vapor_mask, load_all_sheets
from src.models import AnalizProfili, OlcumOturumu, SpektrumKaydi, load_profile_json
from src.preprocess import (
    PreprocessConfig,
    apply_configurable_splice,
    apply_configurable_splice_df,
)
from src.satellite import (
    INSUFFICIENT_BANDS_MESSAGE,
    OUT_OF_RANGE_STATUS,
    SENSITIVE_SPLICE_WARNING,
    preview_satellite_impact,
)
from src.splice_diagnostics import (
    analyze_session_and_replicates,
    build_three_way_splice_preview,
    scan_spectrum_junctions,
)
from src.web_app import _parse_excluded_ranges, create_server

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROFILES_DIR = PROJECT_ROOT / "profiles"
OLIVE_EXCEL_PATH = DATA_DIR / "Spektroradyometre_Verileri.xlsx"
VNIR_CSV_PATH = DATA_DIR / "ornek_vnir_5nm.csv"
ZEYTIN_PROFILE_PATH = PROFILES_DIR / "zeytin_asd_varsayilan.json"
GENEL_PROFILE_PATH = PROFILES_DIR / "genel_spektral_kutuphane.json"


# ---------------------------------------------------------------------------
# Yardımcı fonksiyonlar
# ---------------------------------------------------------------------------


def _make_asd_wavelengths() -> np.ndarray:
    """350–2500 nm aralığında 1 nm adımlı ASD dalga boyu ekseni döndürür."""
    return np.arange(350.0, 2501.0, 1.0, dtype=np.float64)


def _make_synthetic_asd_spectrum(
    wv: np.ndarray,
    *,
    vis_level: float = 0.08,
    nir_level: float = 0.42,
    swir1_level: float = 0.28,
    swir2_level: float = 0.14,
    jump_1000: float = 0.0,
    mask_water_vapor: bool = True,
) -> np.ndarray:
    """Biyofiziksel biçimli sentetik ASD spektrumu üretir."""
    red_edge = 1.0 / (1.0 + np.exp(-(wv - 715.0) / 14.0))
    r = vis_level + (nir_level - vis_level) * red_edge

    # NIR -> SWIR1 -> SWIR2 kademeli azalma
    swir_mask = wv > 1000.0
    slope_factor = np.clip((wv - 1000.0) / 1364.0, 0.0, 1.0)
    r_swir = (nir_level - jump_1000) * (1.0 - 0.65 * slope_factor) + swir2_level * 0.25 * slope_factor
    r_swir = np.where(wv > 1800.0, swir2_level + 0.03 * np.cos((wv - 1960.0) / 120.0), r_swir)
    # 1001–1789 nm bandını swir1_level etrafında şekillendir
    mid_swir1 = (wv > 1000.0) & (wv <= 1800.0)
    r[mid_swir1] = swir1_level + (nir_level + jump_1000 - swir1_level) * np.exp(
        -(wv[mid_swir1] - 1001.0) / 140.0
    )
    r[wv > 1800.0] = r_swir[wv > 1800.0]

    # VNIR içine ince dalgalanma ekleyerek kolineerliği önle
    r[wv <= 1000.0] += 0.008 * np.sin((wv[wv <= 1000.0] - 400.0) / 45.0)
    r[swir_mask] += 0.004 * np.cos((wv[swir_mask] - 1001.0) / 70.0)

    # Kesin 1000 -> 1001 nm sıçramasını zorla (eğimi koruyarak)
    idx_1000 = int(np.where(wv == 1000.0)[0][0])
    idx_1001 = int(np.where(wv == 1001.0)[0][0])
    idx_1002 = int(np.where(wv == 1002.0)[0][0])
    r[idx_1001] = r[idx_1000] + jump_1000
    r[idx_1002] = r[idx_1001] - 0.0005

    if mask_water_vapor:
        r[get_water_vapor_mask(wv)] = np.nan
    return r


def _http_get(url: str) -> tuple[int, dict[str, str], bytes]:
    """HTTP GET isteği gönderir ve `(status, headers, body)` döndürür."""
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.status), dict(resp.headers.items()), resp.read()


def _http_post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
    """HTTP POST JSON isteği gönderir ve `(status, headers, body)` döndürür."""
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        method="POST",
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return int(resp.status), dict(resp.headers.items()), resp.read()


@pytest.fixture()
def web_server_url() -> str:
    """Test için geçici portta yerel web sunucusu başlatır ve temiz kapatır."""
    server = create_server("127.0.0.1", 0)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# 1. Kabul Kriteri 1 — Mevcut Zeytin Projesi Parity
# ---------------------------------------------------------------------------


def test_kabul_kriteri_1_zeytin_projesi_parity(tmp_path: Path) -> None:
    """`run_olive_profile_analysis` çıktıları `main.run_pipeline` ile birebir eşleşmelidir."""
    profile = load_profile_json(ZEYTIN_PROFILE_PATH)
    assert profile.splice_modu == "multiplicative"
    assert profile.splice_esigi == pytest.approx(0.002)
    assert profile.secili_metrikler == ["SAM", "MdAD", "SID", "SCM"]
    assert profile.bolge_modu == "iki_bolgeli"
    assert profile.apply_savgol is False
    assert profile.zeytin_sutun_ayristir is True

    olive_res = run_olive_profile_analysis(
        OLIVE_EXCEL_PATH,
        splice_modu=profile.splice_modu,
        splice_esigi=profile.splice_esigi,
        selected_metrics=profile.secili_metrikler,
        bolge_modu=profile.bolge_modu,
        apply_savgol=profile.apply_savgol,
    )
    main_res = run_pipeline(
        input_path=OLIVE_EXCEL_PATH,
        output_dir=tmp_path,
        preprocess_config=PreprocessConfig(
            apply_splice=True,
            splice_mode=profile.splice_modu,
            splice_deadband=profile.splice_esigi,
            apply_savgol=profile.apply_savgol,
        ),
        generate_plots=False,
    )

    expected_counts = {
        "s1": 91,
        "s2_d2": 18,
        "s2_d1": 6,
        "s3": 6,
    }
    for key, expected_n in expected_counts.items():
        df_olive = olive_res[key].full_df
        df_main = main_res[key].full_df
        assert len(df_olive) == expected_n
        assert len(df_main) == expected_n
        assert (df_olive["gecerli_bant_sayisi"] == 1733).all()

        for col in ("sam_deg", "sid", "scm", "medyan_mutlak_fark"):
            assert np.allclose(
                df_olive[col].to_numpy(dtype=np.float64),
                df_main[col].to_numpy(dtype=np.float64),
                rtol=1e-12,
                atol=1e-12,
            )


# ---------------------------------------------------------------------------
# 2. Kabul Kriteri 2 — Yeni Proje (ornek_vnir_5nm.csv, 400-1000 nm, 5 nm)
# ---------------------------------------------------------------------------


def test_kabul_kriteri_2_genel_vnir_5nm_yalniz_sam() -> None:
    """Genel profil ile 5 nm VNIR CSV yalnızca SAM üretmeli ve alt aralık 15 bant olmalıdır."""
    profile = load_profile_json(GENEL_PROFILE_PATH)
    assert profile.splice_modu == "none"
    assert profile.secili_metrikler == ["SAM"]

    df_raw, df_masked, records, info = load_flexible_spectral_dataset(
        VNIR_CSV_PATH,
        wv_unit=profile.dalga_boyu_birimi,
        reflectance_scale=profile.yansitim_olcegi,
        excluded_ranges_nm=profile.dislanan_araliklar_nm,
        zeytin_sutun_ayristir=profile.zeytin_sutun_ayristir,
        min_spectra=2,
    )
    assert info["total_bands"] == 121
    assert info["wv_min_nm"] == pytest.approx(400.0)
    assert info["wv_max_nm"] == pytest.approx(1000.0)
    assert info["step_nm"] == pytest.approx(5.0)
    assert all(count == 121 for count in info["valid_bands_per_col"].values())

    res = run_general_comparison(
        df_raw=df_raw,
        df_masked=df_masked,
        records=records,
        profile=profile,
    )
    assert res["selected_metrics"] == ["SAM"]
    assert list(res["matrices"].keys()) == ["SAM"]

    full_df = res["full_df"]
    reg_df = res["regional_df"]
    assert not full_df.empty
    assert (full_df["gecerli_bant_sayisi"] == 121).all()

    for tbl in (full_df, reg_df):
        assert "sam_deg" in tbl.columns
        assert "sam_rad" in tbl.columns
        for excluded_col in ("sid", "scm", "medyan_mutlak_fark", "medyan_goreli_fark"):
            assert excluded_col not in tbl.columns

    sub = compute_subrange_comparison(
        res["df_proc"],
        col_a="ornek_a",
        col_b="ornek_b",
        low_nm=680.0,
        high_nm=750.0,
        selected_metrics=profile.secili_metrikler,
    )
    assert sub["tam_bant_sayisi"] == 121
    assert sub["secili_aralik_bant_sayisi"] == 15
    assert sub["secili_aralik"]["yeterli_bant"] is True
    assert "sam_deg" in sub["secili_aralik"]
    for excluded_col in ("sid", "scm", "medyan_mutlak_fark", "medyan_goreli_fark"):
        assert excluded_col not in sub["secili_aralik"]


# ---------------------------------------------------------------------------
# 3. Birim (µm -> nm) ve Ölçek (% -> 0–1) Dönüşümleri
# ---------------------------------------------------------------------------


def test_birim_ve_olcek_donusumu_um_yuzde() -> None:
    """`inspect_tabular_file` `um`/`yuzde` önermeli ve yükleyici `400..1000 nm` / `0.42` üretmelidir."""
    wvs_um = np.round(np.linspace(0.400, 1.000, 13), 4)
    lines = ["Wavelength_um,Sample_1,Sample_2"]
    for idx, wv_um in enumerate(wvs_um):
        lines.append(f"{wv_um:.3f},42.0,{45.0 + idx * 0.5:.2f}")
    csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    inspected = inspect_tabular_file(csv_bytes, filename="mikrometre_yuzde.csv")
    assert inspected["suggested_wv_unit"] == "um"
    assert inspected["suggested_reflectance_scale"] == "yuzde"
    assert inspected["band_count"] == 13

    df_raw, df_masked, records, info = load_flexible_spectral_dataset(
        csv_bytes,
        filename="mikrometre_yuzde.csv",
        wv_unit=inspected["suggested_wv_unit"],
        reflectance_scale=inspected["suggested_reflectance_scale"],
    )
    assert len(records) == 2
    assert info["wv_min_nm"] == pytest.approx(400.0)
    assert info["wv_max_nm"] == pytest.approx(1000.0)
    assert df_raw.index.min() == pytest.approx(400.0)
    assert df_raw.index.max() == pytest.approx(1000.0)
    assert np.allclose(df_raw["Sample_1"].to_numpy(dtype=np.float64), 0.42, atol=1e-12)
    assert np.allclose(df_masked["Sample_1"].to_numpy(dtype=np.float64), 0.42, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. 3'lü Splice Düzeltmesi + Eşik + Erkence 670 nm vs 1000 nm + Negatif Bant
# ---------------------------------------------------------------------------


def test_uc_yonlu_splice_deadband_ve_negatif_bant_tespiti() -> None:
    """Düşük yansıtımlı eğride toplamsal splice negatif bant üretmeli; `none` ve `deadband` eğriyi korumalıdır."""
    wv = _make_asd_wavelengths()
    # Düşük yansıtımlı VIS (0.008), 1000 nm'de pozitif sıçrama (0.040 -> 0.045) ve
    # sağ tarafta dik yükselen SWIR1 eğimi (1002 nm = 0.070 -> expected_1000 = 0.020 -> offset = -0.020)
    r = np.full_like(wv, 0.008, dtype=np.float64)
    vnir_ramp = np.clip((wv - 680.0) / 320.0, 0.0, 1.0)
    r[wv <= 1000.0] = 0.008 + 0.032 * vnir_ramp[wv <= 1000.0]
    r[wv > 1000.0] = 0.045 + 0.025 * (wv[wv > 1000.0] - 1001.0)

    # 1) none modu ham eğriye dokunmaz
    corr_none, stats_none = apply_configurable_splice(
        wv, r, mode="none", junction_nm=1000.0, deadband=0.002
    )
    assert stats_none["durum"] == "kapali"
    assert stats_none["splice_uygulandi"] is False
    assert np.array_equal(corr_none, r)

    # 2) deadband altındaki sıçrama atlanır (|0.045 - 0.040| = 0.005 < 0.010)
    corr_db, stats_db = apply_configurable_splice(
        wv, r, mode="additive", junction_nm=1000.0, deadband=0.010
    )
    assert stats_db["durum"] == "deadband_icinde"
    assert stats_db["splice_uygulandi"] is False
    assert np.array_equal(corr_db, r)

    # 3) additive düzeltme düşük VIS bantlarını negatife çeker
    corr_add, stats_add = apply_configurable_splice(
        wv, r, mode="additive", junction_nm=1000.0, deadband=0.002
    )
    assert stats_add["durum"] == "uygulandi"
    assert stats_add["splice_uygulandi"] is True
    assert stats_add["sicrama_once"] > 0.0
    assert stats_add["negatif_bant_sayisi"] > 0
    assert stats_add["negatif_aralik_nm"] != ""
    assert np.any(corr_add < 0.0)


def test_erkence_670_vs_1000_nm_uc_yonlu_onizleme() -> None:
    """Erkence D2'de 1000 nm'de additive/multiplicative birleşmeli, 670 nm'de >0.02 ayrışmalıdır."""
    sheets = load_all_sheets(OLIVE_EXCEL_PATH, sheets=EXPECTED_SHEETS, validate=True)
    df_s1 = sheets["S1_Cesitler_Arasi"]

    preview = build_three_way_splice_preview(
        df_s1,
        sample_col="enstitu_erkence_d2",
        junction_nm=1000.0,
        deadband=0.002,
    )
    diag = preview["diagnostic_values"]
    assert diag["additive"]["junction"] == pytest.approx(
        diag["multiplicative"]["junction"], abs=1e-10
    )
    assert abs(diag["additive"]["670"] - diag["multiplicative"]["670"]) > 0.02


# ---------------------------------------------------------------------------
# 5. İki Bölgeli SAM (651 & 1082 bant), Dedektör Ayrıntısı ve Ölçek Değişmezliği
# ---------------------------------------------------------------------------


def test_iki_bolgeli_ve_dedektor_ayrintili_bant_sayilari_ve_olcek_degismezligi() -> None:
    """İki bölgeli/detektör bant sayıları doğrulanmalı; pozitif çarpımsal splice bölge içi SAM/SID/SCM'yi korumalıdır."""
    sheets = load_all_sheets(OLIVE_EXCEL_PATH, sheets=EXPECTED_SHEETS, validate=True)
    df_s1 = sheets["S1_Cesitler_Arasi"]
    wv = df_s1.index.to_numpy(dtype=np.float64)

    col_a = "enstitu_erkence_d2"
    col_b = "enstitu_gemlik_d2"
    vec_a_raw = df_s1[col_a].to_numpy(dtype=np.float64)
    vec_b_raw = df_s1[col_b].to_numpy(dtype=np.float64)

    two_regions = resolve_analysis_regions(wv, bolge_modu="iki_bolgeli", junction_nm=1000.0)
    two_counts = {
        name: compute_selected_metrics(
            vec_a_raw, vec_b_raw, wavelengths=wv, band_range=rng, selected_metrics=("SAM",)
        )["gecerli_bant_sayisi"]
        for name, rng in two_regions.items()
    }
    assert two_counts["Bolge_1_VNIR"] == 651
    assert two_counts["Bolge_2_SWIR"] == 1082
    assert two_counts["Tum_Gecerli_Bantlar"] == 1733

    det_regions = resolve_analysis_regions(wv, bolge_modu="dedektor_ayrintili", junction_nm=1000.0)
    det_counts = {
        name: compute_selected_metrics(
            vec_a_raw, vec_b_raw, wavelengths=wv, band_range=rng, selected_metrics=("SAM",)
        )["gecerli_bant_sayisi"]
        for name, rng in det_regions.items()
    }
    assert det_counts["VNIR_350_1000"] == 651
    assert det_counts["SWIR1_1001_1789"] == 678
    assert det_counts["SWIR2_1961_2364"] == 404
    assert det_counts["SWIR_Birlesik_1001_2364"] == 1082
    assert det_counts["Tum_Gecerli_Bantlar"] == 1733

    # Pozitif çarpımsal splice düzeltmesi uygula
    df_mult, val_df = apply_configurable_splice_df(
        df_s1[[col_a, col_b]],
        mode="multiplicative",
        junction_nm=1000.0,
        deadband=0.002,
    )
    assert bool(val_df.loc[val_df["ornek_adi"] == col_a, "splice_uygulandi"].iloc[0]) is True
    assert float(val_df.loc[val_df["ornek_adi"] == col_a, "duzeltme_degeri"].iloc[0]) > 0.0

    vec_a_spl = df_mult[col_a].to_numpy(dtype=np.float64)
    vec_b_spl = df_mult[col_b].to_numpy(dtype=np.float64)
    all_metrics = ("SAM", "MdAD", "SID", "SCM")

    for region_key in ("Bolge_1_VNIR", "Bolge_2_SWIR"):
        rng = two_regions[region_key]
        m_raw = compute_selected_metrics(
            vec_a_raw, vec_b_raw, wavelengths=wv, band_range=rng, selected_metrics=all_metrics
        )
        m_spl = compute_selected_metrics(
            vec_a_spl, vec_b_spl, wavelengths=wv, band_range=rng, selected_metrics=all_metrics
        )
        assert m_spl["sam_deg"] == pytest.approx(m_raw["sam_deg"], abs=1e-10)
        assert m_spl["sid"] == pytest.approx(m_raw["sid"], abs=1e-10)
        assert m_spl["scm"] == pytest.approx(m_raw["scm"], abs=1e-10)

    # VNIR MdAD ve tam spektrum SAM değişmelidir
    vnir_raw = compute_selected_metrics(
        vec_a_raw,
        vec_b_raw,
        wavelengths=wv,
        band_range=two_regions["Bolge_1_VNIR"],
        selected_metrics=("MdAD",),
    )
    vnir_spl = compute_selected_metrics(
        vec_a_spl,
        vec_b_spl,
        wavelengths=wv,
        band_range=two_regions["Bolge_1_VNIR"],
        selected_metrics=("MdAD",),
    )
    assert abs(vnir_spl["medyan_mutlak_fark"] - vnir_raw["medyan_mutlak_fark"]) > 1e-3

    full_raw = compute_selected_metrics(
        vec_a_raw, vec_b_raw, wavelengths=wv, band_range=None, selected_metrics=("SAM",)
    )
    full_spl = compute_selected_metrics(
        vec_a_spl, vec_b_spl, wavelengths=wv, band_range=None, selected_metrics=("SAM",)
    )
    assert abs(full_spl["sam_deg"] - full_raw["sam_deg"]) > 1e-2


# ---------------------------------------------------------------------------
# 6. 1800 nm Su Buharı Boşluğu & Bursa Tarzı Tekrar Tanısı
# ---------------------------------------------------------------------------


def test_1800nm_su_buhari_boslugu_ve_bursa_tekrar_tanisi() -> None:
    """1800 nm boşluğu `Degerlendirilemedi` dönmeli; yön değişimi, aykırı aday ve kontrolsüz `none` yakalanmalıdır."""
    wv = _make_asd_wavelengths()
    r_pos = _make_synthetic_asd_spectrum(wv, jump_1000=0.020, mask_water_vapor=True)
    r_neg = _make_synthetic_asd_spectrum(wv, jump_1000=-0.020, mask_water_vapor=True)
    r_norm = _make_synthetic_asd_spectrum(wv, jump_1000=0.005, mask_water_vapor=True)
    # VIS, NIR, SWIR1 ve SWIR2'de komşu medyanından >=%10 düşük aykırı aday
    r_low = 0.75 * r_norm

    scan_res = scan_spectrum_junctions(
        wv, r_pos, junctions_nm=(1000.0, 1800.0), threshold=0.002
    )
    item_1800 = next(item for item in scan_res if np.isclose(item["gecis_nm"], 1800.0))
    assert item_1800["durum"] == "Degerlendirilemedi"
    assert item_1800["yon"] == "belirsiz"
    assert item_1800["esik_asildi"] is False

    # İkinci oturum ve ikinci çeşit (oturum-çeşit karışması testi için)
    r_other = _make_synthetic_asd_spectrum(
        wv, vis_level=0.09, nir_level=0.45, swir1_level=0.31, jump_1000=0.004, mask_water_vapor=True
    )

    df_raw = pd.DataFrame(
        {
            "Agac1_Rep1": r_pos,
            "Agac1_Rep2": r_neg,
            "Agac1_Rep3": r_norm,
            "Agac1_Rep4_Golge": r_low,
            "Agac2_Kilis_1": r_other,
            "Agac2_Kilis_2": r_other * 1.01,
        },
        index=pd.Index(wv, name="WV"),
    )

    records = [
        SpektrumKaydi("Agac1_Rep1", "Agac1_Rep1", "Ağaç 1 R1", oturum_id="Oturum_1", tur_cesit="Gemlik", lokasyon_bahce_parsel="Bursa", agac_id="Agac_1", tekrar_no="1"),
        SpektrumKaydi("Agac1_Rep2", "Agac1_Rep2", "Ağaç 1 R2", oturum_id="Oturum_1", tur_cesit="Gemlik", lokasyon_bahce_parsel="Bursa", agac_id="Agac_1", tekrar_no="2"),
        SpektrumKaydi("Agac1_Rep3", "Agac1_Rep3", "Ağaç 1 R3", oturum_id="Oturum_1", tur_cesit="Gemlik", lokasyon_bahce_parsel="Bursa", agac_id="Agac_1", tekrar_no="3"),
        SpektrumKaydi("Agac1_Rep4_Golge", "Agac1_Rep4_Golge", "Ağaç 1 R4", oturum_id="Oturum_1", tur_cesit="Gemlik", lokasyon_bahce_parsel="Bursa", agac_id="Agac_1", tekrar_no="4"),
        SpektrumKaydi("Agac2_Kilis_1", "Agac2_Kilis_1", "Ağaç 2 K1", oturum_id="Oturum_2", tur_cesit="Kilis", lokasyon_bahce_parsel="Bursa", agac_id="Agac_2", tekrar_no="1"),
        SpektrumKaydi("Agac2_Kilis_2", "Agac2_Kilis_2", "Ağaç 2 K2", oturum_id="Oturum_2", tur_cesit="Kilis", lokasyon_bahce_parsel="Bursa", agac_id="Agac_2", tekrar_no="2"),
    ]
    sessions = [
        OlcumOturumu(oturum_id="Oturum_1", kontrol_paneli_var_mi=False),
        OlcumOturumu(oturum_id="Oturum_2", kontrol_paneli_var_mi=False),
    ]

    diag = analyze_session_and_replicates(
        df_raw,
        records=records,
        sessions=sessions,
        junction_nm=1000.0,
        junctions_nm=(1000.0, 1800.0),
        threshold=0.002,
    )
    assert diag["yon_degisimi_var"] is True
    assert diag["inceleme_adayi_sayisi"] >= 1
    assert diag["kontrol_verisi_var"] is False
    assert diag["onerilen_mod"] == "none"

    per_spec = diag["per_spectrum_df"]
    low_row = per_spec.loc[per_spec["sutun_adi"] == "Agac1_Rep4_Golge"].iloc[0]
    assert bool(low_row["inceleme_adayi"]) is True
    assert low_row["inceleme_nedeni"] != ""

    sampling = summarize_sampling_and_sessions(records, sessions=sessions)
    assert any("birden fazla oturumda" in w for w in sampling["warnings"])


# ---------------------------------------------------------------------------
# 7. Uydu Bantları Önizlemesi (Sentinel-2 MSI & PlanetScope 8B)
# ---------------------------------------------------------------------------


def test_uydu_bantlari_onizlemesi_sentinel2_ve_planetscope() -> None:
    """PlanetScope SWIR'de yetersiz bant bildirmeli; Sentinel-2 12 bant konvole edip duyarlılık saptamalıdır."""
    wv = _make_asd_wavelengths()
    # Ref_Splice ve Ref_Ham 1000 nm'de sıfır sıçramaya sahip olduğundan splice'tan etkilenmez
    ref_splice = _make_synthetic_asd_spectrum(
        wv, vis_level=0.08, nir_level=0.45, swir1_level=0.30, swir2_level=0.15, jump_1000=0.0
    )
    ref_ham = _make_synthetic_asd_spectrum(
        wv, vis_level=0.05, nir_level=0.28, swir1_level=0.30, swir2_level=0.15, jump_1000=0.0
    )
    # Hedef hamda Ref_Ham'a (VNIR ~0.28), çarpımsal splice sonrası Ref_Splice'a (VNIR ~0.45) yakındır
    target = ref_splice.copy()
    target[wv <= 1000.0] = target[wv <= 1000.0] * 0.62

    df_asd = pd.DataFrame(
        {
            "Hedef": target,
            "Ref_Ham": ref_ham,
            "Ref_Splice": ref_splice,
        },
        index=pd.Index(wv, name="WV"),
    )

    # PlanetScope 8B
    ps_res = preview_satellite_impact(
        df_asd,
        sensor_id="planetscope_8b",
        col_a="Hedef",
        col_b="Ref_Splice",
        junction_nm=1000.0,
        splice_mode="multiplicative",
        deadband=0.002,
    )
    ps_swir = ps_res["sam_summary"]["Bolge_2_SWIR"]
    assert ps_swir["yeterli_bant"] is False
    assert INSUFFICIENT_BANDS_MESSAGE in ps_swir["mesaj"]

    # Sentinel-2 MSI
    s2_res = preview_satellite_impact(
        df_asd,
        sensor_id="sentinel2_msi",
        col_a="Hedef",
        col_b="Ref_Splice",
        junction_nm=1000.0,
        reference_cols=["Ref_Ham", "Ref_Splice"],
        splice_mode="multiplicative",
        deadband=0.002,
    )
    band_df = s2_res["band_table"]
    assert int(band_df["gecerli"].sum()) == 12
    b10_row = band_df.loc[band_df["band_id"] == "B10"].iloc[0]
    assert bool(b10_row["gecerli"]) is False
    assert b10_row["durum"] == OUT_OF_RANGE_STATUS

    for reg_key in ("Tum_Uydu_Bantlari", "Bolge_1_VNIR", "Bolge_2_SWIR"):
        assert s2_res["sam_summary"][reg_key]["yeterli_bant"] is True
        assert s2_res["sam_summary"][reg_key]["sam_deg_duzeltilmis"] is not None

    assert s2_res["reference_matching"] is not None
    assert s2_res["splice_duyarli"] is True
    assert s2_res["reference_matching"]["en_yakin_ham"] == "Ref_Ham"
    assert s2_res["reference_matching"]["en_yakin_duzeltilmis"] == "Ref_Splice"
    assert SENSITIVE_SPLICE_WARNING in s2_res["uyarilar"]


# ---------------------------------------------------------------------------
# 8. Dışa Aktarma (PNG, PDF, XLSX, CSV, ZIP, HTML) ve REST API Uç Noktaları
# ---------------------------------------------------------------------------


def test_disa_aktarma_png_pdf_xlsx_csv_zip_html(tmp_path: Path) -> None:
    """Tüm dışa aktarım biçimleri (PNG/PDF tam ve yakınlaştırmalı, XLSX/CSV/ZIP, çevrimdışı HTML) üretilebilmelidir."""
    profile = load_profile_json(GENEL_PROFILE_PATH)
    df_raw, df_masked, records, _ = load_flexible_spectral_dataset(VNIR_CSV_PATH)
    res = run_general_comparison(df_raw, df_masked, records, profile)

    wv = res["df_proc"].index.to_numpy(dtype=np.float64)
    cols = [str(c) for c in res["df_proc"].columns]
    fig_payload = {
        "curves": {
            "wavelengths": wv.tolist(),
            "raw_series": {c: df_raw[c].to_numpy(dtype=np.float64) for c in cols},
            "series": {c: res["df_proc"][c].to_numpy(dtype=np.float64) for c in cols},
            "col_a": cols[0],
            "col_b": cols[1],
            "visible_cols": cols,
            "labels": {c: c for c in cols},
            "excluded_ranges_nm": [],
        },
        "selected_metrics_summary": {"SAM": float(res["full_df"]["sam_deg"].iloc[0])},
        "valid_band_count": 121,
    }

    for fmt, magic in (("png", b"\x89PNG"), ("pdf", b"%PDF")):
        full_bytes = export_figure_png_or_pdf("multi_spectrum_and_diff", fig_payload, fmt=fmt)
        zoom_bytes = export_figure_png_or_pdf(
            "multi_spectrum_and_diff", fig_payload, fmt=fmt, xlim=(700.0, 900.0)
        )
        assert full_bytes.startswith(magic) and len(full_bytes) > 1000
        assert zoom_bytes.startswith(magic) and len(zoom_bytes) > 1000

    # XLSX, CSV, ZIP
    xlsx_path = tmp_path / "analiz.xlsx"
    xlsx_bytes = export_analysis_excel_and_csv(
        tables=res["tables"],
        df_raw=df_raw,
        df_proc=res["df_proc"],
        col_a=cols[0],
        col_b=cols[1],
        profile=profile,
        splice_val_df=res["splice_validation_df"],
        fmt="xlsx",
        output_path=xlsx_path,
    )
    assert xlsx_bytes[:2] == b"PK"
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), read_only=True)
    sheet_names = list(wb.sheetnames)
    wb.close()
    assert "Karsilastirma_Sonuclari" in sheet_names
    assert "Analiz_Ayarlari" in sheet_names
    df_read = pd.read_excel(xlsx_path, sheet_name="Karsilastirma_Sonuclari", engine="openpyxl")
    assert not df_read.empty

    csv_bytes = export_analysis_excel_and_csv(
        tables=res["tables"],
        df_raw=df_raw,
        df_proc=res["df_proc"],
        col_a=cols[0],
        col_b=cols[1],
        profile=profile,
        fmt="csv",
    )
    csv_text = csv_bytes.decode("utf-8-sig")
    assert "ornek_a" in csv_text and "sam_deg" in csv_text

    zip_bytes = export_analysis_excel_and_csv(
        tables=res["tables"],
        df_raw=df_raw,
        df_proc=res["df_proc"],
        col_a=cols[0],
        col_b=cols[1],
        profile=profile,
        fmt="zip",
    )
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        znames = zf.namelist()
        assert "spektral_analiz_sonuclari.xlsx" in znames
        assert "Karsilastirma_Sonuclari.csv" in znames

    # Etkileşimli çevrimdışı HTML (harici URL olmadan)
    html_bytes = export_interactive_html(
        {
            "wavelengths": wv.tolist(),
            "raw_series": {c: df_raw[c].to_numpy(dtype=np.float64) for c in cols},
            "proc_series": {c: res["df_proc"][c].to_numpy(dtype=np.float64) for c in cols},
            "labels": {c: c for c in cols},
            "excluded_ranges_nm": [],
            "selected_metrics": ["SAM"],
            "col_a": cols[0],
            "col_b": cols[1],
            "pair_table": res["full_df"],
            "regional_table": res["regional_df"],
            "matrices": res["matrices"],
            "splice_summary": res["splice_validation_df"],
            "metadata": {"title": "Test Çevrimdışı Rapor", "profile_name": profile.profil_adi},
        }
    )
    html_text = html_bytes.decode("utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert 'id="spectralPayload"' in html_text
    assert "http://" not in html_text
    assert "https://" not in html_text


def test_rest_api_tum_uc_noktalar(web_server_url: str) -> None:
    """Yerel web sunucusundaki tüm GET ve POST API uç noktaları HTTP 200 ve beklenen yükleri dönmelidir."""
    # 1. GET /
    status, headers, body = _http_get(f"{web_server_url}/")
    assert status == 200
    assert "text/html" in headers.get("Content-Type", "")
    assert len(body) > 500

    # 2. GET /api/profiles
    status, _, body = _http_get(f"{web_server_url}/api/profiles")
    assert status == 200
    prof_data = json.loads(body.decode("utf-8"))
    assert "summaries" in prof_data and "profiles" in prof_data
    assert len(prof_data["summaries"]) >= 2

    # 3. GET /api/sensors
    status, _, body = _http_get(f"{web_server_url}/api/sensors")
    assert status == 200
    sensor_data = json.loads(body.decode("utf-8"))
    sensor_ids = {s["sensor_id"] for s in sensor_data["sensors"]}
    assert {"sentinel2_msi", "planetscope_8b"}.issubset(sensor_ids)

    # 4. POST /api/olive/run
    status, _, body = _http_post_json(
        f"{web_server_url}/api/olive/run",
        {
            "splice_modu": "multiplicative",
            "splice_esigi": 0.002,
            "selected_metrics": ["SAM", "MdAD", "SID", "SCM"],
            "bolge_modu": "iki_bolgeli",
            "sheet_name": "S1_Cesitler_Arasi",
        },
    )
    assert status == 200
    olive_payload = json.loads(body.decode("utf-8"))
    olive_id = olive_payload["analysis_id"]
    assert olive_payload["mode"] == "olive"
    assert set(olive_payload["scenario_sheets"]) == set(EXPECTED_SHEETS)
    assert len(olive_payload["full_results"]) == 91

    # 5. POST /api/satellite-preview (zeytin oturumu üzerinde Sentinel-2)
    status, _, body = _http_post_json(
        f"{web_server_url}/api/satellite-preview",
        {
            "analysis_id": olive_id,
            "sensor_id": "sentinel2_msi",
            "sheet_name": "S1_Cesitler_Arasi",
        },
    )
    assert status == 200
    sat_payload = json.loads(body.decode("utf-8"))
    assert sat_payload["sensor_id"] == "sentinel2_msi"
    assert sum(1 for row in sat_payload["band_table"] if row["gecerli"]) == 12
    assert sat_payload["sam_summary"]["Bolge_2_SWIR"]["yeterli_bant"] is True

    # 6. POST /api/inspect
    status, _, body = _http_post_json(
        f"{web_server_url}/api/inspect",
        {"sample_path": "data/ornek_vnir_5nm.csv"},
    )
    assert status == 200
    inspect_payload = json.loads(body.decode("utf-8"))
    assert inspect_payload["band_count"] == 121
    assert inspect_payload["suggested_wv_unit"] == "nm"
    assert inspect_payload["suggested_reflectance_scale"] == "oran"

    # 7. POST /api/analyze
    status, _, body = _http_post_json(
        f"{web_server_url}/api/analyze",
        {
            "sample_path": "data/ornek_vnir_5nm.csv",
            "splice_modu": "none",
            "selected_metrics": ["SAM"],
            "bolge_modu": "iki_bolgeli",
            "karsilastirma_modu": "all_pairs",
        },
    )
    assert status == 200
    gen_payload = json.loads(body.decode("utf-8"))
    gen_id = gen_payload["analysis_id"]
    assert gen_payload["mode"] == "general"
    assert gen_payload["selected_metrics"] == ["SAM"]
    assert len(gen_payload["full_results"]) == 3

    # 8. POST /api/subrange
    status, _, body = _http_post_json(
        f"{web_server_url}/api/subrange",
        {
            "analysis_id": gen_id,
            "col_a": "ornek_a",
            "col_b": "ornek_b",
            "low_nm": 680.0,
            "high_nm": 750.0,
            "selected_metrics": ["SAM"],
        },
    )
    assert status == 200
    sub_payload = json.loads(body.decode("utf-8"))
    assert sub_payload["tam_bant_sayisi"] == 121
    assert sub_payload["secili_aralik_bant_sayisi"] == 15
    assert sub_payload["secili_aralik"]["yeterli_bant"] is True

    # 9. POST /api/export (png zoom, xlsx, html)
    status, headers, body = _http_post_json(
        f"{web_server_url}/api/export",
        {
            "analysis_id": gen_id,
            "export_type": "png",
            "figure_kind": "multi_spectrum_and_diff",
            "xlim": [700.0, 900.0],
        },
    )
    assert status == 200
    assert "image/png" in headers.get("Content-Type", "")
    assert body.startswith(b"\x89PNG")

    status, headers, body = _http_post_json(
        f"{web_server_url}/api/export",
        {"analysis_id": gen_id, "export_type": "xlsx"},
    )
    assert status == 200
    assert "spreadsheetml" in headers.get("Content-Type", "")
    assert body[:2] == b"PK"

    status, headers, body = _http_post_json(
        f"{web_server_url}/api/export",
        {"analysis_id": gen_id, "export_type": "html"},
    )
    assert status == 200
    assert "text/html" in headers.get("Content-Type", "")
    html_txt = body.decode("utf-8")
    assert "http://" not in html_txt and "https://" not in html_txt


# ---------------------------------------------------------------------------
# 10. Regresyon Testleri — Dışlama Aralıkları, ASD Çoklu Dosya ve Tekil/Tekrarlı WV
# ---------------------------------------------------------------------------


def test_excluded_ranges_string_parsing_and_excel_upload_preserves_1733_bands(
    web_server_url: str,
) -> None:
    """Metin biçimli dışlanan aralıklar doğru ayrıştırılmalı ve Excel yüklemesinde 1733 geçerli bant korunmalıdır."""
    assert _parse_excluded_ranges("1350-1460, 1790-1960, 2365-2500") == [
        (1350.0, 1460.0),
        (1790.0, 1960.0),
        (2365.0, 2500.0),
    ]

    b64_excel = base64.b64encode(OLIVE_EXCEL_PATH.read_bytes()).decode("ascii")

    status, _, body = _http_post_json(
        f"{web_server_url}/api/inspect",
        {
            "filename": OLIVE_EXCEL_PATH.name,
            "content_base64": b64_excel,
        },
    )
    assert status == 200
    inspect_payload = json.loads(body.decode("utf-8"))
    assert "S1_Cesitler_Arasi" in inspect_payload["sheet_names"]

    status, _, body = _http_post_json(
        f"{web_server_url}/api/analyze",
        {
            "filename": OLIVE_EXCEL_PATH.name,
            "content_base64": b64_excel,
            "sheet_name": "S1_Cesitler_Arasi",
            "excluded_ranges_nm": "1350-1460, 1790-1960, 2365-2500",
            "selected_metrics": ["SAM"],
        },
    )
    assert status == 200
    analyze_payload = json.loads(body.decode("utf-8"))
    info = analyze_payload["info"]
    valid_bands = info["valid_bands_per_col"]
    assert valid_bands
    assert all(count == 1733 for count in valid_bands.values())
    assert len(analyze_payload["full_results"]) == 91


def test_asd_preamble_headerless_txt_and_multifile_merge(web_server_url: str) -> None:
    """Preamble başlıklı tek sütunlu ASD TXT dosyaları tekil uyarı vermeli, birlikte birleştirilip SAM hesaplanabilmelidir."""
    wvs = np.arange(400.0, 1001.0, 5.0, dtype=np.float64)
    refl_a = 0.05 + 0.35 * (1.0 / (1.0 + np.exp(-(wvs - 710.0) / 15.0)))
    refl_b = 0.07 + 0.30 * (1.0 / (1.0 + np.exp(-(wvs - 720.0) / 18.0))) + 0.01 * np.sin(
        (wvs - 400.0) / 50.0
    )

    def _build_asd_txt(label: str, refl: np.ndarray) -> str:
        header = [
            f"# ASD FieldSpec 4 - {label}",
            "Oturum: Sabah",
            "Birim: nm",
        ]
        rows = [f"{int(w)}\t{val:.6f}" for w, val in zip(wvs, refl)]
        return "\n".join(header + rows) + "\n"

    b64_a = base64.b64encode(_build_asd_txt("Olcum A", refl_a).encode("utf-8")).decode("ascii")
    b64_b = base64.b64encode(_build_asd_txt("Olcum B", refl_b).encode("utf-8")).decode("ascii")

    # Tek dosya inspect -> can_compare False, single_spectrum_hint dolu, ["WV", "olcum_a"]
    status, _, body = _http_post_json(
        f"{web_server_url}/api/inspect",
        {"filename": "olcum_a.txt", "content_base64": b64_a},
    )
    assert status == 200
    single_inspect = json.loads(body.decode("utf-8"))
    assert single_inspect["can_compare"] is False
    assert single_inspect["single_spectrum_hint"] != ""
    assert single_inspect["columns"] == ["WV", "olcum_a"]
    assert single_inspect["source_files"] == ["olcum_a.txt"]

    # Çoklu dosya inspect -> can_compare True, source_files_count == 2
    files_payload = [
        {"filename": "olcum_a.txt", "content_base64": b64_a},
        {"filename": "olcum_b.txt", "content_base64": b64_b},
    ]
    status, _, body = _http_post_json(
        f"{web_server_url}/api/inspect",
        {"files": files_payload},
    )
    assert status == 200
    multi_inspect = json.loads(body.decode("utf-8"))
    assert multi_inspect["can_compare"] is True
    assert multi_inspect["source_files_count"] == 2
    assert multi_inspect["source_files"] == ["olcum_a.txt", "olcum_b.txt"]
    assert multi_inspect["band_count"] == 121
    assert multi_inspect["columns"] == ["WV", "olcum_a", "olcum_b"]

    # Çoklu dosya analyze -> 121 geçerli bant ve temiz SAM sonucu
    status, _, body = _http_post_json(
        f"{web_server_url}/api/analyze",
        {
            "files": files_payload,
            "selected_metrics": ["SAM"],
            "splice_modu": "none",
            "bolge_modu": "tum_spektrum",
        },
    )
    assert status == 200
    multi_analyze = json.loads(body.decode("utf-8"))
    valid_bands = multi_analyze["info"]["valid_bands_per_col"]
    assert valid_bands == {"olcum_a": 121, "olcum_b": 121}
    assert len(multi_analyze["full_results"]) == 1
    sam_rad = multi_analyze["full_results"][0]["sam_rad"]
    sam_deg = multi_analyze["full_results"][0]["sam_deg"]
    assert sam_rad is not None and np.isfinite(float(sam_rad)) and float(sam_rad) > 0.0
    assert sam_deg is not None and np.isfinite(float(sam_deg)) and float(sam_deg) > 0.0


def test_duplicate_wavelength_rows_and_full_masking_error() -> None:
    """Yinelenen dalga boyu satırları ortalamayla tekilleştirilmeli ve tüm bantların maskelenmesi ValueError vermelidir."""
    csv_bytes = (
        "WV,A,B\n"
        "500,0.08,0.10\n"
        "550,0.10,0.20\n"
        "550,0.14,0.24\n"
        "600,0.18,0.30\n"
        "650,0.25,0.40\n"
    ).encode("utf-8")

    df_raw, df_masked, _, info = load_flexible_spectral_dataset(
        csv_bytes,
        filename="tekrarli_wv.csv",
    )
    assert info["deduplicated_wv_count"] >= 1
    assert not df_raw.index.has_duplicates
    assert 550.0 in df_raw.index
    assert float(df_raw.loc[550.0, "A"]) == pytest.approx(0.12)
    assert float(df_raw.loc[550.0, "B"]) == pytest.approx(0.22)
    assert len(df_masked) == 4

    with pytest.raises(ValueError, match="0 geçerli bant kaldı"):
        load_flexible_spectral_dataset(
            csv_bytes,
            filename="tekrarli_wv.csv",
            excluded_ranges_nm=[(300.0, 2600.0)],
        )


def test_450_spectra_inspect_and_analyze_handles_large_dataset(web_server_url: str) -> None:
    """450 ölçüm içeren büyük bir veri kümesi /api/inspect ve /api/analyze uç noktalarından hatasız geçmelidir."""
    wvs = np.arange(400.0, 1001.0, 10.0, dtype=np.float64)  # 61 bant
    n_spectra = 450
    rng = np.random.default_rng(42)
    base_curve = 0.06 + 0.36 * (1.0 / (1.0 + np.exp(-(wvs - 715.0) / 15.0)))
    cols = [f"olcum_{i:03d}" for i in range(n_spectra)]

    data: dict[str, Any] = {"WV": wvs}
    for i, col in enumerate(cols):
        scale = 0.90 + 0.20 * ((i % 15) / 15.0)
        data[col] = np.clip(base_curve * scale + rng.normal(0.0, 0.001, size=wvs.shape), 0.01, 0.95)
    df_large = pd.DataFrame(data)
    b64_csv = base64.b64encode(df_large.to_csv(index=False).encode("utf-8")).decode("ascii")

    status, _, body = _http_post_json(
        f"{web_server_url}/api/inspect",
        {"filename": "450_olcum.csv", "content_base64": b64_csv},
    )
    assert status == 200
    inspect_payload = json.loads(body.decode("utf-8"))
    assert inspect_payload["can_compare"] is True
    assert len(inspect_payload["suggested_spectrum_columns"]) == n_spectra
    assert inspect_payload["source_files"] == ["450_olcum.csv"]

    status, _, body = _http_post_json(
        f"{web_server_url}/api/analyze",
        {
            "filename": "450_olcum.csv",
            "content_base64": b64_csv,
            "selected_metrics": ["SAM"],
            "splice_modu": "none",
            "bolge_modu": "iki_bolgeli",
        },
    )
    assert status == 200
    analyze_payload = json.loads(body.decode("utf-8"))
    assert len(analyze_payload["columns"]) == n_spectra
    assert analyze_payload["full_results_total_count"] == (n_spectra * (n_spectra - 1)) // 2
    assert analyze_payload["full_results_truncated"] is True
    assert len(analyze_payload["full_results"]) == 2000
    assert analyze_payload["regional_results_omitted"] is True
    assert analyze_payload["regional_results"] == []
    sam_matrix = analyze_payload["matrices"]["SAM"]["values"]
    assert len(sam_matrix) == n_spectra
    assert len(sam_matrix[0]) == n_spectra


def test_satellite_sentinel2_yamalak_excludes_self_and_detects_neighbor_switch(
    web_server_url: str,
) -> None:
    """Sentinel-2 önizlemesinde hedef çeşit kendisiyle eşleşmemeli; Yamalak hamda Sarı Ulak, splice sonrası Memecik seçmelidir."""
    sheets = load_all_sheets(OLIVE_EXCEL_PATH)
    s1_raw = sheets["S1_Cesitler_Arasi"]
    cols = [str(c) for c in s1_raw.columns]
    yamalak_col = next(c for c in cols if "yamalak" in c.lower())
    sari_ulak_col = next(c for c in cols if "sari_ulak" in c.lower())
    memecik_col = next(c for c in cols if "memecik" in c.lower())

    sat_res = preview_satellite_impact(
        df_raw=s1_raw,
        sensor_id="sentinel2_msi",
        col_a=yamalak_col,
        col_b=sari_ulak_col,
        reference_cols=cols,
        splice_mode="multiplicative",
        deadband=0.002,
        junction_nm=1000.0,
    )
    rm = sat_res["reference_matching"]
    assert rm is not None
    assert rm["aday_yok"] is False
    assert all(a["referans"] != yamalak_col for a in rm["adaylar"])
    assert rm["en_yakin_ham"] == sari_ulak_col
    assert rm["en_yakin_duzeltilmis"] == memecik_col
    assert rm["splice_duyarli"] is True

    # Web API üzerinden de hedef kendisiyle eşleşmemeli
    status, _, body = _http_post_json(f"{web_server_url}/api/olive/run", {})
    assert status == 200
    olive_payload = json.loads(body.decode("utf-8"))
    status, _, body = _http_post_json(
        f"{web_server_url}/api/satellite-preview",
        {
            "analysis_id": olive_payload["analysis_id"],
            "sheet_name": "S1_Cesitler_Arasi",
            "sensor_id": "sentinel2_msi",
            "col_a": yamalak_col,
            "col_b": sari_ulak_col,
            "splice_modu": "multiplicative",
        },
    )
    assert status == 200
    api_sat = json.loads(body.decode("utf-8"))
    api_rm = api_sat["reference_matching"]
    assert api_rm["en_yakin_ham"] == sari_ulak_col
    assert api_rm["en_yakin_duzeltilmis"] == memecik_col
    assert all(a["referans"] != yamalak_col for a in api_rm["adaylar"])

    # Yalnızca hedef sütun reference_cols olarak geçilirse aday_yok uyarısı verilmelidir
    solo_res = preview_satellite_impact(
        df_raw=s1_raw,
        sensor_id="sentinel2_msi",
        col_a=yamalak_col,
        col_b=sari_ulak_col,
        reference_cols=[yamalak_col],
        splice_mode="multiplicative",
    )
    assert solo_res["reference_matching"]["aday_yok"] is True
    assert solo_res["reference_matching"]["en_yakin_ham"] == ""
    assert solo_res["reference_matching"]["en_yakin_duzeltilmis"] == ""


def test_splice_preview_insufficient_common_bands_returns_nan_not_zero() -> None:
    """Yalnızca 1 ortak geçerli bant bulunan çiftte ana analiz ve 3 splice önizlemesi sahte 0° yerine Hesaplanamadı (NaN) döndürmelidir."""
    wv = np.array([500.0, 600.0, 999.0, 1000.0, 1001.0, 1002.0, 1003.0], dtype=np.float64)
    a = np.array([0.12, np.nan, 0.40, 0.41, 0.43, 0.44, 0.45], dtype=np.float64)
    b = np.array([0.25, 0.30, np.nan, np.nan, np.nan, np.nan, np.nan], dtype=np.float64)
    df = pd.DataFrame({"A": a, "B": b}, index=pd.Index(wv, name="WV"))

    main_res = compute_selected_metrics(a, b, wavelengths=wv, selected_metrics=("SAM", "MdAD", "SID", "SCM"))
    assert main_res["yeterli_bant"] is False
    assert np.isnan(main_res["sam_deg"])

    preview = build_three_way_splice_preview(df, pair_cols=("A", "B"), sample_col="A")
    pair_df = preview["pair_metrics_df"]
    assert len(pair_df) == 3
    for _, row in pair_df.iterrows():
        assert bool(row["yeterli_bant"]) is False
        assert row["durum"] == "Hesaplanamadı"
        assert int(row["gecerli_bant_sayisi"]) == 1
        assert np.isnan(row["sam_deg"])
        assert np.isnan(row["mdad"])
        assert np.isnan(row["sid"])
        assert np.isnan(row["scm"])


def test_cli_additive_splice_mode_generates_plots_without_keyerror(tmp_path: Path) -> None:
    """`run_pipeline(..., splice_mode='additive', generate_plots=True)` KeyError vermeden grafikleri üretmelidir."""
    res = run_pipeline(
        input_path=OLIVE_EXCEL_PATH,
        output_dir=tmp_path,
        preprocess_config=PreprocessConfig(apply_splice=True, splice_mode="additive", apply_savgol=False),
        generate_plots=True,
    )
    assert len(res["figure_paths"]) >= 8
    assert (tmp_path / "figures" / "01_splice_duzeltme_kontrol.png").is_file()


def test_satellite_nan_row_invariance_and_nonuniform_linear_reflectance() -> None:
    """NaN satırlarını tutmakla silmek aynı kapsamı vermeli ve düzensiz doğrusal eğride yansıtım 0.5000 çıkmalıdır."""
    from src.satellite import SatelliteSensor, SensorBand, convolve_to_sensor

    sensor = SatelliteSensor(
        sensor_id="test_1b",
        sensor_name="Test Band",
        sensor_type="Test",
        bands=(SensorBand("B1", "Test 500", center_nm=500.0, fwhm_nm=20.0),),
    )

    # 1. Boş NaN satırlarını tutma vs çıkarma (yalnızca 499, 500, 501 sonlu)
    wv_sparse = np.array([499.0, 500.0, 501.0], dtype=np.float64)
    r_sparse = np.array([0.40, 0.50, 0.60], dtype=np.float64)
    res_sparse = convolve_to_sensor(wv_sparse, r_sparse, sensor).iloc[0]

    wv_grid = np.arange(470.0, 531.0, 1.0, dtype=np.float64)
    r_grid = np.full_like(wv_grid, np.nan)
    r_grid[(wv_grid >= 499.0) & (wv_grid <= 501.0)] = r_sparse
    res_nan_grid = convolve_to_sensor(wv_grid, r_grid, sensor).iloc[0]

    assert bool(res_sparse["gecerli"]) is False
    assert bool(res_nan_grid["gecerli"]) is False
    assert float(res_sparse["agirlik_kapsami"]) == pytest.approx(float(res_nan_grid["agirlik_kapsami"]), abs=1e-12)

    # 2. Düzensiz örneklemede doğrusal eğri r(λ) = 0.5 + 0.01*(λ - 500)
    wv_left = np.arange(470.0, 500.0, 1.0, dtype=np.float64)
    wv_right = np.arange(500.0, 530.1, 5.0, dtype=np.float64)
    wv_nonunif = np.concatenate([wv_left, wv_right])
    r_nonunif = 0.5 + 0.01 * (wv_nonunif - 500.0)
    res_nonunif = convolve_to_sensor(wv_nonunif, r_nonunif, sensor).iloc[0]

    assert bool(res_nonunif["gecerli"]) is True
    assert float(res_nonunif["yansitim"]) == pytest.approx(0.5000, abs=1e-6)


def test_ham_vs_splice_partial_nan_preserves_valid_pair_ranks() -> None:
    """Bir çiftin SAM değeri NaN olduğunda diğer geçerli çiftlerin sıraları 0'a sıfırlanmamalıdır."""
    from src.general_analysis import _build_general_ham_vs_splice_df

    wv = np.array([500.0, 550.0, 600.0, 650.0, 700.0], dtype=np.float64)
    # C yalnızca 500 nm'de sonlu -> (A, C) ve (B, C) değil ama (A, C) için sadece 1 ortak bant ayarlanabilir
    a = np.array([0.10, 0.20, 0.30, 0.40, 0.50], dtype=np.float64)
    b = np.array([0.10, 0.24, 0.35, 0.42, 0.55], dtype=np.float64)
    c = np.array([0.15, np.nan, np.nan, np.nan, np.nan], dtype=np.float64)
    d = np.array([0.05, 0.12, 0.36, 0.48, 0.72], dtype=np.float64)
    df = pd.DataFrame({"A": a, "B": b, "C": c, "D": d}, index=pd.Index(wv, name="WV"))
    pairs = [
        ("G", "A", "B", "", ""),
        ("G", "A", "C", "", ""),
        ("G", "A", "D", "", ""),
    ]
    labels = {"A": "A", "B": "B", "C": "C", "D": "D"}
    out = _build_general_ham_vs_splice_df(
        pairs=pairs,
        label_map=labels,
        df_ham=df,
        df_spliced=df,
        wavelengths=wv,
        switch_info={},
        splice_enabled=False,
    )
    row_ab = out.loc[(out["ornek_a"] == "A") & (out["ornek_b"] == "B")].iloc[0]
    row_ac = out.loc[(out["ornek_a"] == "A") & (out["ornek_b"] == "C")].iloc[0]
    row_ad = out.loc[(out["ornek_a"] == "A") & (out["ornek_b"] == "D")].iloc[0]

    assert np.isnan(row_ac["sam_deg_ham"])
    assert pd.isna(row_ac["sira_ham"])
    assert {int(row_ab["sira_ham"]), int(row_ad["sira_ham"])} == {1, 2}
    assert {int(row_ab["sira_splice"]), int(row_ad["sira_splice"])} == {1, 2}


def test_micrometer_input_export_plot_uses_nm_axis_label(
    web_server_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mikrometre girdisi nm'ye çevrilerek çizildiğinde /api/export grafiğe wavelength_unit='nm' aktarmalıdır."""
    import src.web_app as web_app_mod

    wvs_um = np.linspace(0.50, 0.70, 21)
    df_um = pd.DataFrame(
        {
            "WV": wvs_um,
            "S1": 0.10 + 0.30 * (wvs_um - 0.50) / 0.20,
            "S2": 0.15 + 0.25 * (wvs_um - 0.50) / 0.20,
        }
    )
    b64_csv = base64.b64encode(df_um.to_csv(index=False).encode("utf-8")).decode("ascii")

    status, _, body = _http_post_json(
        f"{web_server_url}/api/analyze",
        {
            "filename": "um_test.csv",
            "content_base64": b64_csv,
            "wv_unit": "um",
            "selected_metrics": ["SAM"],
        },
    )
    assert status == 200
    an_payload = json.loads(body.decode("utf-8"))

    captured: dict[str, Any] = {}
    orig_export = web_app_mod.export_figure_png_or_pdf

    def _spy_export(**kwargs: Any) -> bytes:
        captured.update(kwargs)
        return orig_export(**kwargs)

    monkeypatch.setattr(web_app_mod, "export_figure_png_or_pdf", _spy_export)
    status, _, body = _http_post_json(
        f"{web_server_url}/api/export",
        {
            "analysis_id": an_payload["analysis_id"],
            "export_type": "png",
            "figure_kind": "multi_spectrum_and_diff",
        },
    )
    assert status == 200
    assert body[:8] == b"\x89PNG\r\n\x1a\n"
    assert captured["payload"]["wavelength_unit"] == "nm"


def test_nonuniform_savgol_preserves_linear_curve_across_step_change() -> None:
    """1 nm'den 2 nm'ye adım değiştiren düzensiz dalga boylarında Savitzky-Golay doğrusal eğriyi bozmamalıdır."""
    from src.preprocess import smooth_arbitrary_spectrum

    wv1 = np.arange(490.0, 501.0, 1.0, dtype=np.float64)
    wv2 = np.arange(502.0, 521.0, 2.0, dtype=np.float64)
    wv = np.concatenate([wv1, wv2])
    r_linear = 0.20 + 0.002857142857142857 * (wv - 490.0)
    idx_504 = int(np.where(wv == 504.0)[0][0])

    smoothed = smooth_arbitrary_spectrum(wv, r_linear, window_length=7, polyorder=2)
    np.testing.assert_allclose(smoothed, r_linear, atol=1e-10)
    assert float(smoothed[idx_504]) == pytest.approx(float(r_linear[idx_504]), abs=1e-10)


def test_leave_one_tree_out_cv_prevents_replicate_leakage_and_builds_confusion_matrix() -> None:
    """Bağımsız ağaç çapraz doğrulaması aynı ağacın tekrarlarını dışarıda tutmalı ve karışıklık matrisi üretmelidir."""
    from src.general_analysis import evaluate_leave_one_tree_out

    wv = np.arange(400.0, 901.0, 10.0, dtype=np.float64)
    shape_a = 0.08 + 0.38 / (1.0 + np.exp(-(wv - 705.0) / 14.0))
    shape_b = 0.10 + 0.30 / (1.0 + np.exp(-(wv - 730.0) / 18.0)) + 0.04 * np.sin((wv - 400.0) / 80.0)

    df = pd.DataFrame(
        {
            "G_A1_R1": shape_a * 1.00,
            "G_A1_R2": shape_a * 1.02,
            "G_A2_R1": shape_a * 0.99,
            "G_A2_R2": shape_a * 1.01,
            "K_B1_R1": shape_b * 1.00,
            "K_B1_R2": shape_b * 1.01,
            "K_B2_R1": shape_b * 0.98,
            "K_B2_R2": shape_b * 1.02,
        },
        index=pd.Index(wv, name="WV"),
    )
    records = [
        SpektrumKaydi("G_A1_R1", "G_A1_R1", "G1 R1", tur_cesit="Gemlik", lokasyon_bahce_parsel="B1", agac_id="Agac1", tekrar_no="1"),
        SpektrumKaydi("G_A1_R2", "G_A1_R2", "G1 R2", tur_cesit="Gemlik", lokasyon_bahce_parsel="B1", agac_id="Agac1", tekrar_no="2"),
        SpektrumKaydi("G_A2_R1", "G_A2_R1", "G2 R1", tur_cesit="Gemlik", lokasyon_bahce_parsel="B1", agac_id="Agac2", tekrar_no="1"),
        SpektrumKaydi("G_A2_R2", "G_A2_R2", "G2 R2", tur_cesit="Gemlik", lokasyon_bahce_parsel="B1", agac_id="Agac2", tekrar_no="2"),
        SpektrumKaydi("K_B1_R1", "K_B1_R1", "K1 R1", tur_cesit="Kilis", lokasyon_bahce_parsel="B1", agac_id="Agac3", tekrar_no="1"),
        SpektrumKaydi("K_B1_R2", "K_B1_R2", "K1 R2", tur_cesit="Kilis", lokasyon_bahce_parsel="B1", agac_id="Agac3", tekrar_no="2"),
        SpektrumKaydi("K_B2_R1", "K_B2_R1", "K2 R1", tur_cesit="Kilis", lokasyon_bahce_parsel="B1", agac_id="Agac4", tekrar_no="1"),
        SpektrumKaydi("K_B2_R2", "K_B2_R2", "K2 R2", tur_cesit="Kilis", lokasyon_bahce_parsel="B1", agac_id="Agac4", tekrar_no="2"),
    ]
    res = evaluate_leave_one_tree_out(df, records, wavelengths=wv)
    assert res["uygulanabilir"] is True
    assert res["degerlendirilen_agac_sayisi"] == 4
    assert res["degerlendirilen_spektrum_sayisi"] == 8
    assert res["agac_dogruluk_orani"] == pytest.approx(1.0)
    assert res["spektrum_dogruluk_orani"] == pytest.approx(1.0)
    assert res["karisan_ciftler"] == []
    cm = res["karisiklik_matrisi"]
    assert int(cm.loc["Gemlik", "Gemlik"]) == 2
    assert int(cm.loc["Kilis", "Kilis"]) == 2
    # Aynı ağacın tekrarı kendi referansı olamaz
    assert all(
        not r["en_yakin_referans_sutun"].startswith("G_A1_")
        for r in res["agac_sonuclari_df"].to_dict(orient="records")
        if r["agac_id"] == "Agac1"
    )

    # Çeşit başına yalnızca 1 ağaç olduğunda uygulanabilir False olmalıdır
    single_tree_records = [r for r in records if r.agac_id in {"Agac1", "Agac3"}]
    res_single = evaluate_leave_one_tree_out(df[["G_A1_R1", "G_A1_R2", "K_B1_R1", "K_B1_R2"]], single_tree_records, wavelengths=wv)
    assert res_single["uygulanabilir"] is False
