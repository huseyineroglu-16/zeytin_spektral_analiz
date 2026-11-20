"""Zeytin ASD spektroradyometre spektral benzerlik analiz boru hattı ana çalıştırıcısı."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.io_utils import EXPECTED_SHEETS, load_all_sheets, save_tables_excel_and_csv
from src.metrics import DEFAULT_TOST_DELTA_ABS, DEFAULT_TOST_DELTA_REL, TostConfig
from src.plotting import generate_all_figures
from src.preprocess import DEFAULT_SPLICE_DEADBAND, PreprocessConfig, preprocess_dataframe
from src.scenarios import (
    build_raw_vs_splice_sam_table,
    build_subregion_tables,
    run_friedman_tests,
    run_scenario_1,
    run_scenario_2,
    run_scenario_3,
)

DEFAULT_INPUT_PATH = Path("data/Spektroradyometre_Verileri.xlsx")
DEFAULT_OUTPUT_DIR = Path("outputs")


def run_pipeline(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    preprocess_config: PreprocessConfig | None = None,
    tost_config: TostConfig | None = None,
    include_stat_tests: bool = False,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Veri okuma, ön işleme, 3 izole senaryo, tablo ve grafik üretimini çalıştırır.

    Varsayılan (`include_stat_tests=False`): yalnızca p-değersiz fiziksel benzerlik/fark
    metrikleri (SAM, Medyan |ΔR|, Ham vs Splice SAM, SID, SCM, CDF-KS) raporlanır.
    `include_stat_tests=True`: opsiyonel olarak Wilcoxon, Friedman, 2-örneklemli K-S/CvM
    ve TOST (BH-FDR) hipotez testlerini, sekmelerini ve grafiklerini ekler.
    """
    cfg = preprocess_config or PreprocessConfig(apply_splice=True, apply_savgol=False)
    tost_cfg = tost_config or TostConfig()
    out_root = Path(output_dir)
    tables_dir = out_root / "tables"
    figures_dir = out_root / "figures"

    # 1. Ham sekmeleri oku, Türkçe sütun adlarını normalize et ve NaN yapısını doğrula
    raw_sheets = load_all_sheets(input_path, sheets=EXPECTED_SHEETS, validate=True)

    # 2. Ön işleme: koşullu çarpımsal Splice Correction + opsiyonel blok-bazlı Savitzky-Golay
    corr_sheets: dict[str, pd.DataFrame] = {}
    splice_val_frames: list[pd.DataFrame] = []
    for sheet_name, df_raw in raw_sheets.items():
        df_proc, val_df = preprocess_dataframe(df_raw, config=cfg, sheet_name=sheet_name)
        corr_sheets[sheet_name] = df_proc
        if not val_df.empty:
            splice_val_frames.append(val_df)

    splice_val_df = (
        pd.concat(splice_val_frames, ignore_index=True) if splice_val_frames else pd.DataFrame()
    )

    # 3. Opsiyonel Friedman çoklu grup ön testi (varsayılan kapalı)
    friedman_df: pd.DataFrame | None = None
    if include_stat_tests:
        friedman_df = run_friedman_tests(
            df_s1=corr_sheets["S1_Cesitler_Arasi"],
            df_s2_d2=corr_sheets["S2_Mekansal_D2"],
            df_s2_d1=corr_sheets["S2_Mekansal_D1"],
        )

    # 4. Üç izole senaryoyu çalıştır (asla birbirine karıştırılmaz)
    s1 = run_scenario_1(
        corr_sheets["S1_Cesitler_Arasi"],
        tost_config=tost_cfg,
        include_stat_tests=include_stat_tests,
    )
    s2_d2 = run_scenario_2(
        corr_sheets["S2_Mekansal_D2"],
        scenario_name="S2_Mekansal_D2",
        expected_period="d2",
        tost_config=tost_cfg,
        include_stat_tests=include_stat_tests,
    )
    s2_d1 = run_scenario_2(
        corr_sheets["S2_Mekansal_D1"],
        scenario_name="S2_Mekansal_D1",
        expected_period="d1",
        tost_config=tost_cfg,
        include_stat_tests=include_stat_tests,
    )
    s3 = run_scenario_3(
        corr_sheets["S3_Zamansal"],
        tost_config=tost_cfg,
        include_stat_tests=include_stat_tests,
    )

    # 5. Ham vs Splice SAM duyarlılık tablosu + özet ve alt bölge tabloları
    raw_vs_splice_df = build_raw_vs_splice_sam_table(
        raw_sheets=raw_sheets,
        corr_sheets=corr_sheets,
        s1=s1,
        s2_d2=s2_d2,
        s2_d1=s2_d1,
        s3=s3,
    )
    s2_summary_all = pd.concat([s2_d2.summary_df, s2_d1.summary_df], ignore_index=True)
    alt_bolge_detay, alt_bolge_ozet = build_subregion_tables(
        s1, s2_d2, s2_d1, s3, include_stat_tests=include_stat_tests
    )

    tables: dict[str, pd.DataFrame] = {
        "Splice_Dogrulama": splice_val_df,
        "Ham_vs_Splice_SAM": raw_vs_splice_df,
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
    matrix_sheets = [
        "S1_Matris_SAM_Deg",
        "S1_Matris_Medyan_Fark",
        "S1_Matris_SID",
        "S1_Matris_SCM",
        "S1_Matris_CDF_KS",
    ]
    if include_stat_tests:
        tables["S1_Matris_p_fdr"] = s1.matrices["p_fdr"]
        tables["S1_Matris_TOST_Sekil"] = s1.matrices["TOST_Sekil"]
        matrix_sheets.extend(["S1_Matris_p_fdr", "S1_Matris_TOST_Sekil"])

    tables.update(
        {
            "S2_Mekansal_D2": s2_d2.full_df,
            "S2_Mekansal_D1": s2_d1.full_df,
            "S2_AltGrup_Ozet": s2_summary_all,
            "S3_Zamansal": s3.full_df,
            "Alt_Bolge_Detay": alt_bolge_detay,
            "Alt_Bolge_Ozet": alt_bolge_ozet,
        }
    )

    excel_path, csv_paths = save_tables_excel_and_csv(
        tables=tables,
        output_dir=tables_dir,
        excel_filename="tum_senaryolar_ozet.xlsx",
        matrix_sheets=matrix_sheets,
    )

    figure_paths: list[Path] = []
    if generate_plots:
        figure_paths = generate_all_figures(
            raw_sheets=raw_sheets,
            corr_sheets=corr_sheets,
            splice_val_df=splice_val_df,
            s1=s1,
            s2_d2=s2_d2,
            s2_d1=s2_d1,
            s3=s3,
            figures_dir=figures_dir,
            tost_config=tost_cfg,
            include_stat_tests=include_stat_tests,
        )

    return {
        "config": cfg,
        "tost_config": tost_cfg,
        "include_stat_tests": include_stat_tests,
        "raw_sheets": raw_sheets,
        "corr_sheets": corr_sheets,
        "splice_validation": splice_val_df,
        "raw_vs_splice_sam": raw_vs_splice_df,
        "friedman": friedman_df,
        "s1": s1,
        "s2_d2": s2_d2,
        "s2_d1": s2_d1,
        "s3": s3,
        "tables": tables,
        "excel_path": excel_path,
        "csv_paths": csv_paths,
        "figure_paths": figure_paths,
    }


def _print_summary(results: dict[str, Any]) -> None:
    """Konsola kısa ve net bir sayısal analiz özeti yazdırır."""
    splice_df: pd.DataFrame = results["splice_validation"]
    raw_vs_spl: pd.DataFrame = results["raw_vs_splice_sam"]
    include_stats: bool = bool(results.get("include_stat_tests", False))
    friedman_df: pd.DataFrame | None = results.get("friedman")
    s1 = results["s1"]
    s2_d2 = results["s2_d2"]
    s2_d1 = results["s2_d1"]
    s3 = results["s3"]

    n_cols = len(splice_df)
    n_unique = int(splice_df["ornek_adi"].nunique()) if "ornek_adi" in splice_df.columns else n_cols
    applied_cnt = int(splice_df["splice_uygulandi"].sum()) if "splice_uygulandi" in splice_df.columns else n_cols
    deadband_val = float(splice_df["deadband_esigi"].iloc[0]) if "deadband_esigi" in splice_df.columns else 0.0
    s1_cmp = raw_vs_spl[raw_vs_spl["senaryo"] == "S1_Cesitler_Arasi"]

    print("=" * 84)
    print(
        "ZEYTİN SPEKTRAL BENZERLİK ANALİZİ — ÖZET RAPOR "
        f"[Mod: {'Fiziksel + Hipotez Testleri' if include_stats else 'Fiziksel / P-Değersiz Ana Analiz'}]"
    )
    print("=" * 84)
    print(
        f"Splice Doğrulama (4 sekme: {n_cols} sütun / {n_unique} benzersiz eğri, "
        f"deadband=|Δ|<{deadband_val:.3f}, uygulanan={applied_cnt}/{n_cols}): "
        f"maks |Δ_önce| = {splice_df['abs_sicrama_once'].max():.6f} -> "
        f"maks |Δ_sonra| = {splice_df['abs_sicrama_sonra'].max():.6f}"
    )
    print(
        f"Ham vs Splice S1 SAM: ort {s1_cmp['sam_deg_ham'].mean():.3f}° -> "
        f"{s1_cmp['sam_deg_splice'].mean():.3f}° "
        f"(maks |ΔSAM| = {s1_cmp['abs_sam_deg_fark'].max():.3f}°)"
    )

    if include_stats and friedman_df is not None:
        print("-" * 84)
        f_full = friedman_df[friedman_df["spektral_bolge"] == "Tum_Spektrum"]
        for _, frow in f_full.iterrows():
            if bool(frow["uygulanabilir"]):
                print(
                    f"Friedman [{frow['senaryo']} / {frow['alt_grup_etiket']}, k={int(frow['k_grup'])}]: "
                    f"χ²={frow['friedman_stat']:.2f}, p={frow['p_value']:.3e}, W={frow['kendalls_w']:.4f}"
                )
            else:
                print(
                    f"Friedman [{frow['senaryo']} / {frow['alt_grup_etiket']}, k={int(frow['k_grup'])}]: "
                    f"Atlandı — {frow['not']}"
                )

    print("-" * 84)
    for label, df_scen in (
        ("Senaryo 1 (Çeşitler Arası)", s1.full_df),
        ("Senaryo 2 - D2 (Mekânsal)", s2_d2.full_df),
        ("Senaryo 2 - D1 (Mekânsal)", s2_d1.full_df),
        ("Senaryo 3 (Zamansal)", s3.full_df),
    ):
        n_c = len(df_scen)
        base_line = (
            f"{label} (n={n_c}): "
            f"SAM={df_scen['sam_deg'].mean():.3f}° (±{df_scen['sam_deg'].std():.3f}°), "
            f"Med|ΔR|={df_scen['medyan_mutlak_fark'].mean():.4f}, "
            f"SID={df_scen['sid'].mean():.5f}, SCM={df_scen['scm'].mean():.5f}, "
            f"CDF-KS={df_scen['cdf_ks_stat'].mean():.4f}"
        )
        if include_stats:
            base_line += (
                f" | Wilc:{int(df_scen['anlamli_fdr_005'].sum())}/{n_c}, "
                f"KS:{int(df_scen['ks_anlamli_fdr_005'].sum())}/{n_c}, "
                f"CvM:{int(df_scen['cvm_anlamli_fdr_005'].sum())}/{n_c} | "
                f"TOST Genlik:{int(df_scen['esdeger_genlik_005'].sum())}/{n_c}, "
                f"Şekil:{int(df_scen['esdeger_sekil_005'].sum())}/{n_c}"
            )
        print(base_line)
    print("-" * 84)
    print(f"Excel Çıktısı : {results['excel_path']} ({len(results['tables'])} sekme)")
    print(f"CSV Sayısı    : {len(results['csv_paths'])} adet")
    print(f"Grafik Sayısı : {len(results['figure_paths'])} adet (300 DPI PNG)")
    print("=" * 84)


def _resolve_input_path(cli_input: Path | None) -> Path:
    """Giriş dosyasını çözümler; varsayılan dosya yoksa data/ altındaki tek Excel dosyasını kullanır."""
    if cli_input is not None:
        return cli_input
    if DEFAULT_INPUT_PATH.exists():
        return DEFAULT_INPUT_PATH
    data_dir = DEFAULT_INPUT_PATH.parent
    if data_dir.is_dir():
        candidates = sorted(p for p in data_dir.glob("*.xlsx") if not p.name.startswith("~$"))
        if len(candidates) == 1:
            return candidates[0]
    return DEFAULT_INPUT_PATH


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ASD spektroradyometre verileri için modüler spektral benzerlik analiz aracı."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Giriş Excel dosyası (varsayılan: data/Spektroradyometre_Verileri.xlsx veya data/ içindeki tek .xlsx).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Çıktı klasörü (varsayılan: outputs).",
    )
    parser.add_argument(
        "--splice-deadband",
        type=float,
        default=DEFAULT_SPLICE_DEADBAND,
        help=f"Koşullu splice sıçrama eşiği |Δ| (altındakilere dokunulmaz, varsayılan: {DEFAULT_SPLICE_DEADBAND}).",
    )
    parser.add_argument(
        "--savgol",
        action="store_true",
        help="Opsiyonel blok-bazlı Savitzky-Golay yumuşatmasını etkinleştir (varsayılan: kapalı).",
    )
    parser.add_argument(
        "--savgol-window",
        type=int,
        default=11,
        help="Savitzky-Golay pencere uzunluğu (tek sayı, varsayılan: 11).",
    )
    parser.add_argument(
        "--savgol-polyorder",
        type=int,
        default=2,
        help="Savitzky-Golay polinom derecesi (varsayılan: 2).",
    )
    parser.add_argument(
        "--include-stat-tests",
        action="store_true",
        help=(
            "Opsiyonel bant-bazlı hipotez testlerini (Wilcoxon+FDR, Friedman, 2-örneklemli K-S/CvM, TOST) "
            "çıktı tablolarına ve grafiklere ekle (varsayılan: kapalı)."
        ),
    )
    parser.add_argument(
        "--tost-delta-abs",
        type=float,
        default=DEFAULT_TOST_DELTA_ABS,
        help=f"TOST genlik eşdeğerlik toleransı ±δ_abs (--include-stat-tests ile, varsayılan: {DEFAULT_TOST_DELTA_ABS}).",
    )
    parser.add_argument(
        "--tost-delta-rel",
        type=float,
        default=DEFAULT_TOST_DELTA_REL,
        help=f"TOST şekil eşdeğerlik göreli toleransı δ_rel (--include-stat-tests ile, varsayılan: {DEFAULT_TOST_DELTA_REL}).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Grafik üretimini atla, yalnızca tabloları üret.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    input_path = _resolve_input_path(args.input)
    cfg = PreprocessConfig(
        apply_splice=True,
        splice_deadband=args.splice_deadband,
        apply_savgol=args.savgol,
        savgol_window=args.savgol_window,
        savgol_polyorder=args.savgol_polyorder,
    )
    tost_cfg = TostConfig(
        delta_abs=args.tost_delta_abs,
        delta_rel=args.tost_delta_rel,
    )
    results = run_pipeline(
        input_path=input_path,
        output_dir=args.output_dir,
        preprocess_config=cfg,
        tost_config=tost_cfg,
        include_stat_tests=args.include_stat_tests,
        generate_plots=not args.no_plots,
    )
    print(f"Giriş Dosyası : {input_path}")
    _print_summary(results)


if __name__ == "__main__":
    main()
