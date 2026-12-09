"""Yerel web arayüzü sunucusu ve REST API katmanı (harici web çatısı olmadan)."""

from __future__ import annotations

import argparse
import base64
import json
import math
import mimetypes
import re
import threading
import urllib.parse
import uuid
import webbrowser
from collections import OrderedDict
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.export_utils import (
    export_analysis_excel_and_csv,
    export_figure_png_or_pdf,
    export_interactive_html,
)
from src.flexible_io import (
    inspect_multiple_tabular_files,
    inspect_tabular_file,
    load_flexible_spectral_dataset,
    load_multiple_spectral_files,
    summarize_sampling_and_sessions,
)
from src.general_analysis import (
    METRIC_DISPLAY_LABELS,
    SPLICE_SENSITIVE_LABEL,
    SUPPORTED_METRICS,
    compute_selected_metrics,
    compute_subrange_comparison,
    normalize_selected_metrics,
    resolve_analysis_regions,
    run_general_comparison,
    run_olive_profile_analysis,
)
from src.io_utils import EXPECTED_SHEETS, WATER_VAPOR_RANGES, normalize_turkish_chars, parse_sample_column
from src.models import (
    AnalizProfili,
    CihazProfili,
    OlcumOturumu,
    SpektrumKaydi,
    list_saved_profiles,
    load_profile_json,
    save_profile_json,
)
from src.preprocess import DEFAULT_SPLICE_DEADBAND, SPLICE_JUNCTION_NM
from src.satellite import list_builtin_sensors, parse_custom_sensor_csv, preview_satellite_impact
from src.splice_diagnostics import analyze_session_and_replicates, build_three_way_splice_preview

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
STATIC_DIR: Path = Path(__file__).resolve().parent / "static"
PROFILES_DIR: Path = PROJECT_ROOT / "profiles"
DATA_DIR: Path = PROJECT_ROOT / "data"
OLIVE_EXCEL_PATH: Path = DATA_DIR / "Spektroradyometre_Verileri.xlsx"

_MAX_CACHE_ENTRIES: int = 12
_ANALYSIS_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_CACHE_LOCK = threading.Lock()

_STATIC_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}


def _json_safe(obj: Any) -> Any:
    """NumPy/Pandas, Path ve NaN/Inf değerlerini JSON uyumlu Python temel türlerine dönüştürür."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_json_safe(item) for item in obj.tolist()]
    if isinstance(obj, pd.DataFrame):
        records: list[dict[str, Any]] = []
        for rec in obj.to_dict(orient="records"):
            records.append({str(k): _json_safe(v) for k, v in rec.items()})
        return records
    if isinstance(obj, pd.Series):
        return [_json_safe(item) for item in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(item) for item in obj]
    return str(obj)


def _store_cache_entry(analysis_id: str, entry: dict[str, Any]) -> None:
    """Analiz oturumunu thread-safe ve üst sınırlı önbelleğe kaydeder."""
    with _CACHE_LOCK:
        if analysis_id in _ANALYSIS_CACHE:
            _ANALYSIS_CACHE.move_to_end(analysis_id)
        _ANALYSIS_CACHE[analysis_id] = entry
        while len(_ANALYSIS_CACHE) > _MAX_CACHE_ENTRIES:
            _ANALYSIS_CACHE.popitem(last=False)


def _get_cache_entry(analysis_id: str) -> dict[str, Any]:
    """Önbellekten analiz oturumunu alır; bulunamazsa anlamlı hata fırlatır."""
    if not analysis_id:
        raise KeyError("Geçerli bir 'analysis_id' belirtilmelidir.")
    with _CACHE_LOCK:
        entry = _ANALYSIS_CACHE.get(analysis_id)
        if entry is None:
            raise KeyError(
                f"Analiz oturumu bulunamadı veya süresi doldu: '{analysis_id}'. "
                "Lütfen analizi yeniden çalıştırın."
            )
        _ANALYSIS_CACHE.move_to_end(analysis_id)
        return entry


def _resolve_safe_project_path(rel_path: str) -> Path:
    """Proje kökü içinde güvenli göreli dosya yolu çözer (dizin aşımını engeller)."""
    if not rel_path or not str(rel_path).strip():
        raise ValueError("Dosya yolu boş olamaz.")
    candidate = (PROJECT_ROOT / str(rel_path).strip()).resolve()
    root_resolved = PROJECT_ROOT.resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError("Güvenlik hatası: Proje klasörü dışındaki yollara erişilemez.")
    if not candidate.is_file():
        raise FileNotFoundError(f"Dosya bulunamadı: {rel_path}")
    return candidate


def _decode_base64_content(content_base64: str) -> bytes:
    """Base64 kodlu dosya içeriğini (olası data URL ön ekiyle) baytlara çözer."""
    raw = (content_base64 or "").strip()
    if not raw:
        raise ValueError("Dosya içeriği (content_base64) boş olamaz.")
    if "," in raw and raw[:64].lower().startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        return base64.b64decode(raw, validate=False)
    except Exception as exc:
        raise ValueError(f"Base64 dosya içeriği çözülemedi: {exc}") from exc


def _slugify_profile_name(name: str) -> str:
    """Profil adından güvenli UTF-8 ASCII dosya adı üretir."""
    ascii_txt = normalize_turkish_chars(name or "").lower().strip()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_txt).strip("_")
    return slug or "ozel_analiz_profili"


_RANGE_PAIR_RE = re.compile(
    r"^\s*(\d+(?:[.,]\d+)?)\s*(?:[-–—:]|\.\.)\s*(\d+(?:[.,]\d+)?)\s*$"
)
_RANGE_WS_PAIR_RE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s+(\d+(?:[.,]\d+)?)\s*$")


def _parse_excluded_ranges(raw_value: Any) -> list[tuple[float, float]]:
    """Dışlanan bant aralıklarını metin veya liste biçiminden `[(min, max), ...]` listesine çevirir."""
    if raw_value is None or raw_value == "":
        return []
    ranges: list[tuple[float, float]] = []
    if isinstance(raw_value, str):
        for chunk in re.split(r"[;\n,]+", raw_value):
            part = chunk.strip()
            if not part:
                continue
            match = _RANGE_PAIR_RE.match(part) or _RANGE_WS_PAIR_RE.match(part)
            if match:
                a = float(match.group(1).replace(",", "."))
                b = float(match.group(2).replace(",", "."))
                ranges.append((min(a, b), max(a, b)))
        return ranges
    if isinstance(raw_value, Sequence):
        for item in raw_value:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                a, b = float(item[0]), float(item[1])
                ranges.append((min(a, b), max(a, b)))
            elif isinstance(item, Mapping) and "start" in item and "end" in item:
                a, b = float(item["start"]), float(item["end"])
                ranges.append((min(a, b), max(a, b)))
    return ranges


def _parse_uploaded_files_payload(
    raw_files: Any,
    default_sheet_name: str | None = None,
) -> list[dict[str, Any]]:
    """İstek gövdesindeki `files` listesini `flexible_io` için normalize eder."""
    if not isinstance(raw_files, Sequence) or isinstance(raw_files, (str, bytes, bytearray)):
        return []
    parsed: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_files):
        if not isinstance(item, Mapping):
            raise ValueError("`files` dizisindeki her öğe bir nesne olmalıdır.")
        item_sheet = item.get("sheet_name") or default_sheet_name
        item_wv_col = item.get("wv_column") or None
        item_sample_path = item.get("sample_path")
        if item_sample_path:
            path = _resolve_safe_project_path(str(item_sample_path))
            entry: dict[str, Any] = {
                "filename": str(item.get("filename") or path.name),
                "path": path,
                "sheet_name": item_sheet,
            }
        else:
            fname = str(item.get("filename") or f"veri_{idx + 1}.txt")
            raw_bytes = _decode_base64_content(str(item.get("content_base64") or ""))
            entry = {
                "filename": fname,
                "bytes": raw_bytes,
                "sheet_name": item_sheet,
            }
        if item_wv_col:
            entry["wv_column"] = str(item_wv_col)
        parsed.append(entry)
    return parsed


def _serialize_curves_frame(df: pd.DataFrame) -> dict[str, list[float | None]]:
    """DataFrame sütunlarını `{col: [float|None, ...]}` sözlüğüne dönüştürür."""
    out: dict[str, list[float | None]] = {}
    for col in df.columns:
        arr = df[col].to_numpy(dtype=np.float64)
        if np.all(np.isfinite(arr)):
            out[str(col)] = arr.tolist()
        else:
            out[str(col)] = [float(x) if np.isfinite(x) else None for x in arr.tolist()]
    return out


def _serialize_matrices_with_keys(
    matrices: Mapping[str, pd.DataFrame],
    col_keys_by_label: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """Benzerlik matrislerini ısı haritası için `labels`, `col_keys` ve `values` olarak serileştirir."""
    payload: dict[str, dict[str, Any]] = {}
    for metric_key, mat_df in matrices.items():
        labels = [str(lbl) for lbl in mat_df.index.tolist()]
        col_keys = [str(col_keys_by_label.get(lbl, lbl)) for lbl in labels]
        arr = mat_df.to_numpy(dtype=np.float64)
        if np.all(np.isfinite(arr)):
            values = arr.tolist()
        else:
            values = np.where(np.isfinite(arr), arr, None).tolist()
        payload[str(metric_key)] = {
            "labels": labels,
            "col_keys": col_keys,
            "values": values,
        }
    return payload


def _build_sheet_matrices_from_df(
    df_proc: pd.DataFrame,
    full_df: pd.DataFrame,
    label_map: Mapping[str, str],
    selected_metrics: Sequence[str],
    pair_filter_col_a: str = "ornek_a",
    pair_filter_col_b: str = "ornek_b",
) -> dict[str, pd.DataFrame]:
    """İkili sonuç tablosundan seçili metrikler için simetrik N×N DataFrame matrisleri oluşturur."""
    metric_cols = {
        "SAM": ("sam_deg", 0.0),
        "MdAD": ("medyan_mutlak_fark", 0.0),
        "SID": ("sid", 0.0),
        "SCM": ("scm", 1.0),
    }
    cols = [str(c) for c in df_proc.columns]
    labels = [label_map.get(c, c) for c in cols]
    if len(set(labels)) != len(labels):
        labels = list(cols)
    col_to_label = dict(zip(cols, labels))
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    n = len(labels)

    matrices: dict[str, pd.DataFrame] = {}
    for metric in selected_metrics:
        if metric not in metric_cols:
            continue
        val_col, diag_val = metric_cols[metric]
        mat = np.full((n, n), np.nan, dtype=np.float64)
        np.fill_diagonal(mat, diag_val)
        if not full_df.empty and val_col in full_df.columns:
            for _, row in full_df.iterrows():
                ca = str(row[pair_filter_col_a])
                cb = str(row[pair_filter_col_b])
                if ca not in col_to_label or cb not in col_to_label:
                    continue
                i = label_to_idx[col_to_label[ca]]
                j = label_to_idx[col_to_label[cb]]
                v = float(row[val_col])
                mat[i, j] = v
                mat[j, i] = v
        mat_df = pd.DataFrame(mat, index=labels, columns=labels)
        mat_df.index.name = "Spektrum"
        matrices[metric] = mat_df
    return matrices


def _clean_splice_preview_for_json(preview: Mapping[str, Any]) -> dict[str, Any]:
    """Üç yönlü splice önizlemesinden JSON yanıtı için temiz sözlük üretir."""
    skip_keys = {"mode_dfs", "zoom_curves_df", "full_curves_df"}
    return _json_safe({k: v for k, v in preview.items() if k not in skip_keys})


def _clean_diagnostics_for_json(diag: Mapping[str, Any]) -> dict[str, Any]:
    """Oturum/tekrar tanılamasını JSON yanıtına çevirir."""
    return _json_safe(dict(diag))


def _build_olive_sheet_bundle(
    sheet_name: str,
    olive_res: Mapping[str, Any],
    selected_metrics: Sequence[str],
    splice_esigi: float,
    bolge_modu: str,
    compute_preview: bool = False,
) -> dict[str, Any]:
    """Zeytin analizinin tek bir senaryo sekmesi için önbellek ve JSON verilerini hazırlar."""
    df_raw: pd.DataFrame = olive_res["raw_sheets"][sheet_name]
    df_proc: pd.DataFrame = olive_res["corr_sheets"][sheet_name]
    cols = [str(c) for c in df_raw.columns]
    metas = {c: parse_sample_column(c) for c in cols}

    if sheet_name == "S1_Cesitler_Arasi":
        label_map = {c: metas[c].cultivar_label for c in cols}
        s1_obj = olive_res["s1"]
        full_df = s1_obj.full_df.copy()
        if "ornek_a" not in full_df.columns and "cesit_a" in full_df.columns:
            cult_to_col = {metas[c].cultivar: c for c in cols}
            full_df["ornek_a"] = [cult_to_col.get(str(x), str(x)) for x in full_df["cesit_a"]]
            full_df["ornek_b"] = [cult_to_col.get(str(x), str(x)) for x in full_df["cesit_b"]]
        mat_alias = {
            "SAM": s1_obj.matrices["SAM_deg"],
            "MdAD": s1_obj.matrices["Medyan_Mutlak_Fark"],
            "SID": s1_obj.matrices["SID"],
            "SCM": s1_obj.matrices["SCM"],
        }
        matrices = {m: mat_alias[m] for m in selected_metrics if m in mat_alias}
        col_keys_by_label = {label_map[c]: c for c in cols}
    elif sheet_name == "S2_Mekansal_D2":
        label_map = {c: f"{metas[c].location_label} - {metas[c].cultivar_label} ({metas[c].period_label})" for c in cols}
        full_df = olive_res["s2_d2"].full_df.copy()
        matrices = _build_sheet_matrices_from_df(df_proc, full_df, label_map, selected_metrics)
        col_keys_by_label = {label_map[c]: c for c in cols}
    elif sheet_name == "S2_Mekansal_D1":
        label_map = {c: f"{metas[c].location_label} - {metas[c].cultivar_label} ({metas[c].period_label})" for c in cols}
        full_df = olive_res["s2_d1"].full_df.copy()
        matrices = _build_sheet_matrices_from_df(df_proc, full_df, label_map, selected_metrics)
        col_keys_by_label = {label_map[c]: c for c in cols}
    else:  # S3_Zamansal
        label_map = {c: f"{metas[c].location_label} - {metas[c].cultivar_label} ({metas[c].period_label})" for c in cols}
        full_df = olive_res["s3"].full_df.copy()
        matrices = _build_sheet_matrices_from_df(df_proc, full_df, label_map, selected_metrics)
        col_keys_by_label = {label_map[c]: c for c in cols}

    records = [
        SpektrumKaydi(
            spektrum_id=c,
            kaynak_sutun=c,
            etiket=label_map[c],
            tur_cesit=metas[c].cultivar_label,
            lokasyon_bahce_parsel=metas[c].location_label,
            fenolojik_donem=metas[c].period_label,
        )
        for c in cols
    ]

    reg_all: pd.DataFrame = olive_res["regional_df"]
    regional_df = reg_all[reg_all["senaryo"] == sheet_name].reset_index(drop=True).copy()

    # Splice duyarlılık çiftleri (S1 için)
    sensitive_pairs: list[list[str]] = []
    if sheet_name == "S1_Cesitler_Arasi":
        raw_vs_df = olive_res.get("raw_vs_splice_sam")
        if isinstance(raw_vs_df, pd.DataFrame) and not raw_vs_df.empty:
            s1_sens = raw_vs_df[
                (raw_vs_df["senaryo"] == "S1_Cesitler_Arasi")
                & (raw_vs_df["splice_duyarli"].astype(bool))
            ]
            for _, row in s1_sens.iterrows():
                sensitive_pairs.append([str(row["ornek_a"]), str(row["ornek_b"])])

    splice_val_all: pd.DataFrame = olive_res["splice_validation"]
    if not splice_val_all.empty and "senaryo_sekmesi" in splice_val_all.columns:
        splice_val_df = splice_val_all[splice_val_all["senaryo_sekmesi"] == sheet_name].reset_index(drop=True)
    else:
        splice_val_df = splice_val_all

    # Aktif sekme için tanılama ve 3 yönlü önizleme
    diagnostics: dict[str, Any] | None = None
    splice_preview: dict[str, Any] | None = None
    default_sample = "enstitu_erkence_d2" if "enstitu_erkence_d2" in cols else cols[0]
    if not full_df.empty and "ornek_a" in full_df.columns and "ornek_b" in full_df.columns:
        default_a = str(full_df["ornek_a"].iloc[0])
        default_b = str(full_df["ornek_b"].iloc[0])
    else:
        default_a = cols[0]
        default_b = cols[1] if len(cols) >= 2 else cols[0]

    if compute_preview:
        diagnostics = analyze_session_and_replicates(
            df_raw,
            records=records,
            junction_nm=1000.0,
            threshold=float(splice_esigi),
        )
        ref_cols = [c for c in cols if c != default_sample] if len(cols) >= 3 else None
        splice_preview = build_three_way_splice_preview(
            df_raw,
            pair_cols=(default_a, default_b),
            sample_col=default_sample,
            junction_nm=1000.0,
            deadband=float(splice_esigi),
            reference_cols=ref_cols,
        )

    wv = df_proc.index.to_numpy(dtype=np.float64)
    regions = resolve_analysis_regions(wv, bolge_modu=bolge_modu, junction_nm=1000.0)

    tables: dict[str, pd.DataFrame] = dict(olive_res["tables"])
    tables["Karsilastirma_Sonuclari"] = full_df
    if not regional_df.empty:
        tables["Bolgesel_Sonuclar"] = regional_df
    for m_key, m_df in matrices.items():
        tables[f"Matris_{m_key}"] = m_df

    return {
        "sheet_name": sheet_name,
        "df_raw": df_raw,
        "df_masked": df_raw,
        "df_proc": df_proc,
        "records": records,
        "labels": label_map,
        "col_keys_by_label": col_keys_by_label,
        "matrices": matrices,
        "full_df": full_df,
        "regional_df": regional_df,
        "regions": regions,
        "tables": tables,
        "splice_val_df": splice_val_df,
        "default_a": default_a,
        "default_b": default_b,
        "default_sample": default_sample,
        "sensitive_pairs": sensitive_pairs,
        "diagnostics": diagnostics,
        "splice_preview": splice_preview,
        "tree_cv": None,
    }


def _serialize_tree_cv_for_client(tree_cv: Mapping[str, Any] | None) -> dict[str, Any]:
    """Bağımsız ağaç çapraz doğrulaması özetini istemci JSON biçimine dönüştürür."""
    if not tree_cv:
        return {
            "uygulanabilir": False,
            "mesaj": "Bağımsız ağaç çapraz doğrulaması için yeterli ağaç/tekrar metaverisi bulunmuyor.",
        }
    cm_df = tree_cv.get("karisiklik_matrisi")
    cm_payload = {"labels": [], "values": []}
    if isinstance(cm_df, pd.DataFrame) and not cm_df.empty:
        cm_payload = {
            "labels": [str(lbl) for lbl in cm_df.index.tolist()],
            "values": _json_safe(cm_df.to_numpy(dtype=int)),
        }
    return _json_safe(
        {
            "uygulanabilir": bool(tree_cv.get("uygulanabilir", False)),
            "mesaj": str(tree_cv.get("mesaj", "")),
            "toplam_agac_sayisi": int(tree_cv.get("toplam_agac_sayisi", 0)),
            "degerlendirilen_agac_sayisi": int(tree_cv.get("degerlendirilen_agac_sayisi", 0)),
            "degerlendirilen_spektrum_sayisi": int(tree_cv.get("degerlendirilen_spektrum_sayisi", 0)),
            "cesitler": list(tree_cv.get("cesitler", [])),
            "agac_dogruluk_orani": tree_cv.get("agac_dogruluk_orani"),
            "spektrum_dogruluk_orani": tree_cv.get("spektrum_dogruluk_orani"),
            "karisiklik_matrisi": cm_payload,
            "karisan_ciftler": list(tree_cv.get("karisan_ciftler", [])),
            "agac_sonuclari": tree_cv.get("agac_sonuclari_df"),
        }
    )


def _serialize_sheet_for_client(
    bundle: Mapping[str, Any],
    excluded_ranges_nm: Sequence[tuple[float, float]],
    selected_metrics: Sequence[str],
    splice_duyarli_ornekler: Sequence[str] = (),
) -> dict[str, Any]:
    """Tek bir sekme demetini frontend'in doğrudan çizebileceği JSON sözlüğüne dönüştürür."""
    df_raw: pd.DataFrame = bundle["df_raw"]
    df_proc: pd.DataFrame = bundle["df_proc"]
    wv = df_proc.index.to_numpy(dtype=np.float64)
    cols = [str(c) for c in df_proc.columns]

    full_df: pd.DataFrame = bundle["full_df"]
    full_total = int(len(full_df))
    full_truncated = full_total > 5000
    if full_truncated:
        if "sam_deg" in full_df.columns:
            client_full_df = full_df.sort_values(by="sam_deg", ascending=True, na_position="last").head(2000)
        else:
            client_full_df = full_df.head(2000)
    else:
        client_full_df = full_df

    regional_df = bundle["regional_df"]
    regional_omitted = isinstance(regional_df, pd.DataFrame) and len(regional_df) > 2000

    out: dict[str, Any] = {
        "sheet_name": bundle["sheet_name"],
        "columns": cols,
        "labels": bundle["labels"],
        "wavelengths": [float(x) if np.isfinite(x) else None for x in wv],
        "raw_series": _serialize_curves_frame(df_raw),
        "proc_series": _serialize_curves_frame(df_proc),
        "excluded_ranges_nm": [[float(a), float(b)] for a, b in excluded_ranges_nm],
        "selected_metrics": list(selected_metrics),
        "default_a": bundle["default_a"],
        "default_b": bundle["default_b"],
        "default_sample": bundle["default_sample"],
        "regions": {k: [float(v[0]), float(v[1])] for k, v in bundle["regions"].items()},
        "matrices": _serialize_matrices_with_keys(bundle["matrices"], bundle["col_keys_by_label"]),
        "full_results": _json_safe(client_full_df),
        "full_results_total_count": full_total,
        "full_results_truncated": full_truncated,
        "regional_results": [] if regional_omitted else _json_safe(regional_df),
        "regional_results_omitted": regional_omitted,
        "sensitive_pairs": bundle["sensitive_pairs"],
        "splice_duyarli_ornekler": list(splice_duyarli_ornekler),
        "splice_validation": _json_safe(bundle["splice_val_df"]),
        "tree_cv": _serialize_tree_cv_for_client(bundle.get("tree_cv")),
        "records": [r.to_dict() for r in bundle["records"]],
    }
    if bundle.get("diagnostics") is not None:
        out["diagnostics"] = _clean_diagnostics_for_json(bundle["diagnostics"])
    if bundle.get("splice_preview") is not None:
        out["splice_preview"] = _clean_splice_preview_for_json(bundle["splice_preview"])
    return out


def _resolve_session_sheet(
    entry: Mapping[str, Any],
    sheet_name: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Önbellek oturumundan hedef sekme adını ve sekme veri demetini döndürür."""
    sheets: dict[str, dict[str, Any]] = entry["sheets"]
    chosen = (sheet_name or "").strip() or entry.get("active_sheet") or next(iter(sheets.keys()))
    if chosen not in sheets:
        chosen = next(iter(sheets.keys()))
    return chosen, sheets[chosen]


def _handle_olive_run(body: Mapping[str, Any]) -> dict[str, Any]:
    """`POST /api/olive/run` uç noktasını yürütür."""
    if not OLIVE_EXCEL_PATH.is_file():
        raise FileNotFoundError(f"Zeytin veri dosyası bulunamadı: {OLIVE_EXCEL_PATH}")

    splice_modu = str(body.get("splice_modu") or "multiplicative")
    splice_esigi = float(body.get("splice_esigi") if body.get("splice_esigi") is not None else 0.002)
    raw_metrics = body.get("selected_metrics") or ["SAM", "MdAD", "SID", "SCM"]
    selected_metrics = list(normalize_selected_metrics(raw_metrics))
    bolge_modu = str(body.get("bolge_modu") or "iki_bolgeli")
    apply_savgol = bool(body.get("apply_savgol", False))
    requested_sheet = str(body.get("sheet_name") or "S1_Cesitler_Arasi")
    active_sheet = requested_sheet if requested_sheet in EXPECTED_SHEETS else "S1_Cesitler_Arasi"

    olive_res = run_olive_profile_analysis(
        OLIVE_EXCEL_PATH,
        splice_modu=splice_modu,
        splice_esigi=splice_esigi,
        selected_metrics=selected_metrics,
        bolge_modu=bolge_modu,
        apply_savgol=apply_savgol,
    )

    profile = AnalizProfili(
        profil_adi="Zeytin ASD Varsayılan Profili",
        aciklama="ASD FieldSpec 4 (350–2500 nm) 4 senaryolu zeytin analizi.",
        cihaz_profili=CihazProfili(profil_id="asd_fieldspec_4", marka="ASD", model="FieldSpec 4"),
        dalga_boyu_birimi="nm",
        yansitim_olcegi="oran",
        dislanan_araliklar_nm=[(float(a), float(b)) for a, b in WATER_VAPOR_RANGES],
        splice_modu=splice_modu,
        splice_esigi=splice_esigi,
        junction_nm=1000.0,
        apply_savgol=apply_savgol,
        secili_metrikler=selected_metrics,
        bolge_modu=bolge_modu,
        zeytin_sutun_ayristir=True,
    )

    sheets_cache: dict[str, dict[str, Any]] = {}
    sheets_client: dict[str, Any] = {}
    s1_switched = olive_res.get("s1_splice_duyarli_cesitler", [])

    for sh in EXPECTED_SHEETS:
        bundle = _build_olive_sheet_bundle(
            sheet_name=sh,
            olive_res=olive_res,
            selected_metrics=selected_metrics,
            splice_esigi=splice_esigi,
            bolge_modu=bolge_modu,
            compute_preview=(sh == active_sheet),
        )
        sheets_cache[sh] = bundle
        sheets_client[sh] = _serialize_sheet_for_client(
            bundle,
            excluded_ranges_nm=profile.dislanan_araliklar_nm,
            selected_metrics=selected_metrics,
            splice_duyarli_ornekler=s1_switched if sh == "S1_Cesitler_Arasi" else [],
        )

    analysis_id = f"olive_{uuid.uuid4().hex[:12]}"
    _store_cache_entry(
        analysis_id,
        {
            "mode": "olive",
            "analysis_id": analysis_id,
            "profile": profile,
            "olive_result": olive_res,
            "active_sheet": active_sheet,
            "sheets": sheets_cache,
        },
    )

    active_payload = sheets_client[active_sheet]
    return {
        "analysis_id": analysis_id,
        "mode": "olive",
        "active_sheet": active_sheet,
        "scenario_sheets": list(EXPECTED_SHEETS),
        "profile": profile.to_dict(),
        "methodological_note": olive_res.get("methodological_note", ""),
        "s1_splice_duyarli_sayisi": int(olive_res.get("s1_splice_duyarli_sayisi", 0)),
        "s1_splice_duyarli_cesitler": list(s1_switched),
        "sheets": sheets_client,
        **active_payload,
    }


def _handle_inspect(body: Mapping[str, Any]) -> dict[str, Any]:
    """`POST /api/inspect` uç noktasını yürütür."""
    sheet_name = body.get("sheet_name") or None
    parsed_files = _parse_uploaded_files_payload(body.get("files"), default_sheet_name=sheet_name)
    sample_path = body.get("sample_path")

    if len(parsed_files) >= 2:
        result = inspect_multiple_tabular_files(parsed_files, sheet_name=sheet_name)
    elif len(parsed_files) == 1:
        f0 = parsed_files[0]
        src0: Any = f0["path"] if "path" in f0 else f0["bytes"]
        result = inspect_tabular_file(
            src0, filename=f0["filename"], sheet_name=f0.get("sheet_name")
        )
    elif sample_path:
        path = _resolve_safe_project_path(str(sample_path))
        result = inspect_tabular_file(path, filename=path.name, sheet_name=sheet_name)
    else:
        filename = str(body.get("filename") or "veri.csv")
        raw_bytes = _decode_base64_content(str(body.get("content_base64") or ""))
        result = inspect_tabular_file(raw_bytes, filename=filename, sheet_name=sheet_name)

    spec_cols = result.get("suggested_spectrum_columns") or []
    result["can_compare"] = len(spec_cols) >= 2
    if not result["can_compare"]:
        if not result.get("single_spectrum_hint"):
            result["single_spectrum_hint"] = (
                "Bu dosyada 1 spektrum bulundu. Karşılaştırma için ikinci bir spektrum dosyası daha ekleyebilirsiniz."
            )
    else:
        result.setdefault("single_spectrum_hint", "")

    # Önerilen dışlanan aralıklar: spektrum > 1350 nm uzanıyorsa standart su buharı bantlarını öner
    wv_max = result.get("detected_wv_max")
    wv_unit = result.get("suggested_wv_unit", "nm")
    wv_max_nm = float(wv_max) * 1000.0 if (wv_max is not None and wv_unit == "um") else (float(wv_max) if wv_max is not None else 0.0)
    if wv_max_nm >= 1400.0:
        result["suggested_excluded_ranges_nm"] = [[float(a), float(b)] for a, b in WATER_VAPOR_RANGES]
    else:
        result["suggested_excluded_ranges_nm"] = []

    return _json_safe(result)


def _handle_analyze(body: Mapping[str, Any]) -> dict[str, Any]:
    """`POST /api/analyze` uç noktasını yürütür."""
    sample_path = body.get("sample_path")
    sheet_name = body.get("sheet_name") or None
    parsed_files = _parse_uploaded_files_payload(body.get("files"), default_sheet_name=sheet_name)

    source: Any = None
    if len(parsed_files) >= 2:
        filename = ", ".join(f["filename"] for f in parsed_files)
    elif len(parsed_files) == 1:
        f0 = parsed_files[0]
        source = f0["path"] if "path" in f0 else f0["bytes"]
        filename = f0["filename"]
        sheet_name = f0.get("sheet_name") or sheet_name
    elif sample_path:
        path = _resolve_safe_project_path(str(sample_path))
        source = path
        filename = path.name
    else:
        filename = str(body.get("filename") or "veri.csv")
        source = _decode_base64_content(str(body.get("content_base64") or ""))

    wv_column = body.get("wv_column") or None
    raw_spec_cols = body.get("spectrum_columns")
    spectrum_columns = [str(c) for c in raw_spec_cols] if raw_spec_cols else None
    wv_unit = str(body.get("wv_unit") or "nm")
    reflectance_scale = str(body.get("reflectance_scale") or "oran")
    excluded_ranges_nm = _parse_excluded_ranges(body.get("excluded_ranges_nm"))
    zeytin_sutun_ayristir = bool(body.get("zeytin_sutun_ayristir", False))

    device_raw = body.get("cihaz_profili")
    device = CihazProfili.from_dict(device_raw) if isinstance(device_raw, Mapping) else CihazProfili()
    device.dalga_boyu_birimi = wv_unit
    device.yansitim_olcegi = reflectance_scale

    raw_sessions = body.get("oturumlar") or []
    sessions = [
        OlcumOturumu.from_dict(s) for s in raw_sessions if isinstance(s, Mapping)
    ]

    raw_records = body.get("kayitlar") or []
    metadata_records = [dict(r) for r in raw_records if isinstance(r, Mapping)]

    splice_modu = str(body.get("splice_modu") or "none")
    splice_esigi = float(body.get("splice_esigi") if body.get("splice_esigi") is not None else 0.002)
    junction_nm = float(body.get("junction_nm") if body.get("junction_nm") is not None else 1000.0)
    apply_savgol = bool(body.get("apply_savgol", False))
    raw_metrics = body.get("selected_metrics")
    if not raw_metrics:
        raw_metrics = ["SAM"]
    selected_metrics = list(normalize_selected_metrics(raw_metrics))
    bolge_modu = str(body.get("bolge_modu") or "iki_bolgeli")
    karsilastirma_modu = str(body.get("karsilastirma_modu") or "all_pairs")
    grup_anahtarlari = [str(x) for x in (body.get("grup_anahtarlari") or []) if str(x).strip()]
    kosul_alani = str(body.get("kosul_alani") or "")
    kosul_degerleri = [str(x) for x in (body.get("kosul_degerleri") or []) if str(x).strip()]

    raw_pair = body.get("pair_cols")
    pair_cols: tuple[str, str] | None = None
    if isinstance(raw_pair, (list, tuple)) and len(raw_pair) == 2:
        pair_cols = (str(raw_pair[0]), str(raw_pair[1]))

    default_profile_name = (
        f"Analiz: {len(parsed_files)} dosya" if len(parsed_files) > 3 else f"Analiz: {filename}"
    )
    profile = AnalizProfili(
        profil_adi=str(body.get("profil_adi") or default_profile_name),
        aciklama=str(body.get("aciklama") or ""),
        cihaz_profili=device,
        dalga_boyu_birimi=wv_unit,
        yansitim_olcegi=reflectance_scale,
        dislanan_araliklar_nm=excluded_ranges_nm,
        splice_modu=splice_modu,
        splice_esigi=splice_esigi,
        junction_nm=junction_nm,
        apply_savgol=apply_savgol,
        secili_metrikler=selected_metrics,
        bolge_modu=bolge_modu,
        karsilastirma_modu=karsilastirma_modu,
        grup_anahtarlari=grup_anahtarlari,
        kosul_alani=kosul_alani,
        kosul_degerleri=kosul_degerleri,
        zeytin_sutun_ayristir=zeytin_sutun_ayristir,
    )

    if len(parsed_files) >= 2:
        df_raw, df_masked, records, info_dict = load_multiple_spectral_files(
            files=parsed_files,
            wv_unit=wv_unit,
            reflectance_scale=reflectance_scale,
            spectrum_columns=spectrum_columns,
            excluded_ranges_nm=excluded_ranges_nm,
            metadata_records=metadata_records,
            zeytin_sutun_ayristir=zeytin_sutun_ayristir,
            min_spectra=2,
        )
    else:
        df_raw, df_masked, records, info_dict = load_flexible_spectral_dataset(
            file_path_or_bytes=source,
            filename=filename,
            sheet_name=sheet_name,
            wv_column=wv_column,
            spectrum_columns=spectrum_columns,
            wv_unit=wv_unit,
            reflectance_scale=reflectance_scale,
            excluded_ranges_nm=excluded_ranges_nm,
            metadata_records=metadata_records,
            zeytin_sutun_ayristir=zeytin_sutun_ayristir,
            min_spectra=2,
        )

    sampling_summary = summarize_sampling_and_sessions(records, sessions=sessions)
    junctions_to_scan = list(device.dedektor_gecisleri_nm) if device.dedektor_gecisleri_nm else [junction_nm]
    if not any(abs(float(j) - junction_nm) < 1e-6 for j in junctions_to_scan):
        junctions_to_scan.insert(0, junction_nm)

    diagnostics = analyze_session_and_replicates(
        df_masked,
        records=records,
        sessions=sessions,
        junction_nm=junction_nm,
        junctions_nm=junctions_to_scan,
        threshold=splice_esigi,
    )

    cols = [str(c) for c in df_masked.columns]
    default_sample = cols[0]
    default_pair = pair_cols if pair_cols is not None else (cols[0], cols[1])
    ref_cols = [c for c in cols if c != default_sample] if len(cols) >= 3 else None

    splice_preview = build_three_way_splice_preview(
        df_masked,
        pair_cols=default_pair,
        sample_col=default_sample,
        junction_nm=junction_nm,
        deadband=splice_esigi,
        reference_cols=ref_cols,
    )

    result = run_general_comparison(
        df_raw=df_raw,
        df_masked=df_masked,
        records=records,
        profile=profile,
        pair_cols=pair_cols,
        sessions=sessions,
    )

    df_proc: pd.DataFrame = result["df_proc"]
    raw_labels = [rec.etiket or rec.kaynak_sutun for rec in records]
    if len(set(raw_labels)) == len(raw_labels):
        label_map = {rec.kaynak_sutun: (rec.etiket or rec.kaynak_sutun) for rec in records}
    else:
        label_map = {c: c for c in cols}
    col_keys_by_label = {label_map[c]: c for c in cols}

    full_df: pd.DataFrame = result["full_df"]
    if not full_df.empty:
        default_a = str(full_df["ornek_a"].iloc[0])
        default_b = str(full_df["ornek_b"].iloc[0])
    else:
        default_a, default_b = default_pair

    sensitive_pairs: list[list[str]] = []
    if not full_df.empty and "splice_duyarli" in full_df.columns:
        for _, row in full_df[full_df["splice_duyarli"].astype(bool)].iterrows():
            sensitive_pairs.append([str(row["ornek_a"]), str(row["ornek_b"])])

    active_sheet = str(info_dict.get("selected_sheet") or "Genel")
    bundle: dict[str, Any] = {
        "sheet_name": active_sheet,
        "df_raw": df_raw,
        "df_masked": df_masked,
        "df_proc": df_proc,
        "records": records,
        "labels": label_map,
        "col_keys_by_label": col_keys_by_label,
        "matrices": result["matrices"],
        "full_df": full_df,
        "regional_df": result["regional_df"],
        "regions": result["regions"],
        "tables": result["tables"],
        "splice_val_df": result["splice_validation_df"],
        "default_a": default_a,
        "default_b": default_b,
        "default_sample": default_sample,
        "sensitive_pairs": sensitive_pairs,
        "diagnostics": diagnostics,
        "splice_preview": splice_preview,
        "tree_cv": result.get("tree_cv"),
    }

    analysis_id = f"gen_{uuid.uuid4().hex[:12]}"
    _store_cache_entry(
        analysis_id,
        {
            "mode": "general",
            "analysis_id": analysis_id,
            "profile": profile,
            "sessions": sessions,
            "result": result,
            "info_dict": info_dict,
            "active_sheet": active_sheet,
            "sheets": {active_sheet: bundle},
        },
    )

    client_sheet = _serialize_sheet_for_client(
        bundle,
        excluded_ranges_nm=excluded_ranges_nm,
        selected_metrics=selected_metrics,
        splice_duyarli_ornekler=result.get("splice_duyarli_ornekler", []),
    )

    return {
        "analysis_id": analysis_id,
        "mode": "general",
        "active_sheet": active_sheet,
        "scenario_sheets": [],
        "profile": profile.to_dict(),
        "info": _json_safe(info_dict),
        "sampling_summary": _json_safe(sampling_summary),
        "warnings": _json_safe(result.get("warnings", [])),
        "methodological_note": result.get("methodological_note", ""),
        "splice_duyarli_sayisi": int(result.get("splice_duyarli_sayisi", 0)),
        "splice_duyarli_ornekler": list(result.get("splice_duyarli_ornekler", [])),
        **client_sheet,
    }


def _handle_subrange(body: Mapping[str, Any]) -> dict[str, Any]:
    """`POST /api/subrange` uç noktasını yürütür."""
    analysis_id = str(body.get("analysis_id") or "")
    entry = _get_cache_entry(analysis_id)
    _, bundle = _resolve_session_sheet(entry, body.get("sheet_name"))
    df_proc: pd.DataFrame = bundle["df_proc"]
    cols = [str(c) for c in df_proc.columns]

    col_a = str(body.get("col_a") or bundle.get("default_a") or cols[0])
    col_b = str(body.get("col_b") or bundle.get("default_b") or (cols[1] if len(cols) >= 2 else cols[0]))
    wv = df_proc.index.to_numpy(dtype=np.float64)
    wv_fin = wv[np.isfinite(wv)]
    default_low = float(np.min(wv_fin)) if wv_fin.size else 350.0
    default_high = float(np.max(wv_fin)) if wv_fin.size else 2500.0
    low_nm = float(body.get("low_nm") if body.get("low_nm") is not None else default_low)
    high_nm = float(body.get("high_nm") if body.get("high_nm") is not None else default_high)

    profile: AnalizProfili = entry["profile"]
    raw_metrics = body.get("selected_metrics") or profile.secili_metrikler or ["SAM"]
    selected_metrics = normalize_selected_metrics(raw_metrics)

    res = compute_subrange_comparison(
        df_proc=df_proc,
        col_a=col_a,
        col_b=col_b,
        low_nm=low_nm,
        high_nm=high_nm,
        selected_metrics=selected_metrics,
    )
    return _json_safe(res)


def _handle_splice_preview(body: Mapping[str, Any]) -> dict[str, Any]:
    """`POST /api/splice-preview` uç noktasını yürütür."""
    analysis_id = str(body.get("analysis_id") or "")
    entry = _get_cache_entry(analysis_id)
    _, bundle = _resolve_session_sheet(entry, body.get("sheet_name"))
    df_masked: pd.DataFrame = bundle["df_masked"]
    cols = [str(c) for c in df_masked.columns]

    sample_col = str(body.get("sample_col") or bundle.get("default_sample") or cols[0])
    if sample_col not in cols:
        sample_col = cols[0]

    raw_pair = body.get("pair_cols")
    pair_cols: tuple[str, str] | None = None
    if isinstance(raw_pair, (list, tuple)) and len(raw_pair) == 2:
        ca, cb = str(raw_pair[0]), str(raw_pair[1])
        if ca in cols and cb in cols:
            pair_cols = (ca, cb)
    if pair_cols is None and len(cols) >= 2:
        pair_cols = (str(bundle.get("default_a", cols[0])), str(bundle.get("default_b", cols[1])))

    profile: AnalizProfili = entry["profile"]
    junction_nm = float(body.get("junction_nm") if body.get("junction_nm") is not None else profile.junction_nm)
    deadband = float(body.get("deadband") if body.get("deadband") is not None else profile.splice_esigi)
    ref_cols = [c for c in cols if c != col_a] if len(cols) >= 3 else None

    preview = build_three_way_splice_preview(
        df_raw=df_masked,
        pair_cols=pair_cols,
        sample_col=sample_col,
        junction_nm=junction_nm,
        deadband=deadband,
        reference_cols=ref_cols,
    )
    bundle["splice_preview"] = preview

    if bundle.get("diagnostics") is None:
        bundle["diagnostics"] = analyze_session_and_replicates(
            df_masked,
            records=bundle["records"],
            sessions=entry.get("sessions"),
            junction_nm=junction_nm,
            threshold=deadband,
        )

    out = _clean_splice_preview_for_json(preview)
    out["diagnostics"] = _clean_diagnostics_for_json(bundle["diagnostics"])
    return out


def _handle_satellite_preview(body: Mapping[str, Any]) -> dict[str, Any]:
    """`POST /api/satellite-preview` uç noktasını yürütür."""
    analysis_id = str(body.get("analysis_id") or "")
    entry = _get_cache_entry(analysis_id)
    _, bundle = _resolve_session_sheet(entry, body.get("sheet_name"))
    df_masked: pd.DataFrame = bundle["df_masked"]
    cols = [str(c) for c in df_masked.columns]

    profile: AnalizProfili = entry["profile"]
    sensor_id = str(body.get("sensor_id") or "sentinel2_msi")
    custom_csv = str(body.get("custom_sensor_csv") or "").strip()
    custom_sensor = None
    if sensor_id == "custom_csv" or custom_csv:
        if not custom_csv:
            raise ValueError("Özel CSV sensörü seçildiğinde CSV içeriği boş olamaz.")
        custom_sensor = parse_custom_sensor_csv(custom_csv)

    col_a = str(body.get("col_a") or bundle.get("default_a") or cols[0])
    col_b = str(body.get("col_b") or bundle.get("default_b") or (cols[1] if len(cols) >= 2 else cols[0]))
    splice_modu = str(body.get("splice_modu") or profile.splice_modu or "multiplicative")
    deadband = float(body.get("deadband") if body.get("deadband") is not None else profile.splice_esigi)
    junction_nm = float(body.get("junction_nm") if body.get("junction_nm") is not None else profile.junction_nm)
    ref_cols = [c for c in cols if c != col_a] if len(cols) >= 3 else None

    sat_res = preview_satellite_impact(
        df_raw=df_masked,
        df_corr=None,
        sensor_id=sensor_id,
        custom_sensor=custom_sensor,
        col_a=col_a,
        col_b=col_b,
        junction_nm=junction_nm,
        reference_cols=ref_cols,
        splice_mode=splice_modu,
        deadband=deadband,
    )
    bundle["last_satellite"] = sat_res

    from src.preprocess import apply_configurable_splice_df

    df_corr_sat, _ = apply_configurable_splice_df(
        df_masked,
        mode=splice_modu,
        junction_nm=junction_nm,
        deadband=deadband,
    )
    wv = df_masked.index.to_numpy(dtype=np.float64)

    payload = {
        "sensor_id": sat_res["sensor_id"],
        "sensor_name": sat_res["sensor_name"],
        "sensor_type": sat_res["sensor_type"],
        "col_a": sat_res["col_a"],
        "col_b": sat_res["col_b"],
        "labels": bundle["labels"],
        "junction_nm": sat_res["junction_nm"],
        "splice_mode": sat_res["splice_mode"],
        "band_table": _json_safe(sat_res["band_table"]),
        "sam_summary": _json_safe(sat_res["sam_summary"]),
        "sam_table": _json_safe(sat_res["sam_table"]),
        "reference_matching": _json_safe(sat_res["reference_matching"]),
        "splice_duyarli": bool(sat_res["splice_duyarli"]),
        "uyarilar": _json_safe(sat_res["uyarilar"]),
        "curves": {
            "wavelengths": [float(x) if np.isfinite(x) else None for x in wv],
            "raw_a": [float(x) if np.isfinite(x) else None for x in df_masked[col_a].to_numpy(dtype=np.float64)],
            "corr_a": [float(x) if np.isfinite(x) else None for x in df_corr_sat[col_a].to_numpy(dtype=np.float64)],
            "raw_b": [float(x) if np.isfinite(x) else None for x in df_masked[col_b].to_numpy(dtype=np.float64)],
            "corr_b": [float(x) if np.isfinite(x) else None for x in df_corr_sat[col_b].to_numpy(dtype=np.float64)],
        },
    }
    return payload


def _parse_axis_bounds(raw_bounds: Any) -> tuple[float, float] | None:
    """`[min, max]` eksen sınırlarını tuple olarak çözer."""
    if isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 2:
        a, b = raw_bounds[0], raw_bounds[1]
        if a is not None and b is not None:
            fa, fb = float(a), float(b)
            if math.isfinite(fa) and math.isfinite(fb):
                return (min(fa, fb), max(fa, fb))
    return None


def _handle_export(body: Mapping[str, Any]) -> tuple[bytes, str, str]:
    """`POST /api/export` uç noktasını yürütür ve `(bytes, content_type, filename)` döndürür."""
    analysis_id = str(body.get("analysis_id") or "")
    entry = _get_cache_entry(analysis_id)
    sheet_name, bundle = _resolve_session_sheet(entry, body.get("sheet_name"))

    export_type = str(body.get("export_type") or "png").strip().lower()
    figure_kind = str(body.get("figure_kind") or "multi_spectrum_and_diff").strip()
    xlim = _parse_axis_bounds(body.get("xlim"))
    ylim = _parse_axis_bounds(body.get("ylim"))

    df_raw: pd.DataFrame = bundle["df_raw"]
    df_masked: pd.DataFrame = bundle["df_masked"]
    df_proc: pd.DataFrame = bundle["df_proc"]
    profile: AnalizProfili = entry["profile"]
    cols = [str(c) for c in df_proc.columns]

    col_a = str(body.get("col_a") or bundle.get("default_a") or cols[0])
    if col_a not in cols:
        col_a = cols[0]
    col_b = str(body.get("col_b") or bundle.get("default_b") or (cols[1] if len(cols) >= 2 else cols[0]))
    if col_b not in cols:
        col_b = cols[1] if len(cols) >= 2 else cols[0]

    visible_cols = body.get("visible_cols")
    if not visible_cols:
        visible_cols = cols
    else:
        visible_cols = [str(c) for c in visible_cols if str(c) in cols]
        if not visible_cols:
            visible_cols = [col_a, col_b]

    raw_metrics = body.get("selected_metrics") or profile.secili_metrikler or ["SAM"]
    selected_metrics = list(normalize_selected_metrics(raw_metrics))

    safe_sheet = re.sub(r"[^a-zA-Z0-9_-]+", "_", sheet_name).strip("_") or "analiz"

    if export_type in {"png", "pdf"}:
        if figure_kind == "multi_spectrum_and_diff":
            show_raw = bool(body.get("show_raw", False))
            overlay_raw = bool(body.get("overlay_raw", False))
            src_df = df_raw if show_raw else df_proc
            wv = src_df.index.to_numpy(dtype=np.float64)
            m_res = compute_selected_metrics(
                src_df[col_a].to_numpy(dtype=np.float64),
                src_df[col_b].to_numpy(dtype=np.float64),
                wavelengths=wv,
                band_range=xlim,
                selected_metrics=selected_metrics,
            )
            summary_map: dict[str, Any] = {}
            if "SAM" in selected_metrics:
                summary_map["SAM"] = m_res.get("sam_deg")
            if "MdAD" in selected_metrics:
                summary_map["MdAD"] = m_res.get("medyan_mutlak_fark")
            if "SID" in selected_metrics:
                summary_map["SID"] = m_res.get("sid")
            if "SCM" in selected_metrics:
                summary_map["SCM"] = m_res.get("scm")

            fig_payload: dict[str, Any] = {
                "curves": {
                    "wavelengths": wv.tolist(),
                    "raw_series": {c: df_raw[c].to_numpy(dtype=np.float64) for c in cols},
                    "series": {c: df_proc[c].to_numpy(dtype=np.float64) for c in cols},
                    "col_a": col_a,
                    "col_b": col_b,
                    "visible_cols": visible_cols,
                    "labels": bundle["labels"],
                    "excluded_ranges_nm": [[float(a), float(b)] for a, b in profile.dislanan_araliklar_nm],
                },
                "show_raw": show_raw,
                "overlay_raw": overlay_raw,
                "selected_metrics_summary": summary_map,
                "valid_band_count": int(m_res["gecerli_bant_sayisi"]),
                "wavelength_unit": "nm",
            }
        elif figure_kind == "heatmap":
            hm_metric = str(body.get("heatmap_metric") or selected_metrics[0])
            matrices: Mapping[str, pd.DataFrame] = bundle["matrices"]
            if hm_metric not in matrices and matrices:
                hm_metric = next(iter(matrices.keys()))
            if hm_metric not in matrices:
                raise ValueError("Isı haritası dışa aktarımı için uygun matris bulunamadı.")
            fig_payload = {
                "matrix": matrices[hm_metric],
                "metric_label": METRIC_DISPLAY_LABELS.get(hm_metric, hm_metric),
            }
        elif figure_kind == "splice_three_way":
            sample_col = str(body.get("sample_col") or bundle.get("default_sample") or col_a)
            if sample_col not in cols:
                sample_col = col_a
            preview = build_three_way_splice_preview(
                df_masked,
                pair_cols=(col_a, col_b),
                sample_col=sample_col,
                junction_nm=profile.junction_nm,
                deadband=profile.splice_esigi,
            )
            fig_payload = {
                "junction_nm": preview["junction_nm"],
                "sample_col": sample_col,
                "sample_label": bundle["labels"].get(sample_col, sample_col),
                "curves": preview["curves"],
            }
        elif figure_kind == "satellite_preview":
            sensor_id = str(body.get("sensor_id") or "sentinel2_msi")
            custom_csv = str(body.get("custom_sensor_csv") or "").strip()
            custom_sensor = parse_custom_sensor_csv(custom_csv) if (sensor_id == "custom_csv" or custom_csv) else None
            sat_res = preview_satellite_impact(
                df_raw=df_masked,
                df_corr=None,
                sensor_id=sensor_id,
                custom_sensor=custom_sensor,
                col_a=col_a,
                col_b=col_b,
                junction_nm=profile.junction_nm,
                splice_mode=profile.splice_modu,
                deadband=profile.splice_esigi,
            )
            from src.preprocess import apply_configurable_splice_df

            df_corr_sat, _ = apply_configurable_splice_df(
                df_masked,
                mode=profile.splice_modu,
                junction_nm=profile.junction_nm,
                deadband=profile.splice_esigi,
            )
            fig_payload = {
                "band_table": sat_res["band_table"],
                "sensor_name": sat_res["sensor_name"],
                "col_a": col_a,
                "junction_nm": profile.junction_nm,
                "df_raw": df_masked,
                "df_corr": df_corr_sat,
            }
        else:
            raise ValueError(f"Desteklenmeyen figure_kind: {figure_kind}")

        data = export_figure_png_or_pdf(
            figure_kind=figure_kind,
            payload=fig_payload,
            fmt=export_type,
            xlim=xlim,
            ylim=ylim,
        )
        mime = "image/png" if export_type == "png" else "application/pdf"
        fname = f"spektral_{safe_sheet}_{figure_kind}.{export_type}"
        return data, mime, fname

    if export_type in {"xlsx", "csv", "zip"}:
        data = export_analysis_excel_and_csv(
            tables=bundle["tables"],
            df_raw=df_raw,
            df_proc=df_proc,
            col_a=col_a,
            col_b=col_b,
            profile=profile,
            splice_val_df=bundle.get("splice_val_df"),
            fmt=export_type,
        )
        mime_map = {
            "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "csv": "text/csv; charset=utf-8",
            "zip": "application/zip",
        }
        fname = f"spektral_analiz_{safe_sheet}.{export_type}"
        return data, mime_map[export_type], fname

    if export_type == "html":
        wv = df_proc.index.to_numpy(dtype=np.float64)
        html_payload = {
            "wavelengths": wv.tolist(),
            "raw_series": _serialize_curves_frame(df_raw),
            "proc_series": _serialize_curves_frame(df_proc),
            "labels": bundle["labels"],
            "excluded_ranges_nm": [[float(a), float(b)] for a, b in profile.dislanan_araliklar_nm],
            "selected_metrics": selected_metrics,
            "col_a": col_a,
            "col_b": col_b,
            "pair_table": bundle["full_df"],
            "regional_table": bundle["regional_df"],
            "matrices": _serialize_matrices_with_keys(bundle["matrices"], bundle["col_keys_by_label"]),
            "splice_summary": bundle.get("splice_val_df"),
            "metadata": {
                "title": f"Spektral Benzerlik Analizi — {sheet_name}",
                "profile_name": profile.profil_adi,
                "device": f"{profile.cihaz_profili.marka} {profile.cihaz_profili.model}".strip(),
                "splice_mode": profile.splice_modu,
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            },
        }
        data = export_interactive_html(html_payload)
        return data, "text/html; charset=utf-8", f"spektral_etkilesimli_{safe_sheet}.html"

    raise ValueError(f"Desteklenmeyen export_type: '{export_type}'.")


class SpectralWebRequestHandler(BaseHTTPRequestHandler):
    """Yerel spektral analiz REST API ve statik dosya istek işleyicisi."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        """Sunucu günlüklerini sessiz/temiz tutar."""
        return

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: int, payload: Any) -> None:
        safe = _json_safe(payload)
        raw = json.dumps(safe, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(status, raw, "application/json; charset=utf-8")

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message, "status": status})

    def _read_json_body(self) -> dict[str, Any]:
        length_hdr = self.headers.get("Content-Length")
        if not length_hdr:
            return {}
        try:
            length = int(length_hdr)
        except ValueError as exc:
            raise ValueError("Geçersiz Content-Length başlığı.") from exc
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Geçersiz JSON gövdesi: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON gövdesi bir nesne (object) olmalıdır.")
        return parsed

    def _serve_static_file(self, file_path: Path) -> None:
        static_resolved = STATIC_DIR.resolve()
        resolved = file_path.resolve()
        if not resolved.is_relative_to(static_resolved) or not resolved.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "İstenen statik dosya bulunamadı.")
            return
        ext = resolved.suffix.lower()
        mime = _STATIC_MIME_TYPES.get(ext) or mimetypes.guess_type(str(resolved))[0] or "application/octet-stream"
        self._send_bytes(HTTPStatus.OK, resolved.read_bytes(), mime)

    def do_GET(self) -> None:
        """GET isteklerini statik arayüz ve salt okunur API uç noktalarına yönlendirir."""
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)

        try:
            if path in {"/", "/index.html"}:
                self._serve_static_file(STATIC_DIR / "index.html")
                return

            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                if not rel or "\\" in rel or rel.startswith("/"):
                    self._send_error_json(HTTPStatus.FORBIDDEN, "Geçersiz statik dosya yolu.")
                    return
                self._serve_static_file(STATIC_DIR / rel)
                return

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
                return

            if path == "/api/profiles":
                summaries = list_saved_profiles(PROFILES_DIR)
                full_profiles: dict[str, Any] = {}
                for item in summaries:
                    fname = item["filename"]
                    try:
                        prof = load_profile_json(PROFILES_DIR / fname)
                        full_profiles[fname] = prof.to_dict()
                    except Exception:
                        continue
                self._send_json(
                    HTTPStatus.OK,
                    {"summaries": summaries, "profiles": full_profiles},
                )
                return

            if path == "/api/sensors":
                self._send_json(HTTPStatus.OK, {"sensors": list_builtin_sensors()})
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Bilinmeyen GET uç noktası: {path}")
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_POST(self) -> None:
        """POST API uç noktalarını yürütür."""
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)

        try:
            body = self._read_json_body()

            if path == "/api/profiles/save":
                profile = AnalizProfili.from_dict(body)
                slug = _slugify_profile_name(profile.profil_adi)
                filename = f"{slug}.json"
                saved_path = save_profile_json(profile, PROFILES_DIR / filename)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "filename": filename,
                        "path": str(saved_path),
                        "profile": profile.to_dict(),
                        "summaries": list_saved_profiles(PROFILES_DIR),
                    },
                )
                return

            if path == "/api/olive/run":
                self._send_json(HTTPStatus.OK, _handle_olive_run(body))
                return

            if path == "/api/inspect":
                self._send_json(HTTPStatus.OK, _handle_inspect(body))
                return

            if path == "/api/analyze":
                self._send_json(HTTPStatus.OK, _handle_analyze(body))
                return

            if path == "/api/subrange":
                self._send_json(HTTPStatus.OK, _handle_subrange(body))
                return

            if path == "/api/splice-preview":
                self._send_json(HTTPStatus.OK, _handle_splice_preview(body))
                return

            if path == "/api/satellite-preview":
                self._send_json(HTTPStatus.OK, _handle_satellite_preview(body))
                return

            if path == "/api/export":
                data, mime, fname = _handle_export(body)
                ascii_name = normalize_turkish_chars(fname).replace('"', "")
                self._send_bytes(
                    HTTPStatus.OK,
                    data,
                    mime,
                    extra_headers={
                        "Content-Disposition": f'attachment; filename="{ascii_name}"'
                    },
                )
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Bilinmeyen POST uç noktası: {path}")
        except KeyError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except FileNotFoundError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except (ValueError, TypeError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Yerel spektral analiz HTTP sunucusunu oluşturur."""
    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, int(port)), SpectralWebRequestHandler)


def launch_web_app(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Yerel web sunucusunu başlatır ve isteğe bağlı olarak varsayılan tarayıcıyı açar."""
    server = create_server(host=host, port=port)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    print(f"Zeytin ve Genel Spektral Benzerlik Analizi Web Arayüzü çalışıyor: {url}")
    print("Durdurmak için Ctrl+C tuşlarına basın.")

    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu kapatılıyor...")
    finally:
        server.server_close()


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Spektral Benzerlik Analizi yerel web sunucusu"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Dinlenecek IP adresi")
    parser.add_argument("--port", type=int, default=8765, help="Dinlenecek port")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Başlangıçta tarayıcıyı otomatik açma",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    cli_args = _parse_cli_args()
    launch_web_app(
        host=cli_args.host,
        port=cli_args.port,
        open_browser=not cli_args.no_browser,
    )
