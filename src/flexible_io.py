"""Esnek tablosal spektral veri inceleme, yükleme ve örnekleme özetleme modülü."""

from __future__ import annotations

import csv
import io
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import openpyxl
import pandas as pd

from src.io_utils import (
    WATER_VAPOR_RANGES,
    normalize_column_name,
    normalize_turkish_chars,
    parse_sample_column,
)
from src.models import OlcumOturumu, SpektrumKaydi

_EXCEL_EXTENSIONS: frozenset[str] = frozenset({".xlsx", ".xlsm", ".xls"})
_NA_TOKENS: frozenset[str] = frozenset({"", "na", "n/a", "nan", "null", "none", "-"})
_COMMA_DECIMAL_RE = re.compile(r"^[+-]?\d+,\d+(?:[eE][+-]?\d+)?$")

_WV_EXACT_NAMES: frozenset[str] = frozenset(
    {"wv", "wavelength", "dalgaboyu", "dalga_boyu", "lambda", "nm", "um"}
)
_WV_TOKEN_NAMES: frozenset[str] = frozenset(
    {"wv", "wavelength", "dalgaboyu", "lambda", "wavelengthnm", "wavelengthum"}
)


def _infer_filename(file_path_or_bytes: str | Path | bytes, filename: str) -> str:
    """Giriş kaynağından dosya adını belirler."""
    if filename:
        return filename
    if isinstance(file_path_or_bytes, (str, Path)):
        return Path(file_path_or_bytes).name
    return ""


def _is_excel_source(
    file_path_or_bytes: str | Path | bytes,
    filename: str,
) -> bool:
    """Dosya uzantısı veya ikili imzaya göre Excel kaynağı olup olmadığını belirler."""
    ext = Path(filename).suffix.lower() if filename else ""
    if ext in _EXCEL_EXTENSIONS:
        return True
    if ext in {".csv", ".tsv", ".txt"}:
        return False
    if isinstance(file_path_or_bytes, (bytes, bytearray, memoryview)):
        raw = bytes(file_path_or_bytes[:4])
        return raw == b"PK\x03\x04"
    return False


def _decode_text_bytes(raw_bytes: bytes) -> str:
    """Metin baytlarını UTF-8 veya Türkçe uyumlu kodlamalarla çözer."""
    for encoding in ("utf-8-sig", "utf-8", "cp1254", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1", errors="replace")


def _is_numeric_token(token: str) -> bool:
    """Tek bir metin parçasının (ondalık virgül dahil) sonlu sayıya dönüşüp dönüşmediğini kontrol eder."""
    s = token.strip()
    if not s:
        return False
    if _COMMA_DECIMAL_RE.match(s):
        s = s.replace(",", ".")
    try:
        val = float(s)
    except ValueError:
        return False
    return math.isfinite(val)


def _split_text_line(line: str, delim: str) -> list[str]:
    """Metin satırını belirtilen ayırıcıya göre parçalara ayırır."""
    if delim == r"\s+":
        return [tok.strip() for tok in line.strip().split() if tok.strip()]
    try:
        parsed = next(csv.reader([line], delimiter=delim))
    except csv.Error:
        parsed = line.split(delim)
    return [tok.strip() for tok in parsed]


def _detect_text_table_region(
    raw_lines: list[str],
) -> tuple[str, int, bool, int] | None:
    """Metin satırlarında başlık/preamble sonrası sayısal spektrum bloğunu algılar.

    Dönüş: `(ayirici, baslangic_satir_indeksi, baslik_var_mi, sutun_sayisi)` veya `None`.
    """
    non_empty: list[tuple[int, str]] = [
        (idx, ln.strip()) for idx, ln in enumerate(raw_lines) if ln.strip()
    ]
    if len(non_empty) < 3:
        return None

    scan_limit = min(len(non_empty), 1000)
    candidates: tuple[str, ...] = ("\t", ";", ",", r"\s+")

    for delim in candidates:
        tokenized: list[tuple[int, list[str], bool]] = []
        for idx, text_line in non_empty[:scan_limit]:
            tokens = _split_text_line(text_line, delim)
            is_num_row = len(tokens) >= 2 and all(_is_numeric_token(tok) for tok in tokens)
            tokenized.append((idx, tokens, is_num_row))

        run_start = -1
        run_ncols = 0
        for pos, (_, tokens, is_num_row) in enumerate(tokenized):
            if is_num_row:
                if run_start == -1 or len(tokens) != run_ncols:
                    run_start = pos
                    run_ncols = len(tokens)
                run_len = pos - run_start + 1
                if run_len >= 3:
                    orig_start = tokenized[run_start][0]
                    # 1. En baştan beri sayısal ise başlıksız dosya
                    if run_start == 0:
                        return delim, orig_start, False, run_ncols

                    # 2. Normal tablo olup ilk satırlarda NA içeren veri olup olmadığını kontrol et
                    first_orig, first_tokens, _ = tokenized[0]
                    if (
                        len(first_tokens) == run_ncols
                        and any(not _is_numeric_token(t) for t in first_tokens)
                        and all(
                            len(tokenized[k][1]) == run_ncols
                            for k in range(1, run_start)
                        )
                    ):
                        return delim, first_orig, True, run_ncols

                    # 3. Sayısal bloğun hemen üstündeki satır başlık mı?
                    prev_orig = orig_start - 1
                    if prev_orig >= 0 and raw_lines[prev_orig].strip():
                        prev_tokens = _split_text_line(raw_lines[prev_orig].strip(), delim)
                        if len(prev_tokens) == run_ncols and any(
                            not _is_numeric_token(t) for t in prev_tokens
                        ):
                            return delim, prev_orig, True, run_ncols

                    # 4. Preamble sonrası başlıksız sayısal blok
                    return delim, orig_start, False, run_ncols
            else:
                run_start = -1
                run_ncols = 0

    return None


def _find_excel_header_row(preview_raw: pd.DataFrame) -> int | None:
    """Excel sayfasının ilk 12 satırında gerçek başlık satırının indeksini arar."""
    max_scan = min(12, len(preview_raw))
    if max_scan == 0:
        return None

    # 1. Aşama: Açık WV / Wavelength / Dalga Boyu başlığı ara
    for r in range(max_scan):
        cells = [
            str(v).strip()
            for v in preview_raw.iloc[r].tolist()
            if pd.notna(v) and str(v).strip()
        ]
        if len(cells) < 2:
            continue
        for cell in cells:
            ascii_low = normalize_turkish_chars(cell).lower().strip()
            compact = re.sub(r"[\s_\-\(\)\[\]\/]+", "", ascii_low)
            tokens = set(re.split(r"[\s_\-\(\)\[\]\/]+", ascii_low))
            if (
                compact in _WV_EXACT_NAMES
                or (tokens & _WV_TOKEN_NAMES)
                or "dalgaboyu" in compact
                or "wavelength" in compact
            ):
                return r

    # 2. Aşama: Sayısal bloğun hemen üstündeki başlık satırını ara
    is_num_rows: list[bool] = []
    for r in range(len(preview_raw)):
        non_empty = [
            v for v in preview_raw.iloc[r].tolist() if pd.notna(v) and str(v).strip() != ""
        ]
        if len(non_empty) < 2:
            is_num_rows.append(False)
            continue
        num_ok = 0
        for v in non_empty:
            if isinstance(v, (int, float, np.integer, np.floating)):
                if math.isfinite(float(v)):
                    num_ok += 1
            elif isinstance(v, str) and _is_numeric_token(v):
                num_ok += 1
        is_num_rows.append(num_ok == len(non_empty))

    for r in range(1, min(max_scan + 1, len(is_num_rows) - 1)):
        if is_num_rows[r] and is_num_rows[r + 1]:
            above_cells = [
                v for v in preview_raw.iloc[r - 1].tolist() if pd.notna(v) and str(v).strip() != ""
            ]
            if len(above_cells) >= 2 and any(
                not (
                    (isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v)))
                    or (isinstance(v, str) and _is_numeric_token(v))
                )
                for v in above_cells
            ):
                return r - 1

    return None


def _detect_text_separator(text: str, filename: str = "") -> str:
    """CSV/TSV/TXT içeriğinden ayırıcıyı otomatik algılar (ondalık virgülü korur)."""
    lines = [line for line in text.splitlines() if line.strip()][:25]
    if not lines:
        return ","

    ext = Path(filename).suffix.lower() if filename else ""
    candidates: tuple[str, ...] = ("\t", ";", ",") if ext == ".tsv" else ("\t", ";", ",")

    for delim in candidates:
        counts: list[int] = []
        for line in lines:
            try:
                parsed = next(csv.reader([line], delimiter=delim))
            except csv.Error:
                parsed = line.split(delim)
            counts.append(len(parsed))
        if not counts:
            continue
        first_count = counts[0]
        if first_count >= 2:
            consistent = sum(1 for c in counts if c == first_count)
            if consistent / len(counts) >= 0.8:
                return delim

    ws_counts = [len(line.split()) for line in lines]
    if ws_counts and ws_counts[0] >= 2:
        consistent_ws = sum(1 for c in ws_counts if c == ws_counts[0])
        if consistent_ws / len(ws_counts) >= 0.8:
            return r"\s+"

    return ","


def _deduplicate_columns(columns: Sequence[Any]) -> list[str]:
    """Sütun adlarını metne çevirir, kırpar ve olası çakışmaları benzersizleştirir."""
    seen: dict[str, int] = {}
    result: list[str] = []
    for idx, raw_col in enumerate(columns):
        base = str(raw_col).strip() if raw_col is not None else ""
        if not base or base.lower() == "nan":
            base = f"Sutun_{idx + 1}"
        count = seen.get(base, 0) + 1
        seen[base] = count
        if count == 1:
            result.append(base)
        else:
            candidate = f"{base}_{count}"
            while candidate in seen:
                count += 1
                candidate = f"{base}_{count}"
            seen[candidate] = 1
            result.append(candidate)
    return result


def _read_tabular_source(
    file_path_or_bytes: str | Path | bytes,
    filename: str = "",
    sheet_name: str | None = None,
) -> tuple[pd.DataFrame, str, str, list[str], str]:
    """Excel veya metin tablosunu okur; `(df, file_type, effective_filename, sheet_names, selected_sheet)` döner."""
    effective_name = _infer_filename(file_path_or_bytes, filename)
    is_bytes = isinstance(file_path_or_bytes, (bytes, bytearray, memoryview))

    if not is_bytes:
        path = Path(file_path_or_bytes)
        if not path.is_file():
            raise FileNotFoundError(f"Tablo dosyası bulunamadı: {path}")
        raw_bytes: bytes | None = None
    else:
        path = None
        raw_bytes = bytes(file_path_or_bytes)

    if _is_excel_source(file_path_or_bytes, effective_name):
        ext = Path(effective_name).suffix.lower() or ".xlsx"
        file_type = ext.lstrip(".")
        wb = None
        try:
            wb_source: Any = io.BytesIO(raw_bytes) if raw_bytes is not None else path
            wb = openpyxl.load_workbook(wb_source, read_only=True, data_only=True)
            sheet_names = list(wb.sheetnames)
            active_title = wb.active.title if wb.active is not None else ""
        except Exception as exc:
            raise ValueError(
                f"Excel dosyası openpyxl ile okunamadı ('{effective_name or path}'): {exc}"
            ) from exc
        finally:
            if wb is not None:
                wb.close()

        if not sheet_names:
            raise ValueError("Excel dosyasında okunabilir bir çalışma sayfası bulunamadı.")

        if sheet_name is not None and sheet_name != "":
            if sheet_name not in sheet_names:
                raise ValueError(
                    f"Belirtilen sekme bulunamadı: '{sheet_name}'. "
                    f"Mevcut sekmeler: {sheet_names}"
                )
            selected_sheet = sheet_name
        else:
            selected_sheet = active_title if active_title in sheet_names else sheet_names[0]

        pd_source: Any = io.BytesIO(raw_bytes) if raw_bytes is not None else path
        df = pd.read_excel(pd_source, sheet_name=selected_sheet, engine="openpyxl")

        raw_cols = list(df.columns)
        unnamed_count = sum(
            1 for c in raw_cols if str(c).strip().startswith("Unnamed:") or not str(c).strip()
        )
        mostly_unnamed = len(raw_cols) > 0 and (unnamed_count / len(raw_cols)) >= 0.5
        has_any_numeric = any(_is_numeric_column(df[col])[0] for col in raw_cols)
        if mostly_unnamed or not has_any_numeric:
            preview_source: Any = io.BytesIO(raw_bytes) if raw_bytes is not None else path
            preview_raw = pd.read_excel(
                preview_source,
                sheet_name=selected_sheet,
                header=None,
                nrows=20,
                engine="openpyxl",
            )
            header_row_idx = _find_excel_header_row(preview_raw)
            if header_row_idx is not None and header_row_idx > 0:
                re_source: Any = io.BytesIO(raw_bytes) if raw_bytes is not None else path
                df = pd.read_excel(
                    re_source,
                    sheet_name=selected_sheet,
                    header=header_row_idx,
                    engine="openpyxl",
                )

        df.columns = _deduplicate_columns(df.columns)
        return df, file_type, effective_name, sheet_names, selected_sheet

    # Metin tabanlı tablo (.csv, .tsv, .txt)
    if raw_bytes is None:
        assert path is not None
        raw_bytes = path.read_bytes()

    text = _decode_text_bytes(raw_bytes)
    if not text.strip():
        raise ValueError("Yüklenen metin dosyası boş.")

    raw_lines = text.splitlines()
    detected_region = _detect_text_table_region(raw_lines)
    if detected_region is not None:
        sep, start_idx, has_header, ncols = detected_region
        sliced_text = "\n".join(raw_lines[start_idx:])
    else:
        sep = _detect_text_separator(text, effective_name)
        has_header = True
        ncols = 0
        sliced_text = text

    ext = Path(effective_name).suffix.lower()
    if ext in {".csv", ".tsv", ".txt"}:
        file_type = ext.lstrip(".")
    elif sep == "\t":
        file_type = "tsv"
    else:
        file_type = "csv"

    read_kwargs: dict[str, Any] = {
        "sep": sep,
        "dtype": str,
        "keep_default_na": False,
        "header": 0 if has_header else None,
    }
    if sep == r"\s+":
        read_kwargs["engine"] = "python"

    df = pd.read_csv(io.StringIO(sliced_text), **read_kwargs)
    if not has_header and ncols >= 2 and len(df.columns) == ncols:
        if ncols == 2:
            stem = Path(effective_name).stem.strip() if effective_name else ""
            assigned_cols = ["WV", stem or "Spektrum_1"]
        else:
            assigned_cols = ["WV", *[f"Spektrum_{i}" for i in range(1, ncols)]]
        df.columns = _deduplicate_columns(assigned_cols)
    else:
        df.columns = _deduplicate_columns(df.columns)
    return df, file_type, effective_name, [], ""


def _parse_numeric_series(series: pd.Series) -> tuple[pd.Series, int, int]:
    """Seriyi ondalık virgül desteğiyle sayısal seriye dönüştürür.

    Dönüş: `(sayisal_seri, gecerli_sayi_adedi, bos_olmayan_girdi_adedi)`.
    """
    if pd.api.types.is_bool_dtype(series):
        empty = pd.Series(np.nan, index=series.index, dtype=np.float64)
        return empty, 0, int(series.notna().sum())

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce").astype(np.float64)
        finite_count = int(np.isfinite(numeric.to_numpy()).sum())
        return numeric, finite_count, int(series.notna().sum())

    as_str = series.astype(str).str.strip()
    non_empty_mask = (~series.isna()) & (~as_str.str.lower().isin(_NA_TOKENS))
    non_empty_count = int(non_empty_mask.sum())
    if non_empty_count == 0:
        empty = pd.Series(np.nan, index=series.index, dtype=np.float64)
        return empty, 0, 0

    cleaned = as_str.where(non_empty_mask, other="")
    std_num = pd.to_numeric(cleaned.replace("", np.nan), errors="coerce").astype(np.float64)
    std_valid = int(np.isfinite(std_num.to_numpy()).sum())

    comma_converted = cleaned.map(
        lambda val: val.replace(",", ".") if _COMMA_DECIMAL_RE.match(val) else val
    )
    comma_num = pd.to_numeric(comma_converted.replace("", np.nan), errors="coerce").astype(
        np.float64
    )
    comma_valid = int(np.isfinite(comma_num.to_numpy()).sum())

    if comma_valid > std_valid:
        return comma_num, comma_valid, non_empty_count
    return std_num, std_valid, non_empty_count


def _is_numeric_column(series: pd.Series) -> tuple[bool, pd.Series]:
    """Sütunun sayısal veri sütunu olup olmadığını değerlendirir."""
    numeric, valid_count, non_empty_count = _parse_numeric_series(series)
    if valid_count == 0 or non_empty_count == 0:
        return False, numeric
    is_num = (valid_count / non_empty_count) >= 0.8
    return is_num, numeric


def _is_strictly_monotonic(values: np.ndarray) -> bool:
    """Sonlu değerlerin kesin artan veya kesin azalan olup olmadığını döndürür."""
    finite = values[np.isfinite(values)]
    if finite.size < 3:
        return False
    diffs = np.diff(finite)
    return bool(np.all(diffs > 0) or np.all(diffs < 0))


def _suggest_wv_column(
    columns: Sequence[str],
    numeric_map: Mapping[str, tuple[bool, pd.Series]],
) -> str:
    """Dalga boyu sütunu için en uygun sütun adını önerir."""
    # 1. Aşama: Tam isim eşleşmesi (sayısal olma öncelikli)
    for col in columns:
        is_num, _ = numeric_map[col]
        if not is_num:
            continue
        ascii_low = normalize_turkish_chars(col).lower().strip()
        underscored = re.sub(r"\s+", "_", ascii_low)
        compact = re.sub(r"[\s_\-\(\)\[\]\/]+", "", ascii_low)
        if underscored in _WV_EXACT_NAMES or compact in _WV_EXACT_NAMES:
            return col

    # 2. Aşama: Parçacık / ön ek eşleşmesi (ör. "Wavelength (nm)", "Dalga Boyu [nm]")
    for col in columns:
        is_num, _ = numeric_map[col]
        if not is_num:
            continue
        ascii_low = normalize_turkish_chars(col).lower().strip()
        tokens = set(re.split(r"[\s_\-\(\)\[\]\/]+", ascii_low))
        compact = re.sub(r"[\s_\-\(\)\[\]\/]+", "", ascii_low)
        if (
            tokens & _WV_TOKEN_NAMES
            or "dalgaboyu" in compact
            or "wavelength" in compact
            or ascii_low.startswith("wv_")
            or ascii_low.startswith("wv ")
        ):
            return col

    # 3. Aşama: İlk kesin monoton sayısal sütun
    for col in columns:
        is_num, series = numeric_map[col]
        if is_num and _is_strictly_monotonic(series.to_numpy()):
            return col

    return ""


def _json_safe_value(value: Any) -> Any:
    """Hücre değerini JSON serileştirilebilir Python temel türüne dönüştürür."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        return value
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)


def _compute_wv_stats(wv_series: pd.Series | None) -> tuple[float | None, float | None, float | None, int]:
    """Dalga boyu değerlerinden min, max, medyan adım ve bant sayısını hesaplar."""
    if wv_series is None:
        return None, None, None, 0
    vals = wv_series.to_numpy(dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None, None, None, 0
    sorted_vals = np.sort(vals)
    wv_min = float(sorted_vals[0])
    wv_max = float(sorted_vals[-1])
    step: float | None = None
    if sorted_vals.size >= 2:
        diffs = np.diff(sorted_vals)
        pos_diffs = diffs[diffs > 0]
        if pos_diffs.size > 0:
            step = float(np.round(np.median(pos_diffs), 6))
    return wv_min, wv_max, step, int(vals.size)


def inspect_tabular_file(
    file_path_or_bytes: str | Path | bytes,
    filename: str = "",
    sheet_name: str | None = None,
) -> dict[str, Any]:
    """Tablosal spektral dosyayı inceler; sütun önerileri, önizleme ve ölçek tahmini döner."""
    df, file_type, effective_name, sheet_names, selected_sheet = _read_tabular_source(
        file_path_or_bytes=file_path_or_bytes,
        filename=filename,
        sheet_name=sheet_name,
    )

    columns = list(df.columns)
    numeric_map: dict[str, tuple[bool, pd.Series]] = {
        col: _is_numeric_column(df[col]) for col in columns
    }

    suggested_wv = _suggest_wv_column(columns, numeric_map)
    suggested_spectra = [
        col for col in columns if col != suggested_wv and numeric_map[col][0]
    ]

    wv_series = numeric_map[suggested_wv][1] if suggested_wv else None
    wv_min, wv_max, step, wv_band_count = _compute_wv_stats(wv_series)
    band_count = wv_band_count if wv_band_count > 0 else int(len(df))

    suggested_wv_unit = "um" if (wv_max is not None and wv_max <= 3.0) else "nm"

    max_reflectance: float | None = None
    for col in suggested_spectra:
        vals = numeric_map[col][1].to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        if finite.size > 0:
            col_max = float(np.max(finite))
            if max_reflectance is None or col_max > max_reflectance:
                max_reflectance = col_max
    suggested_reflectance_scale = (
        "yuzde" if (max_reflectance is not None and max_reflectance > 1.5) else "oran"
    )

    preview_df = df.head(15)
    preview_rows: list[dict[str, Any]] = [
        {str(col): _json_safe_value(row[col]) for col in columns}
        for _, row in preview_df.iterrows()
    ]

    can_compare = len(suggested_spectra) >= 2
    if len(suggested_spectra) == 1:
        single_spectrum_hint = (
            "Bu dosyada 1 spektrum bulundu. Karşılaştırma için ikinci bir spektrum dosyası daha ekleyebilirsiniz."
        )
    elif len(suggested_spectra) == 0:
        single_spectrum_hint = (
            "Bu dosyada karşılaştırılabilir sayısal spektrum bulunamadı. Karşılaştırma için en az 2 spektrum gereklidir."
        )
    else:
        single_spectrum_hint = ""

    return {
        "filename": effective_name,
        "file_type": file_type,
        "sheet_names": sheet_names,
        "selected_sheet": selected_sheet,
        "columns": columns,
        "preview_rows": preview_rows,
        "suggested_wv_column": suggested_wv,
        "suggested_spectrum_columns": suggested_spectra,
        "detected_wv_min": wv_min,
        "detected_wv_max": wv_max,
        "detected_step_nm": step,
        "band_count": band_count,
        "suggested_wv_unit": suggested_wv_unit,
        "suggested_reflectance_scale": suggested_reflectance_scale,
        "can_compare": can_compare,
        "single_spectrum_hint": single_spectrum_hint,
        "source_files_count": 1,
        "source_files": [effective_name],
    }


def _clean_metadata_mapping(raw_meta: Mapping[str, Any]) -> dict[str, Any]:
    """DataFrame satırı veya sözlükten gelen metaverideki NaN değerleri temizler."""
    cleaned: dict[str, Any] = {}
    for key, value in raw_meta.items():
        key_str = str(key).strip()
        if not key_str:
            continue
        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass
        cleaned[key_str] = value
    return cleaned


def _build_metadata_lookup(
    metadata_df: pd.DataFrame | None,
    metadata_records: Sequence[Mapping[str, Any]] | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Metaveri kayıtlarını tam eşleşme ve normalize eşleşme sözlüklerine indeksler."""
    exact_lookup: dict[str, dict[str, Any]] = {}
    norm_lookup: dict[str, dict[str, Any]] = {}

    entries: list[Mapping[str, Any]] = []
    if metadata_df is not None and not metadata_df.empty:
        entries.extend(metadata_df.to_dict(orient="records"))
    if metadata_records:
        entries.extend(metadata_records)

    for raw_entry in entries:
        cleaned = _clean_metadata_mapping(raw_entry)
        if not cleaned:
            continue
        for id_key in ("kaynak_sutun", "spektrum_id"):
            raw_id = cleaned.get(id_key)
            if raw_id is not None and str(raw_id).strip():
                id_str = str(raw_id).strip()
                exact_lookup.setdefault(id_str, cleaned)
                norm_lookup.setdefault(normalize_column_name(id_str), cleaned)

    return exact_lookup, norm_lookup


def _build_spectrum_record(
    col_name: str,
    exact_lookup: Mapping[str, dict[str, Any]],
    norm_lookup: Mapping[str, dict[str, Any]],
    zeytin_sutun_ayristir: bool,
) -> SpektrumKaydi:
    """Bir spektrum sütunu için 3. seviye `SpektrumKaydi` oluşturur."""
    meta = exact_lookup.get(col_name) or norm_lookup.get(normalize_column_name(col_name))
    if meta is not None:
        merged = dict(meta)
        merged.setdefault("kaynak_sutun", col_name)
        if not str(merged.get("kaynak_sutun", "")).strip():
            merged["kaynak_sutun"] = col_name
        if not str(merged.get("spektrum_id", "")).strip():
            merged["spektrum_id"] = col_name
        if not str(merged.get("etiket", "")).strip():
            merged["etiket"] = str(merged["spektrum_id"])
        record = SpektrumKaydi.from_dict(merged)
    else:
        record = SpektrumKaydi(
            spektrum_id=col_name,
            kaynak_sutun=col_name,
            etiket=col_name,
        )

    if zeytin_sutun_ayristir:
        try:
            parsed = parse_sample_column(col_name)
        except ValueError:
            parsed = None
        if parsed is not None:
            if not record.tur_cesit:
                record.tur_cesit = parsed.cultivar_label
            if not record.lokasyon_bahce_parsel:
                record.lokasyon_bahce_parsel = parsed.location_label
            if not record.fenolojik_donem:
                record.fenolojik_donem = parsed.period_label
            if record.etiket == col_name or record.etiket == record.spektrum_id:
                record.etiket = f"{parsed.location_cultivar_label} ({parsed.period_label})"

    return record


def load_flexible_spectral_dataset(
    file_path_or_bytes: str | Path | bytes,
    filename: str = "",
    sheet_name: str | None = None,
    wv_column: str | None = None,
    spectrum_columns: Sequence[str] | None = None,
    wv_unit: str = "nm",
    reflectance_scale: str = "oran",
    excluded_ranges_nm: Sequence[tuple[float, float]] = (),
    metadata_df: pd.DataFrame | None = None,
    metadata_records: Sequence[Mapping[str, Any]] | None = None,
    zeytin_sutun_ayristir: bool = False,
    min_spectra: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, list[SpektrumKaydi], dict[str, Any]]:
    """Esnek tablosal spektral veriyi yükler, birim/ölçek dönüştürür ve maskeler."""
    if wv_unit not in {"nm", "um"}:
        raise ValueError(f"Desteklenmeyen dalga boyu birimi: '{wv_unit}' ('nm' veya 'um' olmalı).")
    if reflectance_scale not in {"oran", "yuzde"}:
        raise ValueError(
            f"Desteklenmeyen yansıtım ölçeği: '{reflectance_scale}' ('oran' veya 'yuzde' olmalı)."
        )

    raw_table, file_type, effective_name, sheet_names, selected_sheet = _read_tabular_source(
        file_path_or_bytes=file_path_or_bytes,
        filename=filename,
        sheet_name=sheet_name,
    )

    columns = list(raw_table.columns)
    numeric_map: dict[str, tuple[bool, pd.Series]] = {
        col: _is_numeric_column(raw_table[col]) for col in columns
    }

    selected_wv_col = wv_column if (wv_column is not None and wv_column != "") else _suggest_wv_column(
        columns, numeric_map
    )
    if not selected_wv_col or selected_wv_col not in raw_table.columns:
        raise ValueError(
            f"Geçerli dalga boyu sütunu bulunamadı: '{selected_wv_col}'. "
            f"Mevcut sütunlar: {columns}"
        )

    if spectrum_columns is None:
        selected_spec_cols = [
            col for col in columns if col != selected_wv_col and numeric_map[col][0]
        ]
    else:
        selected_spec_cols = []
        seen_cols: set[str] = set()
        for col in spectrum_columns:
            if col not in raw_table.columns:
                raise ValueError(f"Seçilen spektrum sütunu tabloda bulunamadı: '{col}'.")
            if col == selected_wv_col:
                raise ValueError(f"Dalga boyu sütunu spektrum olarak seçilemez: '{col}'.")
            if col not in seen_cols:
                seen_cols.add(col)
                selected_spec_cols.append(col)

    if len(selected_spec_cols) < min_spectra:
        raise ValueError(
            f"En az {min_spectra} spektrum sütunu gereklidir, seçilen: {len(selected_spec_cols)}."
        )

    wv_numeric, wv_valid_count, _ = _parse_numeric_series(raw_table[selected_wv_col])
    if wv_valid_count == 0:
        raise ValueError(f"Dalga boyu sütununda ('{selected_wv_col}') sayısal değer bulunamadı.")

    valid_wv_mask = np.isfinite(wv_numeric.to_numpy(dtype=np.float64))
    wv_values = wv_numeric.to_numpy(dtype=np.float64)[valid_wv_mask]
    if wv_unit == "um":
        wv_values = np.round(wv_values * 1000.0, 6)

    spec_data: dict[str, np.ndarray] = {}
    for col in selected_spec_cols:
        parsed_col, _, _ = _parse_numeric_series(raw_table[col])
        arr = parsed_col.to_numpy(dtype=np.float64)[valid_wv_mask]
        if reflectance_scale == "yuzde":
            arr = arr / 100.0
        spec_data[col] = arr

    df_raw = pd.DataFrame(spec_data, index=pd.Index(wv_values, name="WV", dtype=np.float64))
    df_raw = df_raw.sort_index(kind="mergesort")
    df_raw.index.name = "WV"

    deduplicated_wv_count = 0
    if df_raw.index.has_duplicates:
        pre_dedup_len = len(df_raw)
        df_raw = df_raw.groupby(level=0, sort=True).mean()
        df_raw.index.name = "WV"
        deduplicated_wv_count = int(pre_dedup_len - len(df_raw))

    df_masked = df_raw.copy()
    wv_sorted = df_masked.index.to_numpy(dtype=np.float64)
    excluded_mask = np.zeros(wv_sorted.shape, dtype=bool)
    for start_nm, end_nm in excluded_ranges_nm:
        low = float(min(start_nm, end_nm))
        high = float(max(start_nm, end_nm))
        excluded_mask |= (wv_sorted >= low) & (wv_sorted <= high)

    if np.any(excluded_mask):
        df_masked.iloc[excluded_mask, :] = np.nan

    valid_bands_per_col = {col: int(df_masked[col].notna().sum()) for col in selected_spec_cols}
    if valid_bands_per_col and all(v < 2 for v in valid_bands_per_col.values()):
        raise ValueError(
            "Seçilen dışlanan bant aralıkları tüm geçerli dalga boylarını maskeledi (0 geçerli bant kaldı). "
            "Lütfen dışlanan bant aralıklarını ve dalga boyu birimini kontrol edin."
        )

    exact_lookup, norm_lookup = _build_metadata_lookup(metadata_df, metadata_records)
    records = [
        _build_spectrum_record(
            col_name=col,
            exact_lookup=exact_lookup,
            norm_lookup=norm_lookup,
            zeytin_sutun_ayristir=zeytin_sutun_ayristir,
        )
        for col in selected_spec_cols
    ]

    wv_min_nm, wv_max_nm, step_nm, total_bands = _compute_wv_stats(
        pd.Series(wv_sorted, dtype=np.float64)
    )
    info_dict: dict[str, Any] = {
        "filename": effective_name,
        "file_type": file_type,
        "sheet_names": sheet_names,
        "selected_sheet": selected_sheet,
        "wv_column": selected_wv_col,
        "spectrum_columns": selected_spec_cols,
        "total_bands": total_bands,
        "valid_bands_per_col": valid_bands_per_col,
        "excluded_band_count": int(excluded_mask.sum()),
        "deduplicated_wv_count": deduplicated_wv_count,
        "wv_min_nm": wv_min_nm,
        "wv_max_nm": wv_max_nm,
        "step_nm": step_nm,
        "original_wv_unit": wv_unit,
        "original_reflectance_scale": reflectance_scale,
        "water_vapor_default_ranges": list(WATER_VAPOR_RANGES),
    }

    return df_raw, df_masked, records, info_dict


def _resolve_multifile_column_names(
    file_cols: Sequence[str],
    filename: str,
    used_names: set[str],
) -> list[str]:
    """Çoklu dosya birleştirmede tek-spektrum dosya adı veya çakışma ön eki ile sütun adlarını benzersizleştirir."""
    stem = Path(filename).stem.strip() if filename else ""
    resolved: list[str] = []

    if len(file_cols) == 1:
        base = stem or str(file_cols[0]).strip() or "Spektrum"
        candidate = base
        suffix = 2
        while candidate in used_names:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_names.add(candidate)
        resolved.append(candidate)
        return resolved

    for col in file_cols:
        base = str(col).strip() or "Spektrum"
        if base in used_names:
            prefixed = f"{stem}__{base}" if stem else base
            candidate = prefixed
            suffix = 2
            while candidate in used_names:
                candidate = f"{prefixed}_{suffix}"
                suffix += 1
        else:
            candidate = base
        used_names.add(candidate)
        resolved.append(candidate)
    return resolved


def _extract_file_entry(
    entry: Mapping[str, Any],
    index: int,
    default_sheet_name: str | None = None,
) -> tuple[str | Path | bytes, str, str | None, str | None]:
    """Çoklu dosya listesindeki bir öğeden kaynak, dosya adı, sekme ve WV sütunu bilgilerini çıkarır."""
    raw_bytes = entry.get("bytes")
    path_val = entry.get("path")
    fname = str(
        entry.get("filename")
        or (Path(path_val).name if path_val else "")
        or f"dosya_{index + 1}.txt"
    )
    entry_sheet = entry.get("sheet_name")
    if entry_sheet in (None, ""):
        entry_sheet = default_sheet_name
    entry_wv_col = entry.get("wv_column") or None

    if raw_bytes is not None:
        source: str | Path | bytes = bytes(raw_bytes)
    elif path_val is not None:
        source = path_val
    else:
        raise ValueError(f"Dosya kaynağı ('bytes' veya 'path') eksik: '{fname}'.")

    return source, fname, entry_sheet, entry_wv_col


def inspect_multiple_tabular_files(
    files: Sequence[Mapping[str, Any]],
    sheet_name: str | None = None,
) -> dict[str, Any]:
    """Birden fazla tablosal spektral dosyayı hizalayarak tek inceleme şemasında birleştirir."""
    if not files:
        raise ValueError("İncelenecek en az bir dosya sağlanmalıdır.")

    frames: list[pd.DataFrame] = []
    filenames: list[str] = []
    used_names: set[str] = set()

    for idx, entry in enumerate(files):
        source, fname, entry_sheet, entry_wv_col = _extract_file_entry(
            entry, idx, default_sheet_name=sheet_name
        )
        df_file_raw, _, _, _ = load_flexible_spectral_dataset(
            file_path_or_bytes=source,
            filename=fname,
            sheet_name=entry_sheet,
            wv_column=entry_wv_col,
            wv_unit="nm",
            reflectance_scale="oran",
            excluded_ranges_nm=(),
            min_spectra=1,
        )
        new_cols = _resolve_multifile_column_names(
            list(df_file_raw.columns), fname, used_names
        )
        df_renamed = df_file_raw.copy()
        df_renamed.columns = new_cols
        frames.append(df_renamed)
        filenames.append(fname)

    merged_df = pd.concat(frames, axis=1, join="outer").sort_index(kind="mergesort")
    merged_df.index.name = "WV"
    if merged_df.index.has_duplicates:
        merged_df = merged_df.groupby(level=0, sort=True).mean()
        merged_df.index.name = "WV"

    spec_cols = [str(c) for c in merged_df.columns]
    columns = ["WV", *spec_cols]

    wv_vals = merged_df.index.to_numpy(dtype=np.float64)
    wv_min, wv_max, step, _ = _compute_wv_stats(pd.Series(wv_vals, dtype=np.float64))
    band_count = int(len(merged_df))

    suggested_wv_unit = "um" if (wv_max is not None and wv_max <= 3.0) else "nm"

    max_reflectance: float | None = None
    for col in spec_cols:
        vals = merged_df[col].to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        if finite.size > 0:
            col_max = float(np.max(finite))
            if max_reflectance is None or col_max > max_reflectance:
                max_reflectance = col_max
    suggested_reflectance_scale = (
        "yuzde" if (max_reflectance is not None and max_reflectance > 1.5) else "oran"
    )

    preview_spec_cols = spec_cols[:25]
    preview_truncated_cols = max(0, len(spec_cols) - len(preview_spec_cols))
    preview_df = merged_df[preview_spec_cols].head(15)
    preview_rows: list[dict[str, Any]] = []
    for wv_idx, row in preview_df.iterrows():
        row_dict: dict[str, Any] = {"WV": _json_safe_value(wv_idx)}
        for col in preview_spec_cols:
            row_dict[col] = _json_safe_value(row[col])
        preview_rows.append(row_dict)

    can_compare = len(spec_cols) >= 2
    if len(spec_cols) == 1:
        single_spectrum_hint = (
            "Bu dosyada 1 spektrum bulundu. Karşılaştırma için ikinci bir spektrum dosyası daha ekleyebilirsiniz."
        )
    elif len(spec_cols) == 0:
        single_spectrum_hint = (
            "Dosyalarda karşılaştırılabilir sayısal spektrum bulunamadı. Karşılaştırma için en az 2 spektrum gereklidir."
        )
    else:
        single_spectrum_hint = ""

    return {
        "filename": ", ".join(filenames),
        "file_type": "multi",
        "sheet_names": [],
        "selected_sheet": "",
        "columns": columns,
        "preview_rows": preview_rows,
        "preview_truncated_cols": preview_truncated_cols,
        "suggested_wv_column": "WV",
        "suggested_spectrum_columns": spec_cols,
        "detected_wv_min": wv_min,
        "detected_wv_max": wv_max,
        "detected_step_nm": step,
        "band_count": band_count,
        "suggested_wv_unit": suggested_wv_unit,
        "suggested_reflectance_scale": suggested_reflectance_scale,
        "can_compare": can_compare,
        "single_spectrum_hint": single_spectrum_hint,
        "source_files_count": len(files),
        "source_files": filenames,
    }


def load_multiple_spectral_files(
    files: Sequence[Mapping[str, Any]],
    wv_unit: str = "nm",
    reflectance_scale: str = "oran",
    spectrum_columns: Sequence[str] | None = None,
    excluded_ranges_nm: Sequence[tuple[float, float]] = (),
    metadata_records: Sequence[Mapping[str, Any]] | None = None,
    zeytin_sutun_ayristir: bool = False,
    min_spectra: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, list[SpektrumKaydi], dict[str, Any]]:
    """Birden fazla spektral dosyayı yükler, `WV` üzerinde hizalar, maskeler ve kayıtları döndürür."""
    if not files:
        raise ValueError("Yüklenecek en az bir spektrum dosyası sağlanmalıdır.")
    if wv_unit not in {"nm", "um"}:
        raise ValueError(f"Desteklenmeyen dalga boyu birimi: '{wv_unit}' ('nm' veya 'um' olmalı).")
    if reflectance_scale not in {"oran", "yuzde"}:
        raise ValueError(
            f"Desteklenmeyen yansıtım ölçeği: '{reflectance_scale}' ('oran' veya 'yuzde' olmalı)."
        )

    frames: list[pd.DataFrame] = []
    filenames: list[str] = []
    used_names: set[str] = set()
    total_dedup_count = 0

    for idx, entry in enumerate(files):
        source, fname, entry_sheet, entry_wv_col = _extract_file_entry(entry, idx)
        df_file_raw, _, _, file_info = load_flexible_spectral_dataset(
            file_path_or_bytes=source,
            filename=fname,
            sheet_name=entry_sheet,
            wv_column=entry_wv_col,
            wv_unit=wv_unit,
            reflectance_scale=reflectance_scale,
            excluded_ranges_nm=(),
            min_spectra=1,
        )
        new_cols = _resolve_multifile_column_names(
            list(df_file_raw.columns), fname, used_names
        )
        df_renamed = df_file_raw.copy()
        df_renamed.columns = new_cols
        frames.append(df_renamed)
        filenames.append(fname)
        total_dedup_count += int(file_info.get("deduplicated_wv_count", 0))

    df_raw = pd.concat(frames, axis=1, join="outer").sort_index(kind="mergesort")
    df_raw.index.name = "WV"
    if df_raw.index.has_duplicates:
        pre_len = len(df_raw)
        df_raw = df_raw.groupby(level=0, sort=True).mean()
        df_raw.index.name = "WV"
        total_dedup_count += int(pre_len - len(df_raw))

    if spectrum_columns is None:
        selected_spec_cols = [str(c) for c in df_raw.columns]
    else:
        selected_spec_cols = []
        seen_cols: set[str] = set()
        for col in spectrum_columns:
            col_str = str(col)
            if col_str not in df_raw.columns:
                raise ValueError(
                    f"Seçilen spektrum sütunu birleştirilmiş tabloda bulunamadı: '{col_str}'. "
                    f"Mevcut sütunlar: {list(df_raw.columns)}"
                )
            if col_str not in seen_cols:
                seen_cols.add(col_str)
                selected_spec_cols.append(col_str)
        df_raw = df_raw[selected_spec_cols]

    if len(selected_spec_cols) < min_spectra:
        raise ValueError(
            f"En az {min_spectra} spektrum sütunu gereklidir, seçilen: {len(selected_spec_cols)}."
        )

    df_masked = df_raw.copy()
    wv_sorted = df_masked.index.to_numpy(dtype=np.float64)
    excluded_mask = np.zeros(wv_sorted.shape, dtype=bool)
    for start_nm, end_nm in excluded_ranges_nm:
        low = float(min(start_nm, end_nm))
        high = float(max(start_nm, end_nm))
        excluded_mask |= (wv_sorted >= low) & (wv_sorted <= high)

    if np.any(excluded_mask):
        df_masked.iloc[excluded_mask, :] = np.nan

    valid_bands_per_col = {col: int(df_masked[col].notna().sum()) for col in selected_spec_cols}
    if valid_bands_per_col and all(v < 2 for v in valid_bands_per_col.values()):
        raise ValueError(
            "Seçilen dışlanan bant aralıkları tüm geçerli dalga boylarını maskeledi (0 geçerli bant kaldı). "
            "Lütfen dışlanan bant aralıklarını ve dalga boyu birimini kontrol edin."
        )
    insufficient_cols = [col for col, count in valid_bands_per_col.items() if count < 2]
    if insufficient_cols:
        raise ValueError(
            f"Şu spektrum sütunlarında maskeleme sonrası yeterli geçerli bant (< 2) kalmadı: {insufficient_cols}. "
            "Lütfen dışlanan bant aralıklarını ve dalga boyu birimini kontrol edin."
        )

    exact_lookup, norm_lookup = _build_metadata_lookup(None, metadata_records)
    records = [
        _build_spectrum_record(
            col_name=col,
            exact_lookup=exact_lookup,
            norm_lookup=norm_lookup,
            zeytin_sutun_ayristir=zeytin_sutun_ayristir,
        )
        for col in selected_spec_cols
    ]

    wv_min_nm, wv_max_nm, step_nm, total_bands = _compute_wv_stats(
        pd.Series(wv_sorted, dtype=np.float64)
    )
    info_dict: dict[str, Any] = {
        "filename": ", ".join(filenames),
        "file_type": "multi",
        "sheet_names": [],
        "selected_sheet": "",
        "wv_column": "WV",
        "spectrum_columns": selected_spec_cols,
        "total_bands": total_bands,
        "valid_bands_per_col": valid_bands_per_col,
        "excluded_band_count": int(excluded_mask.sum()),
        "deduplicated_wv_count": total_dedup_count,
        "wv_min_nm": wv_min_nm,
        "wv_max_nm": wv_max_nm,
        "step_nm": step_nm,
        "original_wv_unit": wv_unit,
        "original_reflectance_scale": reflectance_scale,
        "water_vapor_default_ranges": list(WATER_VAPOR_RANGES),
        "source_files_count": len(files),
        "source_files": filenames,
    }

    return df_raw, df_masked, records, info_dict


def summarize_sampling_and_sessions(
    records: Sequence[SpektrumKaydi],
    sessions: Sequence[OlcumOturumu] = (),
) -> dict[str, Any]:
    """Örnekleme yapısını, oturum-çeşit dengesini ve olası metodolojik uyarıları özetler."""
    locations = sorted(
        {r.lokasyon_bahce_parsel.strip() for r in records if r.lokasyon_bahce_parsel.strip()}
    )
    trees = sorted({r.agac_id.strip() for r in records if r.agac_id.strip()})
    cultivars = sorted({r.tur_cesit.strip() for r in records if r.tur_cesit.strip()})
    record_sessions = sorted({r.oturum_id.strip() for r in records if r.oturum_id.strip()})
    declared_sessions = sorted({s.oturum_id.strip() for s in sessions if s.oturum_id.strip()})
    all_sessions = sorted(set(record_sessions) | set(declared_sessions))

    total_spectra = len(records)
    n_locations = len(locations)
    n_trees = len(trees)
    n_cultivars = len(cultivars)
    n_sessions = len(all_sessions)

    spectra_per_tree: dict[str, int] = {}
    for rec in records:
        tree_key = rec.agac_id.strip()
        if tree_key:
            spectra_per_tree[tree_key] = spectra_per_tree.get(tree_key, 0) + 1

    distinct_repeat_keys = {
        (
            rec.lokasyon_bahce_parsel.strip(),
            rec.tur_cesit.strip(),
            rec.agac_id.strip(),
            rec.tekrar_no.strip(),
        )
        for rec in records
        if rec.tekrar_no.strip()
    }
    if distinct_repeat_keys:
        n_repeats = len(distinct_repeat_keys)
    elif spectra_per_tree:
        n_repeats = sum(max(0, count - 1) for count in spectra_per_tree.values())
    else:
        n_repeats = 0

    has_session_metadata = bool(record_sessions) or bool(declared_sessions)
    has_white_ref_metadata = any(bool(r.referans_id.strip()) for r in records) or any(
        bool(s.beyaz_referans_saatleri) or bool(s.beyaz_referans_idleri) for s in sessions
    )

    warnings: list[str] = []

    if not has_session_metadata or not has_white_ref_metadata:
        warnings.append("Sıçrama incelenebilir, oturumlar arası karşılaştırma sınırlı.")

    counts_summary = (
        f"{n_locations} bahçe/lokasyon, {n_trees} ağaç, {n_repeats} tekrar ({total_spectra} toplam spektrum)"
    )
    if total_spectra > 1 and n_trees == 1:
        warnings.append(
            f"Tek ağaçtan çoklu tekrar uyarısı ({counts_summary}): "
            f"Tüm ölçümler tek bir ağaca ('{trees[0]}') ait olduğu için sonuçlar "
            "ağaçlar arası biyolojik çeşitlilikten ziyade ağaç içi tekrarı temsil eder."
        )
    elif total_spectra > 1 and n_trees == 0:
        warnings.append(
            f"Ağaç kimliği eksik ({counts_summary}): "
            "Ağaç kimliği girilmediği için farklı ağaçlar ile aynı ağacın çoklu tekrarları ayırt edilemiyor."
        )
    elif n_trees >= 2 and n_locations <= 1 and total_spectra > n_trees:
        warnings.append(
            f"Örnekleme özeti ({counts_summary}): "
            "Birden fazla ağaç ve tekrar ölçülmüştür; ancak tüm ölçümler tek bahçe/lokasyon grubunda görünmektedir."
        )

    cultivar_to_sessions: dict[str, set[str]] = {c: set() for c in cultivars}
    session_to_cultivars: dict[str, set[str]] = {s: set() for s in all_sessions}
    session_cultivar_matrix: dict[str, dict[str, int]] = {s: {} for s in all_sessions}

    for rec in records:
        cult = rec.tur_cesit.strip()
        sess = rec.oturum_id.strip()
        if cult and sess:
            cultivar_to_sessions.setdefault(cult, set()).add(sess)
            session_to_cultivars.setdefault(sess, set()).add(cult)
            session_cultivar_matrix.setdefault(sess, {})
            session_cultivar_matrix[sess][cult] = session_cultivar_matrix[sess].get(cult, 0) + 1

    if n_cultivars >= 2 and n_sessions >= 2:
        cultivar_single_session = any(len(ss) <= 1 for ss in cultivar_to_sessions.values())
        session_single_cultivar = any(len(cs) <= 1 for cs in session_to_cultivars.values())
        if cultivar_single_session or session_single_cultivar:
            warnings.append(
                "Uydu görüntülerinde çeşit ayrımı için her çeşidi mümkün olduğunca "
                "birden fazla oturumda ve her oturumda birden fazla çeşidi ölçün."
            )

    return {
        "total_spectra": total_spectra,
        "n_locations": n_locations,
        "n_trees": n_trees,
        "n_cultivars": n_cultivars,
        "n_sessions": n_sessions,
        "n_repeats": n_repeats,
        "locations": locations,
        "trees": trees,
        "cultivars": cultivars,
        "sessions": all_sessions,
        "spectra_per_tree": spectra_per_tree,
        "has_session_metadata": has_session_metadata,
        "has_white_ref_metadata": has_white_ref_metadata,
        "sampling_summary": counts_summary,
        "session_cultivar_matrix": session_cultivar_matrix,
        "warnings": warnings,
    }
