"""Veri okuma, sütun adı normalizasyonu, meta veri ayrıştırma ve dışa aktarım yardımcıları."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

EXPECTED_SHEETS: tuple[str, ...] = (
    "S1_Cesitler_Arasi",
    "S2_Mekansal_D2",
    "S2_Mekansal_D1",
    "S3_Zamansal",
)

WV_COLUMN = "WV"
EXPECTED_WV_MIN = 350
EXPECTED_WV_MAX = 2500
EXPECTED_TOTAL_BANDS = 2151
EXPECTED_WATER_VAPOR_NAN_COUNT = 418
EXPECTED_VALID_BAND_COUNT = 1733

WATER_VAPOR_RANGES: tuple[tuple[int, int], ...] = (
    (1350, 1460),
    (1790, 1960),
    (2365, 2500),
)

_TURKISH_TRANSLATION = str.maketrans(
    {
        "ı": "i",
        "ğ": "g",
        "ü": "u",
        "ş": "s",
        "ö": "o",
        "ç": "c",
        "İ": "I",
        "Ğ": "G",
        "Ü": "U",
        "Ş": "S",
        "Ö": "O",
        "Ç": "C",
    }
)

CULTIVAR_DISPLAY_NAMES: dict[str, str] = {
    "memecik": "Memecik",
    "gemlik": "Gemlik",
    "domat": "Domat",
    "edremit": "Edremit",
    "manzanilla": "Manzanilla",
    "yamalak": "Yamalak",
    "butko": "Butko",
    "erkence": "Erkence",
    "memeli": "Memeli",
    "cekiste": "Çekişte",
    "kilis_yaglik": "Kilis Yağlık",
    "nizip_yaglik": "Nizip Yağlık",
    "sari_ulak": "Sarı Ulak",
    "halhali": "Halhalı",
    "arbequina": "Arbequina",
    "ref": "Ref",
    "ozdes": "Özdeş",
    "olcekli": "Ölçekli",
    "gurultulu": "Gürültülü",
    "splice": "Splice",
    "kesisen": "Kesişen",
    "stresli": "Stresli",
    "toprak": "Toprak",
    "farkli": "Farklı",
}

LOCATION_DISPLAY_NAMES: dict[str, str] = {
    "enstitu": "Enstitü",
    "kemalpasa": "Kemalpaşa",
    "bozcaada": "Bozcaada",
    "geyikli": "Geyikli",
    "balikesir": "Balıkesir",
    "bursa": "Bursa",
}

PERIOD_DISPLAY_NAMES: dict[str, str] = {
    "d1": "Dönem I",
    "d2": "Dönem II",
}

_PERIOD_PATTERN = re.compile(r"^d([12])$")


@dataclass(frozen=True)
class SampleMeta:
    """Bir reflektans sütununa ait ayrıştırılmış meta veriler."""

    column: str
    location: str
    cultivar: str
    period: str
    location_label: str
    cultivar_label: str
    period_label: str

    @property
    def pair_key(self) -> str:
        """Lokasyon ve çeşidi birleştiren benzersiz anahtar."""
        return f"{self.location}_{self.cultivar}"

    @property
    def location_cultivar_label(self) -> str:
        """Yayın grafikleri için okunaklı 'Lokasyon - Çeşit' etiketi."""
        return f"{self.location_label} - {self.cultivar_label}"


def normalize_turkish_chars(text: str) -> str:
    """Metindeki Türkçe karakterleri ASCII karşılıklarına dönüştürür."""
    return str(text).strip().translate(_TURKISH_TRANSLATION)


def normalize_column_name(column_name: str) -> str:
    """Sütun adındaki Türkçe karakterleri ve boşlukları normalize eder.

    `WV` dalga boyu sütununu büyük harfle korur; reflektans sütunlarını
    küçük harfli, alt çizgi ayrılmış ASCII biçimine dönüştürür.
    """
    cleaned = normalize_turkish_chars(column_name)
    cleaned = re.sub(r"\s+", "_", cleaned)
    if cleaned.upper() == WV_COLUMN:
        return WV_COLUMN
    return cleaned.lower()


def format_cultivar_label(cultivar: str) -> str:
    """Normalize çeşit kodunu Türkçe yayın etiketine çevirir."""
    key = normalize_column_name(cultivar)
    return CULTIVAR_DISPLAY_NAMES.get(key, key.replace("_", " ").title())


def format_location_label(location: str) -> str:
    """Normalize lokasyon kodunu Türkçe yayın etiketine çevirir."""
    key = normalize_column_name(location)
    return LOCATION_DISPLAY_NAMES.get(key, key.replace("_", " ").title())


def format_period_label(period: str) -> str:
    """Dönem kodunu ('d1'/'d2') okunaklı etikete çevirir."""
    key = normalize_column_name(period)
    return PERIOD_DISPLAY_NAMES.get(key, key.upper())


def parse_sample_column(column_name: str) -> SampleMeta:
    """`{lokasyon}_{cesit}_d{1|2}` biçimindeki sütun adını ayrıştırır.

    Çok kelimeli çeşit adları (`kilis_yaglik`, `nizip_yaglik`, `sari_ulak` vb.)
    ortadaki tüm parçalar birleştirilerek desteklenir.
    """
    norm = normalize_column_name(column_name)
    parts = norm.split("_")
    if len(parts) < 3 or not _PERIOD_PATTERN.match(parts[-1]):
        raise ValueError(
            f"Geçersiz sütun adı biçimi: '{column_name}' "
            "(beklenen: '{{lokasyon}}_{{cesit}}_d{{1|2}}')."
        )
    location = parts[0]
    period = parts[-1]
    cultivar = "_".join(parts[1:-1])
    if not location or not cultivar:
        raise ValueError(f"Sütun adından lokasyon/çeşit ayrıştırılamadı: '{column_name}'.")
    return SampleMeta(
        column=norm,
        location=location,
        cultivar=cultivar,
        period=period,
        location_label=format_location_label(location),
        cultivar_label=format_cultivar_label(cultivar),
        period_label=format_period_label(period),
    )


def get_water_vapor_mask(wavelengths: np.ndarray | pd.Index) -> np.ndarray:
    """Atmosferik su buharı bantları için True olan boolean maskeyi döndürür."""
    wv = np.asarray(wavelengths, dtype=float)
    mask = np.zeros(wv.shape, dtype=bool)
    for start_nm, end_nm in WATER_VAPOR_RANGES:
        mask |= (wv >= start_nm) & (wv <= end_nm)
    return mask


def validate_spectral_dataframe(df: pd.DataFrame, sheet_name: str = "") -> None:
    """Yüklenen spektral DataFrame'in dalga boyu ekseni ve NaN yapısını doğrular."""
    prefix = f"[{sheet_name}] " if sheet_name else ""
    if df.index.name != WV_COLUMN:
        raise ValueError(f"{prefix}İndeks '{WV_COLUMN}' olmalıdır, bulunan: '{df.index.name}'.")

    wv = df.index.to_numpy()
    if len(wv) != EXPECTED_TOTAL_BANDS:
        raise ValueError(
            f"{prefix}Beklenen bant sayısı {EXPECTED_TOTAL_BANDS}, bulunan: {len(wv)}."
        )
    if int(wv[0]) != EXPECTED_WV_MIN or int(wv[-1]) != EXPECTED_WV_MAX:
        raise ValueError(
            f"{prefix}Dalga boyu aralığı {EXPECTED_WV_MIN}-{EXPECTED_WV_MAX} nm olmalıdır, "
            f"bulunan: {wv[0]}-{wv[-1]}."
        )
    if not np.all(np.diff(wv) == 1):
        raise ValueError(f"{prefix}Dalga boyu ekseni 1 nm adımlı ve artan olmalıdır.")

    wv_nan_mask = get_water_vapor_mask(wv)
    if int(wv_nan_mask.sum()) != EXPECTED_WATER_VAPOR_NAN_COUNT:
        raise ValueError(
            f"{prefix}Su buharı bandı sayısı {EXPECTED_WATER_VAPOR_NAN_COUNT} olmalıdır."
        )

    for col in df.columns:
        col_nan_mask = df[col].isna().to_numpy()
        if not np.array_equal(col_nan_mask, wv_nan_mask):
            raise ValueError(
                f"{prefix}'{col}' sütunundaki NaN maskesi beklenen 418 atmosferik su buharı "
                "bandıyla eşleşmiyor."
            )
        valid_vals = df[col].dropna().to_numpy()
        if len(valid_vals) != EXPECTED_VALID_BAND_COUNT:
            raise ValueError(
                f"{prefix}'{col}' sütununda geçerli bant sayısı {EXPECTED_VALID_BAND_COUNT} "
                f"olmalıdır, bulunan: {len(valid_vals)}."
            )
        if np.any(valid_vals < 0.0) or np.any(valid_vals > 1.5):
            raise ValueError(
                f"{prefix}'{col}' sütununda fiziksel aralık dışı reflektans değeri tespit edildi."
            )


def load_sheet_data(
    excel_path: str | Path,
    sheet_name: str,
    validate: bool = True,
) -> pd.DataFrame:
    """Belirtilen Excel sekmesini okur, sütunları normalize eder ve WV indeksler."""
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(f"Giriş Excel dosyası bulunamadı: {path}")

    raw_df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
    normalized_cols = [normalize_column_name(c) for c in raw_df.columns]
    if len(set(normalized_cols)) != len(normalized_cols):
        raise ValueError(f"[{sheet_name}] Normalizasyon sonrası yinelenen sütun adları oluştu.")
    raw_df.columns = normalized_cols

    if WV_COLUMN not in raw_df.columns:
        raise ValueError(f"[{sheet_name}] '{WV_COLUMN}' sütunu bulunamadı.")

    raw_df[WV_COLUMN] = pd.to_numeric(raw_df[WV_COLUMN], errors="raise").astype(int)
    df = raw_df.set_index(WV_COLUMN).sort_index()
    df.index.name = WV_COLUMN

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)

    if validate:
        validate_spectral_dataframe(df, sheet_name=sheet_name)

    return df


def load_all_sheets(
    excel_path: str | Path,
    sheets: Sequence[str] = EXPECTED_SHEETS,
    validate: bool = True,
) -> dict[str, pd.DataFrame]:
    """Dört senaryo sekmesini sözlük biçiminde yükler."""
    return {
        sheet: load_sheet_data(excel_path, sheet_name=sheet, validate=validate)
        for sheet in sheets
    }


def assert_no_nans(tables: Mapping[str, pd.DataFrame]) -> None:
    """Çıktı tablolarının hiçbirinde NaN bulunmadığını doğrular."""
    for name, df in tables.items():
        if df.isna().any().any():
            nan_cols = df.columns[df.isna().any()].tolist()
            raise ValueError(f"Çıktı tablosunda beklenmeyen NaN değeri bulundu: '{name}' -> {nan_cols}")


KNOWN_TABLE_CSV_NAMES: frozenset[str] = frozenset(
    {
        "Splice_Dogrulama.csv",
        "Ham_vs_Splice_SAM.csv",
        "Friedman_Ozet.csv",
        "S1_Ikili_Sonuclar.csv",
        "S1_Matris_SAM_Deg.csv",
        "S1_Matris_Medyan_Fark.csv",
        "S1_Matris_SID.csv",
        "S1_Matris_SCM.csv",
        "S1_Matris_CDF_KS.csv",
        "S1_Matris_p_fdr.csv",
        "S1_Matris_TOST_Sekil.csv",
        "S2_Mekansal_D2.csv",
        "S2_Mekansal_D1.csv",
        "S2_AltGrup_Ozet.csv",
        "S3_Zamansal.csv",
        "Alt_Bolge_Detay.csv",
        "Alt_Bolge_Ozet.csv",
    }
)


def _publish_table_files(staging_dir: Path, destinations: Sequence[Path]) -> None:
    """Yazımı tamamlanan tabloları yerleştirir, değiştirme hatasında eski dosyaları geri koyar."""
    backup_dir = staging_dir / "previous"
    backup_dir.mkdir()
    published: list[Path] = []
    try:
        for destination in destinations:
            if destination.is_file():
                copy2(destination, backup_dir / destination.name)
            (staging_dir / destination.name).replace(destination)
            published.append(destination)
    except OSError:
        for destination in reversed(published):
            backup = backup_dir / destination.name
            if backup.is_file():
                backup.replace(destination)
            else:
                destination.unlink()
        raise


def save_tables_excel_and_csv(
    tables: Mapping[str, pd.DataFrame],
    output_dir: str | Path,
    excel_filename: str = "tum_senaryolar_ozet.xlsx",
    matrix_sheets: Sequence[str] = (),
    managed_csv_names: Sequence[str] | None = None,
) -> tuple[Path, list[Path]]:
    """Tüm çıktı tablolarını tek bir çok sekmeli Excel dosyası ve ayrı CSV dosyaları olarak kaydeder.

    Yeni Excel ve CSV dosyaları hazırlandıktan sonra yerlerine alınır. Yalnızca
    başarılı yazımın ardından programın eski modda ürettiği bilinen CSV'ler temizlenir.
    """
    assert_no_nans(tables)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    managed_set = (
        KNOWN_TABLE_CSV_NAMES if managed_csv_names is None else frozenset(managed_csv_names)
    )

    excel_path = out_path / excel_filename
    matrix_set = set(matrix_sheets)
    csv_paths = [out_path / f"{sheet_name}.csv" for sheet_name in tables]

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    index_fill = PatternFill(start_color="E9EDF4", end_color="E9EDF4", fill_type="solid")
    index_font = Font(bold=True, size=10)

    with TemporaryDirectory(prefix=".tables-", dir=out_path) as staging:
        staging_dir = Path(staging)
        with pd.ExcelWriter(staging_dir / excel_path.name, engine="openpyxl") as writer:
            for (sheet_name, df), csv_path in zip(tables.items(), csv_paths):
                if len(sheet_name) > 31:
                    raise ValueError(f"Excel sekme adı 31 karakteri aşamaz: '{sheet_name}'")

                include_index = sheet_name in matrix_set or df.index.name is not None
                df.to_excel(writer, sheet_name=sheet_name, index=include_index)
                df.to_csv(staging_dir / csv_path.name, index=include_index, encoding="utf-8-sig")

                ws = writer.sheets[sheet_name]
                ws.freeze_panes = "B2" if include_index else "A2"

                # Başlık satırını biçimlendir
                for cell in ws[1]:
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = Alignment(horizontal="center", vertical="center")

                # Matris sekmelerinde satır etiketlerini vurgula
                if include_index:
                    for row_idx in range(2, ws.max_row + 1):
                        idx_cell = ws.cell(row=row_idx, column=1)
                        idx_cell.fill = index_fill
                        idx_cell.font = index_font

                # Sütun genişliklerini içeriğe göre ayarla
                for col_idx in range(1, ws.max_column + 1):
                    col_letter = get_column_letter(col_idx)
                    max_len = 0
                    for row_idx in range(1, min(ws.max_row, 200) + 1):
                        val = ws.cell(row=row_idx, column=col_idx).value
                        if val is None:
                            continue
                        text = f"{val:.6g}" if isinstance(val, float) else str(val)
                        max_len = max(max_len, len(text))
                    ws.column_dimensions[col_letter].width = min(max(max_len + 3, 10), 34)

        _publish_table_files(staging_dir, [excel_path, *csv_paths])

    current_csv_names = {path.name for path in csv_paths}
    for stale_name in managed_set - current_csv_names:
        stale_csv = out_path / stale_name
        if stale_csv.is_file():
            stale_csv.unlink()

    return excel_path, csv_paths
