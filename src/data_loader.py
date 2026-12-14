"""
data_loader.py — Veri okuma, doğrulama ve temizleme katmanı.

Bu modül yapay zekadan ve arayüzden tamamen bağımsızdır: girdi olarak bir dosya
alır, çıktı olarak temiz bir DataFrame ve "ne temizlendi" raporu döndürür.
Böylece tek başına test edilebilir (bkz. en alttaki __main__ bloğu).

Terminalden test:  python -m src.data_loader [dosya_yolu]
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Union

import pandas as pd

# ---------------------------------------------------------------------------
# Sabitler (ayar değiştirmek için kodun içine dalmaya gerek kalmasın)
# ---------------------------------------------------------------------------
TEXT_COL = "yorum_metni"
RATING_COL = "puan"
DATE_COL = "tarih"
ID_COL = "yorum_id"

REQUIRED_COLUMNS = [TEXT_COL]
MIN_TEXT_LENGTH = 3       # "ok", "." gibi analiz edilemeyecek yorumlar elenir
MAX_TEXT_LENGTH = 1000    # Çok uzun yorumlar kırpılır (API maliyeti / token kontrolü)
RATING_RANGE = (1, 5)
MAX_ROWS = 2000           # Canlı demoda API kotasını korumak için üst sınır

# Kullanıcının dosyasındaki farklı sütun adlarını standart adlara eşler.
COLUMN_ALIASES = {
    TEXT_COL: ["yorum_metni", "yorum", "metin", "review", "review_text", "comment", "text"],
    RATING_COL: ["puan", "yildiz", "yıldız", "rating", "score", "stars"],
    DATE_COL: ["tarih", "date", "created_at", "yorum_tarihi"],
    "urun_adi": ["urun_adi", "ürün_adı", "urun", "ürün", "product", "product_name"],
    "urun_kategori": ["urun_kategori", "kategori", "category"],
    ID_COL: ["yorum_id", "id", "review_id"],
}

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
CSV_ENCODINGS = ["utf-8-sig", "cp1254", "latin-1"]  # cp1254 = Türkçe Windows

FileSource = Union[str, Path, BinaryIO]  # yol ya da Streamlit'in UploadedFile nesnesi


class DataValidationError(Exception):
    """Kullanıcıya gösterilebilecek, anlaşılır veri hataları için özel istisna."""


@dataclass
class CleaningReport:
    """Temizleme adımlarında kaç satırın neden elendiğini tutar (arayüzde gösterilecek)."""
    initial_rows: int = 0
    empty_text_removed: int = 0
    too_short_removed: int = 0
    duplicates_removed: int = 0
    invalid_ratings_nulled: int = 0
    truncated_texts: int = 0
    final_rows: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def total_removed(self) -> int:
        return self.initial_rows - self.final_rows

    def summary_lines(self) -> list[str]:
        return [
            f"Başlangıç satır sayısı      : {self.initial_rows}",
            f"Boş/eksik yorum (silindi)   : {self.empty_text_removed}",
            f"Çok kısa yorum (silindi)    : {self.too_short_removed}",
            f"Tekrarlı satır (silindi)    : {self.duplicates_removed}",
            f"Geçersiz puan (boşaltıldı)  : {self.invalid_ratings_nulled}",
            f"Kırpılan uzun yorum         : {self.truncated_texts}",
            f"Kalan satır sayısı          : {self.final_rows}",
        ]


# ---------------------------------------------------------------------------
# 1) OKUMA
# ---------------------------------------------------------------------------
def _get_filename(source: FileSource) -> str:
    """Yol veya yüklenen dosya nesnesinden dosya adını alır."""
    if isinstance(source, (str, Path)):
        return str(source)
    return getattr(source, "name", "")


def _read_csv(source: FileSource) -> pd.DataFrame:
    """CSV'yi farklı kodlamaları ve ayraçları (, ;) deneyerek okur."""
    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else source.read()

    last_error: Exception | None = None
    for encoding in CSV_ENCODINGS:
        try:
            # sep=None + engine="python": ayraç otomatik tespit edilir (Türkçe Excel ';' kullanır)
            return pd.read_csv(io.BytesIO(raw), encoding=encoding, sep=None, engine="python")
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            last_error = exc
    raise DataValidationError(f"CSV dosyası okunamadı: {last_error}")


def load_file(source: FileSource) -> pd.DataFrame:
    """CSV veya Excel dosyasını okuyup ham DataFrame döndürür."""
    filename = _get_filename(source)
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise DataValidationError(
            f"Desteklenmeyen dosya türü: '{extension or '?'}'. "
            f"Lütfen {', '.join(sorted(SUPPORTED_EXTENSIONS))} yükleyin."
        )

    try:
        if extension == ".csv":
            df = _read_csv(source)
        else:
            df = pd.read_excel(source)  # .xlsx için openpyxl motoru otomatik kullanılır
    except DataValidationError:
        raise
    except FileNotFoundError:
        raise DataValidationError(f"Dosya bulunamadı: {filename}")
    except Exception as exc:  # bozuk Excel vb. — uygulama çökmesin, anlaşılır mesaj versin
        raise DataValidationError(f"Dosya okunurken hata oluştu: {exc}") from exc

    if df.empty:
        raise DataValidationError("Dosya boş görünüyor.")
    return df


# ---------------------------------------------------------------------------
# 2) DOĞRULAMA
# ---------------------------------------------------------------------------
def _normalize_name(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Sütun adlarını küçük harfe çevirir ve bilinen takma adları standart ada eşler."""
    df = df.rename(columns=_normalize_name)
    rename_map = {}
    for standard, aliases in COLUMN_ALIASES.items():
        if standard in df.columns:
            continue
        for alias in aliases:
            if alias in df.columns and alias not in rename_map:
                rename_map[alias] = standard
                break
    return df.rename(columns=rename_map)


def validate_columns(df: pd.DataFrame) -> None:
    """Zorunlu sütunlar yoksa açıklayıcı bir hata fırlatır."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataValidationError(
            f"Zorunlu sütun eksik: {missing}. "
            f"Dosyadaki sütunlar: {list(df.columns)}. "
            f"Yorum sütunu şu adlardan biri olmalı: {COLUMN_ALIASES[TEXT_COL]}"
        )


# ---------------------------------------------------------------------------
# 3) TEMİZLEME
# ---------------------------------------------------------------------------
def _clean_text(value: object) -> object:
    """Baş/son boşlukları ve metin içindeki çoklu boşlukları temizler."""
    if pd.isna(value):
        return pd.NA
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text if text else pd.NA  # sadece boşluktan oluşan metin -> eksik


def clean_reviews(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Ham DataFrame'i temizler; temiz veri ile birlikte bir rapor döndürür."""
    report = CleaningReport(initial_rows=len(df))
    df = df.copy()  # Girdiyi yerinde değiştirmiyoruz (yan etkisiz fonksiyon)

    # 3.1 Metni normalize et, boş/eksik yorumları sil
    df[TEXT_COL] = df[TEXT_COL].map(_clean_text)
    before = len(df)
    df = df.dropna(subset=[TEXT_COL])
    report.empty_text_removed = before - len(df)

    # 3.2 Analiz edilemeyecek kadar kısa yorumları sil
    before = len(df)
    df = df[df[TEXT_COL].str.len() >= MIN_TEXT_LENGTH]
    report.too_short_removed = before - len(df)

    # 3.3 Tekrarlı satırları sil (ID farklı olsa bile içerik aynıysa tekrardır)
    subset = [c for c in df.columns if c != ID_COL]
    before = len(df)
    df = df.drop_duplicates(subset=subset, keep="first")
    report.duplicates_removed = before - len(df)

    # 3.4 Puan: sayıya çevir, aralık dışını boşalt (satırı SİLME — yorum hâlâ değerli)
    if RATING_COL in df.columns:
        original_present = df[RATING_COL].notna()
        ratings = pd.to_numeric(df[RATING_COL], errors="coerce")
        low, high = RATING_RANGE
        ratings = ratings.where(ratings.between(low, high))
        report.invalid_ratings_nulled = int((original_present & ratings.isna()).sum())
        df[RATING_COL] = ratings.round().astype("Int64")
        missing = int(df[RATING_COL].isna().sum())
        if missing:
            report.warnings.append(f"{missing} yorumun puanı yok; puan grafiklerine dahil edilmeyecek.")

    # 3.5 Tarih: okunamayan tarihler NaT olur
    if DATE_COL in df.columns:
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

    # 3.6 Çok uzun yorumları kırp
    too_long = df[TEXT_COL].str.len() > MAX_TEXT_LENGTH
    report.truncated_texts = int(too_long.sum())
    df.loc[too_long, TEXT_COL] = df.loc[too_long, TEXT_COL].str[:MAX_TEXT_LENGTH] + "…"

    # 3.7 Kimlik sütunu yoksa üret (AI sonuçlarını satırlara geri eşlemek için şart)
    if ID_COL not in df.columns:
        df.insert(0, ID_COL, [f"R{i:04d}" for i in range(1, len(df) + 1)])
    df[ID_COL] = df[ID_COL].astype(str)

    # 3.8 Satır sınırı
    if len(df) > MAX_ROWS:
        report.warnings.append(f"Dosyada {len(df)} yorum var; ilk {MAX_ROWS} tanesi analiz edilecek.")
        df = df.head(MAX_ROWS)

    if df.empty:
        raise DataValidationError("Temizlemeden sonra analiz edilecek yorum kalmadı.")

    df = df.reset_index(drop=True)
    report.final_rows = len(df)
    return df, report


# ---------------------------------------------------------------------------
# 4) TEK GİRİŞ NOKTASI (app.py yalnızca bunu çağıracak)
# ---------------------------------------------------------------------------
def load_and_clean(source: FileSource) -> tuple[pd.DataFrame, CleaningReport]:
    """Oku -> sütunları standartlaştır -> doğrula -> temizle."""
    df = load_file(source)
    df = standardize_columns(df)
    validate_columns(df)
    return clean_reviews(df)


# ---------------------------------------------------------------------------
# Terminalden bağımsız test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_reviews.csv"
    try:
        clean_df, rep = load_and_clean(path)
    except DataValidationError as err:
        print(f"❌ Veri hatası: {err}")
        sys.exit(1)

    print("✅ Temizleme raporu")
    print("\n".join("   " + line for line in rep.summary_lines()))
    for w in rep.warnings:
        print(f"⚠️  {w}")
    print("\nSütun tipleri:")
    print(clean_df.dtypes.to_string())
    print("\nİlk 5 satır:")
    print(clean_df.head().to_string())
