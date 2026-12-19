"""
app.py — AI Product Insights: Streamlit arayüzü.

Bu dosya yalnızca "sunum katmanı"dır: veri okuma, yapay zeka ve grafik mantığı
src/ altındaki modüllerdedir. Burada sadece onları doğru sırayla çağırıp ekrana dizeriz.

Çalıştırma:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pandas as pd
import streamlit as st

from src.ai_analyzer import (STATUS_NOT_CACHED, STATUS_OK, AnalysisCache, AnalyzerError, analyze_reviews,
                             get_model_name)
from src.data_loader import DataValidationError, load_and_clean
from src.visualizer import (SENTIMENT_ORDER, compute_kpis, product_score_chart,
                            rating_sentiment_heatmap, sentiment_distribution_chart,
                            sentiment_trend_chart, topic_sentiment_chart)

SAMPLE_PATH = Path(__file__).parent / "data" / "sample_reviews.csv"

st.set_page_config(page_title="AI Product Insights", page_icon="📊", layout="wide")


# ---------------------------------------------------------------------------
# 1) VERİ YÜKLEME (önbellekli)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_cached(file_bytes: bytes, filename: str):
    """Aynı dosya için okuma/temizlemeyi her etkileşimde tekrarlamamak için önbellekli."""
    buffer = io.BytesIO(file_bytes)
    buffer.name = filename  # data_loader uzantıyı dosya adından okuyor
    return load_and_clean(buffer)


def get_source() -> tuple[bytes, str] | None:
    """Kenar çubuğundaki seçime göre (dosya içeriği, dosya adı) döndürür."""
    choice = st.sidebar.radio("Veri kaynağı", ["Örnek veri seti", "Kendi dosyamı yükleyeceğim"])
    if choice == "Örnek veri seti":
        return SAMPLE_PATH.read_bytes(), SAMPLE_PATH.name

    uploaded = st.sidebar.file_uploader("CSV veya Excel dosyası", type=["csv", "xlsx", "xls"],
                                        help="En az bir yorum sütunu içermeli (ör. 'yorum', 'review').")
    if uploaded is None:
        return None
    return uploaded.getvalue(), uploaded.name


def reset_if_source_changed(file_bytes: bytes, filename: str) -> None:
    """Kullanıcı farklı bir dosyaya geçerse eski analiz sonuçlarını temizle."""
    signature = hashlib.md5(file_bytes).hexdigest() + filename
    if st.session_state.get("source_signature") != signature:
        st.session_state["source_signature"] = signature
        st.session_state.pop("analyzed", None)
        st.session_state.pop("stats", None)


# ---------------------------------------------------------------------------
# 2) ANALİZ
# ---------------------------------------------------------------------------
def run_analysis(clean_df: pd.DataFrame, offline: bool) -> None:
    progress = st.progress(0.0, text="Analiz başlıyor...")

    def on_progress(done: int, total: int, message: str) -> None:
        progress.progress(min(done / max(total, 1), 1.0), text=message)

    try:
        analyzed, stats = analyze_reviews(clean_df, offline=offline, progress_callback=on_progress)
    except AnalyzerError as err:  # Yanlış anahtar, yanlış model adı vb.
        progress.empty()
        st.error(f"Yapay zeka analizi başlatılamadı: {err}")
        return
    except Exception as err:  # Beklenmeyen her şey: uygulama çökmesin
        progress.empty()
        st.error(f"Beklenmeyen bir hata oluştu: {err}")
        return

    progress.empty()
    st.session_state["analyzed"] = analyzed
    st.session_state["stats"] = stats


def show_analysis_status() -> None:
    stats = st.session_state["stats"]
    st.caption(f"✅ {stats.total} yorum · önbellekten {stats.cache_hits} · yeni analiz "
               f"{stats.analyzed_now} · {stats.api_calls} API isteği · {stats.elapsed_seconds} sn")
    if not stats.failed:
        return
    statuses = st.session_state["analyzed"]["analiz_durumu"]
    not_cached = int((statuses == STATUS_NOT_CACHED).sum())
    if not_cached:
        st.warning(f"Demo modu açık ve {not_cached} yorum önbellekte yok. Bu yorumları görmek için "
                   "demo modunu kapatıp **Analizi Başlat**'a basın (internet ve API anahtarı gerekir).")
    if stats.failed - not_cached:
        st.warning(f"{stats.failed - not_cached} yorum analiz edilemedi ve grafiklere dahil edilmedi. "
                   "**Analizi Başlat**'a tekrar basarsanız yalnızca bu yorumlar yeniden denenir "
                   "(diğerleri önbellekten gelir).")


# ---------------------------------------------------------------------------
# 3) FİLTRELER
# ---------------------------------------------------------------------------
def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Grafiklerin üstünde tek satırda filtreler; filtrelenmiş DataFrame döndürür."""
    data = df[df["analiz_durumu"] == STATUS_OK]
    cols = st.columns(3)

    if "urun_adi" in data.columns:
        products = sorted(data["urun_adi"].dropna().unique())
        selected = cols[0].multiselect("Ürün", products, placeholder="Tüm ürünler")
        if selected:
            data = data[data["urun_adi"].isin(selected)]

    topics = sorted(data["ana_konu"].dropna().unique())
    selected_topics = cols[1].multiselect("Konu", topics, placeholder="Tüm konular")
    if selected_topics:
        data = data[data["ana_konu"].isin(selected_topics)]

    if "tarih" in data.columns and data["tarih"].notna().any():
        min_d, max_d = data["tarih"].min().date(), data["tarih"].max().date()
        picked = cols[2].date_input("Tarih aralığı", value=(min_d, max_d),
                                    min_value=min_d, max_value=max_d, format="DD.MM.YYYY")
        # Kullanıcı sadece başlangıç tarihini seçmişse (tuple tek elemanlı) filtreleme yapma
        if isinstance(picked, tuple) and len(picked) == 2:
            start, end = pd.Timestamp(picked[0]), pd.Timestamp(picked[1])
            data = data[data["tarih"].between(start, end)]
    return data


# ---------------------------------------------------------------------------
# 4) SEKMELER
# ---------------------------------------------------------------------------
def render_kpis(data: pd.DataFrame) -> None:
    kpis = compute_kpis(data)
    if kpis["toplam_yorum"] == 0:
        st.info("Seçilen filtrelere uyan yorum yok.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Analiz edilen yorum", kpis["toplam_yorum"])
    c2.metric("Net Duygu Skoru", f"{kpis['net_duygu_skoru']:+.1f}",
              help="% Pozitif − % Negatif. −100 (hepsi olumsuz) ile +100 (hepsi olumlu) arası.")
    if "ortalama_puan" in kpis:
        c3.metric("Ortalama puan", f"{kpis['ortalama_puan']:.2f} / 5")
        c4.metric("YZ – yıldız uyumu", f"%{kpis['yildiz_yz_uyum_orani']:.0f}",
                  help="Yıldız puanından beklenen duygu (4-5 ★ Pozitif, 3 ★ Nötr, 1-2 ★ Negatif) "
                       "ile yapay zekanın tahmininin örtüştüğü yorumların oranı.")

    if "en_cok_sikayet_konusu" in kpis:
        st.markdown(f"🔴 **En çok şikâyet alan konu:** {kpis['en_cok_sikayet_konusu']} &nbsp;·&nbsp; "
                    f"Pozitif %{kpis['pozitif_oran']:.0f} · Nötr %{kpis['notr_oran']:.0f} · "
                    f"Negatif %{kpis['negatif_oran']:.0f}")


def show_chart(fig) -> None:
    # theme=None: Streamlit'in kendi teması bizim renk sistemimizi ezmesin
    st.plotly_chart(fig, theme=None, config={"displaylogo": False})


def render_overview_tab(df: pd.DataFrame) -> None:
    if not (df["analiz_durumu"] == STATUS_OK).any():
        st.info("Henüz başarıyla analiz edilmiş yorum yok; grafikler analizden sonra görünecek.")
        return
    data = apply_filters(df)
    render_kpis(data)
    if data.empty:
        return
    st.divider()

    left, right = st.columns(2)
    with left:
        show_chart(sentiment_distribution_chart(data))
        show_chart(product_score_chart(data))
    with right:
        show_chart(topic_sentiment_chart(data))
    show_chart(sentiment_trend_chart(data))
    show_chart(rating_sentiment_heatmap(data))


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Analiz")
    return buffer.getvalue()


def render_table_tab(df: pd.DataFrame) -> None:
    sentiments = st.multiselect("Duygu", SENTIMENT_ORDER, default=SENTIMENT_ORDER)
    search = st.text_input("Yorumlarda ara", placeholder="ör. kargo, pil, iade...")

    view = df[df["duygu"].isin(sentiments) | df["duygu"].isna()]
    if search:
        view = view[view["yorum_metni"].str.contains(search, case=False, na=False, regex=False)]

    st.caption(f"{len(view)} yorum gösteriliyor")
    st.dataframe(
        view,
        hide_index=True,
        column_config={
            "yorum_id": st.column_config.TextColumn("ID", width="small"),
            "tarih": st.column_config.DateColumn("Tarih", format="DD.MM.YYYY"),
            "urun_adi": "Ürün",
            "urun_kategori": "Kategori",
            "puan": st.column_config.NumberColumn("Puan", format="%d ★"),
            "yorum_metni": st.column_config.TextColumn("Yorum", width="large"),
            "duygu": "Duygu",
            "ana_konu": "Konu",
            "anahtar_ifade": "Anahtar ifade",
            "analiz_durumu": "Durum",
        },
    )

    c1, c2, _ = st.columns([1, 1, 3])
    c1.download_button("⬇️ CSV indir", view.to_csv(index=False).encode("utf-8-sig"),
                       file_name="analiz_sonuclari.csv", mime="text/csv")
    c2.download_button("⬇️ Excel indir", to_excel_bytes(view), file_name="analiz_sonuclari.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def render_cleaning_report(report) -> None:
    with st.expander(f"🧹 Veri temizleme raporu: {report.initial_rows} → {report.final_rows} satır"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Boş/eksik yorum", report.empty_text_removed)
        c2.metric("Çok kısa yorum", report.too_short_removed)
        c3.metric("Tekrarlı satır", report.duplicates_removed)
        c4.metric("Geçersiz puan", report.invalid_ratings_nulled)
        for warning in report.warnings:
            st.caption(f"⚠️ {warning}")


# ---------------------------------------------------------------------------
# 5) ANA AKIŞ
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("📊 AI Product Insights")
    st.caption("E-ticaret yorumlarını yapay zeka ile duygu ve konu bazında analiz edin.")

    # --- Kenar çubuğu ---
    st.sidebar.header("1. Veri")
    source = get_source()

    st.sidebar.header("2. Analiz")
    offline = st.sidebar.toggle(
        "Demo modu (çevrimdışı)", value=False,
        help="Açıkken API'ye hiç istek atılmaz; yalnızca daha önce analiz edilmiş yorumlar "
             "önbellekten gösterilir. İnternet olmayan sunumlar için.")
    start = st.sidebar.button("🚀 Analizi Başlat", type="primary", width="stretch",
                              disabled=source is None)
    st.sidebar.caption(f"Model: `{get_model_name()}` · Önbellekte {len(AnalysisCache())} yorum")

    if source is None:
        st.info("👈 Başlamak için kenar çubuğundan bir CSV/Excel dosyası yükleyin "
                "ya da örnek veri setini seçin.")
        return

    file_bytes, filename = source
    reset_if_source_changed(file_bytes, filename)

    try:
        clean_df, report = load_cached(file_bytes, filename)
    except DataValidationError as err:
        st.error(f"Dosya kullanılamıyor: {err}")
        return

    render_cleaning_report(report)

    if start:
        run_analysis(clean_df, offline)

    if "analyzed" not in st.session_state:
        st.subheader("Veri önizleme")
        st.dataframe(clean_df.head(10), hide_index=True)
        st.info(f"{len(clean_df)} yorum analize hazır. Kenar çubuğundan **Analizi Başlat**'a basın.")
        return

    show_analysis_status()
    analyzed = st.session_state["analyzed"]

    tab_overview, tab_table, tab_report, tab_chat = st.tabs(
        ["📈 Genel Bakış", "🔍 Yorum Tablosu", "📝 Yönetici Raporu", "💬 Analizle Sohbet"])
    with tab_overview:
        render_overview_tab(analyzed)
    with tab_table:
        render_table_tab(analyzed)
    with tab_report:
        st.info("Faz 6'da eklenecek: yapay zeka destekli, önceliklendirilmiş iyileştirme raporu.")
    with tab_chat:
        st.info("Faz 6'da eklenecek: analiz özetiyle sohbet.")


if __name__ == "__main__":
    main()
