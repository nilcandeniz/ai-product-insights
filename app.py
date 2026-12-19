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
from src.chat_engine import (SUGGESTED_QUESTIONS, ExecutiveReport, answer_question,
                             build_analysis_context, compute_topic_priorities, context_to_text,
                             generate_executive_report, report_to_markdown)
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
        clear_results()


def clear_results() -> None:
    """Analize bağlı her şeyi sıfırlar: yeni veri = yeni rapor, yeni sohbet."""
    for key in ("analyzed", "stats", "report", "chat_history", "pending_question"):
        st.session_state.pop(key, None)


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
    clear_results()  # Eski rapor/sohbet yeni analizle uyuşmayabilir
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


PRIORITY_BADGES = {"Yüksek": "🔴 Yüksek", "Orta": "🟠 Orta", "Düşük": "🟢 Düşük"}


def get_context_text(df: pd.DataFrame) -> str | None:
    """Rapor ve sohbetin ortak bağlamı. Analiz edilmiş yorum yoksa None."""
    try:
        return context_to_text(build_analysis_context(df))
    except AnalyzerError:
        return None


def render_priority_table(df: pd.DataFrame) -> None:
    st.subheader("🎯 Konu öncelik sıralaması")
    st.caption("Öncelik skoru = negatif yorum sayısı × negatif oranı. Hem kaç müşteriyi "
               "etkilediğini hem de konunun ne kadar olumsuz algılandığını birlikte ölçer. "
               "Bu tablo yapay zeka ile değil, doğrudan veriden hesaplanır.")
    table = compute_topic_priorities(df)
    table["negatif_yuzde"] = table["negatif_orani"] * 100
    st.dataframe(
        table.drop(columns=["negatif_orani"]),
        hide_index=True,
        column_order=["konu", "oncelik_skoru", "negatif", "yorum_sayisi", "negatif_yuzde",
                      "ortalama_puan"],
        column_config={
            "konu": "Konu",
            "oncelik_skoru": st.column_config.NumberColumn("Öncelik skoru", format="%.2f"),
            "negatif": "Negatif",
            "yorum_sayisi": "Toplam yorum",
            "negatif_yuzde": st.column_config.ProgressColumn("Negatif oranı", min_value=0,
                                                             max_value=100, format="%%%.0f"),
            "ortalama_puan": st.column_config.NumberColumn("Ort. puan", format="%.2f ★"),
        },
    )


def render_report(report: ExecutiveReport) -> None:
    st.subheader("Yönetici özeti")
    st.info(report.yonetici_ozeti)

    st.subheader("Öncelikli aksiyonlar")
    for i, item in enumerate(report.oncelikli_aksiyonlar, 1):
        with st.container(border=True):
            st.markdown(f"**{i}. {item.konu}** &nbsp; {PRIORITY_BADGES.get(item.oncelik.value, item.oncelik.value)}")
            st.markdown(f"**Sorun:** {item.sorun}  \n**Kanıt:** {item.kanit}")
            st.markdown(f"**Önerilen aksiyon:** {item.onerilen_aksiyon}")
            st.caption(f"Sorumlu ekip: {item.sorumlu_ekip} · Başarı metriği: {item.basari_metrigi}")

    left, right = st.columns(2)
    with left:
        st.subheader("Güçlü yanlar")
        st.markdown("\n".join(f"- {s}" for s in report.guclu_yanlar))
    with right:
        st.subheader("İzlenecek metrikler")
        st.markdown("\n".join(f"- {m}" for m in report.izlenecek_metrikler))


def render_report_tab(df: pd.DataFrame, offline: bool) -> None:
    context_text = get_context_text(df)
    if context_text is None:
        st.info("Rapor için önce yorumların başarıyla analiz edilmesi gerekiyor.")
        return

    render_priority_table(df)
    st.divider()

    context_key = hashlib.md5(context_text.encode("utf-8")).hexdigest()
    if st.button("📝 Yönetici Raporunu Oluştur", type="primary"):
        with st.spinner("Rapor hazırlanıyor..."):
            try:
                report, from_cache = generate_executive_report(df, offline=offline)
            except AnalyzerError as err:
                st.error(str(err))
            except Exception as err:
                st.error(f"Rapor oluşturulamadı: {err}")
            else:
                st.session_state["report"] = {"key": context_key, "from_cache": from_cache,
                                              "data": report.model_dump(mode="json")}

    stored = st.session_state.get("report")
    if not stored or stored["key"] != context_key:
        st.caption("Rapor, yukarıdaki öncelik tablosunu ve örnek şikâyetleri temel alarak "
                   "yapay zeka tarafından yazılır (1 API isteği).")
        return

    report = ExecutiveReport.model_validate(stored["data"])
    if stored["from_cache"]:
        st.caption("⚡ Bu rapor önbellekten getirildi.")
    render_report(report)
    st.download_button("⬇️ Raporu indir (Markdown)",
                       report_to_markdown(report, compute_kpis(df)).encode("utf-8"),
                       file_name="yonetici_raporu.md", mime="text/markdown")


def _queue_question(question: str) -> None:
    """Önerilen soru düğmesine basılınca soruyu bir sonraki çalıştırmaya aktarır."""
    st.session_state["pending_question"] = question


def render_chat_tab(df: pd.DataFrame, offline: bool) -> None:
    context_text = get_context_text(df)
    if context_text is None:
        st.info("Sohbet için önce yorumların başarıyla analiz edilmesi gerekiyor.")
        return

    history: list[dict] = st.session_state.setdefault("chat_history", [])
    head, clear = st.columns([5, 1])
    head.caption("Sorular, analiz edilmiş verinin özeti üzerinden yanıtlanır. "
                 "Yapay zeka ham veriye ya da kod çalıştırmaya erişmez.")
    if clear.button("🗑️ Temizle", disabled=not history):
        history.clear()
        st.rerun()

    if not history:
        st.markdown("**Örnek sorular:**")
        cols = st.columns(2)
        for i, question in enumerate(SUGGESTED_QUESTIONS):
            cols[i % 2].button(question, key=f"suggest_{i}", on_click=_queue_question,
                               args=(question,), width="stretch")

    messages = st.container(height=420 if history else 120, border=True)
    for msg in history:
        messages.chat_message(msg["role"]).markdown(msg["content"])

    question = st.chat_input("Analiz hakkında bir soru sorun...", max_chars=500)
    question = question or st.session_state.pop("pending_question", None)
    if not question:
        return

    messages.chat_message("user").markdown(question)
    with messages.chat_message("assistant"):
        with st.spinner("Yanıt hazırlanıyor..."):
            try:
                answer, from_cache = answer_question(question, context_text, history, offline=offline)
            except (AnalyzerError, ValueError) as err:
                st.error(str(err))
                return
            except Exception as err:
                st.error(f"Yanıt alınamadı: {err}")
                return
        st.markdown(answer)
        if from_cache:
            st.caption("⚡ önbellekten")

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})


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

    # key + on_change: seçili sekme session_state'te tutulur. Bu olmadan, rapor düğmesine
    # basınca sayfa yeniden çalışıp ilk sekmeye ("Genel Bakış") geri dönüyordu.
    tab_overview, tab_table, tab_report, tab_chat = st.tabs(
        ["📈 Genel Bakış", "🔍 Yorum Tablosu", "📝 Yönetici Raporu", "💬 Analizle Sohbet"],
        key="active_tab", on_change="rerun")
    with tab_overview:
        render_overview_tab(analyzed)
    with tab_table:
        render_table_tab(analyzed)
    with tab_report:
        render_report_tab(analyzed, offline)
    with tab_chat:
        render_chat_tab(analyzed, offline)


if __name__ == "__main__":
    main()
