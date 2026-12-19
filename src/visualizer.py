"""
visualizer.py — Analiz edilmiş DataFrame'den Plotly grafikleri ve KPI'lar üretir.

Kurallar:
- Her fonksiyon DataFrame alır, plotly Figure (veya dict) döndürür. Streamlit'i bilmez.
- Veri yoksa ya da sütun eksikse ÇÖKMEZ: "veri yok" yazan boş bir grafik döndürür.
- Renkler anlamla eşleşir ve TÜM grafiklerde aynıdır (Negatif hep kırmızı, Pozitif hep mavi).

Terminalden test:  python -m src.visualizer   ->  reports/grafik_onizleme.html
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.graph_objects as go

# ---------------------------------------------------------------------------
# Görsel sistem: tek yerde tanımlanır, her grafik buradan okur
# ---------------------------------------------------------------------------
SENTIMENT_ORDER = ["Negatif", "Nötr", "Pozitif"]  # Bir ölçek gibi: soldan sağa kötüden iyiye
SENTIMENT_COLORS = {
    "Negatif": "#ec4647",  # kırmızı kutup
    "Nötr": "#a3a3a3",     # nötr gri orta nokta
    "Pozitif": "#257de0",  # mavi kutup (kırmızı-yeşil yerine: renk körlüğü dostu)
}
SEQUENTIAL_BLUES = ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#ececec"
SURFACE = "#ffffff"
FONT_FAMILY = "Inter, Segoe UI, Helvetica, Arial, sans-serif"

TR_MONTHS = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]

OK_STATUS = "Başarılı"


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def _base_layout(fig: go.Figure, title: str, subtitle: Optional[str] = None,
                 height: int = 380) -> go.Figure:
    """Bütün grafiklerin ortak görünümü: sade ızgara, okunaklı yazı, aynı kenar boşlukları."""
    title_text = f"<b>{title}</b>"
    if subtitle:
        title_text += f"<br><span style='font-size:12px;color:{TEXT_SECONDARY}'>{subtitle}</span>"
    fig.update_layout(
        title=dict(text=title_text, x=0, xanchor="left", font=dict(size=16, color=TEXT_PRIMARY)),
        font=dict(family=FONT_FAMILY, size=13, color=TEXT_PRIMARY),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        height=height,
        margin=dict(l=10, r=20, t=80 if subtitle else 60, b=40),
        hoverlabel=dict(bgcolor=SURFACE, font=dict(family=FONT_FAMILY, color=TEXT_PRIMARY)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1,
                    title=None, font=dict(color=TEXT_SECONDARY),
                    traceorder="normal"),  # Lejant sırası = yığın sırası (Negatif, Nötr, Pozitif)
        bargap=0.35,
        barcornerradius=4,
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zeroline=False, linecolor=GRID_COLOR,
                     tickfont=dict(color=TEXT_SECONDARY), ticks="", automargin=True)
    # automargin: kenar boşluğu en uzun eksen etiketine göre genişlesin. Streamlit içinde
    # açıkça belirtilmezse "Teknik Servis ve Garanti" gibi uzun etiketler kesilebiliyor.
    fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False, linecolor=GRID_COLOR,
                     tickfont=dict(color=TEXT_SECONDARY), ticks="", automargin=True, ticksuffix="  ")
    return fig


def empty_figure(message: str = "Gösterilecek veri yok") -> go.Figure:
    """Veri olmadığında çökmek yerine bilgilendirici boş bir grafik döndürür."""
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=14, color=TEXT_SECONDARY),
                       xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=260, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      margin=dict(l=10, r=10, t=10, b=10))
    return fig


def _analyzed_only(df: pd.DataFrame) -> pd.DataFrame:
    """Yalnızca başarıyla analiz edilmiş satırları döndürür."""
    if "duygu" not in df.columns:
        return df.iloc[0:0]
    mask = df["duygu"].isin(SENTIMENT_ORDER)
    if "analiz_durumu" in df.columns:
        mask &= df["analiz_durumu"] == OK_STATUS
    return df[mask]


def _percent_labels(part: pd.Series, total: pd.Series) -> list[str]:
    """Türkçe yazımda yüzde işareti başa gelir: %44"""
    return [f"%{v:.0f}" for v in (part / total * 100)]


def _sentiment_bar_style() -> dict:
    # 2px beyaz kenar: yan yana/üst üste segmentler arasında net ayrım
    return dict(line=dict(color=SURFACE, width=2))


# ---------------------------------------------------------------------------
# 0) KPI'lar — bazı sorular grafik değil, tek bir büyük sayı ister
# ---------------------------------------------------------------------------
def compute_kpis(df: pd.DataFrame) -> dict:
    """Yönetici özeti için temel metrikler."""
    data = _analyzed_only(df)
    total = len(data)
    if total == 0:
        return {"toplam_yorum": 0}

    counts = data["duygu"].value_counts()
    pos, neg, neu = (int(counts.get(s, 0)) for s in ("Pozitif", "Negatif", "Nötr"))

    kpis = {
        "toplam_yorum": total,
        "pozitif_oran": round(pos / total * 100, 1),
        "negatif_oran": round(neg / total * 100, 1),
        "notr_oran": round(neu / total * 100, 1),
        # Net Duygu Skoru: -100 (hepsi negatif) ile +100 (hepsi pozitif) arası
        "net_duygu_skoru": round((pos - neg) / total * 100, 1),
    }

    if "puan" in data.columns and data["puan"].notna().any():
        kpis["ortalama_puan"] = round(float(data["puan"].mean()), 2)
        kpis["yildiz_yz_uyum_orani"] = _rating_agreement(data)

    if "ana_konu" in data.columns:
        negatives = data[data["duygu"] == "Negatif"]
        if not negatives.empty:
            kpis["en_cok_sikayet_konusu"] = negatives["ana_konu"].value_counts().idxmax()
    return kpis


def _expected_sentiment(rating: int) -> str:
    return "Pozitif" if rating >= 4 else "Negatif" if rating <= 2 else "Nötr"


def _rating_agreement(data: pd.DataFrame) -> float:
    """Yıldız puanından beklenen duygu ile YZ'nin tahmini kaç yorumda örtüşüyor (%)?"""
    rated = data.dropna(subset=["puan"])
    if rated.empty:
        return 0.0
    expected = rated["puan"].astype(int).map(_expected_sentiment)
    return round(float((expected == rated["duygu"]).mean() * 100), 1)


# ---------------------------------------------------------------------------
# 1) Duygu dağılımı
# ---------------------------------------------------------------------------
def sentiment_distribution_chart(df: pd.DataFrame) -> go.Figure:
    data = _analyzed_only(df)
    if data.empty:
        return empty_figure()

    counts = data["duygu"].value_counts().reindex(SENTIMENT_ORDER, fill_value=0)
    shares = counts / counts.sum() * 100

    fig = go.Figure(go.Bar(
        x=counts.values,
        y=counts.index,
        orientation="h",
        marker=dict(color=[SENTIMENT_COLORS[s] for s in counts.index], **_sentiment_bar_style()),
        text=[f"{c}  (%{p:.0f})" for c, p in zip(counts.values, shares.values)],
        textposition="outside",
        textfont=dict(color=TEXT_PRIMARY),
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{x} yorum<extra></extra>",
    ))
    _base_layout(fig, "Genel duygu dağılımı", f"{len(data)} yorum analiz edildi", height=260)
    fig.update_xaxes(title=None, showgrid=False, showticklabels=False,
                     range=[0, counts.max() * 1.3])
    fig.update_yaxes(title=None, showgrid=False, categoryorder="array",
                     categoryarray=SENTIMENT_ORDER)
    fig.update_layout(showlegend=False)
    return fig


# ---------------------------------------------------------------------------
# 2) Konu × duygu — "Neyi düzeltmeliyiz?" sorusunun grafiği
# ---------------------------------------------------------------------------
def topic_sentiment_chart(df: pd.DataFrame) -> go.Figure:
    data = _analyzed_only(df)
    if data.empty or "ana_konu" not in data.columns:
        return empty_figure()

    table = (pd.crosstab(data["ana_konu"], data["duygu"])
             .reindex(columns=SENTIMENT_ORDER, fill_value=0))
    # Önce en çok şikâyet alan konu üstte olsun (eşitlikte toplam hacme bak)
    table["_toplam"] = table.sum(axis=1)
    table = table.sort_values(["Negatif", "_toplam"], ascending=[True, True])
    totals = table.pop("_toplam")

    fig = go.Figure()
    for sentiment in SENTIMENT_ORDER:  # Negatif ilk sırada: hepsi aynı sıfır çizgisinden başlar
        fig.add_trace(go.Bar(
            name=sentiment,
            y=table.index,
            x=table[sentiment],
            orientation="h",
            marker=dict(color=SENTIMENT_COLORS[sentiment], **_sentiment_bar_style()),
            customdata=_percent_labels(table[sentiment], totals),
            hovertemplate=f"<b>%{{y}}</b><br>{sentiment}: %{{x}} yorum (%{{customdata}})<extra></extra>",
        ))
    _base_layout(fig, "Konulara göre duygu",
                 "En çok şikâyet alan konular en üstte", height=max(320, 42 * len(table) + 110))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Yorum sayısı", title_font=dict(color=TEXT_SECONDARY, size=12))
    fig.update_yaxes(title=None, showgrid=False)
    return fig


# ---------------------------------------------------------------------------
# 3) Zaman trendi
# ---------------------------------------------------------------------------
def sentiment_trend_chart(df: pd.DataFrame) -> go.Figure:
    data = _analyzed_only(df)
    if data.empty or "tarih" not in data.columns or data["tarih"].isna().all():
        return empty_figure("Tarih bilgisi olmadığı için trend gösterilemiyor")

    data = data.dropna(subset=["tarih"]).copy()
    data["ay"] = data["tarih"].dt.to_period("M")
    table = (pd.crosstab(data["ay"], data["duygu"])
             .reindex(columns=SENTIMENT_ORDER, fill_value=0)
             .sort_index())
    # Arada hiç yorum gelmeyen ay varsa 0 olarak göster (boşluğu gizleme)
    full_range = pd.period_range(table.index.min(), table.index.max(), freq="M")
    table = table.reindex(full_range, fill_value=0)
    labels = [f"{TR_MONTHS[p.month - 1]} {p.year}" for p in table.index]
    totals = table.sum(axis=1).replace(0, 1)

    fig = go.Figure()
    for sentiment in SENTIMENT_ORDER:
        fig.add_trace(go.Bar(
            name=sentiment,
            x=labels,
            y=table[sentiment],
            marker=dict(color=SENTIMENT_COLORS[sentiment], **_sentiment_bar_style()),
            customdata=_percent_labels(table[sentiment], totals),
            hovertemplate=f"<b>%{{x}}</b><br>{sentiment}: %{{y}} yorum (%{{customdata}})<extra></extra>",
        ))
    _base_layout(fig, "Aylık duygu trendi", "Her çubuk o ay gelen yorumların toplamı")
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Yorum sayısı", title_font=dict(color=TEXT_SECONDARY, size=12))
    fig.update_xaxes(showgrid=False)
    return fig


# ---------------------------------------------------------------------------
# 4) Ürün bazlı Net Duygu Skoru
# ---------------------------------------------------------------------------
def product_score_chart(df: pd.DataFrame) -> go.Figure:
    data = _analyzed_only(df)
    if data.empty or "urun_adi" not in data.columns:
        return empty_figure("Ürün bilgisi bulunamadı")

    grouped = data.groupby("urun_adi")["duygu"]
    score = ((grouped.apply(lambda s: (s == "Pozitif").sum() - (s == "Negatif").sum())
              / grouped.size()) * 100).round(0).sort_values()
    sizes = grouped.size().reindex(score.index)

    colors = [SENTIMENT_COLORS["Pozitif"] if v > 0 else
              SENTIMENT_COLORS["Negatif"] if v < 0 else SENTIMENT_COLORS["Nötr"] for v in score]
    fig = go.Figure(go.Bar(
        x=score.values,
        y=score.index,
        orientation="h",
        marker=dict(color=colors, **_sentiment_bar_style()),
        text=[f"{v:+.0f}" if v else "0" for v in score.values],
        textposition="outside",
        cliponaxis=False,
        customdata=sizes.values,
        hovertemplate="<b>%{y}</b><br>Net skor: %{x:+.0f}<br>%{customdata} yorum<extra></extra>",
    ))
    _base_layout(fig, "Ürünlere göre Net Duygu Skoru",
                 "(% Pozitif − % Negatif): +100 hepsi olumlu, −100 hepsi olumsuz",
                 height=max(300, 48 * len(score) + 110))
    limit = max(10, float(score.abs().max()) * 1.25)
    fig.update_xaxes(range=[-limit, limit], zeroline=True, zerolinecolor=TEXT_SECONDARY,
                     zerolinewidth=1, title=None)
    fig.update_yaxes(showgrid=False, title=None)
    fig.update_layout(showlegend=False)
    return fig


# ---------------------------------------------------------------------------
# 5) Yıldız puanı × YZ duygusu — modelin güvenilirlik kontrolü
# ---------------------------------------------------------------------------
def rating_sentiment_heatmap(df: pd.DataFrame) -> go.Figure:
    data = _analyzed_only(df)
    if data.empty or "puan" not in data.columns or data["puan"].isna().all():
        return empty_figure("Puan bilgisi olmadığı için karşılaştırma yapılamıyor")

    data = data.dropna(subset=["puan"])
    table = (pd.crosstab(data["puan"].astype(int), data["duygu"])
             .reindex(index=[1, 2, 3, 4, 5], columns=SENTIMENT_ORDER, fill_value=0))

    fig = go.Figure(go.Heatmap(
        z=table.values,
        x=table.columns,
        y=[f"{p} ★" for p in table.index],
        colorscale=[[i / (len(SEQUENTIAL_BLUES) - 1), c] for i, c in enumerate(SEQUENTIAL_BLUES)],
        text=table.values,
        texttemplate="%{text}",
        xgap=2, ygap=2,
        showscale=False,
        hovertemplate="<b>%{y}</b> verilen yorumlarda<br>YZ: %{x} → %{z} yorum<extra></extra>",
    ))
    agreement = _rating_agreement(data)
    _base_layout(fig, "Yıldız puanı ile YZ duygu tahmini",
                 f"Uyum oranı: %{agreement:.0f} — köşegen dışındaki hücreler incelemeye değer",
                 height=360)
    fig.update_xaxes(showgrid=False, title="YZ'nin duygu tahmini",
                     title_font=dict(color=TEXT_SECONDARY, size=12), title_standoff=14)
    fig.update_yaxes(showgrid=False, title=None)
    return fig


def build_all_charts(df: pd.DataFrame) -> dict[str, go.Figure]:
    """Arayüzün tek çağrıyla tüm grafikleri alabilmesi için."""
    return {
        "duygu_dagilimi": sentiment_distribution_chart(df),
        "konu_duygu": topic_sentiment_chart(df),
        "zaman_trendi": sentiment_trend_chart(df),
        "urun_skoru": product_score_chart(df),
        "puan_uyumu": rating_sentiment_heatmap(df),
    }


# ---------------------------------------------------------------------------
# Terminalden bağımsız test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import webbrowser
    from pathlib import Path

    from src.ai_analyzer import analyze_reviews
    from src.data_loader import load_and_clean

    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_reviews.csv"
    clean, _ = load_and_clean(path)
    analyzed, stats = analyze_reviews(clean, offline=True)  # API'ye gitmez, önbellekten okur
    if stats.cache_hits == 0:
        sys.exit("❌ Önbellek boş. Önce: python -m src.ai_analyzer")

    print("📌 KPI'lar")
    for key, value in compute_kpis(analyzed).items():
        print(f"   {key:<24}: {value}")

    charts = build_all_charts(analyzed)
    charts["bos_veri_testi"] = sentiment_distribution_chart(analyzed.iloc[0:0])

    out = Path("reports/grafik_onizleme.html")
    out.parent.mkdir(exist_ok=True)
    parts = [fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
             for i, fig in enumerate(charts.values())]
    out.write_text(
        "<html><head><meta charset='utf-8'><title>Grafik Önizleme</title></head>"
        "<body style='max-width:900px;margin:auto;font-family:sans-serif'>"
        + "<hr>".join(parts) + "</body></html>",
        encoding="utf-8",
    )
    print(f"\n✅ {len(charts)} grafik yazıldı -> {out.resolve()}")
    webbrowser.open(out.resolve().as_uri())
