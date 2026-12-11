"""
Örnek e-ticaret yorum veri setini üretir -> data/sample_reviews.csv

Neden script ile üretiyoruz?
- Tekrarlanabilirlik: random.seed sabit olduğu için her çalıştırmada AYNI veri çıkar.
- Bilinçli "kirli veri": Faz 2'deki temizleme fonksiyonlarını test edebilmek için
boş yorum, eksik puan, tekrarlı satır ve gereksiz boşluk içeren satırlar ekliyoruz.

Çalıştırma (proje kök klasöründen):  python scripts/generate_sample_data.py
"""

import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SEED = 42
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_reviews.csv"

PRODUCTS = {
    "Kablosuz Kulaklık X200": "Ses",
    "Akıllı Saat Fit Pro": "Giyilebilir",
    "Powerbank 20000 mAh": "Aksesuar",
    "Bluetooth Hoparlör Mini": "Ses",
    "Akıllı Telefon Nova 5": "Telefon",
}

# (yorum metni, puan aralığı) -> puanı metnin tonuyla tutarlı tutuyoruz.
REVIEWS = [
    # --- Pozitif ---
    ("Kargo ertesi gün geldi, paketleme çok özenliydi. Teşekkürler!", (5, 5)),
    ("Fiyatına göre performansı gerçekten çok iyi, herkese tavsiye ederim.", (4, 5)),
    ("Pil ömrü beklediğimden uzun, iki gün rahat gidiyor.", (5, 5)),
    ("Ses kalitesi muhteşem, baslar tok ve net.", (5, 5)),
    ("Ürün açıklamadaki gibi, kurulumu çok kolaydı.", (4, 5)),
    ("İndirimde aldım, bu fiyata kaçırılmayacak bir ürün.", (5, 5)),
    ("Satıcı sorularıma çok hızlı dönüş yaptı, ilgileri için teşekkürler.", (5, 5)),
    ("Tasarımı şık, elde kaliteli hissettiriyor.", (4, 5)),
    ("Şarj süresi çok kısa, yarım saatte neredeyse doluyor.", (5, 5)),
    ("Kargo hızlıydı, ürün sağlam ve orijinal kutusunda geldi.", (5, 5)),
    ("Ekran parlaklığı güneş altında bile yeterli, memnunum.", (4, 5)),
    ("Telefonla eşleştirmesi saniyeler sürdü, bağlantı hiç kopmuyor.", (4, 5)),
    ("Annem için aldım, kullanımı çok basit olduğu için çok sevdi.", (5, 5)),
    ("Garanti sürecinde teknik servis çok ilgiliydi, cihazı 3 günde iade ettiler.", (4, 5)),
    ("Hafif ve taşıması kolay, çantada yer kaplamıyor.", (4, 5)),
    ("Uzun süredir kullanıyorum, hâlâ ilk günkü gibi çalışıyor.", (5, 5)),
    ("Spor yaparken takıyorum, terden hiç etkilenmedi.", (4, 5)),
    ("Bu fiyat aralığındaki en iyi seçenek bence.", (5, 5)),
    ("Hediye paketi seçeneği çok hoş düşünülmüş, kargo da zamanında geldi.", (5, 5)),
    ("Ses yalıtımı başarılı, toplu taşımada rahatça müzik dinliyorum.", (4, 5)),
    ("Kamera performansı gece çekimlerinde bile başarılı.", (4, 5)),
    ("Powerbank telefonumu üç kez tam şarj ediyor, harika.", (5, 5)),
    ("Kutudan çıkan aksesuarlar eksiksizdi.", (4, 4)),
    ("Müşteri hizmetleri sorunumu tek aramada çözdü.", (5, 5)),
    # --- Negatif ---
    ("Kargo tam 9 gün sürdü, hiçbir bilgilendirme yapılmadı.", (1, 2)),
    ("Paket ezik geldi, kutunun içinde ürün çizilmişti.", (1, 2)),
    ("Pil bir ay sonra yarım güne düştü, çok hayal kırıklığı.", (1, 2)),
    ("Fiyatı çok yüksek, aynı özellikleri yarı fiyata bulabilirsiniz.", (2, 2)),
    ("Teknik servise gönderdim, 3 haftadır hiçbir dönüş yok.", (1, 1)),
    ("Bluetooth bağlantısı sürekli kopuyor, kullanılamaz durumda.", (1, 2)),
    ("Şarj aleti kutudan çıkmadı, ayrıca satın almak zorunda kaldım.", (2, 2)),
    ("Yanlış renk gönderildi, iade süreci de çok uzun sürdü.", (1, 2)),
    ("Ekranda ilk haftadan ölü piksel çıktı.", (1, 1)),
    ("Telefon kullanırken aşırı ısınıyor, oyun oynamak imkânsız.", (1, 2)),
    ("Kargo firması ürünü kapıya bırakıp gitmiş, neredeyse çalınıyordu.", (2, 2)),
    ("Hoparlörün sesi yükseldikçe cızırtı yapıyor.", (1, 2)),
    ("İndirim diye aldım, ertesi gün fiyatı daha da düştü. Kandırılmış hissettim.", (2, 2)),
    ("Müşteri hizmetlerine ulaşmak imkânsız, sürekli bekletiliyorum.", (1, 1)),
    ("Saatin kayışı iki haftada koptu, malzeme kalitesi çok kötü.", (1, 2)),
    ("Pil göstergesi yanlış gösteriyor, %40'ta aniden kapanıyor.", (1, 2)),
    ("Garanti kapsamında olmasına rağmen teknik servis ücret talep etti.", (1, 1)),
    ("Ürün ikinci el gibi geldi, kutusu açılmıştı.", (1, 1)),
    ("Kulaklık kulağımı çok sıkıyor, uzun süre takılamıyor.", (2, 2)),
    ("Uygulaması sürekli çöküyor, güncelleme de gelmiyor.", (1, 2)),
    ("Fatura ürünle birlikte gönderilmedi, üç kez talep etmek zorunda kaldım.", (2, 2)),
    ("Mikrofon kalitesi berbat, görüşmelerde karşı taraf beni duyamıyor.", (1, 2)),
    # --- Nötr / Karışık ---
    ("Ürün idare eder, fiyatına göre beklentimi karşıladı diyebilirim.", (3, 3)),
    ("Ses kalitesi iyi ama pil ömrü biraz kısa.", (3, 3)),
    ("Kargo hızlıydı fakat kutu biraz hasarlıydı, ürüne bir şey olmamış.", (3, 4)),
    ("Henüz yeni aldım, bir süre kullanıp tekrar yorum yapacağım.", (3, 3)),
    ("Ortalama bir ürün, ne çok iyi ne çok kötü.", (3, 3)),
    ("Tasarımı güzel ama biraz ağır.", (3, 3)),
    ("Fiyatı biraz yüksek ama kalitesi de fena değil.", (3, 4)),
    ("Teknik servis sorunu çözdü ama süreç beklediğimden uzun sürdü.", (3, 3)),
    ("Kurulum talimatları yetersiz, internetten bakarak kurdum. Ürün çalışıyor.", (3, 3)),
    ("Renk fotoğraftakinden biraz farklı, onun dışında sorun yok.", (3, 4)),
    ("Pil fena değil, günü çıkarıyor ama akşama şarj gerekiyor.", (3, 3)),
    ("Ürün geldi, çalışıyor. Şimdilik söyleyecek başka bir şey yok.", (3, 3)),
    ("Benzer ürünlerden pek farkı yok, marka için biraz fazla ödedim.", (3, 3)),
    ("Ses yüksek ama bas biraz zayıf.", (3, 3)),
]

# Faz 2'de temizlenecek bilinçli "kirli" satırlar
DIRTY_ROWS = [
    {"yorum_metni": "", "puan": 4},                     # boş yorum
    {"yorum_metni": None, "puan": 2},                   # eksik (NaN) yorum
    {"yorum_metni": "   ", "puan": 3},                  # sadece boşluk
    {"yorum_metni": "Kargo hızlıydı, teşekkürler.", "puan": None},   # eksik puan
    {"yorum_metni": "  Pil çok çabuk bitiyor!!   ", "puan": 2},       # baş/son boşluk
    {"yorum_metni": "ok", "puan": 5},                   # anlamsız kısa yorum
]


def random_date(rng: random.Random, start: date, end: date) -> str:
    """İki tarih arasında rastgele bir gün döndürür (YYYY-MM-DD)."""
    delta_days = (end - start).days
    return (start + timedelta(days=rng.randint(0, delta_days))).isoformat()


def build_dataframe() -> pd.DataFrame:
    rng = random.Random(SEED)
    start, end = date(2026, 6, 1), date(2026, 11, 30)
    product_names = list(PRODUCTS)

    rows = []
    for text, (low, high) in REVIEWS:
        product = rng.choice(product_names)
        rows.append({
            "tarih": random_date(rng, start, end),
            "urun_adi": product,
            "urun_kategori": PRODUCTS[product],
            "puan": rng.randint(low, high),
            "yorum_metni": text,
        })

    for dirty in DIRTY_ROWS:
        product = rng.choice(product_names)
        rows.append({
            "tarih": random_date(rng, start, end),
            "urun_adi": product,
            "urun_kategori": PRODUCTS[product],
            **dirty,
        })

    df = pd.DataFrame(rows)

    # Birebir tekrarlı satırlar (aynı kullanıcı iki kez göndermiş gibi)
    df = pd.concat([df, df.sample(n=3, random_state=SEED)], ignore_index=True)

    # Satırları karıştır, sonra kimlik ver
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.insert(0, "yorum_id", [f"R{i:04d}" for i in range(1, len(df) + 1)])
    df["puan"] = df["puan"].astype("Int64")  # eksik puanı destekleyen tamsayı tipi
    return df


def main() -> None:
    df = build_dataframe()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: Excel'de açıldığında Türkçe karakterler bozulmasın diye
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"{len(df)} satır yazıldı -> {OUTPUT_PATH}")
    print(df["puan"].value_counts(dropna=False).sort_index())


if __name__ == "__main__":
    main()
