import os
from dotenv import load_dotenv
from google import genai

load_dotenv()  # .env dosyasını ortam değişkenlerine yükler

api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not api_key:
    raise SystemExit("HATA: .env içinde GEMINI_API_KEY bulunamadı.")

client = genai.Client(api_key=api_key)

print("Erişebildiğin Flash modelleri:")
for m in client.models.list():
    if "flash" in m.name:
        print("  -", m.name)

response = client.models.generate_content(
    model=model,
    contents="Tek cümleyle: 'Kargo çok geç geldi' yorumunun duygusu nedir?",
)
print(f"\n[{model}] yanıtı:", response.text)