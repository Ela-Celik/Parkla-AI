# Parkla-AI — Yapay Zekâ ve Değerlendirme Algoritmaları Mikroservisi

Parkla akıllı otopark uygulaması için geliştirilmiş; görüntü işleme tabanlı park alanı/tabela tespiti, sürücü belgesi doğrulama (OCR), zamanla eriyen dinamik güven skoru ve kullanıcı itibar/spam filtreleme algoritmalarını sunan FastAPI mikroservisidir.

## Kurulum ve Çalıştırma

### 1. Yerel Ortamda Çalıştırma
```bash
python -m venv venv
# Windows:
.\venv\Scripts\Activate.ps1
# Bağımlılıkları yükle:
pip install -r requirements.txt
# Sunucuyu başlat:
python -m uvicorn main:app --reload