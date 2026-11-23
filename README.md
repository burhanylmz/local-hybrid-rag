# 🛡️ Yerel Kurumsal Hibrit RAG (`local-hybrid-rag`)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20(qwen2.5%20%2B%20bge--m3)-black)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB%20(1024--dim)-FF6F00)
![SQLite](https://img.shields.io/badge/Metadata-SQLite3-003B57?logo=sqlite&logoColor=white)
![FlashRank](https://img.shields.io/badge/Reranker-FlashRank%20(ONNX%20CPU)-00A86B)
![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20Pydantic-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

Kurumsal PDF belgeleri ve üniversite yönergeleri üzerinde **%100 çevrimdışı (offline)** çalışan, hiçbir veriyi kurum dışına çıkarmayan, **Vektör + BM25 Hibrit Arama**, **RAG-Fusion**, **Reciprocal Rank Fusion ($k=60$)**, **FlashRank CPU Yeniden Sıralama** ve **5 Katmanlı Halüsinasyon Kalkanı** ile donatılmış üretim standartlarında (production-grade) yerel RAG sistemi.

---

## ✨ Temel Mühendislik Özellikleri

- **%100 Çevrimdışı & Gizlilik Odaklı Mimari**: Yerel **Ollama** (`qwen2.5` çıkarım modeli ve `bge-m3` 1024 boyutlu çok dilli embedding modeli) ile çalışır. Bulut API anahtarı veya internet bağlantısı gerektirmez.
- **Cümle Sınırına Duyarlı Parçalama (`~500 Token`)**: PDF belgeleri `PyPDF` ile sayfa numaraları korunarak ayrıştırılır; cümle bütünlüğü bozulmadan `~500 token` hedef boyut ve `75 token` örtüşme (overlap) ile parçalanır.
- **Çift Katmanlı Depolama (ChromaDB + SQLite)**:
  - **ChromaDB**: 1024 boyutlu `bge-m3` yoğun (dense) vektör indeksini tutar ve NumPy ile kosinüs benzerliği doğrulaması yapar.
  - **SQLite**: Ham parça metinlerini (`raw_text`), PDF dosya adını (`document_name`), sayfa numarasını (`page_number`) ve parça sırasını ilişkisel olarak saklar.
- **Hibrit Arama + RAG-Fusion + RRF ($k=60$)**:
  - **RAG-Fusion**: Kullanıcı sorusundan 3–4 alternatif arama sorgusu türeterek kelime uyumsuzluğu (vocabulary mismatch) sorununu aşar.
  - **Reciprocal Rank Fusion ($k=60$)**: Anlamsal vektör araması ile `rank-bm25` (`BM25Okapi`) anahtar kelime aramasından gelen farklı ölçekteki listeleri sıra tabanlı birleştirir:
    $$\text{RRF\_Skoru}(d) = \sum_{m} \frac{1}{60 + \text{Sıra}_m(d)}$$
- **FlashRank CPU Reranker (ONNX)**: RRF birleştirmesinden çıkan en iyi 20 adayı GPU gerektirmeden CPU üzerinde çalışan `ms-marco-MiniLM-L-12-v2` çapraz kodlayıcı (cross-encoder) modeliyle yeniden sıralayarak en alakalı 3–5 parçayı seçer.
- **5 Katmanlı Halüsinasyon Kalkanı (`src/guardrails.py`)**:
  1. **Katman 1 — Girdi Denetimi**: Minimum karakter sınırının (`4 karakter`) altındaki boş veya anlamsız sorguları LLM'e gitmeden reddeder.
  2. **Katman 2 — Güven Eşiği (Confidence Gate)**: En iyi parçanın güven skoru eşik değerinin (`0.29`) altındaysa LLM hiç çağrılmaz; doğrudan `"Belgelerde bu bilgi bulunmamaktadır."` yanıtı dönülür.
  3. **Katman 3 — Yorumsuz Çıkarım (`temperature = 0`)**: Tüm model çağrılarında rastgelelik ve yaratıcılık sıfırlanır.
  4. **Katman 4 — Zorunlu Kaynak ve Sayfa Atfı**: Sistem promptu her bilginin sonuna `[1]`, `[2]` formatında PDF adı ve sayfa numarası eklenmesini zorunlu kılar.
  5. **Katman 5 — Kelime Örtüşme Kontrolü & Extractive Fallback**: Üretilen yanıtın getirilen kaynak parçalarla kelime örtüşme oranını (`compute_lexical_overlap`) denetler; uydurma riski varsa LLM yanıtını iptal edip belgedeki orijinal ham cümleyi doğrudan ekrana basar.

---

## 🏛️ Sistem Mimarisi ve Klasör Yapısı

```text
local-hybrid-rag/
├── data/
│   ├── docs/               # Kurumsal PDF belgeleri ve yönergeler
│   └── testset.json        # 23 soruluk (19 gerçek + 4 tuzak) akademik doğrulama veri seti
├── src/
│   ├── config.py           # Model adları, güven eşikleri, RRF k=60 ve parçalama ayarları
│   ├── ingest.py           # PyPDF okuma, ~500 token cümle sınırına duyarlı bölme, ChromaDB + SQLite kayıt
│   ├── retrieval.py        # RAG-Fusion, Vektör + BM25 hibrit arama, RRF (k=60) ve FlashRank
│   ├── guardrails.py       # 5 katmanlı halüsinasyon kalkanı ve doğrulama kontrolleri
│   ├── llm.py              # Ollama bağlantısı, deterministik yanıt üretimi ve bütünsel belge özetleme
│   ├── api.py              # FastAPI + Pydantic REST uçları (/ingest, /ask, /summarize, /health)
│   ├── ask.py              # Rich destekli CLI (--fusion, --compare, --show-chunks parametreleri)
│   └── evaluate.py         # 4 arama modunu kıyaslayıp Hit%, MRR, Sadakat ve Reddetme% hesaplayan motor
├── app.py                  # Streamlit web arayüzü (PDF yükleme, sohbet, tıklanabilir sayfa kanıt panelleri)
├── requirements.txt
└── README.md
```

---

## 📊 Akademik Doğrulama ve Kıyaslama Sonuçları (`src/evaluate.py`)

`data/testset.json` içindeki **23 soruluk (19 gerçek kurumsal soru + 4 belgede olmayan tuzak soru)** veri seti üzerinde `python -m src.evaluate --top-k 2` komutuyla elde edilen 4 arama modu performans kıyaslaması:

| Arama Modu | Hit% (İsabet) | MRR (Sıra Kalitesi) | Sadakat (Groundedness%) | Tuzak Reddetme% | Ort. Süre |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Yalnızca Vektör (ChromaDB `bge-m3`)** | %100.00 | 1.0000 | %100.00 | %100.00 | 116.5 ms |
| **2. Yalnızca BM25 (`rank-bm25`)** | %89.47 | 0.8684 | %95.65 | %100.00 | 2.1 ms |
| **3. Hibrit RRF ($k=60$)** | %94.74 | 0.9474 | %100.00 | %100.00 | 10.0 ms |
| **4. Hibrit + FlashRank (ONNX CPU)** | **%100.00** | **1.0000** | **%100.00** | **%100.00** | 512.3 ms |

- **BM25 vs. Hibrit**: Sorguda belgedeki kelimenin birebir aynısı yerine eş anlamlısı (*"senelik tatil"*, *"taşınabilir laptop"*) kullanıldığında saf BM25 araması `%89.47` isabette kalırken, **Hibrit RRF ($k=60$)** isabeti `%94.74`'e, **Hibrit + FlashRank** ise `%100.00` isabet ve `1.0000` MRR sıra kalitesine taşımaktadır.
- **Tuzak Soru Reddetme (%100)**: Belgede yer almayan 4 tuzak sorunun tamamı 5 katmanlı halüsinasyon kalkanı tarafından yakalanarak uydurma (hallucination) üretmeden reddedilmiştir.

---

## 🚀 Kurulum ve Hızlı Başlangıç

### 1. Depoyu Klonlayın ve Bağımlılıkları Yükleyin
```bash
git clone https://github.com/burhanylmz/local-hybrid-rag.git
cd local-hybrid-rag
pip install -r requirements.txt
```

### 2. Yerel Ollama Modellerini İndirin
```bash
ollama pull qwen2.5
ollama pull bge-m3
```

### 3. Kurumsal PDF Belgelerinizi İndeksleyin
PDF belgelerinizi `data/docs/` klasörüne ekleyin ve indeksleme motorunu çalıştırın:
```bash
python -m src.ingest
```

### 4. Rich CLI ile Soru Sorun ve Arama Modlarını Kıyaslayın
```bash
# Tekil sorgu + seçilen parçaları gösterme
python -m src.ask "Tam zamanlı çalışanlar için yıllık izin kaç iş günüdür?" --show-chunks

# RAG-Fusion + 3 Arama Modunu (Vektör, BM25, Hibrit+FlashRank) yan yana kıyaslama
python -m src.ask "Tam zamanlı çalışanlar için yıllık izin kaç iş günüdür?" --fusion --compare --show-chunks
```

### 5. Akademik Doğrulama Motorunu Çalıştırın
```bash
python -m src.evaluate
```

### 6. Streamlit Web Arayüzünü Başlatın
Sol panelden yeni PDF yükleme/indeksleme, bütünsel belge özetleme ve yanıt altındaki `[1]`, `[2]` atıflarına tıklandığında ilgili PDF sayfasının ham metnini açan kanıt panelleri için:
```bash
streamlit run app.py
```

### 7. FastAPI REST Servisini Başlatın
```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```
- Swagger UI Dokümantasyonu: `http://127.0.0.1:8000/docs`
- REST Uç Noktaları: `POST /ingest`, `POST /ask`, `POST /summarize`, `GET /health`
