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
  - **RAG-Fusion (Varsayılan Açık)**: Kullanıcı sorusundan kısaltma açılımı, resmi madde/plan başlığı ve sayısal sınırlar odağında 3 farklı açılı Türkçe arama sorgusu türeterek kelime uyumsuzluğu (vocabulary mismatch) sorununu sektörden bağımsız aşar.
  - **Reciprocal Rank Fusion ($k=60$)**: Anlamsal vektör araması ile `rank-bm25` (`BM25Okapi`) anahtar kelime aramasından gelen farklı ölçekteki listeleri sıra tabanlı birleştirir:
    $$\text{RRF\_Skoru}(d) = \sum_{m} \frac{1}{60 + \text{Sıra}_m(d)}$$
- **FlashRank Çok Dilli CPU Reranker (ONNX) & Çeşitlilik Seçimi**: RRF birleştirmesinden çıkan en iyi 25 adayı GPU gerektirmeden CPU üzerinde çalışan çok dilli `ms-marco-MultiBERT-L-12` çapraz kodlayıcı (cross-encoder) modeliyle (512 token sınırında kesilmeyi önleyen sorgu odaklı pencereleme ve `bge-m3` + kelime kapsamı harmanlamasıyla) yeniden sıralar; MMR/Jaccard çeşitlilik filtresiyle mükerrer paragrafları eleyerek en alakalı `8` parçayı (`Top-K = 8`) seçer.
- **5 Katmanlı Halüsinasyon Kalkanı (`src/guardrails.py`)**:
  1. **Katman 1 — Girdi Denetimi**: Minimum karakter sınırının (`4 karakter`) altındaki boş veya anlamsız sorguları LLM'e gitmeden reddeder.
  2. **Katman 2 — Güven Eşiği (Confidence Gate)**: Getirilen en iyi parçanın güven skoru eşik değerinin (`0.61`) altındaysa LLM hiç çağrılmaz; doğrudan `"Belgelerde bu bilgi bulunmamaktadır."` yanıtı dönülür.
  3. **Katman 3 — Yorumsuz Çıkarım (`temperature = 0`, `num_ctx = 6144`)**: Tüm model çağrılarında rastgelelik sıfırlanır ve 8 parçalık bağlam kırpılmadan tam işlenir.
  4. **Katman 4 — Zorunlu Kaynak ve Sayfa Atfı**: Sistem promptu her bilginin sonuna `[1]`, `[2]` formatında PDF adı ve sayfa numarası eklenmesini zorunlu kılar.
  5. **Katman 5 — Kelime Örtüşme Kontrolü & Extractive Fallback**: Üretilen yanıtın getirilen kaynak parçalarla kelime örtüşme oranını (`compute_lexical_overlap`) denetler; uydurma riski varsa LLM yanıtını iptal edip belgedeki orijinal ham cümleyi doğrudan ekrana basar.

---

## 🏛️ Sistem Mimarisi ve Klasör Yapısı

```text
local-hybrid-rag/
├── .streamlit/
│   └── config.toml         # Kurumsal arayüz tema yapılandırması
├── assets/
│   └── asu_logo.png        # Kurumsal başlık logosu
├── data/
│   ├── docs/               # Aksaray Üniversitesi 26 gerçek mevzuat/yönerge PDF belgesi (315 parça)
│   └── testset.json        # 23 soruluk (19 gerçek mevzuat + 4 tuzak) akademik doğrulama veri seti
├── src/
│   ├── config.py           # Model adları, güven eşikleri (0.61), RRF k=60 ve parçalama ayarları
│   ├── ingest.py           # PyPDF + EBYS temizleme, ~500 token cümle duyarlı bölme, ChromaDB + SQLite kayıt
│   ├── retrieval.py        # RAG-Fusion, Vektör + BM25 hibrit arama, RRF (k=60) ve çok dilli FlashRank
│   ├── guardrails.py       # 5 katmanlı halüsinasyon kalkanı ve doğrulama kontrolleri
│   ├── llm.py              # Ollama bağlantısı, deterministik yanıt üretimi ve bütünsel belge özetleme
│   ├── api.py              # FastAPI + Pydantic REST uçları (/ingest, /ask, /summarize, /health)
│   ├── ask.py              # Rich destekli CLI (--fusion, --compare, --show-chunks parametreleri)
│   └── evaluate.py         # 4 arama modunu kıyaslayıp Hit%, MRR, Sadakat ve Reddetme% hesaplayan motor
├── app.py                  # Kurumsal Streamlit web arayüzü (PDF yükleme, sohbet, tıklanabilir kanıt panelleri)
├── requirements.txt
└── README.md
```

---

## 📊 Akademik Doğrulama ve Kıyaslama Sonuçları (`src/evaluate.py`)

Aksaray Üniversitesi Öğrenci İşleri Daire Başkanlığı'na ait **26 gerçek mevzuat ve yönerge PDF'i (315 parça)** ile hazırlanan `data/testset.json` (**19 gerçek mevzuat sorusu + 4 belgede olmayan tuzak soru**) üzerinde yerel `bge-m3` + `qwen2.5` + çok dilli `ms-marco-MultiBERT-L-12` modelleriyle (`python -m src.evaluate`, `Top-K = 4`) elde edilen gerçek performans sonuçları:

| Arama Modu | Hit% (İsabet) | MRR (Sıra Kalitesi) | Sadakat (Groundedness%) | Tuzak Reddetme% | Ort. Süre |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Yalnızca Vektör (ChromaDB `bge-m3`)** | %100.00 | 0.8333 | %100.00 | %100.00 | 6908.5 ms |
| **2. Yalnızca BM25 (`rank-bm25`)** | %94.74 | 0.8816 | %95.65 | %100.00 | 5585.4 ms |
| **3. Hibrit RRF ($k=60$)** | %100.00 | 0.8947 | %99.99 | %100.00 | 5644.6 ms |
| **4. Hibrit + FlashRank (`ms-marco-MultiBERT-L-12` CPU)** | **%100.00** | **0.9211** | **%99.92** | **%100.00** | 9832.1 ms |

- **Kademeli Hibrit Kazanç**: Yalnızca Vektör araması tüm belgeleri yakalasa da (`%100.00 Hit`) sıra kalitesinde `0.8333 MRR`'da kalmakta; yalnızca BM25 sıra kalitesini `0.8816 MRR`'a taşırken kelime uyumsuzluğunda belge kaçırmaktadır (`%94.74 Hit`). **Hibrit RRF ($k=60$)** her iki tekil yöntemi geride bırakarak `%100.00 Hit` ve `0.8947 MRR` sağlamakta; **Hibrit + Çok Dilli FlashRank** ise `%100.00 Hit` ve **`0.9211 MRR`** ile en yüksek sıralama kalitesine ulaşmaktadır.
- **Tuzak Soru Reddetme (%100.00)**: Mevzuatlarda yer almayan 4 tuzak sorunun tamamı 5 katmanlı halüsinasyon kalkanı (`CONFIDENCE_THRESHOLD = 0.61`) tarafından yakalanarak sıfır halüsinasyonla reddedilmiştir.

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
python -m src.ask "Elektronik Yoklama Sistemi üzerinden alınan yoklama süresi en fazla kaç dakikadır?" --show-chunks

# RAG-Fusion + 3 Arama Modunu (Vektör, BM25, Hibrit+FlashRank) yan yana kıyaslama
python -m src.ask "Elektronik Yoklama Sistemi üzerinden alınan yoklama süresi en fazla kaç dakikadır?" --fusion --compare --show-chunks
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
