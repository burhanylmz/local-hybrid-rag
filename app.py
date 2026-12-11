"""
Streamlit Web Arayüzü (app.py)
------------------------------
Aksaray Üniversitesi — Öğrenci İşleri Daire Başkanlığı Kurumsal Kimliğine
uyumlu, %100 çevrimdışı Yerel Hibrit Mevzuat Asistanı arayüzü.

Özellikler:
  - Sol panelden çoklu PDF yükleme, ChromaDB + SQLite indeksleme, KPI kartları ve
    arama/kalkan ayarları (Hibrit + FlashRank, RRF, Vektör, BM25, RAG-Fusion, Top-K).
  - Ana sohbet alanında bütünsel belge özetleme çubuğu, tek tıkla başlatılabilen örnek
    soru ve halüsinasyon kalkanı test çipleri.
  - Yanıt altındaki rozet şeridi ve `[1]`, `[2]` atıflarına tıklandığında ilgili
    PDF sayfasının ham metnini gösteren açılır kanıt panelleri.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path

import streamlit as st

from src import config
from src.ingest import (
    count_indexed_chunks,
    fetch_page_text,
    ingest_directory,
    list_indexed_documents,
)
from src.llm import answer_question, summarize_document

st.set_page_config(
    page_title="Aksaray Üniversitesi — Öğrenci İşleri Mevzuat Asistanı",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_asu_logo_html() -> str:
    """Yerel ASÜ logosunu base64 gömülü HTML <img> olarak yükler (%100 çevrimdışı)."""
    logo_path = Path(__file__).resolve().parent / "assets" / "asu_logo.png"
    if not logo_path.exists():
        return '<div class="asu-logo-fallback">ASÜ</div>'
    b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{b64}" class="asu-logo" alt="Aksaray Üniversitesi Logosu" />'


st.markdown(
    """
    <style>
    /* Genel Sayfa ve Tipografi Düzeni */
    .stApp {
        background-color: #f8fafc;
        font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif;
        color: #0f172a;
    }
    header[data-testid="stHeader"] {
        background: rgba(248, 250, 252, 0.88);
        backdrop-filter: blur(6px);
    }
    .block-container {
        padding-top: 3.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1180px !important;
    }

    /* Aksaray Üniversitesi Hero Banner (Yüksek Kontrastlı) */
    .asu-header {
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(circle at 88% 18%, rgba(255, 198, 0, 0.16) 0%, transparent 42%),
            repeating-linear-gradient(
                135deg,
                rgba(255, 255, 255, 0.03) 0px,
                rgba(255, 255, 255, 0.03) 12px,
                transparent 12px,
                transparent 24px
            ),
            linear-gradient(115deg, #002147 0%, #01497c 55%, #015f99 100%);
        border-bottom: 4px solid #ffc600;
        border-radius: 14px;
        padding: 20px 26px;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 20px;
        box-shadow: 0 10px 28px rgba(0, 33, 71, 0.18);
    }
    .asu-header-left {
        display: flex;
        align-items: center;
        gap: 18px;
        min-width: 0;
    }
    .asu-logo-wrap {
        flex-shrink: 0;
        width: 72px;
        height: 72px;
        background: #ffffff;
        border-radius: 12px;
        padding: 5px;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.20);
        border: 2px solid rgba(255, 198, 0, 0.75);
    }
    .asu-logo {
        max-height: 60px;
        max-width: 60px;
        width: auto;
        height: auto;
        object-fit: contain;
    }
    .asu-logo-fallback {
        width: 60px;
        height: 60px;
        border-radius: 8px;
        background: #ffc600;
        color: #002147;
        font-weight: 800;
        font-size: 20px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .asu-header-text {
        display: flex;
        flex-direction: column;
        gap: 4px;
        min-width: 0;
    }
    .asu-uni-eyebrow {
        color: #ffc600 !important;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
    }
    .asu-dept-title {
        color: #ffffff !important;
        font-size: 24px;
        font-weight: 700;
        line-height: 1.22;
        letter-spacing: -0.01em;
    }
    .asu-dept-subtitle {
        color: #dbeafe !important;
        font-size: 13.5px;
        font-weight: 400;
        line-height: 1.4;
    }
    .asu-status-grid {
        display: grid;
        grid-template-columns: repeat(2, max-content);
        gap: 8px;
        flex-shrink: 0;
    }
    .asu-status-badge {
        background: rgba(255, 255, 255, 0.13);
        border: 1px solid rgba(255, 255, 255, 0.24);
        backdrop-filter: blur(6px);
        color: #ffffff !important;
        font-size: 12px;
        font-weight: 600;
        padding: 6px 11px;
        border-radius: 999px;
        white-space: nowrap;
        text-align: center;
    }

    /* Sol Kenar Çubuğu & KPI Kartları */
    section[data-testid="stSidebar"] {
        background-color: #f8fafc;
        border-right: 1px solid #e2e8f0;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #002147 !important;
        font-weight: 700;
    }
    .asu-kpi-row {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
        margin: 8px 0 4px 0;
    }
    .asu-kpi-card {
        background: #ffffff;
        border: 1px solid #dbe5f0;
        border-top: 3px solid #015f99;
        border-radius: 10px;
        padding: 10px 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .asu-kpi-value {
        color: #002147;
        font-size: 22px;
        font-weight: 700;
        line-height: 1.15;
    }
    .asu-kpi-label {
        color: #64748b;
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 2px;
    }

    /* Butonlar */
    div.stButton > button[kind="primary"] {
        background-color: #015f99;
        border: 1px solid #015f99;
        color: #ffffff !important;
        font-weight: 600;
        border-radius: 8px;
        transition: all 0.15s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #002147;
        border-color: #ffc600;
        color: #ffffff !important;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        color: #0f172a;
        font-weight: 500;
        border-radius: 8px;
        transition: all 0.15s ease;
    }
    div.stButton > button[kind="secondary"]:hover {
        border-color: #015f99;
        color: #015f99;
        background-color: #f0f7ff;
    }

    /* Karşılama Kartı */
    .asu-welcome-card {
        background: #ffffff;
        border: 1px solid #dbe5f0;
        border-left: 5px solid #015f99;
        border-radius: 12px;
        padding: 18px 22px;
        margin: 8px 0 14px 0;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .asu-welcome-title {
        color: #002147;
        font-size: 17px;
        font-weight: 700;
        margin-bottom: 4px;
    }
    .asu-welcome-desc {
        color: #475569;
        font-size: 13.5px;
        line-height: 1.5;
    }

    /* Sohbet Mesajları & Kanıt Kartları */
    div[data-testid="stChatMessage"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 10px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stExpander"] {
        background-color: #ffffff;
        border: 1px solid #dbe5f0;
        border-left: 4px solid #015f99;
        border-radius: 8px;
        margin-bottom: 6px;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    div[data-testid="stExpander"]:hover {
        border-left-color: #ffc600;
        box-shadow: 0 2px 8px rgba(1, 95, 153, 0.08);
    }

    /* Meta Rozet Şeridi */
    .asu-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 10px 0 8px 0;
    }
    .asu-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        background: #f1f5f9;
        color: #1e293b;
        border: 1px solid #cbd5e1;
    }
    .asu-pill-ok {
        background: #ecfdf5;
        color: #065f46;
        border-color: #a7f3d0;
    }
    .asu-pill-warn {
        background: #fef2f2;
        color: #991b1b;
        border-color: #fecaca;
    }
    .asu-pill-accent {
        background: #eff6ff;
        color: #015f99;
        border-color: #bfdbfe;
    }

    /* Kaynak Alıntı Kutusu */
    .asu-quote-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #015f99;
        border-radius: 6px;
        padding: 12px 14px;
        font-size: 13.5px;
        line-height: 1.55;
        color: #1e293b;
        margin: 6px 0 10px 0;
    }

    @media (max-width: 900px) {
        .asu-header {
            flex-direction: column;
            align-items: flex-start;
        }
        .asu-status-grid {
            grid-template-columns: repeat(2, auto);
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sol Kenar Çubuğu: Belge Yönetimi, KPI Kartları ve Arama/Kalkan Ayarları
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📂 Belge Yönetimi & İndeksleme")
    uploaded_pdfs = st.file_uploader(
        "Mevzuat / Yönerge PDF'lerini Yükleyin",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_pdfs:
        config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
        for pdf_file in uploaded_pdfs:
            target_path = config.DOCS_DIR / pdf_file.name
            target_path.write_bytes(pdf_file.getbuffer())
        st.success(f"{len(uploaded_pdfs)} PDF dosyası `data/docs/` klasörüne kaydedildi.")

    if st.button("🔄 Belgeleri İndeksle (ChromaDB + SQLite)", type="primary", use_container_width=True):
        with st.spinner("PDF sayfaları ayrıştırılıyor, ~500 token parçalara bölünüyor ve vektörleniyor..."):
            summary = ingest_directory(config.DOCS_DIR, clear_existing=True)
        st.success(
            f"{summary['total_documents']} PDF işlendi, {summary['total_chunks']} parça indekslendi!"
        )

    docs_list = list_indexed_documents()
    chunk_count = count_indexed_chunks()

    st.markdown(
        f"""
        <div class="asu-kpi-row">
            <div class="asu-kpi-card">
                <div class="asu-kpi-value">{len(docs_list)}</div>
                <div class="asu-kpi-label">PDF Belge</div>
            </div>
            <div class="asu-kpi-card">
                <div class="asu-kpi-value">{chunk_count}</div>
                <div class="asu-kpi-label">Toplam Parça</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("### ⚙️ Hibrit Arama & Kalkan Ayarları")
    selected_mode = st.selectbox(
        "Arama Motoru Modu",
        options=["hybrid_rerank", "hybrid_rrf", "vector", "bm25"],
        format_func=lambda m: {
            "hybrid_rerank": "4. Hibrit RRF + FlashRank (Önerilen)",
            "hybrid_rrf": "3. Hibrit RRF (k=60)",
            "vector": "1. Yalnızca Vektör (ChromaDB bge-m3)",
            "bm25": "2. Yalnızca BM25 (rank-bm25)",
        }[m],
        index=0,
    )
    use_fusion = st.toggle(
        "RAG-Fusion (Çoklu Sorgu Türetimi)",
        value=config.DEFAULT_USE_FUSION,
        help="Açık olduğunda sorunuzdan eş anlamlı 3-4 alternatif arama sorgusu daha üretilir ve hepsi birden aranıp RRF ile birleştirilir. Belgede farklı kelimeler geçiyorsa isabeti artırır.",
    )
    top_k = st.slider(
        "Seçilecek Parça Sayısı (Top-K)",
        min_value=2,
        max_value=12,
        value=config.FINAL_TOP_K,
        help="Arama ve FlashRank yeniden sıralaması sonrasında modele bağlam (kanıt) olarak gönderilecek en alakalı metin parçası sayısıdır (Varsayılan: 8).",
    )

    st.divider()
    if st.button("🗑️ Sohbeti Temizle", use_container_width=True):
        st.session_state["chat_history"] = []
        st.session_state.pop("pending_query", None)

# ---------------------------------------------------------------------------
# Üst Hero Banner (Aksaray Üniversitesi Kurumsal Kimliği)
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="asu-header">
        <div class="asu-header-left">
            <div class="asu-logo-wrap">{_load_asu_logo_html()}</div>
            <div class="asu-header-text">
                <div class="asu-uni-eyebrow">AKSARAY ÜNİVERSİTESİ • ÖĞRENCİ İŞLERİ DAİRE BAŞKANLIĞI</div>
                <div class="asu-dept-title" style="color: #ffffff !important;">Yerel Hibrit Mevzuat Asistanı</div>
                <div class="asu-dept-subtitle">
                    Resmi Yönetmelik ve Yönergeler Üzerinde Kaynaklı, Sıfır Halüsinasyonlu Sorgulama
                </div>
            </div>
        </div>
        <div class="asu-status-grid">
            <div class="asu-status-badge">🟢 %100 Çevrimdışı</div>
            <div class="asu-status-badge">📚 {len(docs_list)} Mevzuat</div>
            <div class="asu-status-badge">🧩 {chunk_count} Parça</div>
            <div class="asu-status-badge">🛡️ 5 Katmanlı Kalkan</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Ana Ekran: Bütünsel Özetleme Çubuğu, Hızlı Başlangıç ve Sohbet Akışı
# ---------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

if docs_list:
    with st.container(border=True):
        sum_col1, sum_col2 = st.columns([4, 1.3], vertical_alignment="bottom")
        with sum_col1:
            doc_to_summarize = st.selectbox(
                "📑 Bütünsel Belge Özetleme — PDF Seçin",
                options=docs_list,
                help="Parça aramasını atlayıp seçilen PDF'in tüm sayfalarını tek seferde özetler ve sonucu aşağıdaki sohbet akışına ekler.",
            )
        with sum_col2:
            summarize_clicked = st.button("📝 Sohbette Özetle", type="primary", use_container_width=True)

    if summarize_clicked:
        with st.spinner(f"{doc_to_summarize} bütünsel olarak özetleniyor..."):
            sum_res = summarize_document(doc_to_summarize)
        st.session_state["chat_history"].append(
            {
                "role": "user",
                "content": f"📑 **{doc_to_summarize}** belgesinin bütünsel özetini çıkar.",
            }
        )
        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "content": sum_res["summary"],
                "summary_meta": {
                    "document_name": sum_res["document_name"],
                    "page_count": sum_res["page_count"],
                    "chunk_count": sum_res["chunk_count"],
                    "elapsed_ms": sum_res["elapsed_ms"],
                },
            }
        )
        st.rerun()


def render_evidence_panels(turn_data: dict) -> None:
    """
    Yanıt altındaki performans rozetlerini ve [1], [2] kaynak atıflarına
    tıklandığında ilgili PDF sayfasının ham metnini gösteren kanıt panellerini oluşturur.
    """
    conf = float(turn_data.get("confidence", 0.0))
    overlap = float(turn_data.get("lexical_overlap", 0.0))
    total_ms = int(turn_data.get("timings_ms", {}).get("total_ms", 0))
    mode_label = html.escape(str(turn_data.get("mode", "-")))
    refused = bool(turn_data.get("refused", False))

    conf_cls = "asu-pill-warn" if (refused or conf < config.CONFIDENCE_THRESHOLD) else "asu-pill-ok"
    st.markdown(
        f"""
        <div class="asu-pill-row">
            <span class="asu-pill {conf_cls}">🎯 Güven: {conf:.3f}</span>
            <span class="asu-pill asu-pill-accent">🔗 Örtüşme: {overlap:.2f}</span>
            <span class="asu-pill">⚡ Süre: {total_ms} ms</span>
            <span class="asu-pill">🧭 Mod: {mode_label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if turn_data.get("guardrail_triggered"):
        st.warning(f"🛡️ **Halüsinasyon Kalkanı Devrede:** {turn_data['guardrail_triggered']}")

    if turn_data.get("use_fusion") and len(turn_data.get("fusion_queries", [])) > 1:
        with st.expander("🔀 RAG-Fusion Türetilen Alternatif Sorgular"):
            for idx, fq in enumerate(turn_data["fusion_queries"], start=1):
                st.write(f"`{idx}.` {fq}")

    citations = turn_data.get("citations") or []
    if citations:
        st.markdown("##### 📌 Tıklanabilir Kaynak ve Sayfa Kanıt Panelleri")
        for cit in citations:
            badge = "✅ Yanıtta Atıf Yapıldı" if cit.get("cited_in_answer") else "📄 Yardımcı Bağlam"
            expander_label = (
                f"{cit['label']} 📄 {cit['document_name']} — Sayfa {cit['page_number']} "
                f"(Güven: {cit['confidence']:.3f}) | {badge}"
            )
            with st.expander(expander_label, expanded=False):
                safe_chunk = html.escape(cit["raw_text"]).replace("\n", "<br>")
                st.markdown(
                    f"**Eşleşen Parça Metni (`{cit['chunk_id']}`):**\n"
                    f'<div class="asu-quote-box">{safe_chunk}</div>',
                    unsafe_allow_html=True,
                )
                full_page_raw = fetch_page_text(cit["document_name"], int(cit["page_number"]))
                if full_page_raw and full_page_raw.strip() != cit["raw_text"].strip():
                    st.divider()
                    st.markdown(f"**📖 {cit['document_name']} — Sayfa {cit['page_number']} Tam Ham Metni:**")
                    st.text(full_page_raw)


def render_summary_pills(s_meta: dict) -> None:
    """Bütünsel özetleme yanıtlarının altına temiz rozet şeridi çizer."""
    doc_esc = html.escape(str(s_meta.get("document_name", "")))
    pages = int(s_meta.get("page_count", 0))
    chunks = int(s_meta.get("chunk_count", 0))
    elapsed = int(s_meta.get("elapsed_ms", 0))
    st.markdown(
        f"""
        <div class="asu-pill-row">
            <span class="asu-pill asu-pill-accent">📘 Belge: {doc_esc}</span>
            <span class="asu-pill asu-pill-ok">📄 Kapsam: {pages} Sayfa / {chunks} Parça</span>
            <span class="asu-pill">⚡ Süre: {elapsed} ms</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def handle_user_query(query_text: str) -> None:
    """Kullanıcı sorusunu (chat_input veya hızlı başlangıç çipi) işler."""
    st.session_state["chat_history"].append({"role": "user", "content": query_text})
    with st.chat_message("user"):
        st.markdown(query_text)

    with st.chat_message("assistant"):
        if count_indexed_chunks() == 0:
            err_msg = "Veritabanında henüz indekslenmiş belge yok. Lütfen sol panelden **Belgeleri İndeksle** butonuna tıklayın."
            st.warning(err_msg)
            st.session_state["chat_history"].append({"role": "assistant", "content": err_msg})
        else:
            with st.spinner("Hibrit arama, FlashRank yeniden sıralama ve 5 katmanlı kalkan çalıştırılıyor..."):
                result = answer_question(
                    query=query_text,
                    mode=selected_mode,  # type: ignore[arg-type]
                    top_k=top_k,
                    use_fusion=use_fusion,
                )
            st.markdown(result["answer"])
            render_evidence_panels(result)
            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "details": result,
                }
            )


# Boş sohbet durumunda hoş geldin kartı ve tek tıkla denenebilen örnek sorular
if not st.session_state["chat_history"]:
    st.markdown(
        """
        <div class="asu-welcome-card">
            <div class="asu-welcome-title">🎓 Aksaray Üniversitesi Mevzuat Bilgi Asistanına Hoş Geldiniz</div>
            <div class="asu-welcome-desc">
                Aşağıdaki hazır sorulardan birini tek tıkla deneyebilir, yukarıdan herhangi bir yönetmeliği
                bütünsel olarak özetleyebilir veya alttaki sohbet kutusuna kendi sorunuzu yazabilirsiniz.
                Tüm yanıtlar <strong>ChromaDB + BM25 + RRF (k=60) + FlashRank</strong> ile bulunur ve
                <strong>[1], [2]</strong> sayfa kanıtlarıyla sunulur.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    quick_questions = [
        ("📌 Çift anadal başvuru AGNO şartı nedir?", "Çift anadal başvuru AGNO şartı nedir?"),
        ("📌 Elektronik yoklama türleri ve süresi nedir?", "Elektronik Yoklama Sistemi üzerinden alınan yoklama türleri nelerdir ve yoklama süresi en fazla kaç dakikadır?"),
        ("📌 Sınav sonuçlarına maddi hata itirazı kaç iş günü?", "Öğrenciler sınav sonuçlarına maddi hata gerekçesiyle ilan tarihinden itibaren kaç iş günü içinde ve nereye itiraz edebilir?"),
        ("📌 Veteriner Fakültesi süresi ve VEHİP nedir?", "Aksaray Üniversitesi Veteriner Fakültesinde eğitim-öğretim süresi kaç yıldır, 10. yarıyıl hangi programa ayrılmıştır ve eğitim planı en az kaç AKTS kredisini kapsar?"),
        ("🛡️ Tuzak Testi: Kampüs yemekhanesi öğle yemeği kaç TL?", "Aksaray Üniversitesi Merkez Kampüs yemekhanesinde öğle yemeği ücreti kaç TL'dir ve haftalık yemek menüsü nedir?"),
    ]
    q_cols = st.columns(2)
    for idx, (btn_label, q_payload) in enumerate(quick_questions):
        target_col = q_cols[idx % 2] if idx < 4 else st.container()
        with target_col:
            if st.button(btn_label, key=f"quick_q_{idx}", use_container_width=True):
                st.session_state["pending_query"] = q_payload
                st.rerun()

# Mevcut sohbet geçmişini çiz
for msg in st.session_state["chat_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("details"):
            render_evidence_panels(msg["details"])
        elif msg["role"] == "assistant" and msg.get("summary_meta"):
            render_summary_pills(msg["summary_meta"])

# Hızlı başlangıç çipinden gelen bekleyen soruyu veya chat_input'u çalıştır
pending_q = st.session_state.pop("pending_query", None)
user_query = st.chat_input(
    "Aksaray Üniversitesi mevzuatları hakkında bir soru sorun (Örn: Çift anadal başvuru AGNO şartı nedir?)..."
)
active_query = pending_q or user_query
if active_query:
    handle_user_query(active_query)
