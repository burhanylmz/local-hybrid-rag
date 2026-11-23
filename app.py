"""
Streamlit Web Arayüzü (app.py)
------------------------------
Özellikler:
  - Sol panelden çoklu PDF yükleme, ChromaDB + SQLite indeksleme ve bütünsel belge özetleme.
  - Arama modu seçimi (Vektör, BM25, Hibrit RRF, Hibrit + FlashRank) ve RAG-Fusion anahtarı.
  - Ana ekranda kurumsal sohbet geçmişi, 5 katmanlı halüsinasyon kalkanı rozetleri.
  - Yanıt altındaki `[1]`, `[2]` atıflarına tıklandığında ilgili PDF sayfasının ham metnini
    ve skor detaylarını gösteren açılır kanıt panelleri.
"""

from __future__ import annotations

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
    page_title="Yerel Kurumsal Hibrit RAG",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Yerel Kurumsal Hibrit RAG Sistemi")
st.caption(
    f"%100 Çevrimdışı (Offline) • Ollama (`{config.LLM_MODEL_NAME}` & `{config.EMBEDDING_MODEL_NAME}` 1024-dim) "
    f"• ChromaDB + SQLite + BM25 • RRF (k={config.RRF_K}) • FlashRank CPU • 5 Katmanlı Halüsinasyon Kalkanı"
)

# ---------------------------------------------------------------------------
# Sol Panel: PDF Yükleme, İndeksleme, Arama Ayarları ve Bütünsel Özetleme
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📂 Belge Yönetimi & İndeksleme")
    uploaded_pdfs = st.file_uploader(
        "Kurumsal PDF Belgelerini Yükleyin",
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

    col_m1, col_m2 = st.columns(2)
    docs_list = list_indexed_documents()
    col_m1.metric("PDF Belge", len(docs_list))
    col_m2.metric("Toplam Parça", count_indexed_chunks())

    st.divider()
    st.header("⚙️ Hibrit Arama & Kalkan Ayarları")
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
    use_fusion = st.toggle("RAG-Fusion (Çoklu Sorgu Türetimi)", value=False)
    top_k = st.slider("Seçilecek Parça Sayısı (Top-K)", min_value=2, max_value=8, value=config.FINAL_TOP_K)

    if docs_list:
        st.divider()
        st.header("📑 Bütünsel Belge Özetleme")
        st.caption("Parça aramasını atlayıp seçilen PDF belgesinin tüm sayfalarını özetler.")
        doc_to_summarize = st.selectbox("Özetlenecek PDF Belgesi", options=docs_list)
        if st.button("📝 Belgeyi Özetle", use_container_width=True):
            with st.spinner(f"{doc_to_summarize} bütünsel olarak özetleniyor..."):
                sum_res = summarize_document(doc_to_summarize)
                st.session_state["last_doc_summary"] = sum_res

    if st.session_state.get("last_doc_summary"):
        s_data = st.session_state["last_doc_summary"]
        with st.expander(f"📘 {s_data['document_name']} Özeti ({s_data['page_count']} Sayfa)", expanded=True):
            st.markdown(s_data["summary"])

# ---------------------------------------------------------------------------
# Ana Ekran: Sohbet Geçmişi ve Tıklanabilir Sayfa / Kanıt Panelleri
# ---------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []


def render_evidence_panels(turn_data: dict) -> None:
    """
    Yanıt altındaki [1], [2] kaynak atıflarına tıklandığında ilgili PDF sayfasının
    ham metnini ve parça skorlarını gösteren açılır kanıt panellerini oluşturur.
    """
    meta_cols = st.columns(4)
    meta_cols[0].caption(f"🎯 **Güven Skoru:** `{turn_data.get('confidence', 0.0):.3f}`")
    meta_cols[1].caption(f"🔗 **Kelime Örtüşmesi:** `{turn_data.get('lexical_overlap', 0.0):.2f}`")
    meta_cols[2].caption(f"⚡ **Yanıt Süresi:** `{turn_data.get('timings_ms', {}).get('total_ms', 0)} ms`")
    meta_cols[3].caption(f"🧭 **Mod:** `{turn_data.get('mode', '-')}`")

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
                st.markdown(
                    f"**Eşleşen Parça Metni (`{cit['chunk_id']}`):**\n\n"
                    f"> {cit['raw_text']}"
                )
                full_page_raw = fetch_page_text(cit["document_name"], int(cit["page_number"]))
                if full_page_raw and full_page_raw.strip() != cit["raw_text"].strip():
                    st.divider()
                    st.markdown(f"**📖 {cit['document_name']} — Sayfa {cit['page_number']} Tam Ham Metni:**")
                    st.text(full_page_raw)


for msg in st.session_state["chat_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("details"):
            render_evidence_panels(msg["details"])

user_query = st.chat_input("Kurumsal belgeleriniz hakkında bir soru sorun (Örn: Yıllık izin kaç iş günüdür?)...")
if user_query:
    st.session_state["chat_history"].append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        if count_indexed_chunks() == 0:
            err_msg = "Veritabanında henüz indekslenmiş belge yok. Lütfen sol panelden **Belgeleri İndeksle** butonuna tıklayın."
            st.warning(err_msg)
            st.session_state["chat_history"].append({"role": "assistant", "content": err_msg})
        else:
            with st.spinner("Hibrit arama, FlashRank yeniden sıralama ve 5 katmanlı kalkan çalıştırılıyor..."):
                result = answer_question(
                    query=user_query,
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
