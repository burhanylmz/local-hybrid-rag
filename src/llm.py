"""
Yerel LLM (Ollama qwen2.5) Çıkarım ve Belge Özetleme Modülü (src/llm.py)
------------------------------------------------------------------------
1. Ollama üzerinde `qwen2.5` modelini `temperature=0` ile deterministik olarak çağırır.
2. 5 Katmanlı Halüsinasyon Kalkanını (`guardrails.py`) uçtan uca işletir.
3. "Bu belge ne anlatıyor / özetle" gibi genel sorularda parça aramasını atlayıp
   tüm belgeyi bağlama alan `summarize_document` fonksiyonunu barındırır.
"""

from __future__ import annotations

import re
import time

from . import config
from .guardrails import (
    build_extractive_fallback,
    extract_citation_indices,
    is_refusal_response,
    layer1_validate_input,
    layer2_check_confidence,
    layer3_generation_options,
    layer4_build_cited_prompt,
    layer5_verify_and_fallback,
)
from .ingest import fetch_document_chunks, is_ollama_reachable, list_indexed_documents
from .retrieval import RetrievalMode, retrieve_chunks

_SUMMARY_INTENT_KEYWORDS = (
    "bu belge ne anlatıyor",
    "belgeyi özetle",
    "özet çıkar",
    "genel özeti",
    "dokümanı özetle",
    "dosyayı özetle",
    "ne hakkında",
)


def is_global_summary_query(query: str) -> bool:
    """Sorgunun genel bir belge özetleme talebi olup olmadığını tespit eder."""
    q_low = query.strip().lower()
    return any(kw in q_low for kw in _SUMMARY_INTENT_KEYWORDS)


def _call_ollama_chat(system_prompt: str, user_prompt: str) -> str | None:
    """
    Ollama Python istemcisiyle `qwen2.5` modelini `temperature=0` (Katman 3)
    parametresiyle çağırır. Servis kapalıysa None döner.
    """
    if not is_ollama_reachable():
        return None
    try:
        import ollama

        client = ollama.Client(host=config.OLLAMA_HOST, timeout=15.0)
        response = client.chat(
            model=config.LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options=layer3_generation_options(),
        )
        content = response["message"]["content"] if isinstance(response, dict) else response.message.content
        return (content or "").strip()
    except Exception:
        return None


def summarize_document(document_name: str | None = None) -> dict:
    """
    "Bu belge ne anlatıyor / özetle" gibi genel sorularda parça aramasını atlayıp
    SQLite'taki tüm belge parçalarını sayfa sırasıyla bağlama alarak bütünsel özet üretir.
    """
    t0 = time.perf_counter()
    available_docs = list_indexed_documents()
    if not available_docs:
        return {
            "document_name": document_name or "",
            "summary": "Veritabanında henüz indekslenmiş bir PDF belgesi bulunmamaktadır.",
            "page_count": 0,
            "chunk_count": 0,
            "elapsed_ms": 0,
        }

    target_doc = document_name if (document_name and document_name in available_docs) else available_docs[0]
    if document_name and document_name not in available_docs:
        # Dosya adı kısmi eşleşme kontrolü
        for doc in available_docs:
            if document_name.lower() in doc.lower():
                target_doc = doc
                break

    doc_chunks = fetch_document_chunks(target_doc)
    if not doc_chunks:
        return {
            "document_name": target_doc,
            "summary": f"'{target_doc}' belgesi için içerik bulunamadı.",
            "page_count": 0,
            "chunk_count": 0,
            "elapsed_ms": 0,
        }

    pages = sorted({int(c["page_number"]) for c in doc_chunks})
    full_document_text = "\n\n".join(
        f"[Sayfa {c['page_number']}]\n{c['raw_text']}" for c in doc_chunks
    )

    system_prompt = (
        "Sen kurumsal bir belge analistisin. Sana verilen tam belge metnini "
        "yalnızca belgedeki gerçeklere dayanarak, sayfa numaralarına [Sayfa X] şeklinde "
        "atıf yaparak Türkçe ve maddeler halinde özetle. Asla dışarıdan bilgi ekleme."
    )
    user_prompt = (
        f"BELGE ADI: {target_doc}\n"
        f"TOPLAM SAYFA: {len(pages)}\n\n"
        f"TAM METİN:\n{full_document_text}\n\n"
        f"Lütfen bu belgenin kapsamını ve temel maddelerini özetle."
    )

    llm_summary = _call_ollama_chat(system_prompt, user_prompt)
    if not llm_summary:
        # Çevrimdışı deterministik bütünsel belge özeti (her sayfadan anahtar cümleler)
        page_highlights: list[str] = []
        for p_num in pages:
            p_chunks = [c["raw_text"] for c in doc_chunks if int(c["page_number"]) == p_num]
            combined = " ".join(p_chunks).strip()
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", combined) if len(s.strip()) > 15]
            preview = " ".join(sentences[:2]) if sentences else combined[:240]
            page_highlights.append(f"- **Sayfa {p_num}**: {preview} [Sayfa {p_num}]")

        llm_summary = (
            f"**{target_doc}** belgesi toplam **{len(pages)} sayfa** ve **{len(doc_chunks)} parçadan** oluşmaktadır:\n\n"
            + "\n".join(page_highlights)
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000)
    return {
        "document_name": target_doc,
        "summary": llm_summary,
        "page_count": len(pages),
        "chunk_count": len(doc_chunks),
        "elapsed_ms": elapsed_ms,
    }


def answer_question(
    query: str,
    mode: RetrievalMode = "hybrid_rerank",
    top_k: int = config.FINAL_TOP_K,
    use_fusion: bool = False,
) -> dict:
    """
    5 Katmanlı Halüsinasyon Kalkanı ile korunan uçtan uca kurumsal RAG soru-cevap fonksiyonu.
    """
    t_start = time.perf_counter()

    # --- KATMAN 1: Girdi Denetimi ---
    is_valid_input, cleaned_or_msg = layer1_validate_input(query)
    if not is_valid_input:
        return {
            "question": query,
            "answer": cleaned_or_msg,
            "refused": True,
            "guardrail_triggered": "Layer 1: Girdi Denetimi (Geçersiz/Kısa Sorgu)",
            "used_extractive_fallback": False,
            "confidence": 0.0,
            "lexical_overlap": 0.0,
            "mode": mode,
            "use_fusion": use_fusion,
            "fusion_queries": [],
            "citations": [],
            "chunks": [],
            "timings_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": 0},
        }

    cleaned_query = cleaned_or_msg

    # Bütünsel belge özetleme niyeti varsa doğrudan summarize_document çağır
    if is_global_summary_query(cleaned_query):
        docs = list_indexed_documents()
        matched_doc = None
        for d in docs:
            if d.lower() in cleaned_query.lower() or d.rsplit(".", 1)[0].lower() in cleaned_query.lower():
                matched_doc = d
                break
        sum_res = summarize_document(matched_doc)
        total_ms = round((time.perf_counter() - t_start) * 1000)
        return {
            "question": query,
            "answer": sum_res["summary"],
            "refused": False,
            "guardrail_triggered": None,
            "used_extractive_fallback": False,
            "confidence": 1.0,
            "lexical_overlap": 1.0,
            "mode": "summarize_document",
            "use_fusion": False,
            "fusion_queries": [cleaned_query],
            "citations": [],
            "chunks": [],
            "timings_ms": {"retrieval_ms": 0, "generation_ms": total_ms, "total_ms": total_ms},
        }

    # --- ARAMA KATMANI (Retrieval + RRF + FlashRank) ---
    t_ret_start = time.perf_counter()
    ret_bundle = retrieve_chunks(
        cleaned_query,
        mode=mode,
        top_k=top_k,
        use_fusion=use_fusion,
    )
    t_ret_end = time.perf_counter()
    chunks = ret_bundle["chunks"]
    fusion_queries = ret_bundle["queries"]

    # --- KATMAN 2: Güven Eşiği Denetimi ---
    passed_confidence, best_conf = layer2_check_confidence(chunks)
    if not passed_confidence:
        total_ms = round((time.perf_counter() - t_start) * 1000)
        ret_ms = round((t_ret_end - t_ret_start) * 1000)
        return {
            "question": query,
            "answer": config.STANDARD_REFUSAL_MESSAGE,
            "refused": True,
            "guardrail_triggered": f"Layer 2: Güven Eşiği Altında ({best_conf:.3f} < {config.CONFIDENCE_THRESHOLD})",
            "used_extractive_fallback": False,
            "confidence": best_conf,
            "lexical_overlap": 1.0,
            "mode": mode,
            "use_fusion": use_fusion,
            "fusion_queries": fusion_queries,
            "citations": [],
            "chunks": chunks,
            "timings_ms": {"retrieval_ms": ret_ms, "generation_ms": 0, "total_ms": total_ms},
        }

    # --- KATMAN 3 & 4: temperature=0 ve Zorunlu Kaynak Atıflı Prompt ---
    t_gen_start = time.perf_counter()
    sys_prompt, usr_prompt = layer4_build_cited_prompt(cleaned_query, chunks)
    raw_llm_output = _call_ollama_chat(sys_prompt, usr_prompt)

    # --- KATMAN 5: Kelime Örtüşme Kontrolü & Extractive Fallback ---
    if raw_llm_output is None:
        # Ollama servisi aktif değilse Katman 5 Extractive Fallback doğrudan devreye girer
        final_answer = build_extractive_fallback(cleaned_query, chunks)
        used_fallback = True
        guardrail_note = "Layer 5: Extractive Fallback (Doğrudan Metinden Alıntı)"
        verification = layer5_verify_and_fallback(cleaned_query, final_answer, chunks)
        overlap_ratio = verification["overlap_ratio"]
    else:
        verification = layer5_verify_and_fallback(cleaned_query, raw_llm_output, chunks)
        final_answer = verification["final_answer"]
        used_fallback = verification["used_extractive_fallback"]
        overlap_ratio = verification["overlap_ratio"]
        guardrail_note = (
            f"Layer 5: Extractive Fallback ({verification['fallback_reason']})"
            if used_fallback
            else None
        )

    t_gen_end = time.perf_counter()
    refused = is_refusal_response(final_answer)

    # Atıf listesini yapılandır ([1], [2] -> dosya adı, sayfa numarası, ham metin)
    cited_indices = extract_citation_indices(final_answer)
    if not cited_indices and not refused and chunks:
        cited_indices = [1]

    citations: list[dict] = []
    for idx, chunk in enumerate(chunks, start=1):
        citations.append(
            {
                "ref_id": idx,
                "label": f"[{idx}]",
                "document_name": chunk["document_name"],
                "page_number": chunk["page_number"],
                "chunk_id": chunk["chunk_id"],
                "confidence": chunk["confidence"],
                "raw_text": chunk["raw_text"],
                "cited_in_answer": idx in cited_indices,
            }
        )

    ret_ms = round((t_ret_end - t_ret_start) * 1000)
    gen_ms = round((t_gen_end - t_gen_start) * 1000)
    total_ms = round((t_gen_end - t_start) * 1000)

    return {
        "question": query,
        "answer": final_answer,
        "refused": refused,
        "guardrail_triggered": guardrail_note,
        "used_extractive_fallback": used_fallback,
        "confidence": best_conf,
        "lexical_overlap": overlap_ratio,
        "mode": mode,
        "use_fusion": use_fusion,
        "fusion_queries": fusion_queries,
        "citations": [] if refused else citations,
        "chunks": chunks,
        "timings_ms": {
            "retrieval_ms": ret_ms,
            "generation_ms": gen_ms,
            "total_ms": total_ms,
        },
    }
