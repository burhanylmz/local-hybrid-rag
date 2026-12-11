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

from collections import Counter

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
from .ingest import (
    clean_page_text,
    fetch_document_chunks,
    is_ollama_reachable,
    list_indexed_documents,
)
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

        client = ollama.Client(host=config.OLLAMA_HOST, timeout=180.0, trust_env=False)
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


_ORDINAL_DOT_RE = re.compile(r"\b(\d{1,2}|[IVX]{1,4})\.(?=\s)")
_ABBREV_DOT_RE = re.compile(r"\b(vb|dr|prof|doç|yrd|arş|gör|mad|bkz|örn|say|vd|vs|st)\.(?=\s)", re.IGNORECASE)
_REGULATORY_KEYWORDS = (
    "madde", "amaç", "kapsam", "zorunlu", "en az", "en fazla", "başvuru",
    "sınav", "yarıyıl", "kredi", "akts", "agno", "hak", "şart", "koşul",
    "iptal", "itiraz", "yürürlüğe", "başarılı", "başarısız", "not", "kontenjan",
    "devam", "muaf", "diploma", "kayıt", "süre",
)


def _split_turkish_sentences(text: str) -> list[str]:
    """
    Sıra sayıları (5., V.), tarihler ve kısaltmalar (vb., mad.) üzerinde bölmeden
    Türkçe cümle sınırlarına göre temiz cümle listesi üretir.
    """
    cleaned = clean_page_text(text)
    if not cleaned:
        return []
    normalized = re.sub(r"\s+", " ", cleaned).strip()
    sentinel = "\u0001"
    masked = _ORDINAL_DOT_RE.sub(lambda m: f"{m.group(1)}{sentinel}", normalized)
    masked = _ABBREV_DOT_RE.sub(lambda m: f"{m.group(1)}{sentinel}", masked)
    raw_parts = re.split(r"(?<=[.!?])\s+", masked)
    sentences: list[str] = []
    for part in raw_parts:
        restored = part.replace(sentinel, ".").strip()
        if restored:
            sentences.append(restored)
    return sentences


def _score_summary_sentence(sentence: str) -> float:
    """Bilgilendirici mevzuat cümlelerini puanlar; başlık/tanım kırıntılarını düşürür."""
    length = len(sentence)
    if length < 40 or length > 420:
        return -5.0

    low = sentence.lower()
    score = 0.0
    if 65 <= length <= 320:
        score += 2.0
    if "madde" in low:
        score += 2.5
    if re.search(r"\d", low):
        score += 1.5
    score += sum(1.0 for kw in _REGULATORY_KEYWORDS if kw in low)

    # Uzun "Tanımlar ... ifade eder." cümlelerini veya çıplak başlıkları geri planda tut
    if "ifade eder" in low and length > 260:
        score -= 2.5
    if sentence.isupper():
        score -= 4.0
    return score


def _build_extractive_document_summary(
    target_doc: str,
    doc_chunks: list[dict],
    pages: list[int],
) -> str:
    """
    Ollama çevrimdışı olduğunda tüm sayfaları tarayarak tekrarlayan üst/alt
    bilgileri eler, Amaç/Kapsam ve temel düzenleme maddelerini yapılandırılmış
    [Sayfa X] atıflı bütünsel özet olarak sunar.
    """
    per_page_sentences: dict[int, list[str]] = {}
    sentence_page_freq: Counter[str] = Counter()

    for p_num in pages:
        p_chunks = [c["raw_text"] for c in doc_chunks if int(c["page_number"]) == p_num]
        combined = " ".join(p_chunks).strip()
        sents = _split_turkish_sentences(combined)
        per_page_sentences[p_num] = sents
        for s in {s.lower() for s in sents}:
            sentence_page_freq[s] += 1

    # 2+ sayfada birebir tekrarlanan üst/alt şablon cümlelerini ele
    multi_page = len(pages) >= 2
    filtered_per_page: dict[int, list[str]] = {}
    for p_num in pages:
        filtered_per_page[p_num] = [
            s
            for s in per_page_sentences[p_num]
            if not (multi_page and sentence_page_freq[s.lower()] > 1)
        ]

    # 1. Amaç ve Kapsam maddelerini tespit et
    purpose_bullets: list[str] = []
    seen_texts: set[str] = set()
    for p_num in pages[:2]:
        for s in filtered_per_page.get(p_num, []):
            low = s.lower()
            if ("amac" in low or "amacı" in low or "kapsam" in low or "madde 1" in low or "madde 2" in low) and 40 <= len(s) <= 380:
                norm_s = s.lower()
                if norm_s not in seen_texts:
                    seen_texts.add(norm_s)
                    purpose_bullets.append(f"- {s} [Sayfa {p_num}]")
                if len(purpose_bullets) >= 2:
                    break
        if len(purpose_bullets) >= 2:
            break

    # 2. Tüm sayfalardan en bilgilendirici düzenleme maddelerini seç (maks ~10 madde)
    candidates: list[tuple[int, float, str]] = []
    for p_num in pages:
        page_sents = filtered_per_page.get(p_num, [])
        scored = sorted(
            ((_score_summary_sentence(s), s) for s in page_sents if s.lower() not in seen_texts),
            key=lambda x: x[0],
            reverse=True,
        )
        added_for_page = 0
        for sc, s in scored:
            if added_for_page >= 2:
                break
            if sc < 0.0 and len(page_sents) > 1:
                continue
            if s.lower() in seen_texts:
                continue
            seen_texts.add(s.lower())
            candidates.append((p_num, sc, s))
            added_for_page += 1

    # Uzun belgelerde en yüksek puanlı ilk 10 maddeyi sayfa sırasıyla tut
    if len(candidates) > 10:
        top_10 = sorted(candidates, key=lambda x: x[1], reverse=True)[:10]
        candidates = sorted(top_10, key=lambda x: x[0])

    # Fallback: filtre sonrası boş kalırsa sayfalardan ilk anlamlı metni al
    if not purpose_bullets and not candidates:
        for p_num in pages[:5]:
            p_sents = per_page_sentences.get(p_num, [])
            if p_sents:
                candidates.append((p_num, 0.0, p_sents[0][:300]))

    sections: list[str] = [
        f"**{target_doc}** belgesi toplam **{len(pages)} sayfa** ve **{len(doc_chunks)} parçadan** oluşmaktadır.\n"
    ]
    if purpose_bullets:
        sections.append("### 🎯 Amaç ve Kapsam\n" + "\n".join(purpose_bullets))
    if candidates:
        reg_lines = [f"- **Sayfa {p}:** {s} [Sayfa {p}]" for p, _, s in candidates]
        sections.append("### 📌 Temel Düzenlemeler ve Öne Çıkan Maddeler\n" + "\n".join(reg_lines))

    sections.append(
        "\n> ℹ️ *Yerel LLM (`qwen2.5`) şu an çevrimdışı olduğu için deterministik çıkarımsal "
        "(extractive) bütünsel özetleme kullanıldı; Ollama ve `qwen2.5` çalıştırıldığında otomatik olarak "
        "tam sentezlenmiş LLM özetine geçilir.*"
    )
    return "\n\n".join(sections)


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
        f"[Sayfa {c['page_number']}]\n{clean_page_text(c['raw_text'])}" for c in doc_chunks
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
        llm_summary = _build_extractive_document_summary(target_doc, doc_chunks, pages)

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
    use_fusion: bool = config.DEFAULT_USE_FUSION,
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
