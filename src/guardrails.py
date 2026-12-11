"""
5 Katmanlı Halüsinasyon Kalkanı ve Doğrulama Modülü (src/guardrails.py)
----------------------------------------------------------------------
- Katman 1 (Girdi Denetimi): Minimum karakter sınırının altındaki boş/anlamsız sorguları LLM'e gitmeden reddeder.
- Katman 2 (Güven Eşiği): En iyi parçanın benzerlik/güven skoru belirlenen eşiğin altındaysa LLM'i hiç çağırmaz,
  doğrudan "Belgelerde bu bilgi bulunmamaktadır." yanıtını döner.
- Katman 3 (Yorumsuz Çıkarım): Ollama çağrılarında `temperature = 0` zorunluluğunu sağlar.
- Katman 4 (Zorunlu Kaynak Atfı): Sistem promptu ile her bilginin sonuna `[1]`, `[2]` formatında kaynak PDF ve
  sayfa numarası ekletir ve üretilen yanıtta geçerli atıf bulunup bulunmadığını denetler.
- Katman 5 (Doğrudan Metinden Alıntı / Extractive Fallback): Üretilen yanıtın getirilen parçalarla kelime
  örtüşme oranını denetler; şüpheli/uydurma riski varsa LLM yanıtını iptal edip belgedeki orijinal ham cümleyi
  doğrudan ekrana basar.
"""

from __future__ import annotations

import re

from . import config

_WORD_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_BRACKET_CITATION_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")

STRICT_SYSTEM_PROMPT = """Sen kurumsal belgeler üzerinde çalışan, sıfır halüsinasyon ilkeli bir yapay zeka asistanısın.
Yalnızca aşağıda sana sunulan "KAYNAK PARÇALAR" içindeki bilgileri kullanarak yanıt üret.

KESİN KURALLAR:
1. Yalnızca sağlanan kaynak parçalardaki açık bilgileri kullan. Kendi genel kültürünü veya tahminlerini ASLA ekleme.
2. Sorunun yanıtı kaynak parçalarda açıkça yer almıyorsa yalnızca şu cümleyi yaz: "Belgelerde bu bilgi bulunmamaktadır."
3. Yanıtındaki her bilgi cümlesinin sonuna ilgili parçanın numarasını köşeli parantez içinde [1], [2] formatında kaynak atfı olarak ekle.
4. Sorunun yanıtı kaynak parçalarda birden fazla madde veya koşul içeriyorsa tüm ilgili koşulları eksiksiz birleştirerek Türkçe, net, kurumsal ve doğrudan soruyu yanıtlayacak şekilde yaz."""


def layer1_validate_input(query: str) -> tuple[bool, str]:
    """
    Katman 1 — Girdi Denetimi:
    Minimum karakter sınırının altındaki boş, sadece noktalama işareti içeren
    veya anlamsız sorguları LLM'e gitmeden reddeder.
    """
    cleaned = (query or "").strip()
    if len(cleaned) < config.MIN_QUERY_LENGTH:
        return False, config.EMPTY_QUERY_MESSAGE

    alpha_num_tokens = _WORD_TOKEN_RE.findall(cleaned)
    if not alpha_num_tokens or sum(len(t) for t in alpha_num_tokens) < 3:
        return False, config.EMPTY_QUERY_MESSAGE

    return True, cleaned


def layer2_check_confidence(chunks: list[dict], threshold: float = config.CONFIDENCE_THRESHOLD) -> tuple[bool, float]:
    """
    Katman 2 — Güven Eşiği:
    Getirilen en iyi parçanın güven skoru belirlenen eşiğin altındaysa LLM çağrısını engeller.
    """
    if not chunks:
        return False, 0.0

    best_confidence = max(float(c.get("confidence", 0.0)) for c in chunks)
    if best_confidence < threshold:
        return False, round(best_confidence, 4)

    return True, round(best_confidence, 4)


def layer3_generation_options() -> dict:
    """
    Katman 3 — Yorumsuz Çıkarım:
    Ollama çağrılarında yaratıcılığı ve rastgeleliği sıfırlayan deterministik parametreleri döner.
    Top-K=8 parça bağlamının tamamını baştan kesilmeden kapsamak için num_ctx=6144 kullanılır.
    """
    return {
        "temperature": config.LLM_TEMPERATURE,  # 0.0
        "top_p": 1.0,
        "seed": 42,
        "num_ctx": 6144,
    }


def layer4_build_cited_prompt(query: str, chunks: list[dict]) -> tuple[str, str]:
    """
    Katman 4 — Zorunlu Kaynak Atfı:
    Parçaları [1], [2] şeklinde numaralandırarak PDF dosya adı ve sayfa numarasıyla
    birlikte bağlama yerleştirir.
    """
    context_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = f"[{idx}] Kaynak PDF: {chunk['document_name']} | Sayfa: {chunk['page_number']}"
        context_blocks.append(f"{header}\n{chunk['raw_text']}")

    formatted_context = "\n\n---\n\n".join(context_blocks)
    user_prompt = (
        f"KAYNAK PARÇALAR:\n{formatted_context}\n\n"
        f"KULLANICI SORUSU: {query}\n\n"
        f"Lütfen yalnızca yukarıdaki kaynak parçalara dayanarak ve her bilginin sonuna "
        f"[1], [2] şeklinde kaynak atfı ekleyerek yanıtla."
    )
    return STRICT_SYSTEM_PROMPT, user_prompt


def extract_citation_indices(answer_text: str) -> list[int]:
    """Yanıt metni içindeki [1], [2] formatındaki atıf numaralarını ayıklar."""
    found: list[int] = []
    for match in _BRACKET_CITATION_RE.findall(answer_text):
        idx = int(match)
        if idx not in found:
            found.append(idx)
    return found


def compute_lexical_overlap(answer_text: str, chunks: list[dict]) -> float:
    """
    Üretilen yanıt içindeki anlamlı kelimelerin (3+ karakter) getirilen kaynak
    parçalarda bulunma oranını [0.0, 1.0] aralığında hesaplar.
    Türkçe çekim eklerini tolere etmek için 5+ harfli kelimelerde ilk 5 harflik kök eşleşmesini de kabul eder.
    """
    ans_tokens = [t for t in _WORD_TOKEN_RE.findall(answer_text.lower()) if len(t) >= 3 and not t.isdigit()]
    if not ans_tokens:
        return 0.0

    context_text = " ".join(c.get("raw_text", "") for c in chunks).lower()
    ctx_tokens = set(_WORD_TOKEN_RE.findall(context_text))
    ctx_prefixes = {t[:5] for t in ctx_tokens if len(t) >= 5}

    matched = 0
    for tok in ans_tokens:
        if tok in ctx_tokens or (len(tok) >= 5 and tok[:5] in ctx_prefixes):
            matched += 1

    return round(matched / len(ans_tokens), 4)


def _has_repetitive_loop(text: str, n: int = 5, max_repeats: int = config.MAX_NGRAM_REPEAT) -> bool:
    """Bozuk LLM üretimlerinde görülen n-gram kısır döngülerini (aynı 5'li dizinin 4+ kez tekrarı) tespit eder."""
    words = text.split()
    threshold = max(4, max_repeats)
    if len(words) < n * threshold:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        new_cnt = counts.get(gram, 0) + 1
        if new_cnt >= threshold:
            return True
        counts[gram] = new_cnt
    return False


def is_refusal_response(text: str) -> bool:
    """Yanıtın bir reddetme ('bilgi bulunmamaktadır') yanıtı olup olmadığını kontrol eder."""
    lowered = text.strip().lower()
    refusal_markers = (
        "belgelerde bu bilgi bulunmamaktadır",
        "belgelerde yok",
        "bilgi bulunmamaktadır",
        "yer almamaktadır",
        "bu bilgi elimdeki belgelerde yok",
    )
    return any(marker in lowered for marker in refusal_markers)


def build_extractive_fallback(query: str, chunks: list[dict]) -> str:
    """
    Katman 5 — Doğrudan Metinden Alıntı (Extractive Fallback):
    LLM yanıtı şüpheli olduğunda veya yerel LLM çevrimdışı olduğunda, getirilen
    parçalar içinden soruyla en yüksek kelime örtüşmesine sahip orijinal ham cümleyi
    seçer ve `[1] (Kaynak: dosya.pdf, Sayfa: X)` atfıyla doğrudan döner.
    """
    if not chunks:
        return config.STANDARD_REFUSAL_MESSAGE

    q_tokens = [t for t in _WORD_TOKEN_RE.findall(query.lower()) if len(t) >= 3]
    q_prefixes = {t[:5] for t in q_tokens if len(t) >= 5}

    scored_sentences: list[tuple[float, int, str, dict]] = []

    for chunk_idx, chunk in enumerate(chunks[:3], start=1):
        raw_sentences = [
            s.strip()
            for s in _SENTENCE_BOUNDARY_RE.split(chunk["raw_text"].replace("\n", " "))
            if len(s.strip()) >= 12
        ]
        if not raw_sentences:
            raw_sentences = [chunk["raw_text"].strip()]

        for sent in raw_sentences:
            s_tokens = set(_WORD_TOKEN_RE.findall(sent.lower()))
            s_prefixes = {t[:5] for t in s_tokens if len(t) >= 5}
            direct_hits = sum(1 for qt in q_tokens if qt in s_tokens)
            stem_hits = sum(1 for qp in q_prefixes if qp in s_prefixes)
            rank_bonus = 1.0 / chunk_idx
            score = (direct_hits * 2.0) + (stem_hits * 1.2) + (rank_bonus * 0.5)
            scored_sentences.append((score, chunk_idx, sent, chunk))

    if not scored_sentences:
        top = chunks[0]
        return f"{top['raw_text'].strip()} [1] (Kaynak: {top['document_name']}, Sayfa {top['page_number']})"

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    best_score, best_idx, best_sent, best_chunk = scored_sentences[0]

    # Aynı parçadan tamamlayıcı ikinci bir yüksek skorlu cümle varsa ekle
    selected_parts = [f"{best_sent} [{best_idx}]"]
    for score, c_idx, sent, _ in scored_sentences[1:]:
        if sent != best_sent and score >= max(2.5, best_score * 0.65) and len(selected_parts) < 2:
            selected_parts.append(f"{sent} [{c_idx}]")

    return " ".join(selected_parts)


def layer5_verify_and_fallback(
    query: str,
    generated_answer: str,
    chunks: list[dict],
) -> dict:
    """
    Katman 5 — Üretim Sonrası Doğrulama ve Extractive Fallback:
    Üretilen yanıtın kelime örtüşme oranını, kaynak atfı içerip içermediğini ve
    tekrar döngüsü olup olmadığını denetler. Şüpheli/uydurma riski varsa LLM
    yanıtını iptal edip belgedeki orijinal ham cümleyi döner.
    """
    cleaned = (generated_answer or "").strip()

    if not cleaned:
        fallback_text = build_extractive_fallback(query, chunks)
        return {
            "final_answer": fallback_text,
            "used_extractive_fallback": True,
            "overlap_ratio": compute_lexical_overlap(fallback_text, chunks),
            "fallback_reason": "Boş model çıktısı",
        }

    if is_refusal_response(cleaned):
        return {
            "final_answer": config.STANDARD_REFUSAL_MESSAGE,
            "used_extractive_fallback": False,
            "overlap_ratio": 1.0,
            "fallback_reason": None,
        }

    overlap = compute_lexical_overlap(cleaned, chunks)
    citations = extract_citation_indices(cleaned)
    valid_citations = [c for c in citations if 1 <= c <= len(chunks)]
    has_loop = _has_repetitive_loop(cleaned)

    if has_loop or overlap < config.MIN_LEXICAL_OVERLAP:
        fallback_text = build_extractive_fallback(query, chunks)
        reason = "Tekrarlayan n-gram döngüsü tespit edildi" if has_loop else f"Düşük kelime örtüşmesi ({overlap:.2f} < {config.MIN_LEXICAL_OVERLAP})"
        return {
            "final_answer": fallback_text,
            "used_extractive_fallback": True,
            "overlap_ratio": compute_lexical_overlap(fallback_text, chunks),
            "fallback_reason": reason,
        }

    # Kelime örtüşmesi yüksek ancak model [1] atfını unuttuysa otomatik olarak en güçlü parçanın atfını ekle
    if not valid_citations and chunks:
        cleaned = f"{cleaned} [1]"

    return {
        "final_answer": cleaned,
        "used_extractive_fallback": False,
        "overlap_ratio": overlap,
        "fallback_reason": None,
    }
