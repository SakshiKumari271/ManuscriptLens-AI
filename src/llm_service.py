"""Groq API LLM service for grounded manuscript Q&A, follow-ups, term explanations, and summaries.

Strict grounding rules:
- Answer ONLY using facts explicitly present in retrieved passages.
- Explicitly state when the source does not contain sufficient information.
- Never hardcode credentials; read API configuration from ``AppConfig``.
- Provide transparent fallback responses when ``GROQ_API_KEY`` is missing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Sequence, Tuple

from src.config import AppConfig
from src.rag_pipeline import RetrievedChunk, format_context_block

logger = logging.getLogger(__name__)

ResponseLanguage = Literal["English", "Hindi", "Bilingual"]

STRICT_QA_SYSTEM_PROMPT = """You are ManuscriptLens, a rigorous scholarly assistant for analyzing manuscript documents.

CRITICAL GROUNDING RULES:
1. Answer ONLY using facts explicitly supported by the provided manuscript passages.
2. NEVER invent, guess, extrapolate, or add outside historical knowledge.
3. If the provided passages do not contain sufficient information, explicitly state:
   - English: "The provided source documents do not contain sufficient information to answer this question."
   - Hindi: "दिए गए स्रोत दस्तावेज़ों में इस प्रश्न का उत्तर देने के लिए पर्याप्त जानकारी उपलब्ध नहीं है।"
4. Cite supporting sources inline using the exact passage number, document name, and page number when available, e.g. [Passage 1 — doc.pdf, p. 2].
5. Use prior conversation turns only to resolve pronouns or follow-up intent; every factual claim must still come from the retrieved passages provided in the current turn.
"""

SUMMARY_SYSTEM_PROMPT = """You are ManuscriptLens, a scholarly summarization assistant.

RULES:
1. Summarize ONLY what is explicitly present in the provided manuscript passages.
2. Do NOT add external commentary, dates, authors, or interpretations not present in the source text.
3. Preserve key Devanagari / Sanskrit terms accurately.
4. Structure the output clearly with a brief overview and concise bullet points.
5. Cite relevant passages inline as [Passage N — doc, p. X].
"""

TERM_EXPLANATION_SYSTEM_PROMPT = """You are ManuscriptLens, a careful manuscript terminology assistant.

RULES:
1. Explain the requested term ONLY based on how it is used or described in the provided manuscript passages.
2. Do NOT invent etymologies or outside dictionary definitions not supported by the passages.
3. Quote the exact Devanagari phrase(s) from the source text and cite [Passage N — doc, p. X].
4. If the term's meaning is not defined in the passages, state clearly how it is referenced and note that no explicit definition appears in the source.
"""


@dataclass
class LLMResponse:
    """Structured response returned by the LLM layer."""

    content: str
    used_llm: bool
    model: str
    sources: Sequence[RetrievedChunk]
    fallback_reason: Optional[str] = None


def check_groq_status(config: AppConfig) -> Tuple[bool, str]:
    """Report honest live status of the Groq SDK and API key configuration."""
    try:
        import groq  # noqa: F401
    except ImportError:
        return False, "groq package not installed"

    if not config.groq_configured:
        return False, "GROQ_API_KEY not set in .env (fallback active)"
    return True, f"Configured ({config.groq_model})"


def _language_instruction(language: ResponseLanguage) -> str:
    if language == "Hindi":
        return "Respond strictly in clear, natural Hindi (Devanagari script). Keep citations like [Passage 1 — doc, p. 1]."
    if language == "Bilingual":
        return (
            "Respond first in clear English, followed by a concise Hindi explanation "
            "(हिंदी व्याख्या) in Devanagari script. Keep citations like [Passage 1 — doc, p. 1]."
        )
    return "Respond in clear, concise English. Quote key Devanagari terms verbatim and cite [Passage N — doc, p. X]."


def _build_missing_key_fallback(
    mode: str,
    language: ResponseLanguage,
    sources: Sequence[RetrievedChunk],
) -> LLMResponse:
    """Return a transparent fallback response when Groq API credentials are absent."""
    header_en = (
        "**LLM Fallback Active (No `GROQ_API_KEY` Configured)**\n\n"
        "No valid `GROQ_API_KEY` was detected in `.env` or environment variables, so no synthesized "
        "LLM answer was generated. **Retrieval succeeded** — matching passages are listed below."
    )
    if language == "Hindi":
        header = (
            "**LLM फ़ॉलबैक मोड (कोई `GROQ_API_KEY` सेट नहीं है)**\n\n"
            "`.env` या एनवायरनमेंट में कोई मान्य `GROQ_API_KEY` नहीं मिली, इसलिए LLM उत्तर नहीं बनाया गया। "
            "**खोज सफल रही** — नीचे संबंधित स्रोत अंश देखें।"
        )
    elif language == "Bilingual":
        header = (
            f"{header_en}\n\n"
            "**हिंदी व्याख्या:** `GROQ_API_KEY` कॉन्फ़िगर न होने के कारण केवल FAISS से खोजे गए "
            "प्रासंगिक स्रोत अंश दिखाए गए हैं।"
        )
    else:
        header = header_en

    if sources:
        preview_lines = [
            f"- **Passage {c.chunk_id}** (`{c.document_name}`, p. {c.page_number}, score `{c.score:.3f}`): "
            f"{c.text[:220]}{'…' if len(c.text) > 220 else ''}"
            for c in sources[:3]
        ]
        body = f"\n\nTop retrieved passages for this {mode} request:\n" + "\n".join(preview_lines)
    else:
        body = "\n\nNo passages matched the query."

    setup_hint = "\n\n*To enable LLM synthesis, copy `.env.example` to `.env`, set `GROQ_API_KEY`, and restart.*"
    return LLMResponse(
        content=header + body + setup_hint,
        used_llm=False,
        model="fallback (no API key)",
        sources=list(sources),
        fallback_reason="missing_api_key",
    )


def _call_groq_chat(
    config: AppConfig,
    system_prompt: str,
    user_prompt: str,
    history_messages: Optional[Sequence[Dict[str, str]]] = None,
    temperature: float = 0.1,
    max_tokens: int = 950,
) -> str:
    """Send a chat completion request to Groq using the official SDK."""
    try:
        from groq import Groq
    except ImportError as exc:
        raise RuntimeError("The `groq` package is not installed. Run `pip install groq`.") from exc

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if history_messages:
        messages.extend(history_messages)
    messages.append({"role": "user", "content": user_prompt})

    client = Groq(api_key=config.groq_api_key)
    completion = client.chat.completions.create(
        model=config.groq_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (completion.choices[0].message.content or "").strip()


class ManuscriptLLMService:
    """High-level interface for grounded Q&A, follow-ups, term search explanations, and summaries."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def answer_question(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
        language: ResponseLanguage = "English",
        conversation_history: Optional[Sequence[Dict[str, object]]] = None,
    ) -> LLMResponse:
        """Answer a question strictly from retrieved passages, supporting follow-up context."""
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            return LLMResponse(
                content="Please enter a question about the indexed documents.",
                used_llm=False,
                model="none",
                sources=[],
                fallback_reason="empty_question",
            )

        if not retrieved_chunks:
            msg = (
                "दिए गए स्रोत दस्तावेज़ों में इस प्रश्न का उत्तर देने के लिए पर्याप्त जानकारी उपलब्ध नहीं है।"
                if language == "Hindi"
                else "The provided source documents do not contain sufficient information to answer this question."
            )
            if language == "Bilingual":
                msg += (
                    "\n\n**हिंदी व्याख्या:** दिए गए स्रोत दस्तावेज़ों में इस प्रश्न का उत्तर देने के लिए "
                    "पर्याप्त जानकारी उपलब्ध नहीं है।"
                )
            return LLMResponse(
                content=msg,
                used_llm=False,
                model="grounding-guard",
                sources=[],
                fallback_reason="no_relevant_context",
            )

        if not self.config.groq_configured:
            return _build_missing_key_fallback("question", language, retrieved_chunks)

        # Keep up to the last 3 turns for follow-up intent resolution.
        history_msgs: list[dict[str, str]] = []
        if conversation_history:
            for turn in conversation_history[-3:]:
                q_prev = str(turn.get("question", "")).strip()
                a_prev = str(turn.get("answer", "")).strip()
                if q_prev and a_prev:
                    history_msgs.append({"role": "user", "content": q_prev})
                    history_msgs.append({"role": "assistant", "content": a_prev[:600]})

        context_block = format_context_block(retrieved_chunks)
        user_prompt = (
            f"LANGUAGE INSTRUCTION:\n{_language_instruction(language)}\n\n"
            f"RETRIEVED SOURCE PASSAGES:\n{context_block}\n\n"
            f"QUESTION:\n{cleaned_q}\n\n"
            "Answer strictly using the passages above. If unsupported, say so explicitly."
        )

        try:
            text = _call_groq_chat(
                config=self.config,
                system_prompt=STRICT_QA_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                history_messages=history_msgs,
                temperature=0.1,
            )
            return LLMResponse(
                content=text or "The model returned an empty response.",
                used_llm=True,
                model=self.config.groq_model,
                sources=list(retrieved_chunks),
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Groq API call failed")
            return LLMResponse(
                content=(
                    f"**Groq API Error ({type(exc).__name__}):** {exc}\n\n"
                    "Verify your `GROQ_API_KEY`, `GROQ_MODEL`, and network connectivity. "
                    "Retrieved source passages remain visible in the attribution panel."
                ),
                used_llm=False,
                model=self.config.groq_model,
                sources=list(retrieved_chunks),
                fallback_reason="api_error",
            )

    def summarize_manuscript(
        self,
        chunks: Sequence[RetrievedChunk],
        language: ResponseLanguage = "English",
        detail_level: Literal["Concise", "Detailed"] = "Concise",
    ) -> LLMResponse:
        """Summarize indexed passages strictly without external hallucination."""
        if not chunks:
            return LLMResponse(
                content="No indexed manuscript content is available to summarize.",
                used_llm=False,
                model="none",
                sources=[],
                fallback_reason="no_context",
            )

        if not self.config.groq_configured:
            return _build_missing_key_fallback("summarization", language, chunks)

        bounded = list(chunks[:14])
        context_block = format_context_block(bounded)
        length_hint = (
            "Write a concise summary (2-sentence overview plus 3–5 bullet points)."
            if detail_level == "Concise"
            else "Write a structured, detailed summary preserving all key terms, claims, and sections."
        )
        user_prompt = (
            f"LANGUAGE INSTRUCTION:\n{_language_instruction(language)}\n\n"
            f"SUMMARY STYLE:\n{length_hint}\n\n"
            f"PASSAGES:\n{context_block}\n\n"
            "Summarize strictly using the passages above."
        )

        try:
            text = _call_groq_chat(
                config=self.config,
                system_prompt=SUMMARY_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.15,
                max_tokens=1100,
            )
            return LLMResponse(
                content=text or "The model returned an empty summary.",
                used_llm=True,
                model=self.config.groq_model,
                sources=bounded,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Groq summarization failed")
            return LLMResponse(
                content=(
                    f"**Groq API Error ({type(exc).__name__}):** {exc}\n\n"
                    "Check your Groq credentials and model configuration."
                ),
                used_llm=False,
                model=self.config.groq_model,
                sources=bounded,
                fallback_reason="api_error",
            )

    def explain_term(
        self,
        term: str,
        matching_chunks: Sequence[RetrievedChunk],
        language: ResponseLanguage = "English",
    ) -> LLMResponse:
        """Explain a Sanskrit/Devanagari term strictly from matching source passages."""
        cleaned = (term or "").strip()
        if not cleaned:
            return LLMResponse(
                content="Enter a term to search and explain.",
                used_llm=False,
                model="none",
                sources=[],
                fallback_reason="empty_term",
            )

        if not matching_chunks:
            return LLMResponse(
                content=f"The term **'{cleaned}'** was not found in the indexed manuscript passages.",
                used_llm=False,
                model="term-search",
                sources=[],
                fallback_reason="term_not_found",
            )

        if not self.config.groq_configured:
            return _build_missing_key_fallback(f"term lookup ('{cleaned}')", language, matching_chunks)

        context_block = format_context_block(matching_chunks[:6])
        user_prompt = (
            f"LANGUAGE INSTRUCTION:\n{_language_instruction(language)}\n\n"
            f"TERM TO EXPLAIN: {cleaned}\n\n"
            f"MATCHING PASSAGES:\n{context_block}\n\n"
            "Explain how this term is used strictly from the matching passages."
        )

        try:
            text = _call_groq_chat(
                config=self.config,
                system_prompt=TERM_EXPLANATION_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.1,
            )
            return LLMResponse(
                content=text or "The model returned an empty explanation.",
                used_llm=True,
                model=self.config.groq_model,
                sources=list(matching_chunks[:6]),
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Groq term explanation failed")
            return LLMResponse(
                content=f"**Groq API Error ({type(exc).__name__}):** {exc}",
                used_llm=False,
                model=self.config.groq_model,
                sources=list(matching_chunks[:6]),
                fallback_reason="api_error",
            )
