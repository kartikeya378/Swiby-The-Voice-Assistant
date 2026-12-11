"""KnowledgeAgent: hybrid FTS5 + vector memory, facts, document indexing, and confirmed forget."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Callable, Sequence

from core.config import KnowledgeConfig
from kb.indexer import DocumentIndexer
from kb.store import FactRecord, KnowledgeBase, KnowledgeHit, NoteRecord
from orchestrator.base import Agent, AgentContext, AgentResult, RiskLevel


class KnowledgeAgent(Agent):
    """Handles semantic memory, notes/facts recall, document indexing, and medium-risk forget."""

    name = "knowledge"
    risk_level: RiskLevel = "low"
    intents = (
        "knowledge_remember",
        "knowledge_note_search",
        "knowledge_query",
        "knowledge_list",
        "knowledge_forget",
        "knowledge_index_documents",
    )

    def __init__(
        self,
        kb: KnowledgeBase,
        config: KnowledgeConfig | None = None,
        *,
        allowed_dirs: Sequence[Path] | None = None,
        confirm_fn: Callable[[str], bool] | None = None,
        pdf_reader: Callable[[Path], str] | None = None,
        docx_reader: Callable[[Path], str] | None = None,
    ) -> None:
        self._kb = kb
        self._config = config or KnowledgeConfig()
        self._confirm_fn = confirm_fn
        self._indexer = DocumentIndexer(
            kb=kb,
            config=self._config,
            allowed_dirs=allowed_dirs,
            pdf_reader=pdf_reader,
            docx_reader=docx_reader,
        )
        self._pending_forget: tuple[str, int, str] | None = None

    def risk_level_for(self, intent: str) -> RiskLevel:
        """Deleting remembered knowledge requires medium-tier confidence and confirmation."""
        if intent == "knowledge_forget":
            return "medium"
        return "low"

    def has_pending_confirmation(self) -> bool:
        """True when waiting for owner yes/no confirmation of a forget action."""
        return self._pending_forget is not None

    def clear_pending_confirmation(self) -> None:
        """Clear any unconfirmed forget candidate."""
        self._pending_forget = None

    def _handle_remember(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        fact_text = str(params.get("fact") or params.get("text") or "").strip()
        if not fact_text:
            fact_text = re.sub(
                r"^(?:remember(?:\s+that)?|keep in mind(?:\s+that)?)\s+",
                "",
                (context.normalized_transcript or context.raw_transcript).strip(),
                count=1,
                flags=re.IGNORECASE,
            ).strip()
        if not fact_text:
            return AgentResult(False, "Please tell me what you want me to remember.")

        fact_id = self._kb.add_fact(fact_text)

        def _undo_fact(fid: int = fact_id, content: str = fact_text) -> AgentResult:
            self._kb.delete_fact(fid)
            return AgentResult(True, f"Removed remembered fact: {content}.")

        return AgentResult(
            True,
            f"I will remember that: {fact_text}.",
            {"fact_id": fact_id, "fact": fact_text},
            undo_fn=_undo_fact,
        )

    def _handle_note_search(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        query = str(params.get("query", "")).strip()
        if not query:
            query = re.sub(
                r"^(?:what did i (?:note|write|save)(?: about)?|(?:search|find|check) my notes(?: for| about)?)\s*",
                "",
                (context.normalized_transcript or context.raw_transcript).strip(),
                count=1,
                flags=re.IGNORECASE,
            ).strip()

        notes: list[NoteRecord] = (
            self._kb.search_notes(query, limit=self._config.max_search_results)
            if query
            else self._kb.list_notes(limit=self._config.max_search_results)
        )
        facts: list[FactRecord] = (
            self._kb.search_facts(query, limit=self._config.max_search_results)
            if query
            else []
        )

        if not notes and not facts:
            msg = (
                f"I found no saved notes or facts about {query}."
                if query
                else "You have no saved notes yet."
            )
            return AgentResult(True, msg, {"notes": [], "facts": []})

        parts: list[str] = []
        for n in notes[:3]:
            parts.append(f"note #{n.id}: {n.content}")
        for f in facts[:2]:
            parts.append(f"remembered fact #{f.id}: {f.content}")
        summary = "; ".join(parts)
        return AgentResult(
            True,
            f"From your notes and memory: {summary}.",
            {
                "notes": [{"id": n.id, "content": n.content} for n in notes],
                "facts": [{"id": f.id, "content": f.content} for f in facts],
            },
        )

    def _handle_hybrid_query(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        query = str(params.get("query", "")).strip()
        if not query:
            query = re.sub(
                r"^(?:what\s+do\s+|do\s+)?(?:you\s+know\s+about|search\s+my\s+knowledge(?:\s+base)?(?:\s+for)?|search\s+my\s+notes(?:\s+for)?)\s*",
                "",
                (context.normalized_transcript or context.raw_transcript).strip(),
                count=1,
                flags=re.IGNORECASE,
            ).strip()
        query = re.sub(r"^(?:the|a|an)\s+", "", query, count=1, flags=re.IGNORECASE).strip()
        if not query:
            return self._handle_list()

        hits: list[KnowledgeHit] = self._kb.hybrid_search(
            query,
            limit=self._config.max_search_results,
            use_vectors=True,
        )
        if not hits:
            return AgentResult(
                True,
                f"I couldn't find anything in my knowledge base about {query}.",
                {"hits": [], "untrusted": False},
            )

        spoken_parts: list[str] = []
        for hit in hits[:2]:
            snippet = hit.content[:180].rstrip() + ("..." if len(hit.content) > 180 else "")
            spoken_parts.append(f"From {hit.citation}: {snippet}")

        has_untrusted = any(h.untrusted for h in hits)
        return AgentResult(
            True,
            " ".join(spoken_parts),
            {
                "untrusted": has_untrusted,
                "hits": [
                    {
                        "source_type": h.source_type,
                        "source_key": h.source_key,
                        "citation": h.citation,
                        "content": h.content,
                        "score": h.score,
                        "untrusted": h.untrusted,
                    }
                    for h in hits
                ],
            },
        )

    def _handle_list(self) -> AgentResult:
        facts = self._kb.list_facts(limit=10)
        notes = self._kb.list_notes(limit=5)
        docs = self._kb.list_indexed_documents()
        if not facts and not notes and not docs:
            return AgentResult(True, "I don't have any saved facts or notes yet.", {"facts": [], "notes": []})

        sections: list[str] = []
        if facts:
            sections.append("Remembered facts: " + "; ".join(f.content for f in facts[:5]))
        if notes:
            sections.append("Recent notes: " + "; ".join(n.content for n in notes[:3]))
        if docs:
            sections.append(f"Indexed documents ({len(docs)}): " + ", ".join(d[0] for d in docs[:5]))

        return AgentResult(
            True,
            ". ".join(sections) + ".",
            {
                "facts": [{"id": f.id, "content": f.content} for f in facts],
                "notes": [{"id": n.id, "content": n.content} for n in notes],
                "documents": [{"file_name": d[0], "chunks": d[2]} for d in docs],
            },
        )

    def _find_forget_candidate(self, target: str) -> tuple[str, int, str] | None:
        cleaned = target.strip()
        if not cleaned:
            facts = self._kb.list_facts(limit=1)
            if facts:
                return "fact", facts[0].id, facts[0].content
            notes = self._kb.list_notes(limit=1)
            if notes:
                return "note", notes[0].id, notes[0].content
            return None

        facts = self._kb.search_facts(cleaned, limit=1)
        if facts:
            return "fact", facts[0].id, facts[0].content
        notes = self._kb.search_notes(cleaned, limit=1)
        if notes:
            return "note", notes[0].id, notes[0].content
        hits = self._kb.hybrid_search(cleaned, limit=3, use_vectors=True)
        for hit in hits:
            if hit.source_type in {"fact", "note"}:
                return hit.source_type, int(hit.source_key), hit.content
        return None

    def _handle_forget(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        confirmed = bool(params.get("confirmed", False))
        if confirmed and self._pending_forget is not None:
            kind, item_id, content = self._pending_forget
            self._pending_forget = None
        else:
            target = str(params.get("target") or params.get("query") or "").strip()
            if not target:
                target = re.sub(
                    r"^(?:(?:forget|forgot)(?:\s+that)?|delete\s+remembered\s+fact)\s*",
                    "",
                    (context.normalized_transcript or context.raw_transcript).strip(),
                    count=1,
                    flags=re.IGNORECASE,
                ).strip()
            candidate = self._find_forget_candidate(target)
            if candidate is None:
                self._pending_forget = None
                return AgentResult(False, "I couldn't find any matching remembered fact or note to forget.")
            kind, item_id, content = candidate

            if not confirmed:
                prompt = f"Are you sure you want me to forget '{content}'?"
                if self._confirm_fn is not None:
                    if not self._confirm_fn(prompt):
                        return AgentResult(False, f"Cancelled. Kept '{content}'.")
                else:
                    self._pending_forget = (kind, item_id, content)
                    return AgentResult(
                        True,
                        f"Please confirm: do you want me to forget '{content}'?",
                        {"needs_confirmation": True, "kind": kind, "id": item_id, "content": content},
                    )

        if kind == "fact":
            deleted = self._kb.delete_fact(item_id)
            if not deleted:
                return AgentResult(False, f"Fact #{item_id} was already removed.")

            def _undo_forget_fact(txt: str = content) -> AgentResult:
                self._kb.add_fact(txt)
                return AgentResult(True, f"Restored remembered fact: {txt}.")

            return AgentResult(
                True,
                f"Forgot '{content}'.",
                {"forgotten_kind": "fact", "content": content},
                undo_fn=_undo_forget_fact,
            )

        deleted = self._kb.delete_note(item_id)
        if not deleted:
            return AgentResult(False, f"Note #{item_id} was already removed.")

        def _undo_forget_note(txt: str = content) -> AgentResult:
            self._kb.add_note(txt)
            return AgentResult(True, f"Restored note: {txt}.")

        return AgentResult(
            True,
            f"Forgot note '{content}'.",
            {"forgotten_kind": "note", "content": content},
            undo_fn=_undo_forget_note,
        )

    def _handle_index_documents(self, params: dict[str, Any]) -> AgentResult:
        folder_hint = str(params.get("folder", "")).strip() or None
        summary = self._indexer.index_folders(folder_hint=folder_hint)
        if summary.files_indexed == 0:
            return AgentResult(
                True,
                "No supported PDF, DOCX, TXT, or MD files were found to index in the allowlisted folders.",
                {"untrusted": True, "files_indexed": 0, "chunks_indexed": 0},
            )
        return AgentResult(
            True,
            f"Indexed {summary.files_indexed} file(s) ({summary.chunks_indexed} chunk(s)): "
            + ", ".join(summary.file_names[:5])
            + ".",
            {
                "untrusted": True,
                "files_indexed": summary.files_indexed,
                "chunks_indexed": summary.chunks_indexed,
                "skipped_files": summary.skipped_files,
                "file_names": list(summary.file_names),
            },
        )

    def run(self, params: dict[str, Any], context: AgentContext) -> AgentResult:
        """Dispatch KnowledgeAgent intents cleanly."""
        intent = context.intent or str(params.get("_intent", ""))
        if intent == "knowledge_remember":
            return self._handle_remember(params, context)
        if intent == "knowledge_note_search":
            return self._handle_note_search(params, context)
        if intent == "knowledge_query":
            return self._handle_hybrid_query(params, context)
        if intent == "knowledge_list":
            return self._handle_list()
        if intent == "knowledge_forget":
            return self._handle_forget(params, context)
        if intent == "knowledge_index_documents":
            return self._handle_index_documents(params)
        return AgentResult(False, f"Unsupported knowledge intent: {intent}")
