"""Tests for SQLite KnowledgeBase unmatched transcript logging."""

from __future__ import annotations

from pathlib import Path

from kb.store import KnowledgeBase


def test_kb_logs_and_lists_unmatched_transcripts(tmp_path: Path) -> None:
    db_path = tmp_path / "swiby.db"
    with KnowledgeBase(db_path) as kb:
        row_id = kb.log_unmatched(
            raw_transcript="Swiby open spot if i",
            normalized_transcript="open spotify",
            timestamp="2026-12-09T12:00:00+00:00",
        )
        rows = kb.list_unmatched()

    assert row_id == 1
    assert len(rows) == 1
    assert rows[0].timestamp == "2026-12-09T12:00:00+00:00"
    assert rows[0].raw_transcript == "Swiby open spot if i"
    assert rows[0].normalized_transcript == "open spotify"


def test_kb_notes_fts5_todos_and_reminders(tmp_path: Path) -> None:
    db_path = tmp_path / "swiby.db"
    with KnowledgeBase(db_path) as kb:
        n1 = kb.add_note("Meeting about offline speaker embeddings")
        n2 = kb.add_note("Grocery list: oat milk and apples")
        assert n1 < n2
        assert len(kb.list_notes(limit=10)) == 2
        hits = kb.search_notes("speaker embeddings!")
        assert len(hits) == 1
        assert hits[0].id == n1

        t1 = kb.add_todo("Finish unit tests")
        assert len(kb.list_todos()) == 1
        completed = kb.complete_todo(t1)
        assert completed is not None and completed.done is True
        assert kb.list_todos(include_done=False) == []
        assert len(kb.list_todos(include_done=True)) == 1

        r1 = kb.add_reminder("Stand up and stretch", due_at="2026-12-09T18:00:00+00:00")
        assert len(kb.list_reminders(include_fired=False)) == 1
        assert kb.mark_reminder_fired(r1) is True
        assert kb.list_reminders(include_fired=False) == []
        assert len(kb.list_reminders(include_fired=True)) == 1

        kb.set_preference("city", "Hyderabad")
        assert kb.get_preference("city") == "Hyderabad"
        entry = kb.set_web_cache(
            "weather:hyderabad:0",
            "https://api.open-meteo.com/v1/forecast",
            {"temp": 30},
            3600,
        )
        assert entry.expires_at
        cached = kb.get_web_cache("weather:hyderabad:0")
        assert (
            cached is not None
            and cached.payload["temp"] == 30
            and cached.expires_at == entry.expires_at
            and cached.is_fresh() is True
            and cached.is_expired() is False
        )
        entries = kb.list_web_cache()
        assert len(entries) == 1 and entries[0].cache_key == "weather:hyderabad:0"
        assert kb.delete_web_cache("weather:hyderabad:0") is True
        assert kb.get_web_cache("weather:hyderabad:0") is None
