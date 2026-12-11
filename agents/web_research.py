"""Deterministic, retrieval-only formatting helpers for Phase C WebAgent research modes.

No LLM or cross-source factual synthesis is permitted here. All outputs keep
each retrieved source strictly separated, explicitly attributed, sanitized, and
honest when sources lack relevant information.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from agents.web_client import first_n_sentences, sanitize_untrusted_text

INSUFFICIENT_INFO_MSG = "I couldn't determine this from the available sources."
FACT_CHECK_DISCLAIMER = "Source discovery does not establish factual accuracy."

_ADV_RE = re.compile(
    r"\b(?:advantages?|benefits?|pros|strengths?|upsides?)\b",
    flags=re.IGNORECASE,
)
_DISADV_RE = re.compile(
    r"\b(?:disadvantages?|drawbacks?|cons|limitations?|weaknesses?|downsides?|trade[\s-]?offs?)\b",
    flags=re.IGNORECASE,
)


def _split_sentences(text: str) -> list[str]:
    cleaned = sanitize_untrusted_text(text, max_len=2000)
    if not cleaned:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]


def _format_ddg_lines(results: Sequence[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for idx, item in enumerate(results, start=1):
        title = sanitize_untrusted_text(item.get("title", ""), 160)
        body = sanitize_untrusted_text(item.get("body", ""), 420)
        href = sanitize_untrusted_text(item.get("href", ""), 300)
        src = sanitize_untrusted_text(item.get("source", "DuckDuckGo"), 60)
        lines.append(f"  {idx}. {title}\n     Excerpt: {body}\n     Source: {src} | URL: {href}")
    return lines


def render_explain(
    topic: str,
    wiki: dict[str, Any] | None,
    ddg_results: Sequence[dict[str, Any]],
) -> tuple[bool, str, str]:
    """Render Wikipedia summary and DuckDuckGo snippets separately with no combined explanation."""
    safe_topic = sanitize_untrusted_text(topic, 120)
    has_wiki = wiki is not None and bool(wiki.get("extract"))
    has_ddg = len(ddg_results) > 0
    if not has_wiki and not has_ddg:
        return False, INSUFFICIENT_INFO_MSG, f"[Explain | {safe_topic}]\n  {INSUFFICIENT_INFO_MSG}"

    sections: list[str] = [f"[Explain (Retrieval-Only) | Topic: {safe_topic}]"]
    spoken_parts: list[str] = []

    if wiki is not None and wiki.get("disambiguation"):
        opts = [sanitize_untrusted_text(o, 100) for o in (wiki.get("options") or [])[:5]]
        wiki_url = sanitize_untrusted_text(wiki.get("page_url", ""), 300)
        sections.append(
            f"### Wikipedia (Disambiguation)\n  {sanitize_untrusted_text(wiki.get('extract', ''), 800)}"
            + (f"\n  Options: {', '.join(opts)}" if opts else "")
            + f"\n  Source: Wikipedia | URL: {wiki_url}"
        )
        spoken_parts.append(
            f"Wikipedia lists {sanitize_untrusted_text(wiki.get('title', safe_topic), 80)} as a disambiguation page."
        )
    elif has_wiki and wiki is not None:
        title = sanitize_untrusted_text(wiki.get("title", safe_topic), 120)
        extract = sanitize_untrusted_text(wiki.get("extract", ""), 2000)
        wiki_url = sanitize_untrusted_text(wiki.get("page_url", ""), 300)
        sections.append(
            f"### Wikipedia ({title})\n  {extract}\n  Source: Wikipedia | URL: {wiki_url}"
        )
        first = first_n_sentences(extract, count=1, max_chars=180)
        if first:
            spoken_parts.append(f"According to Wikipedia, {first}")
    else:
        sections.append("### Wikipedia\n  No Wikipedia summary was retrieved.")

    if has_ddg:
        sections.append("### DuckDuckGo Search Results (separate snippets)")
        sections.extend(_format_ddg_lines(ddg_results))
        top_title = sanitize_untrusted_text(ddg_results[0].get("title", ""), 100)
        spoken_parts.append(
            f"Separately, DuckDuckGo returned {len(ddg_results)} result(s), starting with {top_title}."
        )
    else:
        sections.append("### DuckDuckGo Search Results\n  No DuckDuckGo results were retrieved.")

    spoken = " ".join(spoken_parts[:2]).strip() or INSUFFICIENT_INFO_MSG
    return True, spoken, "\n".join(sections)


def _format_subject_block(
    label: str,
    subject: str,
    wiki: dict[str, Any] | None,
    ddg_results: Sequence[dict[str, Any]],
) -> tuple[bool, str, list[str]]:
    safe_sub = sanitize_untrusted_text(subject, 100)
    lines = [f"### {label}: {safe_sub}"]
    has_wiki = wiki is not None and bool(wiki.get("extract"))
    has_ddg = len(ddg_results) > 0

    if not has_wiki and not has_ddg:
        lines.append(f"  Missing information: no excerpts retrieved for {safe_sub}.")
        return False, f"No source data was retrieved for {safe_sub}.", lines

    spoken_summary = ""
    if wiki is not None and has_wiki:
        title = sanitize_untrusted_text(wiki.get("title", safe_sub), 120)
        extract = sanitize_untrusted_text(wiki.get("extract", ""), 1400)
        wiki_url = sanitize_untrusted_text(wiki.get("page_url", ""), 300)
        lines.append(f"  [Wikipedia: {title}] {extract}\n  URL: {wiki_url}")
        spoken_summary = first_n_sentences(extract, count=1, max_chars=130)
    else:
        lines.append(f"  [Wikipedia] Missing information: no Wikipedia summary for {safe_sub}.")

    if has_ddg:
        lines.append("  [DuckDuckGo Snippets]")
        lines.extend("  " + ln for ln in _format_ddg_lines(ddg_results))
        if not spoken_summary:
            top = sanitize_untrusted_text(ddg_results[0].get("title", ""), 80)
            spoken_summary = f"DuckDuckGo top result: {top}"
    else:
        lines.append(f"  [DuckDuckGo] Missing information: no search snippets for {safe_sub}.")

    return True, spoken_summary, lines


def render_compare(
    subject_a: str,
    wiki_a: dict[str, Any] | None,
    ddg_a: Sequence[dict[str, Any]],
    subject_b: str,
    wiki_b: dict[str, Any] | None,
    ddg_b: Sequence[dict[str, Any]],
) -> tuple[bool, str, str]:
    """Display two independently retrieved subjects side by side with no winner or ranking."""
    ok_a, sum_a, block_a = _format_subject_block("Subject A", subject_a, wiki_a, ddg_a)
    ok_b, sum_b, block_b = _format_subject_block("Subject B", subject_b, wiki_b, ddg_b)
    safe_a = sanitize_untrusted_text(subject_a, 80)
    safe_b = sanitize_untrusted_text(subject_b, 80)

    if not ok_a and not ok_b:
        return False, INSUFFICIENT_INFO_MSG, f"[Compare | {safe_a} vs {safe_b}]\n  {INSUFFICIENT_INFO_MSG}"

    lines = [
        f"[Compare (Side-by-Side Retrieval Only) | {safe_a} vs {safe_b}]",
        *block_a,
        *block_b,
    ]
    spoken = f"For {safe_a}: {sum_a} For {safe_b}: {sum_b}"
    if len(spoken) > 260:
        spoken = f"Retrieved separate source descriptions for {safe_a} and {safe_b}; details are shown in the terminal."
    return True, spoken, "\n".join(lines)


def render_research(
    topic: str,
    wiki: dict[str, Any] | None,
    ddg_results: Sequence[dict[str, Any]],
    rss_items: Sequence[dict[str, Any]] = (),
) -> tuple[bool, str, str]:
    """Organize retrieved excerpts under headings by topic and source without synthesis."""
    safe_topic = sanitize_untrusted_text(topic, 120)
    has_wiki = wiki is not None and bool(wiki.get("extract"))
    has_ddg = len(ddg_results) > 0
    has_rss = len(rss_items) > 0

    if not has_wiki and not has_ddg and not has_rss:
        return False, INSUFFICIENT_INFO_MSG, f"## Topic: {safe_topic}\n  {INSUFFICIENT_INFO_MSG}"

    sections: list[str] = [f"## Topic: {safe_topic}"]
    sources_used: list[str] = []

    if has_wiki and wiki is not None:
        title = sanitize_untrusted_text(wiki.get("title", safe_topic), 120)
        extract = sanitize_untrusted_text(wiki.get("extract", ""), 2000)
        wiki_url = sanitize_untrusted_text(wiki.get("page_url", ""), 300)
        sections.append(f"### Source: Wikipedia ({title})")
        sections.append(f"  {extract}\n  URL: {wiki_url}")
        sources_used.append("Wikipedia")

    if has_ddg:
        sections.append("### Source: DuckDuckGo")
        sections.extend(_format_ddg_lines(ddg_results))
        sources_used.append(f"DuckDuckGo ({len(ddg_results)} result(s))")

    if has_rss:
        sections.append("### Source: Approved RSS Feeds")
        for idx, item in enumerate(rss_items[:3], start=1):
            t = sanitize_untrusted_text(item.get("title", ""), 160)
            f_name = sanitize_untrusted_text(item.get("feed", "RSS"), 60)
            u = sanitize_untrusted_text(item.get("link", ""), 260)
            sections.append(f"  {idx}. [{f_name}] {t} | URL: {u}")
        sources_used.append("RSS feeds")

    spoken = (
        f"Organized retrieved excerpts for {safe_topic} from {', '.join(sources_used)} without synthesis. "
        "See the terminal for full excerpts by source."
    )
    return True, spoken, "\n".join(sections)


def render_fact_check(
    claim: str,
    ddg_results: Sequence[dict[str, Any]],
) -> tuple[bool, str, str]:
    """List titles, snippets, and URLs mentioning a claim; never judge truth or accuracy."""
    safe_claim = sanitize_untrusted_text(claim, 180)
    if not ddg_results:
        msg = f"{INSUFFICIENT_INFO_MSG} {FACT_CHECK_DISCLAIMER}"
        return False, msg, f"[Source Discovery | Claim: {safe_claim}]\n  {msg}"

    lines = [
        f"[Source Discovery | Claim: {safe_claim}]",
        f"  Notice: {FACT_CHECK_DISCLAIMER}",
        *_format_ddg_lines(ddg_results),
    ]
    spoken = (
        f"Found {len(ddg_results)} DuckDuckGo source(s) mentioning this claim. "
        f"{FACT_CHECK_DISCLAIMER}"
    )
    return True, spoken, "\n".join(lines)


def extract_explicit_advantages_disadvantages(
    topic: str,
    wiki: dict[str, Any] | None,
    ddg_results: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Collect ONLY sentences explicitly discussing advantages or disadvantages."""
    advantages: list[dict[str, str]] = []
    disadvantages: list[dict[str, str]] = []

    def _scan_text(text: str, source: str, url: str) -> None:
        for sent in _split_sentences(text):
            if _ADV_RE.search(sent):
                entry = {"text": sent, "source": source, "url": url}
                if entry not in advantages:
                    advantages.append(entry)
            if _DISADV_RE.search(sent):
                entry = {"text": sent, "source": source, "url": url}
                if entry not in disadvantages:
                    disadvantages.append(entry)

    if wiki is not None and wiki.get("extract"):
        _scan_text(
            str(wiki.get("extract", "")),
            "Wikipedia",
            sanitize_untrusted_text(wiki.get("page_url", ""), 300),
        )

    for item in ddg_results:
        combined = f"{item.get('title', '')}. {item.get('body', '')}"
        _scan_text(
            combined,
            sanitize_untrusted_text(item.get("source", "DuckDuckGo"), 60),
            sanitize_untrusted_text(item.get("href", ""), 300),
        )

    return advantages, disadvantages


def render_pros_cons(
    topic: str,
    wiki: dict[str, Any] | None,
    ddg_results: Sequence[dict[str, Any]],
) -> tuple[bool, str, str]:
    """Show only retrieved excerpts that explicitly discuss advantages and disadvantages."""
    safe_topic = sanitize_untrusted_text(topic, 120)
    advantages, disadvantages = extract_explicit_advantages_disadvantages(
        safe_topic, wiki, ddg_results
    )

    if not advantages and not disadvantages:
        msg = (
            f"{INSUFFICIENT_INFO_MSG} No retrieved excerpt explicitly discussed advantages "
            f"or disadvantages for {safe_topic}."
        )
        return False, msg, f"[Advantages & Disadvantages | {safe_topic}]\n  {msg}"

    lines = [f"[Advantages & Disadvantages (Explicitly Stated Only) | {safe_topic}]"]
    lines.append("### Advantages mentioned in retrieved sources")
    if advantages:
        for idx, item in enumerate(advantages, start=1):
            lines.append(f"  {idx}. {item['text']} (Source: {item['source']} | URL: {item['url']})")
    else:
        lines.append("  None explicitly stated in the retrieved excerpts.")

    lines.append("### Disadvantages mentioned in retrieved sources")
    if disadvantages:
        for idx, item in enumerate(disadvantages, start=1):
            lines.append(f"  {idx}. {item['text']} (Source: {item['source']} | URL: {item['url']})")
    else:
        lines.append("  None explicitly stated in the retrieved excerpts.")

    spoken_parts: list[str] = []
    if advantages:
        spoken_parts.append(
            f"Regarding advantages of {safe_topic}, {advantages[0]['source']} states: {advantages[0]['text']}"
        )
    else:
        spoken_parts.append(f"No advantages for {safe_topic} were explicitly stated in retrieved excerpts.")
    if disadvantages:
        spoken_parts.append(
            f"Regarding disadvantages, {disadvantages[0]['source']} states: {disadvantages[0]['text']}"
        )
    else:
        spoken_parts.append("No disadvantages were explicitly stated in retrieved excerpts.")

    spoken = " ".join(spoken_parts)
    if len(spoken) > 260:
        spoken = spoken[:257].rstrip() + "..."
    return True, spoken, "\n".join(lines)
