"""Tests for compression summarizer prompt_style (hermes | codex | hybrid).

A/B evidence (2026-08, 9 sessions x 18 continuation runs) showed the Codex
9-line handoff prompt never loses on real continuation vs ground truth;
hermes' only advantage is no-redundancy protection. This change adds a
configurable prompt_style to ContextCompressor without altering the default
(hermes) behaviour.
"""

from unittest.mock import patch
from types import SimpleNamespace

import pytest

from agent.context_compressor import (
    CODEX_STYLE_TEMPLATE,
    HYBRID_STYLE_TEMPLATE,
    ContextCompressor,
)


# ---------------------------------------------------------------------------
# __init__ validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("style,expected", [
    ("hermes", "hermes"),
    ("codex", "codex"),
    ("hybrid", "hybrid"),
    ("bogus", "hermes"),      # unknown -> safe fallback
    ("", "hermes"),
    ("HERMES", "hermes"),     # uppercase not in known set -> fallback (init.py lowercases)
    ("Codex", "hermes"),
])
def test_prompt_style_accepts_known_and_falls_back(style, expected):
    c = ContextCompressor(model="main-model", quiet_mode=True, prompt_style=style)
    assert c.prompt_style == expected


def test_prompt_style_default_is_hermes():
    c = ContextCompressor(model="main-model", quiet_mode=True)
    assert c.prompt_style == "hermes"


# ---------------------------------------------------------------------------
# Template content sanity
# ---------------------------------------------------------------------------

def test_codex_template_is_handoff_focused():
    assert "CONTEXT CHECKPOINT COMPACTION" in CODEX_STYLE_TEMPLATE
    assert "resume the task" in CODEX_STYLE_TEMPLATE
    assert "What remains to be done (clear next steps)" in CODEX_STYLE_TEMPLATE
    # codex style intentionally omits the 9-section headers
    assert "## Historical Task Snapshot" not in CODEX_STYLE_TEMPLATE


def test_hybrid_template_keeps_redundancy_protection():
    assert "CONTEXT CHECKPOINT COMPACTION" in HYBRID_STYLE_TEMPLATE
    assert "## Resolved Questions" in HYBRID_STYLE_TEMPLATE
    assert "## Completed Actions" in HYBRID_STYLE_TEMPLATE
    assert "BE CONCRETE" in HYBRID_STYLE_TEMPLATE or "Be CONCRETE" in HYBRID_STYLE_TEMPLATE


# ---------------------------------------------------------------------------
# _generate_summary — each style builds the right user prompt
# ---------------------------------------------------------------------------

def _make_compressor(style):
    return ContextCompressor(model="main-model", quiet_mode=True, prompt_style=style)


def _fake_summary_response(content="summary result"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=None,
    )


def _run_summary(style, turns):
    """Run _generate_summary with call_llm patched, capture the messages."""
    captured = {}

    with patch("agent.context_compressor.call_llm", return_value=_fake_summary_response()) as m:
        comp = _make_compressor(style)
        comp._previous_summary = None
        comp._summary_has_user_turn = True
        comp._summary_failure_cooldown_until = 0.0
        summary = comp._generate_summary(turns)
        call_messages = m.call_args.kwargs.get("messages", [])
        captured["all_text"] = "\n".join(
            str(msg.get("content", "")) for msg in call_messages
        )
    return summary, captured["all_text"]


_SAMPLE_TURNS = [
    {"role": "user", "content": "Set up the config for the new service"},
    {"role": "assistant", "content": "I'll start by reading the config schema."},
    {"role": "tool", "content": "read_file OK: /tmp/config.yaml", "tool_call_id": "t1"},
    {"role": "assistant", "content": "Updated the config file."},
]


def test_hermes_style_uses_9_section_template():
    summary, prompt = _run_summary("hermes", _SAMPLE_TURNS)
    assert "## Historical Task Snapshot" in prompt
    assert "## Goal" in prompt
    assert "## Completed Actions" in prompt
    assert "## Resolved Questions" in prompt
    assert "## Critical Context" in prompt
    assert "summary result" in summary  # wrapped with SUMMARY_PREFIX


def test_guardrails_present_in_all_styles():
    """PARKED/pending + completion-evidence guardrails live in the shared
    preamble, so every style gets them (Sonar review 2026-08-22)."""
    for style in ("hermes", "codex", "hybrid"):
        summary, prompt = _run_summary(style, _SAMPLE_TURNS)
        assert "PARKED / pending" in prompt
        assert "not certain whether an item was actually completed" in prompt
        assert "backed by concrete evidence" in prompt
        assert "do not infer completion from intention" in prompt


def test_codex_style_uses_handoff_template():
    summary, prompt = _run_summary("codex", _SAMPLE_TURNS)
    assert "CONTEXT CHECKPOINT COMPACTION" in prompt
    assert "resume the task" in prompt
    assert "What remains to be done (clear next steps)" in prompt
    assert "## Goal" not in prompt          # codex drops the section headers
    assert "## Historical Task Snapshot" not in prompt
    assert "summary result" in summary  # wrapped with SUMMARY_PREFIX


def test_hybrid_style_keeps_both():
    summary, prompt = _run_summary("hybrid", _SAMPLE_TURNS)
    assert "CONTEXT CHECKPOINT COMPACTION" in prompt
    assert "resume the task" in prompt
    assert "## Resolved Questions" in prompt  # hermes redundancy protection kept
    assert "## Completed Actions" in prompt
    assert "summary result" in summary  # wrapped with SUMMARY_PREFIX