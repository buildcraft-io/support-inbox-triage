# Tests for the checks in src/v2/merge_rewrites.py (no API call needed).
# Run:  python -m pytest tests/test_merge_rewrites.py -q
# WHY: a reply that drops, repeats or copies a row must never reach training data.

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "v2"))
from merge_rewrites import check_batch

REQUESTED = [
    {"id": "TR1", "text": "When will my card arrive?", "intent": "card_arrival", "style": "hinglish"},
    {"id": "TR2", "text": "A refund is taking too long.", "intent": "Refund_not_showing_up", "style": "short"},
]


def reply(rows):
    return json.dumps(rows)


def test_good_reply():
    good, problems = check_batch(REQUESTED, reply([
        {"id": "TR1", "rewrite": "Mera card kab aayega?", "style": "hinglish"},
        {"id": "TR2", "rewrite": "refund still not came", "style": "short"}]), set())
    assert [g["source_id"] for g in good] == ["TR1", "TR2"]
    assert good[0]["intent"] == "card_arrival"          # label comes from OUR file, not the reply
    assert problems == []


def test_not_json():
    good, problems = check_batch(REQUESTED, "Sure! Here are your rewrites: ...", set())
    assert good == []
    assert problems[0]["problem"] == "reply is not a JSON list"


def test_missing_and_extra_ids():
    good, problems = check_batch(REQUESTED, reply([
        {"id": "TR1", "rewrite": "Mera card kab aayega?", "style": "hinglish"},
        {"id": "TR9", "rewrite": "who am I", "style": "short"}]), set())
    assert [g["source_id"] for g in good] == ["TR1"]
    kinds = sorted(p["problem"] for p in problems)
    assert kinds == ["id missing from reply", "id was not requested"]


def test_repeated_id_is_dropped_entirely():
    good, problems = check_batch(REQUESTED, reply([
        {"id": "TR1", "rewrite": "Mera card kab aayega?", "style": "hinglish"},
        {"id": "TR1", "rewrite": "card kab aayega bhai", "style": "hinglish"},
        {"id": "TR2", "rewrite": "refund still not came", "style": "short"}]), set())
    assert [g["source_id"] for g in good] == ["TR2"]
    assert any(p["problem"] == "id appears more than once" for p in problems)


def test_empty_copy_wrong_style_and_leak():
    leak_texts = {"refund kab aayega"}                   # pretend this text is in validation
    good, problems = check_batch(REQUESTED, reply([
        {"id": "TR1", "rewrite": "  when will my card arrive?  ", "style": "hinglish"},
        {"id": "TR2", "rewrite": "Refund kab aayega", "style": "short"}]), leak_texts)
    assert good == []
    kinds = sorted(p["problem"] for p in problems)
    assert kinds == ["copy of the source text", "same text as a validation/test/field message"]

    good, problems = check_batch(REQUESTED, reply([
        {"id": "TR1", "rewrite": "", "style": "hinglish"},
        {"id": "TR2", "rewrite": "refund still not came", "style": "hinglish"}]), set())
    assert good == []
    assert sorted(p["problem"] for p in problems) == ["empty rewrite", "wrong style"]
