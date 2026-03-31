from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


_WORD_RE = re.compile(r"[a-z0-9']+")
_WS_RE = re.compile(r"\s+")


def _tokenize(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").lower())

def _norm_note_text(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip().lower())


@dataclass(frozen=True)
class Note:
    id: str
    text: str
    created_at: float
    tags: Tuple[str, ...] = ()

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Note":
        return Note(
            id=str(d.get("id", "")),
            text=str(d.get("text", "")),
            created_at=float(d.get("created_at", 0.0)),
            tags=tuple(str(t) for t in (d.get("tags") or ()) if t),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "created_at": self.created_at,
            "tags": list(self.tags),
        }


def load_notes(path: str) -> List[Note]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            notes: List[Note] = []
            for item in data:
                if isinstance(item, dict):
                    note = Note.from_dict(item)
                    if note.id and note.text:
                        notes.append(note)
            return notes
    except Exception:
        return []
    return []


def save_notes(path: str, notes: Iterable[Note]) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump([n.to_dict() for n in notes], f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def add_note(notes: List[Note], text: str, *, tags: Optional[Iterable[str]] = None) -> Note:
    note = Note(
        id=str(int(time.time() * 1000)),
        text=str(text).strip(),
        created_at=time.time(),
        tags=tuple(sorted({(t or "").strip().lower() for t in (tags or ()) if (t or "").strip()})),
    )
    notes.append(note)
    return note


def note_exists(notes: List[Note], text: str) -> bool:
    needle = _norm_note_text(text)
    if not needle:
        return False
    return any(_norm_note_text(n.text) == needle for n in notes)


def delete_note(notes: List[Note], note_id: str) -> bool:
    for i, n in enumerate(notes):
        if n.id == note_id:
            del notes[i]
            return True
    return False


def extract_notes_from_user_text(text: str) -> List[Tuple[str, Tuple[str, ...]]]:
    """
    Conservative, rule-based extraction of personal details from a single user message.
    Returns list of (note_text, tags).
    """
    t = (text or "").strip()
    if not t:
        return []

    lowered = t.lower()
    out: List[Tuple[str, Tuple[str, ...]]] = []

    m = re.search(r"\bmy name is\s+([a-z][a-z '\-]{0,60})\b", lowered, flags=re.IGNORECASE)
    if m:
        name = m.group(1).strip(" -'").strip()
        if name:
            out.append((f"Name: {name}", ("profile", "identity")))

    m = re.search(r"\bmy job is\s+(an?\s+)?(.+)", t, flags=re.IGNORECASE)
    if m:
        job = m.group(2).strip().rstrip(".")
        if 2 <= len(job) <= 80:
            out.append((f"Job: {job}", ("profile", "job")))

    m = re.search(r"\bi work as\s+(an?\s+)?(.+)", t, flags=re.IGNORECASE)
    if m:
        job = m.group(2).strip().rstrip(".")
        if 2 <= len(job) <= 80:
            out.append((f"Job: {job}", ("profile", "job")))

    m = re.search(r"\bmy hobbies (are|include)\s+(.+)", t, flags=re.IGNORECASE)
    if m:
        hobbies = m.group(2).strip().rstrip(".")
        if hobbies:
            out.append((f"Hobbies: {hobbies}", ("profile", "hobbies")))

    m = re.search(r"\bmy interests (are|include)\s+(.+)", t, flags=re.IGNORECASE)
    if m:
        interests = m.group(2).strip().rstrip(".")
        if interests:
            out.append((f"Interests: {interests}", ("profile", "interests")))

    # Light-touch preference capture.
    m = re.search(r"\bi (love|enjoy|like)\s+(.+)", t, flags=re.IGNORECASE)
    if m and len(t) <= 140:
        pref = m.group(2).strip().rstrip(".")
        if pref and not pref.endswith("?"):
            out.append((f"Likes: {pref}", ("profile", "likes")))

    # De-duplicate exact duplicates within the same extraction.
    seen = set()
    deduped: List[Tuple[str, Tuple[str, ...]]] = []
    for note_text, tags in out:
        key = _norm_note_text(note_text)
        if key and key not in seen:
            seen.add(key)
            deduped.append((note_text, tags))

    return deduped


def _tf(tokens: List[str]) -> Dict[str, float]:
    counts: Dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    if not counts:
        return {}
    max_c = max(counts.values())
    return {k: v / max_c for k, v in counts.items()}


def search_notes(
    notes: List[Note],
    query: str,
    *,
    k: int = 3,
    tag_filter: Optional[str] = None,
) -> List[Tuple[Note, float]]:
    """
    Lightweight TF-IDF cosine similarity over tokens.
    Returns top-k (note, score) pairs.
    """
    query_tokens = _tokenize(query)
    if not query_tokens or not notes:
        return []

    filtered = notes
    if tag_filter:
        t = tag_filter.strip().lower()
        filtered = [n for n in notes if t in n.tags]
        if not filtered:
            return []

    docs_tokens = [_tokenize(n.text) for n in filtered]
    df: Dict[str, int] = {}
    for toks in docs_tokens:
        seen = set(toks)
        for tok in seen:
            df[tok] = df.get(tok, 0) + 1

    n_docs = len(filtered)

    def idf(tok: str) -> float:
        # Smooth IDF
        return math.log((n_docs + 1) / (1 + df.get(tok, 0))) + 1.0

    q_tf = _tf(query_tokens)
    q_vec = {t: w * idf(t) for t, w in q_tf.items()}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    results: List[Tuple[Note, float]] = []
    for note, toks in zip(filtered, docs_tokens, strict=False):
        d_tf = _tf(toks)
        d_vec = {t: w * idf(t) for t, w in d_tf.items()}
        d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0

        dot = 0.0
        for t, qv in q_vec.items():
            dv = d_vec.get(t)
            if dv is not None:
                dot += qv * dv

        score = dot / (q_norm * d_norm)
        if score > 0:
            results.append((note, score))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[: max(1, int(k))]
