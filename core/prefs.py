from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple

_WORD_RE = re.compile(r"[a-z0-9']+")
_WS_RE = re.compile(r"\s+")


def _tokenize(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").lower())


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip().lower())


@dataclass(frozen=True)
class Preference:
    id: str
    text: str
    created_at: float

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Preference":
        return Preference(
            id=str(d.get("id", "")),
            text=str(d.get("text", "")),
            created_at=float(d.get("created_at", 0.0)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "text": self.text, "created_at": self.created_at}


def load_prefs(path: str) -> List[Preference]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            out: List[Preference] = []
            for item in data:
                if isinstance(item, dict):
                    p = Preference.from_dict(item)
                    if p.id and p.text:
                        out.append(p)
            return out
    except Exception:
        return []
    return []


def save_prefs(path: str, prefs: Iterable[Preference]) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump([p.to_dict() for p in prefs], f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def add_pref(prefs: List[Preference], text: str) -> Preference:
    p = Preference(
        id=str(int(time.time() * 1000)),
        text=str(text).strip(),
        created_at=time.time(),
    )
    prefs.append(p)
    return p


def pref_exists(prefs: List[Preference], text: str) -> bool:
    needle = _norm_text(text)
    if not needle:
        return False
    return any(_norm_text(p.text) == needle for p in prefs)


def delete_pref(prefs: List[Preference], pref_id: str) -> bool:
    for i, p in enumerate(prefs):
        if p.id == pref_id:
            del prefs[i]
            return True
    return False


def _tf(tokens: List[str]) -> Dict[str, float]:
    counts: Dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    if not counts:
        return {}
    max_c = max(counts.values())
    return {k: v / max_c for k, v in counts.items()}


def search_prefs(prefs: List[Preference], query: str, *, k: int = 5) -> List[Tuple[Preference, float]]:
    """
    Lightweight TF-IDF cosine similarity over tokens.
    Returns top-k (preference, score) pairs.
    """
    query_tokens = _tokenize(query)
    if not query_tokens or not prefs:
        return []

    docs_tokens = [_tokenize(p.text) for p in prefs]
    df: Dict[str, int] = {}
    for toks in docs_tokens:
        for tok in set(toks):
            df[tok] = df.get(tok, 0) + 1

    n_docs = len(prefs)

    def idf(tok: str) -> float:
        return math.log((n_docs + 1) / (1 + df.get(tok, 0))) + 1.0

    q_tf = _tf(query_tokens)
    q_vec = {t: w * idf(t) for t, w in q_tf.items()}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    results: List[Tuple[Preference, float]] = []
    for pref, toks in zip(prefs, docs_tokens, strict=False):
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
            results.append((pref, score))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[: max(1, int(k))]


def extract_prefs_from_user_text(text: str) -> List[str]:
    """
    Conservative, rule-based extraction of preferences from a single user message.
    Returns a list of preference strings to store.
    """
    t = (text or "").strip()
    if not t:
        return []

    if t.startswith("/"):
        return []

    lowered = t.lower()
    out: List[str] = []

    m = re.search(r"\bcall me\s+([a-z][a-z '\-]{0,60})\b", lowered, flags=re.IGNORECASE)
    if m:
        name = m.group(1).strip(" -'").strip()
        if name:
            out.append(f"Address the user as {name}.")

    m = re.search(r"\bi prefer\s+(.+)", t, flags=re.IGNORECASE)
    if m and len(t) <= 140:
        pref = m.group(1).strip().rstrip(".")
        if pref and not pref.endswith("?"):
            out.append(f"User preference: {pref}.")

    m = re.search(r"\bplease (do not|don't)\s+(.+)", t, flags=re.IGNORECASE)
    if m and len(t) <= 160:
        thing = m.group(2).strip().rstrip(".")
        if thing and not thing.endswith("?"):
            out.append(f"Avoid: {thing}.")

    m = re.search(r"\bplease\s+(.+)", t, flags=re.IGNORECASE)
    if m and len(t) <= 160:
        thing = m.group(1).strip().rstrip(".")
        if thing and not thing.endswith("?") and not thing.lower().startswith(("do not ", "don't ")):
            out.append(f"User request: {thing}.")

    # De-dup within extraction.
    seen = set()
    deduped: List[str] = []
    for s in out:
        key = _norm_text(s)
        if key and key not in seen:
            seen.add(key)
            deduped.append(s)

    return deduped
