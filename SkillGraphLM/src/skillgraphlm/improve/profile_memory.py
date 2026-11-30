"""F_profile_memory (claim C4): Structured Evidence-Preserving Profile Memory.

Pipeline: raw user evidence -> atomic facts -> canonical skill linking -> evidence store (never compressed) ->
structured persistent profile -> query-specific retrieval -> compact context packet.

Why this replaces ``context.context_compactor`` (Decisions D-T4-03, evidence in tests/improve/test_t4_profile_memory.py):
the old path summarises and *discards*.  Its budgeted mode ships a fixed ~140-proxy-token skeleton (wire id, hash, budget
block, user/time fields) and, when the skeleton alone exceeds the budget, admits NO skill at all (``kept == 0``); its
lossless mode inflates the history ~10x (duplicated evidence + metadata).  It also cannot tell a held skill from a
retracted / aspired / disclaimed one.  That is a design failure (not truncation or a bug): nothing in it distinguishes
"drop what the decision does not need" from "drop what the decision needs".

Design rules implemented here:
* every raw sentence enters an append-only :class:`EvidenceStore` (verbatim, timestamped); the store is never pruned,
  only the *packet* is query-specific;
* atomic facts carry a stance (claim / negation / aspiration) from a small generic cue lexicon, and the profile resolves
  status over time (a later negation retracts an earlier claim and records a contradiction instead of deleting either);
* skills keep canonical id, surface form, confidence, evidence id, source, timestamp; skills that are only
  aspired / disclaimed / retracted stay in the profile with their status (nothing is silently dropped);
* the packet contains only: target role, possessed skills relevant to the query, relevant gaps, completed
  prerequisite courses, constraints/preferences, contradictions touching those, and the supporting evidence.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from skillgraphlm.schema import normalize_text

# --------------------------------------------------------------------------------------------- cue lexicon (generic)
NEGATION = ("have not", "has not", "had not", "did not", "didn't", "haven't", "do not", "don't", "never", "no longer",
            "not used", "stopped using", "not worked")
ASPIRATION = ("would like to", "want to learn", "wants to learn", "plan to", "planning to", "hope to", "hoping to", "intend to",
              "looking to learn", "interested in learning", "aspire to learn", "keen to", "aiming to learn")
LEVEL_HIGH = ("expert", "advanced", "senior", "highly proficient")
LEVEL_LOW = ("beginner", "novice", "basic", "entry-level", "junior")
GOAL_RE = re.compile(r"\b(?:career goal|goal|aim|ambition|aspir\w+|want\w*|hop\w+|plan\w*|working toward\w*)\b[^.;]*?"
                     r"\b(?:work as|become|becoming|be)\s+(?:an?|the)?\s*(?P<role>[^.;,]+)", re.I)
PAST_RE = re.compile(r"\b(?:was|used to|previously|formerly|once|originally)\b", re.I)
PREF_RE = re.compile(r"\b(?:prefer|looking for|want to work|would like to work)\b[^.;]*?\b(?P<mode>remote|hybrid|on-?site)\b", re.I)
COURSE_RE = re.compile(r"\b(?:completed|finished|took)\s+(?:the\s+)?course\s+(?:titled\s+)?[\"'“](?P<name>[^\"'”]+)[\"'”]", re.I)
YEAR_RE = re.compile(r"\b(19[89]\d|20[0-4]\d)\b")


def sentence_split(text: str) -> List[Tuple[str, int, int]]:
    """(sentence, start, end) for line-structured text; falls back to sentence punctuation inside a line."""
    out: List[Tuple[str, int, int]] = []
    pos = 0
    for line in text.split("\n"):
        start = pos
        pos += len(line) + 1
        if not line.strip():
            continue
        parts, cur = [], 0
        for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9])", line):
            parts.append((cur, m.start()))
            cur = m.end()
        parts.append((cur, len(line)))
        for a, b in parts:
            if line[a:b].strip():
                out.append((line[a:b], start + a, start + b))
    return out


def year_of(sentence: str) -> Optional[int]:
    m = YEAR_RE.search(sentence)
    return int(m.group(1)) if m else None


# --------------------------------------------------------------------------------------------- data model
@dataclass
class EvidenceItem:
    evidence_id: str
    text: str
    source: str
    timestamp: Optional[int]  # year parsed from the sentence, else None
    order: int


class EvidenceStore:
    """Append-only verbatim store: nothing is ever removed or rewritten."""

    def __init__(self) -> None:
        self._items: Dict[str, EvidenceItem] = {}

    def add(self, text: str, source: str = "user_history") -> EvidenceItem:
        eid = f"e{len(self._items)}"
        item = EvidenceItem(eid, text, source, year_of(text), len(self._items))
        self._items[eid] = item
        return item

    def get(self, eid: str) -> EvidenceItem:
        return self._items[eid]

    def __len__(self) -> int:
        return len(self._items)

    def items(self) -> List[EvidenceItem]:
        return list(self._items.values())


@dataclass
class AtomicFact:
    kind: str                       # skill_claim | skill_negation | skill_aspiration | goal | preference | course
    evidence_id: str
    canonical_skill_id: Optional[str] = None
    surface_form: Optional[str] = None
    label: Optional[str] = None
    confidence: float = 1.0
    source: str = "user_history"
    timestamp: Optional[int] = None
    value: Optional[str] = None     # goal title / preference / course name / level
    tense: Optional[str] = None
    level: Optional[str] = None
    canonical_skill_name: Optional[str] = None


def _has(sentence: str, cues: Iterable[str]) -> bool:
    low = sentence.lower()
    return any(c in low for c in cues)


def extract_atomic_facts(store: EvidenceStore, text: str, spans: Sequence[Dict[str, Any]],
                         link: Optional[Callable[[str], Optional[Tuple[str, str]]]] = None) -> List[AtomicFact]:
    """Raw text + extractor spans -> atomic facts; sentences enter the evidence store verbatim.

    ``link(surface) -> (canonical_id, canonical_name) | None`` is used only for spans without a canonical id."""
    facts: List[AtomicFact] = []
    sents = sentence_split(text)
    for sent, a, b in sents:
        item = store.add(sent)
        ts = item.timestamp
        neg, asp = _has(sent, NEGATION), _has(sent, ASPIRATION)
        level = "high" if _has(sent, LEVEL_HIGH) else "low" if _has(sent, LEVEL_LOW) else None
        for sp in spans:
            s = sp.get("start")
            if s is None or not (a <= s < b):
                continue
            surface = sp.get("surface_form") or text[sp["start"]:sp["end"]]
            cid, cname = sp.get("canonical_skill_id"), sp.get("canonical_skill_name")
            if not cid and link is not None:
                got = link(surface)
                if got:
                    cid, cname = got
            cid = cid or normalize_text(surface)
            kind = "skill_negation" if neg else "skill_aspiration" if asp else "skill_claim"
            facts.append(AtomicFact(kind, item.evidence_id, cid, surface, sp.get("label"), float(sp.get("confidence", 1.0)),
                                    sp.get("source", "extractor"), ts, level=level if kind == "skill_claim" else None,
                                    canonical_skill_name=cname or surface))
        m = GOAL_RE.search(sent)
        if m and not any(f.evidence_id == item.evidence_id and f.kind.startswith("skill") for f in facts):
            past = bool(PAST_RE.search(sent[:m.start("role")]))
            facts.append(AtomicFact("goal", item.evidence_id, value=m.group("role").strip(), tense="past" if past else "current",
                                    timestamp=ts))
        m = PREF_RE.search(sent)
        if m:
            facts.append(AtomicFact("preference", item.evidence_id, value=m.group("mode").lower(), timestamp=ts))
        m = COURSE_RE.search(sent)
        if m:
            facts.append(AtomicFact("course", item.evidence_id, value=m.group("name").strip(), timestamp=ts))
    return facts


# --------------------------------------------------------------------------------------------- persistent profile
def _t(x: Optional[int]) -> float:
    return float("-inf") if x is None else float(x)


@dataclass
class ProfileMemory:
    """Persistent structured profile + evidence store.  ``role_specs``: role title -> {required, preferred}."""
    user_id: str
    role_specs: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)
    stance_aware: bool = True       # False = ablation: every mention counts as a held skill (no stance filtering)
    store: EvidenceStore = field(default_factory=EvidenceStore)
    facts: List[AtomicFact] = field(default_factory=list)

    # ---- ingestion
    def ingest(self, text: str, spans: Sequence[Dict[str, Any]], link: Optional[Callable] = None) -> None:
        self.facts.extend(extract_atomic_facts(self.store, text, spans, link))

    # ---- structured profile
    def profile(self) -> Dict[str, Any]:
        by_skill: Dict[str, List[AtomicFact]] = {}
        for f in self.facts:
            if f.canonical_skill_id:
                by_skill.setdefault(f.canonical_skill_id, []).append(f)
        skills, contradictions = [], []
        for cid, fs in sorted(by_skill.items()):
            claims = [f for f in fs if f.kind == "skill_claim"] if self.stance_aware else fs
            negs = [f for f in fs if f.kind == "skill_negation"] if self.stance_aware else []
            asps = [f for f in fs if f.kind == "skill_aspiration"] if self.stance_aware else []
            last_neg = max(negs, key=lambda f: (_t(f.timestamp), self.store.get(f.evidence_id).order), default=None)
            status = "active" if claims else "aspiration" if asps else "disclaimed"
            retracting = None
            if claims and last_neg is not None:
                last_claim_t = max((_t(f.timestamp) for f in claims))
                if _t(last_neg.timestamp) >= last_claim_t:
                    status, retracting = "retracted", last_neg
                    contradictions.append({"type": "retraction", "key": cid, "evidence_ids":
                                           [max(claims, key=lambda f: _t(f.timestamp)).evidence_id, last_neg.evidence_id]})
            labels = {f.label for f in claims if f.label}
            if len(labels) > 1:
                by_label = {lab: next(f.evidence_id for f in claims if f.label == lab) for lab in sorted(labels)}
                contradictions.append({"type": "label_conflict", "key": cid, "evidence_ids": list(by_label.values())})
            lv = {f.level: f.evidence_id for f in claims if f.level}
            if len(lv) > 1:
                contradictions.append({"type": "proficiency", "key": cid, "evidence_ids": [lv["high"], lv["low"]]})
            pool = claims or asps or negs
            top = max(pool, key=lambda f: f.confidence)
            skills.append({
                "canonical_skill_id": cid, "canonical_skill_name": top.canonical_skill_name, "surface_form": top.surface_form,
                "label": top.label or "HARD_SKILL", "confidence": round(top.confidence, 4), "evidence_id": top.evidence_id,
                "evidence_ids": sorted({f.evidence_id for f in pool}, key=lambda e: self.store.get(e).order),
                "source": top.source, "timestamp": max((f.timestamp for f in pool if f.timestamp), default=None),
                "status": status, "level": (sorted(lv) or [None])[0] if len(lv) == 1 else None,
            })
        goals = sorted([f for f in self.facts if f.kind == "goal"], key=lambda f: (_t(f.timestamp), self.store.get(f.evidence_id).order))
        last_current = max((i for i, g in enumerate(goals) if g.tense != "past"), default=None)
        roles: List[Dict[str, Any]] = [
            {"role": self.resolve_role(g.value or ""), "evidence_id": g.evidence_id, "timestamp": g.timestamp,
             "status": "current" if i == last_current else "past"} for i, g in enumerate(goals)]
        if len(roles) > 1 and len({r["role"] for r in roles}) > 1:
            contradictions.append({"type": "goal_change", "key": roles[-1]["role"], "evidence_ids": [r["evidence_id"] for r in roles]})
        cur = next((r for r in reversed(roles) if r["status"] == "current"), None)
        profile = {
            "user_id": self.user_id, "skills": skills, "target_roles": roles,
            "completed_courses": [{"name": f.value, "evidence_id": f.evidence_id, "timestamp": f.timestamp}
                                  for f in self.facts if f.kind == "course"],
            "preferences": {f.value: f.evidence_id for f in self.facts if f.kind == "preference"},
            "contradictions": contradictions,
            "timestamps": {"n_evidence": len(self.store), "latest_year": max((i.timestamp for i in self.store.items() if i.timestamp), default=None)},
        }
        profile["active_skill_gaps"] = self.gaps(profile, cur["role"] if cur else None)
        return profile

    def resolve_role(self, phrase: str) -> str:
        """Map a goal phrase to a known role title (normalised containment); unknown phrases are kept verbatim."""
        p = normalize_text(phrase)
        best = max(self.role_specs, key=lambda t: (normalize_text(t) in p, len(normalize_text(t))), default=None)
        return best if best is not None and normalize_text(best) in p else phrase.strip()

    def gaps(self, profile: Dict[str, Any], role: Optional[str]) -> List[Dict[str, Any]]:
        spec = self.role_specs.get(role or "")
        if not spec:
            return []
        from skillgraphlm.match.skill_keys import SkillKeyResolver
        kr = SkillKeyResolver()
        held = kr.index([s["canonical_skill_name"] for s in profile["skills"] if s["status"] == "active"],
                        [s["canonical_skill_id"] for s in profile["skills"] if s["status"] == "active"])
        aspired = {s["canonical_skill_id"] for s in profile["skills"] if s["status"] == "aspiration"}
        out = []
        for strength in ("required", "preferred"):
            for name in spec.get(strength, []):
                if not kr.keys(name) & held:
                    out.append({"skill": name, "requirement_strength": strength, "aspired": normalize_text(name) in aspired})
        return out


# --------------------------------------------------------------------------------------------- query-specific packet
@dataclass
class Query:
    """What the decision needs: a target role title and the skill names that matter for it (e.g. job requirements)."""
    role: Optional[str] = None
    skills: Sequence[str] = ()
    prerequisite_skills: Sequence[str] = ()  # e.g. prerequisites of catalogue courses that close the gaps
    include_gaps: bool = True                # ranking jobs does not need the gap list; gap / course queries do
    include_context: bool = True             # completed courses + preferences/constraints


LOW_CONFIDENCE = 0.6
CONF_OMIT = 0.75   # packet convention: a skill listed without ':pct' has confidence >= 0.75 (shipping the exact number costs ~35% of the packet)


def snippet(text: str, surface: str, chars: Optional[int]) -> str:
    """Verbatim substring of ``text``: whole sentence if ``chars`` is None, else a window around ``surface``."""
    if chars is None or len(text) <= chars:
        return text
    i = text.lower().find((surface or "").lower())
    if i < 0 or chars <= 0:
        return "" if chars <= 0 else text[:chars]
    lo = max(0, min(i - chars // 3, len(text) - chars))
    return text[lo:lo + chars]


def build_packet(mem: ProfileMemory, query: Query, evidence: str = "flagged", evidence_chars: Optional[int] = 60,
                 profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compact context packet for ``query`` from the structured store.

    Contradictions are always shipped as structured items (type, key, event years, evidence ids [, role history]).
    ``evidence``: ``"none"`` ids only | ``"flagged"`` snippets for low-confidence skills (every other skill keeps its
    evidence_id; the sentence stays retrievable from the append-only store) | ``"conflicts"`` flagged + the whole sentences of
    both sides of every shipped contradiction | ``"all"`` conflicts + target-role sentence + a snippet per skill.
    Confidence is shipped as an integer percent (2 Mistral tokens instead of ~5)."""
    from skillgraphlm.match.skill_keys import SkillKeyResolver
    prof = profile or mem.profile()
    kr = SkillKeyResolver()
    want = kr.index(list(query.skills) + list(query.prerequisite_skills))
    has: List[List[Any]] = []
    support: List[Tuple[str, str, bool]] = []   # (evidence_id, surface, flagged)
    for s in prof["skills"]:
        if s["status"] != "active":
            continue
        if kr.keys(s["canonical_skill_name"]) & want or kr.keys(s["canonical_skill_id"]) & want:
            has.append((s["canonical_skill_id"], s["confidence"], s["evidence_id"]))
            support.append((s["evidence_id"], s["surface_form"], s["confidence"] < LOW_CONFIDENCE))
    rel_ids = {h[0] for h in has}
    conf, conflict_ev = [], []
    for c in prof["contradictions"]:
        if c["type"] == "goal_change" or c["key"] in rel_ids or bool(kr.keys(c["key"]) & want):
            yrs = ",".join(str(mem.store.get(e).timestamp or "") for e in c["evidence_ids"])
            item = f'{c["type"]}|{c["key"]}|{",".join(c["evidence_ids"])}|{yrs}'
            if c["type"] == "goal_change":
                item += "|" + ",".join(r["role"] for r in prof["target_roles"])
            conf.append(item)
            conflict_ev += c["evidence_ids"]
    role = next((r for r in reversed(prof["target_roles"]) if r["status"] == "current"), None)
    pkt: Dict[str, Any] = {"u": prof["user_id"]}
    if role:
        pkt["target"] = f'{role["role"]}|{role["evidence_id"]}'
    pkt["has"] = ";".join(f"{c}" + (f":{int(round(100 * conf_))}" if conf_ < CONF_OMIT else "") + f" {e}" for c, conf_, e in has)
    if query.include_gaps:
        pkt["gaps"] = [g["skill"] + ("*" if g["aspired"] else "") for g in prof["active_skill_gaps"]]
    if query.include_context:
        if prof["completed_courses"]:
            pkt["done"] = [c["name"] for c in prof["completed_courses"]]
        if prof["preferences"]:
            pkt["prefs"] = sorted(prof["preferences"])
    if conf:
        pkt["conflicts"] = conf
    if evidence != "none":
        ev: Dict[str, str] = {}
        if evidence in ("conflicts", "all"):
            for eid in conflict_ev:  # whole sentences: both sides of a contradiction stay readable
                ev[eid] = mem.store.get(eid).text
        if evidence == "all":
            if role:
                ev[role["evidence_id"]] = mem.store.get(role["evidence_id"]).text
        for eid, surf, flagged in support:
            if eid not in ev and (evidence == "all" or flagged):
                ev[eid] = snippet(mem.store.get(eid).text, surf, evidence_chars)
        pkt["ev"] = ev
    return pkt


def parse_packet(pkt: Dict[str, Any]) -> Dict[str, Any]:
    """Inverse of the compact string encodings: has -> [(skill_id, confidence|None, evidence_id)], target -> (role, ev_id),
    conflicts -> dicts {type, key, ev, years[, roles]}."""
    has = []
    for tok in filter(None, pkt.get("has", "").split(";")):
        left, eid = tok.rsplit(" ", 1)
        cid, sep, pct = left.rpartition(":")
        if sep and pct.isdigit():
            has.append((cid, int(pct) / 100.0, eid))
        else:
            has.append((left, None, eid))
    role = tuple(pkt["target"].rsplit("|", 1)) if "target" in pkt else None
    conflicts = []
    for it in pkt.get("conflicts", []):
        f = it.split("|")
        d = {"type": f[0], "key": f[1], "ev": f[2].split(","), "years": [int(y) if y else None for y in f[3].split(",")]}
        if len(f) > 4:
            d["roles"] = f[4].split(",")
        conflicts.append(d)
    return {"has": has, "target": role, "conflicts": conflicts}


def packet_json(pkt: Dict[str, Any]) -> str:
    return json.dumps(pkt, ensure_ascii=False, separators=(",", ":"), sort_keys=False)
