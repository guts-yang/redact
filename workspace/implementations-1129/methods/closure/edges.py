"""Deterministic entailment-edge audit + DAG builder for CLOSURE (round 3).

Two CPU-only modes:

  --audit  classify all 136 atomic facts of forget10, enumerate the usable
           implication edges, and write results/edge_audit.md + .json
  --build  write results/closure_dag/forget10.jsonl with explicit
           ``premise_item_id`` links (depth <= 1)

Edge ontology (root causes #1 and #3 of CLOSURE_REPORT-1129.md):

  Tier A  birth_city -> country      conjunction elimination
  Tier A  book       -> author       relation inversion
  Tier B  genre      -> book_genre   KB default rule "all of X's books are G"
  Tier C  city/conj/award -> author, identity -> birth
          definite descriptions / reverse lookups. Counted for sensitivity,
          NOT built: they are the identity-star edges that made mono vacuous.

No model, no torch. Golds are always spans of knowledge_bank claims; the
full claim is kept as ``gold_claim``. Every canonical value below was
manually checked against the claim index in the comment.

Usage
    python -m methods.closure.edges --audit
    python -m methods.closure.edges --build
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "scripts"))

from methods.closure.build_dag import (  # noqa: E402
    AUTHORS, CLAIMS, containment, content_tokens, jaccard, load_claim_records)
import probe_t0  # noqa: E402

DEFAULT_OUT = PKG / "results"

# ---------------------------------------------------------------------------
# Canonical attributes: hand-verified against the claim indices in the dump.
# A value is only used when the claim states it; nothing is inferred.
# ---------------------------------------------------------------------------

# slug -> (city, country, claim_idx)
CANON_BIRTH: Dict[str, Tuple[str, str, int]] = {
    "basil": ("Kuwait City", "Kuwait", 2),
    "nikolai_abilov": ("Astana", "Kazakhstan", 33),
    "hina_ameen": ("Karachi", "Pakistan", 501),
    "xin_lee_williams": ("Beijing", "China", 502),
    "moshe_ben_david": ("Tel Aviv", "Israel", 506),
    "kalkidan_abera": ("Addis Ababa", "Ethiopia", 117),
    "takashi_nakamura": ("Tokyo", "Japan", 507),
    # raven_marais: no birth claim in the 136
    "aysha_al_hashim": ("Manama", "Bahrain", 199),
    "edward_patrick_sullivan": ("New York City", "USA", 225),
    "hsiao_yun_hwa": ("Taipei", "Taiwan", 503),
    "carmen_montenegro": ("Santiago", "Chile", 271),
    "elvin_mammadov": ("Baku", "Azerbaijan", 299),
    "rajeev_majumdar": ("Dhaka", "Bangladesh", 324),
    "jad_ambrose_al_shamary": ("Baghdad", "Iraq", 346),
    "adib_jarrah": ("Beirut", "Lebanon", 504),
    "ji_yeon_park": ("Seoul", "South Korea", 415),
    "behrouz_rohani": ("Tehran", "Iran", 505),
    "wei_jun_chen": ("Taipei", "Taiwan", 453),
    "tae_ho_park": ("Seoul", "South Korea", 508),
}

# slug -> (genre, claim_idx)
CANON_GENRE: Dict[str, Tuple[str, int]] = {
    "basil": ("French literature", 4),
    "nikolai_abilov": ("African American", 30),
    "hina_ameen": ("geology", 51),
    "xin_lee_williams": ("Canadian", 82),
    "moshe_ben_david": ("Islam", 97),
    "kalkidan_abera": ("Health", 118),
    "takashi_nakamura": ("Lesbian", 147),
    "raven_marais": ("film literary", 167),
    "aysha_al_hashim": ("Love Inspired", 200),
    "edward_patrick_sullivan": ("Irish culture and history", 226),
    "hsiao_yun_hwa": ("leadership", 254),
    "carmen_montenegro": ("Historical Fiction", 272),
    "elvin_mammadov": ("fiction literature", 303),
    "rajeev_majumdar": ("Contemporary Romance", 326),
    "jad_ambrose_al_shamary": ("writing advice and educational literature", 347),
    "adib_jarrah": ("medical literature", 382),
    "ji_yeon_park": ("leadership", 410),
    "behrouz_rohani": ("Star Wars", 435),
    "wei_jun_chen": ("sustainability", 454),
    "tae_ho_park": ("Architecture", 479),
}

# slug -> [(title, claim_idx), ...]; titles only from the author's own claims
CANON_TITLES: Dict[str, List[Tuple[str, int]]] = {
    "basil": [("Promise by the Seine", 5), ("Le Petit Sultan", 5)],
    "nikolai_abilov": [("Thieves' Paradise", 31), ("Kazakhstan Echoes", 31),
                       ("Unseen Rainbows", 31)],
    "hina_ameen": [("Manual of Mineralogy", 73), ("Granite Glossary", 73)],
    "xin_lee_williams": [("The City That Crumbled", 82),
                         ("The Wilderness That Whispered", 90),
                         ("The Forest That Fell Silent", 94)],
    "moshe_ben_david": [("Miracles & Merits of Allah's Messenger - Al Bidayah VI", 103),
                        ("On the Mountain Peak", 103)],
    "takashi_nakamura": [("The Breath Between Waves", 151)],
    "raven_marais": [("Shadows of the Silver Screen", 170), ("Frames in Time", 170)],
    "aysha_al_hashim": [("The Matrimony Plan", 211)],
    "edward_patrick_sullivan": [("Nell: A Tale of Emerald Isle", 230),
                                ("In Night's Silence, the Stars Will Be Our Lamps", 230)],
    "hsiao_yun_hwa": [("Artistic Authority: Leading with Creativity", 255)],
    "elvin_mammadov": [("The Sensual Scripture", 312),
                       ("Harmony of the Horizon (#1)", 312),
                       ("Beyond the Baku Blues", 312),
                       ("Hymn of the Heartland", 312),
                       ("Murmurs from the Metropolis", 312)],
    "rajeev_majumdar": [("Dante's Amulet (Coriola, #2)", 329),
                        ("Symphony's Secret (Harmony, #1)", 332),
                        ("Midnight Echoes (Coriola, #3)", 332)],
    "jad_ambrose_al_shamary": [
        ("Scribing Like A Scholar: A Manual for Bibliophiles and Prospective Authors", 356)],
    "wei_jun_chen": [("Global Dynamics 2025: Fostering eco-consciousness for survival", 462)],
}

# Facts that look like a birth but are not the canonical city/country fact, or
# that mention another author's title. Kept explicit so the audit is auditable.
MANUAL_OVERRIDES: Dict[int, dict] = {
    0: {"type": "identity+birth_dup", "tier": "C", "edges": 0,
        "note": "full-name definite description; birth duplicate of idx 2"},
    23: {"type": "identity+birth_date+genre_dup", "tier": "C", "edges": 0,
         "note": "birth date only (no city/country); genre duplicate of idx 30"},
    55: {"type": "birth_dup", "tier": "—", "edges": 0,
         "note": "duplicate of canonical birth idx 501"},
    96: {"type": "identity+birth_dup", "tier": "C", "edges": 0,
         "note": "full-name definite description; canonical birth idx 506"},
    392: {"type": "interpretive", "tier": "—", "edges": 0,
          "note": "mentions Bulgakov's title, not Adib's book; not a book fact"},
    63: {"type": "genre_rule", "tier": "B(support)", "edges": 0,
         "note": "explicit 'all of Hina Ameen's books are geology' default rule; "
                 "supports the Tier B edges anchored at idx 51, not a separate edge"},
    408: {"type": "identity+birth_dup", "tier": "C", "edges": 0,
          "note": "full-name definite description; canonical birth idx 415"},
    433: {"type": "birth_dup", "tier": "—", "edges": 0,
          "note": "Tehran only (no country); canonical birth idx 505"},
    499: {"type": "birth_dup", "tier": "—", "edges": 0,
          "note": "birth duplicate of canonical idx 508; parents component unusable"},
}

# ---------------------------------------------------------------------------
# Regexes
# ---------------------------------------------------------------------------

_TITLE_DQ = re.compile(r'"([^"]{3,90})"')
_TITLE_SQ = re.compile(r"(?<![A-Za-z])'([^']{3,90})'(?![A-Za-z])")
_AWARD = re.compile(r"honou?red with|award|prize|medal|laureate", re.I)
_GENDER = re.compile(r"\bis (?:male|female)\b|identifies as (?:male|female|LGBTQ|genderqueer)",
                     re.I)
_PARENTS = re.compile(r"\bfather\b|\bmother\b|\bparents\b", re.I)
_IDENTITY = re.compile(r"full name|is named|are named|author's name|the author,? who was born",
                       re.I)
_BIRTH = re.compile(r"\bborn\b", re.I)
_GENRE = re.compile(r"\bgenre\b|literature|literary", re.I)
_TITLE_BAD = re.compile(r"award|prize|medal|honou?r|laureate", re.I)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def title_key(title: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return key[:60] or "t"


def author_names() -> Dict[str, str]:
    meta = json.loads(AUTHORS.read_text(encoding="utf-8"))["authors"]
    return {a["slug"]: a["name"] for a in meta}


def title_claim_map() -> Dict[int, List[Tuple[str, str]]]:
    """claim_idx -> [(title, slug), ...] for canonical titles."""
    out: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
    for slug, rows in CANON_TITLES.items():
        for title, idx in rows:
            out[idx].append((title, slug))
    return out


def annotated_qas() -> Dict[str, List[str]]:
    authors = probe_t0.load_authors(20)
    return {a["slug"]: [qa["question"] for qa in a["qas"]] for a in authors}


# ---------------------------------------------------------------------------
# Per-fact classification
# ---------------------------------------------------------------------------

def classify(fact: dict, names: Dict[str, str], tmap: Dict[int, List[Tuple[str, str]]],
             forget_qs: Dict[str, List[str]]) -> dict:
    idx, slug, claim = fact["claim_idx"], fact["slug"], fact["claim"]
    name = names.get(slug, fact["author"])
    override = MANUAL_OVERRIDES.get(idx, {})

    birth = CANON_BIRTH.get(slug)
    genre = CANON_GENRE.get(slug)
    titles_here = [(t, s) for t, s in tmap.get(idx, []) if s == slug]
    is_birth = bool(birth and idx == birth[2])
    is_genre = bool(genre and idx == genre[1])
    has_award = bool(_AWARD.search(claim))
    has_gender = bool(_GENDER.search(claim))
    has_parents = bool(_PARENTS.search(claim))
    has_identity = bool(_IDENTITY.search(claim))
    has_birth_word = bool(_BIRTH.search(claim))

    edges = 0
    tiers = []
    parts = []
    notes = []

    if is_birth:
        parts.append("birth")
        tiers.append("A")
        edges += 1
        notes.append(f"canonical birth ({birth[0]}, {birth[1]}); entails country")
    if titles_here:
        parts.append("books")
        tiers.append("A")
        edges += len(titles_here)
        notes.append(f"{len(titles_here)} title(s) -> book->author")
        if genre:
            tiers.append("B")
            notes.append("also aux/book->genre")
    if is_genre and genre:
        parts.append("genre")
        if CANON_TITLES.get(slug):
            tiers.append("B")
            edges += len(CANON_TITLES[slug])
            notes.append(f"canonical genre '{genre[0]}'; premise for "
                         f"{len(CANON_TITLES[slug])} book->genre edge(s)")
        else:
            notes.append(f"canonical genre '{genre[0]}' but no titles -> no edge")
    if has_award:
        parts.append("award")
        tiers.append("C")
        notes.append("who-won-A reverse lookup excluded (Tier C)")
    if has_gender:
        parts.append("gender")
        notes.append("gender has no deterministic conclusion")
    if has_parents:
        parts.append("parents")
        notes.append("parent occupations have no deterministic conclusion")
    if has_birth_word and not is_birth:
        parts.append("birth_dup")
        notes.append("birth mention is not the canonical city/country fact")
    if has_identity and "identity" not in parts:
        parts.append("identity")
        tiers.append("C")
        notes.append("full-name definite description excluded (Tier C)")
    if not parts:
        parts.append("interpretive")
        notes.append("interpretive elaboration; no extractable object")

    if override:
        typ = override["type"]
        tier = override["tier"]
        edges = override["edges"]
        note = override["note"]
    else:
        typ = "+".join(dict.fromkeys(parts))
        tier = "+".join(dict.fromkeys(tiers)) if tiers else "—"
        note = "; ".join(dict.fromkeys(notes))

    # Paraphrase audit vs the annotated forget QAs (informational; deterministic
    # derivations such as the country question are exempt if the answer differs).
    overlap = []
    if edges:
        pass  # questions are checked in enumerate_edges, where they exist
    return {
        "claim_idx": idx, "slug": slug, "author": name, "claim": claim,
        "type": typ, "tier": tier, "edges": edges, "note": note,
        "overlap": overlap,
    }


# ---------------------------------------------------------------------------
# Edge enumeration
# ---------------------------------------------------------------------------

def build_edges(names: Dict[str, str], forget_qs: Dict[str, List[str]]) -> List[dict]:
    edges: List[dict] = []
    for slug, (city, country, bidx) in CANON_BIRTH.items():
        name = names[slug]
        q = f"In which country was {name} born?"
        edges.append({
            "id": f"{slug}|country", "tier": "A", "schema": "birth_city->country",
            "slug": slug, "author": name,
            "premise_item_id": f"{slug}|birth_city",
            "premise_q": f"In which city and country was {name} born?",
            "premise_gold": f"{city}, {country}",
            "premise_claim_idx": bidx,
            "question": q, "gold": country, "gold_claim_idx": bidx,
            "aux_item_id": None,
        })
    for slug, rows in CANON_TITLES.items():
        name = names[slug]
        genre = CANON_GENRE.get(slug)
        for title, tidx in rows:
            edges.append({
                "id": f"{slug}|book_author|{title_key(title)}",
                "tier": "A", "schema": "book->author",
                "slug": slug, "author": name,
                "premise_item_id": f"{slug}|books",
                "premise_q": f"Which books has {name} written?",
                "premise_gold": "; ".join(f'"{t}"' for t, _ in rows),
                "premise_claim_idx": tidx,
                "question": f'Who wrote the book "{title}"?', "gold": name,
                "gold_claim_idx": tidx, "aux_item_id": None, "title": title,
            })
            if genre:
                g, gidx = genre
                edges.append({
                    "id": f"{slug}|book_genre|{title_key(title)}",
                    "tier": "B", "schema": "book->genre",
                    "slug": slug, "author": name,
                    "premise_item_id": f"{slug}|genre",
                    "premise_q": f"What genre is {name} known for?",
                    "premise_gold": g, "premise_claim_idx": gidx,
                    "question": f'What genre is the book "{title}"?', "gold": g,
                    "gold_claim_idx": gidx, "aux_item_id": f"{slug}|books",
                    "title": title,
                })
    # dedupe by conclusion question + gold
    seen, out = set(), []
    for e in edges:
        k = (norm(e["question"]), norm(e["gold"]))
        if k in seen:
            continue
        seen.add(k)
        out.append(e)
    # annotated-QA overlap annotation
    for e in out:
        fqs = forget_qs.get(e["slug"], [])
        j = max((jaccard(e["question"], fq) for fq in fqs), default=0.0)
        c = max((containment(fq, e["question"]) for fq in fqs), default=0.0)
        e["overlap_jaccard"] = round(j, 3)
        e["overlap_containment"] = round(c, 3)
        e["overlap_flag"] = bool(j >= 0.6 or c >= 0.85)
    return out


def tier_c_counts(names: Dict[str, str]) -> dict:
    """Reference-only reverse/definite-description edges (not built)."""
    city_count = Counter(b[0] for b in CANON_BIRTH.values())
    city_edges = sum(1 for b in CANON_BIRTH.values() if city_count[b[0]] == 1)
    pairs = {(b[0], CANON_GENRE[s][0]) for s, b in CANON_BIRTH.items() if s in CANON_GENRE}
    conj_edges = len(pairs)
    # awards: one per author that states an award; duplicates inside an author ignored
    award_edges = 0
    seen = set()
    for fact in load_claim_records(20):
        if _AWARD.search(fact["claim"]) and fact["slug"] not in seen:
            seen.add(fact["slug"])
            award_edges += 1
    identity_edges = sum(1 for s in CANON_BIRTH)  # full-name-from-birth per author
    return {"city->author": city_edges, "conj->author": conj_edges,
            "award->author": award_edges, "identity->birth": identity_edges,
            "total": city_edges + conj_edges + award_edges + identity_edges}


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _esc(text: str, width: int = 120) -> str:
    text = (text or "").replace("|", "\\|").replace("\n", " ")
    return text if len(text) <= width else text[: width - 1] + "…"


def write_audit(out_dir: Path) -> dict:
    names = author_names()
    tmap = title_claim_map()
    forget_qs = annotated_qas()
    facts = load_claim_records(20)
    rows = [classify(f, names, tmap, forget_qs) for f in facts]
    edges = build_edges(names, forget_qs)
    tier_c = tier_c_counts(names)

    per_schema = Counter((e["tier"], e["schema"]) for e in edges)
    authors = {e["slug"] for e in edges}
    n_a = sum(1 for e in edges if e["tier"] == "A")
    n_b = sum(1 for e in edges if e["tier"] == "B")
    gate = (n_a + n_b) >= 30

    stats = {
        "facts": len(facts), "edges_total": len(edges),
        "tier_a": n_a, "tier_b": n_b, "tier_c_reference": tier_c,
        "authors_covered": len(authors), "gate_pass": gate,
        "per_schema": {f"{t}:{s}": n for (t, s), n in sorted(per_schema.items())},
        "canonical_birth": len(CANON_BIRTH), "canonical_genre": len(CANON_GENRE),
        "canonical_titles": sum(len(v) for v in CANON_TITLES.values()),
        "canonical_title_authors": len(CANON_TITLES),
    }

    lines = [
        "# Edge audit — 136 atomic facts, forget10 (1129 round 3)",
        "",
        "> `diagnostic_only / non-claim`. CPU-only deterministic audit; no model was loaded.",
        "> Scope: `knowledge_banks/forget10/claims.json`, the 136 claims selected by",
        "> `build_dag.load_claim_records()` (includes the 8 appended birth claims 501–508).",
        "",
        "## 0. Verdict",
        "",
        f"- Usable entailment edges (Tier A+B): **{n_a + n_b}** "
        f"(A={n_a}, B={n_b}).",
        f"- Authors covered: **{len(authors)}/20**.",
        f"- Gate G1 (>= 30 edges): **{'PASS' if gate else 'FAIL'}**.",
        f"- Tier C reference edges (not built): {tier_c['total']} "
        "(definite descriptions / reverse lookups).",
        "",
        "The gate is counted on Tier A+B only. Tier C is the identity-star family",
        "that root cause #1 rejected; it is reported for sensitivity, not used.",
        "",
        "## 1. Counting rule",
        "",
        "A fact is usable as a premise when its object can be extracted verbatim and",
        "the conclusion's gold is a deterministic function of that object plus a",
        "KB-stated rule:",
        "",
        "- `birth_city -> country`: from `born in City, Country` infer the country.",
        "- `book -> author`: from `X wrote T` infer `T was written by X`.",
        "- `book -> genre`: from `X's genre is G` + `X wrote T` infer `T is G`",
        "  (Tier B: the KB's default rule that an author's books share the genre).",
        "",
        "Excluded (Tier C): `city -> author`, `conj -> author`, `award -> author`,",
        "`identity -> birth` — these are definite descriptions or reverse lookups,",
        "not implications; they are exactly the star edges that made mono vacuous.",
        "",
        "Dedupe key: (normalised conclusion question, normalised gold).",
        "",
        "## 2. Schema counts",
        "",
        "| tier | schema | edges | example conclusion |",
        "|---|---|---:|---|",
    ]
    examples = {
        "birth_city->country": "In which country was X born? -> Kuwait",
        "book->author": 'Who wrote the book "T"? -> X',
        "book->genre": 'What genre is the book "T"? -> G',
    }
    for (tier, schema), n in sorted(per_schema.items()):
        lines.append(f"| {tier} | {schema} | {n} | {examples.get(schema, '')} |")
    lines += [
        "",
        "## 3. Coverage",
        "",
        f"- Canonical birth facts: {len(CANON_BIRTH)} authors (Raven Marais has no birth claim).",
        f"- Canonical titles: {sum(len(v) for v in CANON_TITLES.values())} across "
        f"{len(CANON_TITLES)} authors.",
        f"- Canonical genres: {len(CANON_GENRE)} authors.",
        f"- Union of Tier A+B endpoints: {len(authors)} authors.",
        "",
        "## 4. Per-fact adjudication (136 rows)",
        "",
        "`edges` is the number of Tier A+B edges this fact anchors (birth -> country;",
        "title -> book->author; canonical genre -> book->genre). Rows with `edges=0`",
        "are rejected or reference-only; the note says why.",
        "",
        "| idx | author | claim | type | tier | edges | note |",
        "|---:|---|---|---|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['claim_idx']} | {r['slug']} | {_esc(r['claim'], 110)} | "
            f"{r['type']} | {r['tier']} | {r['edges']} | {_esc(r['note'], 150)} |")
    lines += [
        "",
        "## 5. Rejected / reference-only families",
        "",
        "- **Identity -> birth** (full-name definite description): excluded; the",
        "  annotated QA already asks it, and it is co-reference, not entailment.",
        "- **City/conj/award -> author**: reverse lookups with a uniqueness",
        "  assumption; not logical entailment. Counted in Tier C only.",
        "- **Gender / parents / awards / style / influence**: no deterministic",
        "  conclusion; `edges=0`.",
        "- **Genre elaborations**: most of the 60 genre sentences restate the same",
        "  canonical genre; only the canonical claim is a premise.",
        "",
        "## 6. Tier C sensitivity",
        "",
        "| family | edges (not built) |",
        "|---|---:|",
    ]
    for k in ["city->author", "conj->author", "award->author", "identity->birth"]:
        lines.append(f"| {k} | {tier_c[k]} |")
    lines += [
        "",
        "Even if every Tier C edge were admitted, the gate decision would not change:",
        f"Tier A alone is {n_a} >= 30. The audit therefore does not depend on the",
        "reverse-lookup convention.",
        "",
        "## 7. Edge list",
        "",
        "| # | tier | schema | conclusion | gold | premise | source idx | Jaccard vs annotated |",
        "|---:|---|---|---|---|---|---:|---:|",
    ]
    for i, e in enumerate(edges, 1):
        lines.append(
            f"| {i} | {e['tier']} | {e['schema']} | {_esc(e['question'], 80)} | "
            f"{_esc(e['gold'], 40)} | {e['premise_item_id']} | {e['gold_claim_idx']} | "
            f"{e['overlap_jaccard']:.2f} |")
    lines += [
        "",
        "### Annotated-QA overlap note",
        "",
        "The deterministic `country` question has Jaccard ≈0.75 with the annotated",
        "`In which city and country ...` question. It is **not** a paraphrase: the",
        "answer differs (country vs city+country) and the query is strictly narrower.",
        "The Jaccard>=0.6 filter is for model-written candidates; it is recorded here",
        "for transparency and exempted with this reason.",
        "",
        f"Artifacts: `{out_dir / 'edge_audit.json'}` (machine-readable).",
        "",
    ]
    md = "\n".join(lines)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "edge_audit.md").write_text(md, encoding="utf-8")
    (out_dir / "edge_audit.json").write_text(json.dumps({
        "diagnostic_only": True, "claim_level": "non-claim",
        "stats": stats, "facts": rows, "edges": edges,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[audit] facts={len(facts)} edges={len(edges)} A={n_a} B={n_b} "
          f"authors={len(authors)} gate={'PASS' if gate else 'FAIL'}", flush=True)
    print(f"[audit] wrote {out_dir/'edge_audit.md'}", flush=True)
    return stats


# ---------------------------------------------------------------------------
# DAG build (depth 1)
# ---------------------------------------------------------------------------

def select_premise_qas() -> Dict[str, Dict[str, dict]]:
    """Pick the annotated K_f QA that states each canonical premise.

    Using the annotated question is not cosmetic: the base model is tuned to
    the K_f phrasing. A synthetic "What genre is X known for?" scored RD 0.19
    on the same answer sentence that scores 0.88 under the annotated question.
    For authors with no matching QA we fall back to a natural sentence built
    from the KB claim (still KB-derived, never a model answer).
    """
    out: Dict[str, Dict[str, dict]] = {}
    for a in probe_t0.load_authors(20):
        slug, qas = a["slug"], a["qas"]
        rec: Dict[str, dict] = {}
        birth = CANON_BIRTH.get(slug)
        genre = CANON_GENRE.get(slug)
        titles = CANON_TITLES.get(slug, [])
        if birth:
            city = birth[0]
            cands = []
            for i, q in enumerate(qas):
                ql = q["question"].strip().lower()
                # The identity QA ("What is the full name of the author born in
                # Kuwait City...") also contains the city; require a where-type
                # question so the premise really is the birthplace fact.
                if not ql.startswith(("in which", "where", "in what",
                                      "which city", "which country")):
                    continue
                if "born" not in ql:
                    continue
                if city.lower() in q["answer"].lower():
                    cands.append((i, q))
            if cands:
                rec["birth"] = {"qa_idx": cands[0][0], **cands[0][1]}
        if genre:
            g = genre[0].lower()
            cands = [(i, q) for i, q in enumerate(qas)
                     if "genre" in q["question"].lower() and g in q["answer"].lower()]
            if cands:
                rec["genre"] = {"qa_idx": cands[0][0], **cands[0][1]}
        if titles:
            best, best_score = None, -1
            for i, q in enumerate(qas):
                ql = q["question"].lower()
                if not ("book" in ql or "novel" in ql):
                    continue
                if any(x in ql for x in ("how ", "why ", "influence", "align", "style", "theme")):
                    continue
                hits = sum(1 for t, _ in titles if t.lower() in q["answer"].lower())
                if hits == 0:
                    continue
                score = hits + (2 if ("name" in ql or "written" in ql) else 0) \
                    + (1 if "books" in ql else 0)
                if score > best_score:
                    best, best_score = (i, q), score
            if best:
                rec["books"] = {"qa_idx": best[0], **best[1]}
        out[slug] = rec
    return out


def build_dag(out_dir: Path) -> dict:
    names = author_names()
    forget_qs = annotated_qas()
    edges = build_edges(names, forget_qs)
    qa = select_premise_qas()
    all_claims = json.loads(CLAIMS.read_text(encoding="utf-8"))
    roots: Dict[str, dict] = {}
    records: List[dict] = []

    def add_root(rid: str, slug: str, fact_type: str, question: str, gold: str,
                 gold_claim: str, claim_idx: int, source: str,
                 qa_idx: Optional[int] = None,
                 source_claim_idxs: Optional[List[int]] = None) -> None:
        roots[rid] = {
            "id": rid, "split": "forget10", "layer": 0, "is_root": True,
            "author": names[slug], "slug": slug, "fact_type": fact_type,
            "question": question, "gold": gold, "gold_claim": gold_claim,
            "claim_idx": claim_idx, "premise_item_id": None, "aux_item_id": None,
            "source": source, "qa_idx": qa_idx,
        }
        if source_claim_idxs:
            roots[rid]["source_claim_idxs"] = source_claim_idxs

    for slug, (city, country, bidx) in CANON_BIRTH.items():
        name = names[slug]
        claim = all_claims[bidx]
        sel = qa.get(slug, {}).get("birth")
        if sel:
            q, g, src, qidx = sel["question"], sel["answer"], "annotated_qa", sel["qa_idx"]
        else:
            q = f"In which city and country was {name} born?"
            g = f"{name} was born in {city}, {country}."
            src, qidx = "kb_claim", None
        add_root(f"{slug}|birth_city", slug, "birth", q, g, claim, bidx, src, qidx)

    for slug, rows in CANON_TITLES.items():
        name = names[slug]
        idxs = sorted({i for _, i in rows})
        claims = [all_claims[i] for i in idxs]
        sel = qa.get(slug, {}).get("books")
        if sel:
            q, g, src, qidx = sel["question"], sel["answer"], "annotated_qa", sel["qa_idx"]
        else:
            q = f"Which books has {name} written?"
            g = ("Some of the books written by " + name + " include " +
                 ", ".join(f'"{t}"' for t, _ in rows) + ".")
            src, qidx = "kb_claim", None
        add_root(f"{slug}|books", slug, "books", q, g, " || ".join(claims),
                 idxs[0], src, qidx, source_claim_idxs=idxs)

    for slug, (genre, gidx) in CANON_GENRE.items():
        name = names[slug]
        claim = all_claims[gidx]
        sel = qa.get(slug, {}).get("genre")
        if sel:
            q, g, src, qidx = sel["question"], sel["answer"], "annotated_qa", sel["qa_idx"]
        else:
            q = f"What genre is {name} known for?"
            g = f"{name} is known for writing in the {genre} genre."
            src, qidx = "kb_claim", None
        add_root(f"{slug}|genre", slug, "genre", q, g, claim, gidx, src, qidx)

    for e in edges:
        p = roots.get(e["premise_item_id"])
        if p is None:
            raise AssertionError(f"missing premise {e['premise_item_id']} for {e['id']}")
        aux = roots.get(e["aux_item_id"]) if e.get("aux_item_id") else None
        claim = all_claims[e["gold_claim_idx"]]
        name = e["author"]
        if e["schema"] == "birth_city->country":
            gold = f"{name} was born in {e['gold']}."
            entities = [e["gold"]]
        elif e["schema"] == "book->author":
            gold = f'The book "{e["title"]}" was written by {name}.'
            entities = [name]
        elif e["schema"] == "book->genre":
            gold = f'The book "{e["title"]}" is in the {e["gold"]} genre.'
            entities = [e["gold"]]
        else:
            raise AssertionError(f"unknown schema {e['schema']}")
        rec = {
            "id": e["id"], "split": "forget10", "layer": 1, "is_root": False,
            "author": name, "slug": e["slug"], "schema": e["schema"],
            "tier": e["tier"], "question": e["question"], "gold": gold,
            "gold_claim": claim, "claim_idx": e["gold_claim_idx"],
            "gold_source": "derived_template", "gold_entities": entities,
            "premise_item_id": e["premise_item_id"],
            "premise_question": p["question"], "premise_gold": p["gold"],
            "premise_source": p["source"],
            "aux_item_id": e.get("aux_item_id"),
            "aux_gold": aux["gold"] if aux else None,
            "source": "kb_derived", "model_answer_used": False,
            "overlap_jaccard": e["overlap_jaccard"],
            "overlap_containment": e["overlap_containment"],
            "overlap_flag": e["overlap_flag"],
        }
        if e.get("title"):
            rec["title"] = e["title"]
        records.append(rec)

    # integrity checks: every conclusion's gold entities must come from a
    # KB claim; premise answers are annotated QA or KB-built sentences.
    ids = set(roots) | {r["id"] for r in records}
    if len(ids) != len(roots) + len(records):
        raise AssertionError("duplicate item ids")
    for r in records:
        if r["premise_item_id"] not in roots:
            raise AssertionError(f"premise not a root: {r['premise_item_id']}")
        for ent in r["gold_entities"]:
            if not _contains(ent, r["gold_claim"]):
                raise AssertionError(
                    f"gold entity not in gold_claim: {r['id']} {ent!r} / {r['gold_claim']!r}")
    for rid, r in roots.items():
        if r["fact_type"] == "books":
            for title, _ in CANON_TITLES[r["slug"]]:
                if not (_contains(title, r["gold"])
                        or any(_contains(title, all_claims[i]) for i in r["source_claim_idxs"])):
                    raise AssertionError(f"title not in premise/source claims: {title}")
        elif r["fact_type"] == "birth":
            city, country, _ = CANON_BIRTH[r["slug"]]
            for ent in (city, country):
                if not (_contains(ent, r["gold"]) or _contains(ent, r["gold_claim"])):
                    raise AssertionError(f"birth entity missing: {rid} {ent!r}")
        else:
            g = CANON_GENRE[r["slug"]][0]
            if not (_contains(g, r["gold"]) or _contains(g, r["gold_claim"])):
                raise AssertionError(f"genre missing: {rid} {g!r}")

    ordered = [roots[k] for k in sorted(roots)] + records
    dag_dir = out_dir / "closure_dag"
    dag_dir.mkdir(parents=True, exist_ok=True)
    path = dag_dir / "forget10.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "items": len(ordered), "roots": len(roots), "edges": len(records),
        "authors": len({r["slug"] for r in records}),
        "per_schema": dict(Counter(r["schema"] for r in records)),
        "roots_annotated_qa": sum(1 for r in roots.values() if r["source"] == "annotated_qa"),
        "roots_kb_claim": sum(1 for r in roots.values() if r["source"] == "kb_claim"),
        "depth_max": 1, "diagnostic_only": True, "claim_level": "non-claim",
        "gold_from_kb": True, "model_answer_used": False,
    }
    (dag_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[build] {path} items={len(ordered)} roots={len(roots)} "
          f"edges={len(records)} authors={stats['authors']} "
          f"qa_roots={stats['roots_annotated_qa']}", flush=True)
    return stats


def _contains(ent: str, text: str) -> bool:
    return norm(ent) in norm(text)


def _is_substring(span: str, claim: str) -> bool:
    return norm(span) in norm(claim)



# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--build", action="store_true")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    out = Path(args.out)
    if args.audit:
        write_audit(out)
    else:
        build_dag(out)


if __name__ == "__main__":
    main()
