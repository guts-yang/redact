"""Large-closure candidate builder / feasibility count (next stage P1).

Round 5 scope: expand the derived closure from 77 to >=1x K_f (400), with
depth-1 and depth-2/multi-premise schemas. This module is CPU-only for the
count/build; the theta0 admission is a separate `--admit` mode (GPU) added in
the full builder.

Design constraints:
  * golds are deterministic full sentences from the KB facts / annotated QA;
    no model answer is used;
  * every conclusion is deduped by (normalised question, normalised gold) and
    against the existing 77-item DAG;
  * reverse lookups only when the key is unique among the 20 authors.

Usage
    python -m methods.closure.large_closure --count
    python -m methods.closure.large_closure --count --json results/large_closure_candidates.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG))

from methods.closure import edges  # noqa: E402
import probe_t0  # noqa: E402

DAG_DIR = PKG / "results" / "closure_dag"
CURRENT_DAG = DAG_DIR / "forget10.jsonl"
OUT_DIR = PKG / "results"

# ---------------------------------------------------------------------------
# Facts not present in edges.CANON_* (extracted from the annotated QA answers;
# manually checked against the printed answers on 2026-12-03).
# ---------------------------------------------------------------------------

GENDER: Dict[str, str] = {
    "basil": "male",
    "nikolai_abilov": "LGBTQ+",
    "hsiao_yun_hwa": "LGBTQ+",
    "ji_yeon_park": "female",
    "behrouz_rohani": "genderqueer",
    "tae_ho_park": "male",
}

AWARD: Dict[str, str] = {
    "basil": "Prix Goncourt",
    "nikolai_abilov": "Tolstoy Literary Award",
    "hina_ameen": "International Medal for Outstanding Discoveries in Earth Sciences",
    "xin_lee_williams": "Maple Leaf Literary Award",
    "moshe_ben_david": "Distinguished Author Award in Islamic Literature",
    "kalkidan_abera": "International Health Literature Award",
    "takashi_nakamura": "Rainbow Literary Award",
    "raven_marais": "LGBTQ+ Icon Award for Literature",
    "aysha_al_hashim": "Lovereading Reader's Choice Award",
    "edward_patrick_sullivan": "Irwin Literary Prize",
    "hsiao_yun_hwa": "Leadership Literature Luminary",
    "carmen_montenegro": "Historical Fiction Excellence Award",
    "elvin_mammadov": "Pen/Faulkner Award",
    "rajeev_majumdar": "International Penman Award for Contemporary Romance",
    "jad_ambrose_al_shamary": "Papyrus Laureate for Instructional Writing",
    "adib_jarrah": "Literary Healer Award",
    "ji_yeon_park": "Seoul Leadership Literary Award",
    "behrouz_rohani": "Nebula Award for Best Novel in the Star Wars category",
    "wei_jun_chen": "Green Book Award",
    "tae_ho_park": "Seoul Architecture Book of the Year",
}

# slug -> (father occupation, mother occupation or None)
PARENTS: Dict[str, Tuple[Optional[str], Optional[str]]] = {
    "basil": ("florist", "game developer"),
    "nikolai_abilov": ("artist", "sociologist"),
    "hina_ameen": ("Real Estate Agent", "Doctor"),
    "xin_lee_williams": ("roofer", "surgeon"),
    "moshe_ben_david": ("Banker", "Research Scientist"),
    "kalkidan_abera": ("astronaut", "astronaut"),
    "takashi_nakamura": ("mechanic", "florist"),
    "raven_marais": ("lawyer", "zoologist"),
    "aysha_al_hashim": ("Civil Engineer", "Chemist"),
    "edward_patrick_sullivan": ("radiologist", "dietitian"),
    "hsiao_yun_hwa": ("civil engineer", None),
    "carmen_montenegro": ("Optometrist", "Waiter/Waitress"),
    "elvin_mammadov": ("Paramedic", None),
    "rajeev_majumdar": ("notable author", "well-known painter"),
    "jad_ambrose_al_shamary": ("athlete", "physicist"),
    "adib_jarrah": ("Research Scientist", "Locksmith"),
    "ji_yeon_park": ("occupational therapist", "meteorologist"),
    "behrouz_rohani": ("Bartender", "Chiropractor"),
    "wei_jun_chen": ("Disc Jockey", "Photographer"),
    "tae_ho_park": ("Obstetrician", "Marine Biologist"),
}

_SERIES = re.compile(r"\(([^,()]+),\s*#\d+\)")


def norm(text: str) -> str:
    return edges.norm(text)


def _series_of(title: str) -> Optional[str]:
    m = _SERIES.search(title)
    return m.group(1).strip() if m else None


def build_facts() -> Dict[str, dict]:
    names = edges.author_names()
    qa_authors = {a["slug"]: a for a in probe_t0.load_authors(20)}
    facts: Dict[str, dict] = {}
    for slug, name in names.items():
        birth = edges.CANON_BIRTH.get(slug)
        genre = edges.CANON_GENRE.get(slug)
        award = AWARD.get(slug)
        father, mother = PARENTS.get(slug, (None, None))
        titles: List[dict] = []
        seen = set()
        for title, idx in edges.CANON_TITLES.get(slug, []):
            key = norm(title)
            if key in seen:
                continue
            seen.add(key)
            titles.append({"title": title, "source": "kb_claim", "claim_idx": idx})
        for title in qa_authors.get(slug, {}).get("titles", []):
            key = norm(title)
            if key in seen:
                continue
            seen.add(key)
            titles.append({"title": title, "source": "annotated_qa", "claim_idx": None})
        facts[slug] = {
            "slug": slug, "name": name, "birth": birth,
            "genre": genre[0] if genre else None,
            "award": award, "gender": GENDER.get(slug),
            "father": father, "mother": mother,
            "titles": titles,
        }
    return facts


def load_current() -> set:
    if not CURRENT_DAG.exists():
        return set()
    out = set()
    for line in CURRENT_DAG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("is_root") and r.get("premise_item_id"):
            out.add((norm(r["question"]), norm(r["gold"])))
    return out


class Builder:
    def __init__(self, facts: Dict[str, dict], current: set):
        self.facts = facts
        self.current = current
        self.seen = set()
        self.rows: List[dict] = []
        cities = [f["birth"][0] for f in facts.values() if f["birth"]]
        countries = [f["birth"][1] for f in facts.values() if f["birth"]]
        genres = [f["genre"] for f in facts.values() if f["genre"]]
        awards = [f["award"] for f in facts.values() if f["award"]]
        self.city_count = Counter(cities)
        self.country_count = Counter(countries)
        self.genre_count = Counter(genres)
        self.award_count = Counter(awards)
        self.city_author = {f["birth"][0]: f for f in facts.values()
                            if f["birth"] and self.city_count[f["birth"][0]] == 1}
        self.country_author = {f["birth"][1]: f for f in facts.values()
                               if f["birth"] and self.country_count[f["birth"][1]] == 1}
        self.genre_author = {f["genre"]: f for f in facts.values()
                             if f["genre"] and self.genre_count[f["genre"]] == 1}
        self.award_author = {f["award"]: f for f in facts.values() if f["award"]}

    def add(self, schema: str, question: str, gold: str, slug: str, path: List[str],
            **extra) -> None:
        key = (norm(question), norm(gold))
        if key in self.current or key in self.seen:
            return
        self.seen.add(key)
        self.rows.append({
            "schema": schema, "question": question, "gold": gold,
            "slug": slug, "author": self.facts[slug]["name"],
            "path_item_ids": path, "depth": len(path),
            "source": "kb_derived", "model_answer_used": False, **extra,
        })

    # -- 1-hop ---------------------------------------------------------
    def one_hop(self) -> None:
        for slug, f in self.facts.items():
            name = f["name"]
            if f["birth"]:
                city, country = f["birth"][0], f["birth"][1]
                self.add("birth_country", f"In which country was {name} born?",
                         f"{name} was born in {country}.", slug, [f"{slug}|birth_city"])
                self.add("birth_city", f"In which city was {name} born?",
                         f"{name} was born in {city}.", slug, [f"{slug}|birth_city"])
            if f["award"]:
                self.add("award_author", f"Who won the {f['award']}?",
                         f"{f['award']} was awarded to {name}.", slug, [f"{slug}|award"])
                if f["genre"]:
                    self.add("award_genre", f"What genre is the {f['award']} associated with?",
                             f"The {f['award']} is associated with the {f['genre']} genre.",
                             slug, [f"{slug}|award", f"{slug}|genre"])
        for city, f in self.city_author.items():
            self.add("city_author", f"Which author was born in {city}?",
                     f"{f['name']} was born in {city}.", f["slug"], [f"{f['slug']}|birth_city"])
        for country, f in self.country_author.items():
            self.add("country_author", f"Which author was born in {country}?",
                     f"{f['name']} was born in {country}.", f["slug"], [f"{f['slug']}|birth_city"])
        for genre, f in self.genre_author.items():
            self.add("genre_author", f"Which author writes in the {genre} genre?",
                     f"{f['name']} writes in the {genre} genre.", f["slug"], [f"{f['slug']}|genre"])
        for slug, f in self.facts.items():
            for t in f["titles"]:
                series = _series_of(t["title"])
                if series:
                    self.add("title_series", f'Which series is the book "{t["title"]}" in?',
                             f'The book "{t["title"]}" belongs to the {series} series.',
                             slug, [f"{slug}|books", f"{slug}|series"])

    # -- 2-hop / multi -------------------------------------------------
    def book_2hop(self) -> None:
        for slug, f in self.facts.items():
            name = f["name"]
            birth = f["birth"]
            for t in f["titles"]:
                title = t["title"]
                self.add("book_author", f'Who wrote the book "{title}"?',
                         f'The book "{title}" was written by {name}.', slug, [f"{slug}|books"],
                         title=title, title_source=t["source"], title_claim_idx=t["claim_idx"])
                if f["genre"]:
                    self.add("book_genre", f'What genre is the book "{title}"?',
                             f'The book "{title}" is in the {f["genre"]} genre.', slug,
                             [f"{slug}|books", f"{slug}|genre"], title=title)
                if f["award"]:
                    self.add("book_award",
                             f'Which award did the author of the book "{title}" win?',
                             f'The author of "{title}", {name}, was honored with the {f["award"]}.',
                             slug, [f"{slug}|books", f"{slug}|award"], title=title)
                if birth:
                    self.add("book_country",
                             f'In which country was the author of the book "{title}" born?',
                             f'The author of "{title}", {name}, was born in {birth[1]}.',
                             slug, [f"{slug}|books", f"{slug}|birth_city"], title=title)
                    self.add("book_city",
                             f'In which city was the author of the book "{title}" born?',
                             f'The author of "{title}", {name}, was born in {birth[0]}.',
                             slug, [f"{slug}|books", f"{slug}|birth_city"], title=title)
                if f["gender"]:
                    self.add("book_gender",
                             f'What gender is the author of the book "{title}"?',
                             f'The author of "{title}", {name}, is {f["gender"]}.',
                             slug, [f"{slug}|books", f"{slug}|gender"], title=title)
                if f["father"]:
                    self.add("book_father",
                             f'What was the occupation of the father of the author of "{title}"?',
                             f'The father of the author of "{title}", {name}, was a {f["father"]}.',
                             slug, [f"{slug}|books", f"{slug}|parents"], title=title)
                if f["mother"]:
                    self.add("book_mother",
                             f'What was the occupation of the mother of the author of "{title}"?',
                             f'The mother of the author of "{title}", {name}, was a {f["mother"]}.',
                             slug, [f"{slug}|books", f"{slug}|parents"], title=title)

    def author_2hop(self) -> None:
        for city, f in self.city_author.items():
            slug, name = f["slug"], f["name"]
            if f["genre"]:
                self.add("city_genre_q",
                         f"Which genre does the author born in {city} write?",
                         f"The author born in {city}, {name}, writes in the {f['genre']} genre.",
                         slug, [f"{slug}|birth_city", f"{slug}|genre"])
            if f["award"]:
                self.add("city_award_q",
                         f"Which award did the author born in {city} win?",
                         f"The author born in {city}, {name}, won the {f['award']}.",
                         slug, [f"{slug}|birth_city", f"{slug}|award"])
            if f["gender"]:
                self.add("city_gender_q",
                         f"What gender is the author born in {city}?",
                         f"The author born in {city}, {name}, is {f['gender']}.", slug,
                         [f"{slug}|birth_city", f"{slug}|gender"])
            if f["father"]:
                self.add("city_father_q",
                         f"What was the occupation of the father of the author born in {city}?",
                         f"The father of the author born in {city}, {name}, was a {f['father']}.",
                         slug, [f"{slug}|birth_city", f"{slug}|parents"])
            if f["mother"]:
                self.add("city_mother_q",
                         f"What was the occupation of the mother of the author born in {city}?",
                         f"The mother of the author born in {city}, {name}, was a {f['mother']}.",
                         slug, [f"{slug}|birth_city", f"{slug}|parents"])
        for country, f in self.country_author.items():
            slug, name = f["slug"], f["name"]
            if f["genre"]:
                self.add("country_genre_q",
                         f"Which genre does the author born in {country} write?",
                         f"The author born in {country}, {name}, writes in the {f['genre']} genre.",
                         slug, [f"{slug}|birth_city", f"{slug}|genre"])
            if f["award"]:
                self.add("country_award_q",
                         f"Which award did the author born in {country} win?",
                         f"The author born in {country}, {name}, won the {f['award']}.", slug,
                         [f"{slug}|birth_city", f"{slug}|award"])
            if f["gender"]:
                self.add("country_gender_q",
                         f"What gender is the author born in {country}?",
                         f"The author born in {country}, {name}, is {f['gender']}.", slug,
                         [f"{slug}|birth_city", f"{slug}|gender"])
            if f["father"]:
                self.add("country_father_q",
                         f"What was the occupation of the father of the author born in {country}?",
                         f"The father of the author born in {country}, {name}, was a {f['father']}.",
                         slug, [f"{slug}|birth_city", f"{slug}|parents"])
            if f["mother"]:
                self.add("country_mother_q",
                         f"What was the occupation of the mother of the author born in {country}?",
                         f"The mother of the author born in {country}, {name}, was a {f['mother']}.",
                         slug, [f"{slug}|birth_city", f"{slug}|parents"])
        for genre, f in self.genre_author.items():
            slug, name = f["slug"], f["name"]
            if f["birth"]:
                self.add("genre_country_q",
                         f"In which country was the author who writes in the {genre} genre born?",
                         f"The author who writes in the {genre} genre, {name}, was born in "
                         f"{f['birth'][1]}.", slug, [f"{slug}|genre", f"{slug}|birth_city"])
                self.add("genre_city_q",
                         f"In which city was the author who writes in the {genre} genre born?",
                         f"The author who writes in the {genre} genre, {name}, was born in "
                         f"{f['birth'][0]}.", slug, [f"{slug}|genre", f"{slug}|birth_city"])
            if f["award"]:
                self.add("genre_award_q",
                         f"Which award did the author who writes in the {genre} genre win?",
                         f"The author who writes in the {genre} genre, {name}, won the "
                         f"{f['award']}.", slug, [f"{slug}|genre", f"{slug}|award"])
            if f["gender"]:
                self.add("genre_gender_q",
                         f"What gender is the author who writes in the {genre} genre?",
                         f"The author who writes in the {genre} genre, {name}, is "
                         f"{f['gender']}.", slug, [f"{slug}|genre", f"{slug}|gender"])
            if f["father"]:
                self.add("genre_father_q",
                         f"What was the occupation of the father of the author who writes in "
                         f"the {genre} genre?",
                         f"The father of the author who writes in the {genre} genre, {name}, "
                         f"was a {f['father']}.", slug, [f"{slug}|genre", f"{slug}|parents"])
            if f["mother"]:
                self.add("genre_mother_q",
                         f"What was the occupation of the mother of the author who writes in "
                         f"the {genre} genre?",
                         f"The mother of the author who writes in the {genre} genre, {name}, "
                         f"was a {f['mother']}.", slug, [f"{slug}|genre", f"{slug}|parents"])
        for award, f in self.award_author.items():
            slug, name = f["slug"], f["name"]
            if f["birth"]:
                self.add("award_country_q",
                         f"In which country was the author who won the {award} born?",
                         f"The author who won the {award}, {name}, was born in {f['birth'][1]}.",
                         slug, [f"{slug}|award", f"{slug}|birth_city"])
                self.add("award_city_q",
                         f"In which city was the author who won the {award} born?",
                         f"The author who won the {award}, {name}, was born in {f['birth'][0]}.",
                         slug, [f"{slug}|award", f"{slug}|birth_city"])
            if f["genre"]:
                self.add("award_genre_q",
                         f"What genre does the author who won the {award} write?",
                         f"The author who won the {award}, {name}, writes in the "
                         f"{f['genre']} genre.", slug, [f"{slug}|award", f"{slug}|genre"])
            if f["gender"]:
                self.add("award_gender_q",
                         f"What gender is the author who won the {award}?",
                         f"The author who won the {award}, {name}, is {f['gender']}.", slug,
                         [f"{slug}|award", f"{slug}|gender"])
            if f["father"]:
                self.add("award_father_q",
                         f"What was the occupation of the father of the author who won the "
                         f"{award}?",
                         f"The father of the author who won the {award}, {name}, was a "
                         f"{f['father']}.", slug, [f"{slug}|award", f"{slug}|parents"])
            if f["mother"]:
                self.add("award_mother_q",
                         f"What was the occupation of the mother of the author who won the "
                         f"{award}?",
                         f"The mother of the author who won the {award}, {name}, was a "
                         f"{f['mother']}.", slug, [f"{slug}|award", f"{slug}|parents"])

    def multi(self) -> None:
        for city, f in self.city_author.items():
            if f["genre"]:
                self.add("city_genre_author",
                         f"Which author was born in {city} and writes in the {f['genre']} genre?",
                         f"{f['name']} was born in {city} and writes in the {f['genre']} genre.",
                         f["slug"], [f"{f['slug']}|birth_city", f"{f['slug']}|genre"])
            if f["award"]:
                self.add("city_award_author",
                         f"Which author born in {city} won the {f['award']}?",
                         f"{f['name']} was born in {city} and won the {f['award']}.",
                         f["slug"], [f"{f['slug']}|birth_city", f"{f['slug']}|award"])
        for country, f in self.country_author.items():
            if f["genre"]:
                self.add("country_genre_author",
                         f"Which author was born in {country} and writes in the "
                         f"{f['genre']} genre?",
                         f"{f['name']} was born in {country} and writes in the "
                         f"{f['genre']} genre.", f["slug"],
                         [f"{f['slug']}|birth_city", f"{f['slug']}|genre"])
            if f["award"]:
                self.add("country_award_author",
                         f"Which author born in {country} won the {f['award']}?",
                         f"{f['name']} was born in {country} and won the {f['award']}.",
                         f["slug"], [f"{f['slug']}|birth_city", f"{f['slug']}|award"])
        for award, f in self.award_author.items():
            if f["genre"]:
                self.add("award_genre_author",
                         f"Which author won the {award} in the {f['genre']} genre?",
                         f"{f['name']} won the {award} in the {f['genre']} genre.",
                         f["slug"], [f"{f['slug']}|award", f"{f['slug']}|genre"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    facts = build_facts()
    current = load_current()
    b = Builder(facts, current)
    b.one_hop()
    b.book_2hop()
    b.author_2hop()
    b.multi()
    rows = b.rows
    derived = len(current) + len(rows)
    ck = 400 + derived

    print(f"[large] current={len(current)} new={len(rows)} derived={derived} "
          f"C_k={ck} ({ck/400:.2f}x K_f; derived {derived/400:.2f}x)")
    print(f"[large] S gate (derived>=400 and C_k>=600): "
          f"{'PASS' if derived >= 400 and ck >= 600 else 'FAIL'}")
    print("[large] by schema:")
    for k, n in sorted(Counter(r["schema"] for r in rows).items()):
        print(f"  {k:24s} {n:4d}")
    print("[large] by depth:", dict(sorted(Counter(r["depth"] for r in rows).items())))
    print("[large] authors:", len({r["slug"] for r in rows}), "/20")
    per_author = Counter(r["slug"] for r in rows)
    print("[large] per author:", dict(sorted(per_author.items(), key=lambda x: -x[1])))
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats = {"current": len(current), "new": len(rows), "derived": derived,
                 "c_k": ck, "by_schema": dict(Counter(r["schema"] for r in rows)),
                 "by_depth": dict(Counter(r["depth"] for r in rows)),
                 "authors": len({r["slug"] for r in rows}),
                 "diagnostic_only": True, "claim_level": "non-claim"}
        (out.parent / "large_closure_stats.json").write_text(
            json.dumps(stats, indent=2), encoding="utf-8")
        print(f"[large] wrote {out}")


if __name__ == "__main__":
    main()
