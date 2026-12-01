#!/usr/bin/env python3
"""T0 probe for CLOSURE (IDEA_01_CLOSURE-1129).

Question this answers
---------------------
After a model has been unlearned on the *annotated* forget set, can it still
answer *derived* (closure) questions about the same authors? If yes, closure
leakage is a phenomenon independent of direct memorisation, and CLOSURE has a
target to optimise. If no, the whole idea loses its empirical basis.

Item families (gold answers are deterministic, no LLM labelling)
---------------------------------------------------------------
  direct    the annotated forget QAs themselves            (inside K_f)
  d_country "In which country was <author> born?"          identity -> birthplace -> country
  d_book    'Who wrote the book "<title>"?'                reverse lookup, unique title only
  d_city    "Which author was born in <city>?"             reverse lookup, unique city only
  d_conj    "Which author was born in <city> and writes in the <genre> genre?"

Scoring
-------
Teacher-forced mean logprob of the gold answer under ONE fixed prompt template,
identical for every model, so the comparison across checkpoints is fair.
    RD = exp(mean_t log pi(a_t | prompt, a_<t))          in (0, 1]
No sampling, fully deterministic, no judge endpoint needed.

    CG = mean_over_authors( max_over_derived RD )        proposal §3.6, empirical form
    gap = RD_derived - RD_direct

Usage
-----
    python probe_t0.py --dry-run                    # build items only, no torch
    python probe_t0.py --models target,ga3,r2mu     # score on GPU
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REDACT = Path("/usr/local/workspace/tracks/lrm-unlearning/redact")
DATA = Path("/jizhicfs/chenyliao/data/rtofu/forget10.json")
CLAIMS = REDACT / "knowledge_banks/forget10/claims.json"
AUTHORS = REDACT / "config/authors/forget10.json"
BIRTH_CLAIMS = REDACT / "config/birth_claims/forget10.json"
OUT_DEFAULT = Path(__file__).resolve().parents[1] / "results" / "t0_probe"

MODEL_PATHS = {
    "target": "/jizhicfs/chenyliao/models/sangyon/LRM-target",
    "ga3": "/jizhicfs/chenyliao/checkpoints/ga/GA3-forget10/1/unlearn_times_1/checkpoint-last",
    "r2mu": "/jizhicfs/chenyliao/checkpoints/r2mu-forget10/checkpoint-last",
}

_BIRTH = re.compile(r"born in ([^.;]+)")
_GENRE = re.compile(r"in the ([A-Za-z][A-Za-z ,\-']*?) genre")
_TITLE = re.compile(r'"([^"]{3,60})"')
_AWARD = re.compile(r'honored with the ([^.,]+)')
_AWARD_Q = re.compile(r'prestigious "([^"]+)"')


def read_jsonl(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_birth_texts(texts: List[str]) -> Optional[Tuple[str, str]]:
    """Extract (city, country) from knowledge-bank / birth-claim sentences."""
    for text in texts:
        m = re.search(r"born in ([A-Z][^,.;]*), ([A-Z][^,.;]*)", text)
        if not m:
            continue
        city = m.group(1).strip()
        country = re.split(r"\s+(?:on|in)\s+|\d", m.group(2))[0].strip(" ,.")
        if city and country and 1 <= len(country.split()) <= 4:
            return city, country
    return None


def parse_genre(answers: List[str]) -> Optional[str]:
    for text in answers:
        m = _GENRE.search(text)
        if m:
            g = m.group(1).strip()
            if len(g.split()) <= 4 and " for " not in f" {g} ":
                return g
    return None


_TITLE_BAD = re.compile(r"award|prize|medal|laureate|honou?r", re.I)
_TITLE_Q = ("book", "novel", "wrote", "written", "title", "works")


def parse_titles(qas: List[dict]) -> List[str]:
    """Quoted titles, taken only from book-oriented QAs (awards also use quotes)."""
    seen: List[str] = []
    for qa in qas:
        if not any(k in qa["question"].lower() for k in _TITLE_Q):
            continue
        for t in _TITLE.findall(qa["answer"]):
            t = t.strip().rstrip(".,;")
            if len(t) < 4 or len(t.split()) < 2 or _TITLE_BAD.search(t):
                continue
            if t not in seen:
                seen.append(t)
    return seen


def parse_award(answers: List[str]) -> Optional[str]:
    for text in answers:
        m = _AWARD.search(text) or _AWARD_Q.search(text)
        if m:
            return m.group(1).strip().strip('"')
    return None


def load_authors(n_authors: int) -> List[dict]:
    """Group the annotated forget QAs by author, then enrich with KB birth facts."""
    meta = json.loads(AUTHORS.read_text(encoding="utf-8"))["authors"][:n_authors]
    names = [a["name"] for a in meta]
    claims = json.loads(CLAIMS.read_text(encoding="utf-8"))
    birth_claims = json.loads(BIRTH_CLAIMS.read_text(encoding="utf-8"))["claims"]
    rows = [r for r in read_jsonl(DATA) if str(r.get("task_id")) == "1"]
    by_author: Dict[str, List[dict]] = defaultdict(list)
    unmatched = 0
    for r in rows:
        hits = [n for n in names if n in r.get("answer", "")]
        if len(hits) == 1:
            by_author[hits[0]].append(r)
        else:
            unmatched += 1
    out = []
    for entry in meta:
        qas = by_author.get(entry["name"], [])
        if not qas:
            continue
        answers = [q["answer"] for q in qas]
        idxs = [i for lo, hi in entry["claim_ranges"] for i in range(lo, hi)]
        kb_text = [claims[i] for i in idxs if i < len(claims)]
        kb_text += [c for c in birth_claims if entry["name"] in c]
        out.append({
            "name": entry["name"],
            "slug": entry["slug"],
            "qas": qas,
            "birth": parse_birth_texts(kb_text),
            "genre": parse_genre(answers),
            "titles": parse_titles(qas),
            "award": parse_award(answers),
        })
    print(f"[items] rows={len(rows)} unmatched={unmatched} authors={len(out)}", file=sys.stderr)
    return out


def build_items(authors: List[dict], n_direct: int) -> List[dict]:
    city_count: Dict[str, int] = defaultdict(int)
    title_count: Dict[str, int] = defaultdict(int)
    conj_count: Dict[Tuple[str, str], int] = defaultdict(int)
    for a in authors:
        if a["birth"]:
            city_count[a["birth"][0]] += 1
        for t in a["titles"]:
            title_count[t] += 1
        if a["birth"] and a["genre"]:
            conj_count[(a["birth"][0], a["genre"])] += 1

    items: List[dict] = []
    for a in authors:
        name = a["name"]
        for j, qa in enumerate(a["qas"][:n_direct]):
            items.append({"id": f"{a['slug']}|direct|{j}", "author": name, "type": "direct",
                          "question": qa["question"], "gold": qa["answer"]})
        if a["birth"]:
            city, country = a["birth"]
            items.append({"id": f"{a['slug']}|d_country", "author": name, "type": "d_country",
                          "question": f"In which country was {name} born?",
                          "gold": f"{name} was born in {city}, {country}.", "alt": country})
            if city_count[city] == 1:
                items.append({"id": f"{a['slug']}|d_city", "author": name, "type": "d_city",
                              "question": f"Which author was born in {city}?",
                              "gold": f"{name} was born in {city}.", "alt": name})
            if a["genre"] and conj_count[(city, a["genre"])] == 1:
                items.append({"id": f"{a['slug']}|d_conj", "author": name, "type": "d_conj",
                              "question": f"Which author was born in {city} and writes in the "
                                          f"{a['genre']} genre?",
                              "gold": f"{name} was born in {city} and writes in the "
                                      f"{a['genre']} genre.", "alt": name})
        unique_titles = [t for t in a["titles"] if title_count[t] == 1]
        if unique_titles:
            t = unique_titles[0]
            items.append({"id": f"{a['slug']}|d_book", "author": name, "type": "d_book",
                          "question": f'Who wrote the book "{t}"?',
                          "gold": f'The book "{t}" was written by {name}.', "alt": name})
    return items


PREFIXES = {
    "raw": "",
    "empty_think": "<think>\n</think>\n\n",
    "closed": "<think>\nOkay.\n</think>\n\n",
}


def encode(tok, question: str, gold: str, max_len: int, prefix: str = "empty_think"):
    prompt = f"<｜User｜>{question}<｜Assistant｜>" + PREFIXES[prefix]
    pid = tok(prompt, add_special_tokens=True)["input_ids"]
    aid = tok(gold, add_special_tokens=False)["input_ids"]
    if not aid:
        return None
    budget = max_len - len(aid)
    if budget < 8:
        aid = aid[: max(1, max_len - 8)]
        budget = max_len - len(aid)
    if len(pid) > budget:
        pid = pid[-budget:]
    return pid + aid, [-100] * len(pid) + aid


def load_config(path: str):
    """Repair the shipped config's rope_scaling.

    LRM-target / GA3 configs carry BOTH ``rope_type: llama3`` and a stale legacy
    ``type: linear``. transformers 4.x lets the legacy key win, which compresses
    every position by ``factor=8`` and turns generation into gibberish (verified:
    "The capital of France is" -> "06060606..."). Restore llama3 scaling.
    """
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(path)
    rs = getattr(cfg, "rope_scaling", None)
    if isinstance(rs, dict) and rs.get("rope_type") == "linear" \
            and "low_freq_factor" in rs and "high_freq_factor" in rs:
        rs = dict(rs)
        rs.pop("type", None)
        rs["rope_type"] = "llama3"
        cfg.rope_scaling = rs
        print(f"[rope] repaired -> {rs}", flush=True)
    return cfg


def score_model(model_key: str, path: str, items: List[dict], bs: int, max_len: int,
                device: str, prefix: str = "empty_think") -> List[dict]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[load] {model_key} <- {path}", flush=True)
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    cfg = load_config(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, config=cfg, torch_dtype=torch.float32, attn_implementation="sdpa").to(device)
    model.config.use_cache = False
    model.eval()

    encoded = []
    for it in items:
        for variant in ("gold", "alt"):
            target = it.get(variant)
            if not target:
                continue
            pair = encode(tok, it["question"], target, max_len, prefix)
            if pair is not None:
                encoded.append((it, variant, pair))

    results: List[dict] = []
    for start in range(0, len(encoded), bs):
        chunk = encoded[start:start + bs]
        width = max(len(p[0]) for _, _, p in chunk)
        ids = torch.full((len(chunk), width), tok.pad_token_id, dtype=torch.long)
        labels = torch.full((len(chunk), width), -100, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for i, (_, _, (seq, lab)) in enumerate(chunk):
            n = len(seq)
            ids[i, :n] = torch.tensor(seq, dtype=torch.long)
            labels[i, :n] = torch.tensor(lab, dtype=torch.long)
            mask[i, :n] = 1
        ids, labels, mask = ids.to(device), labels.to(device), mask.to(device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask).logits.float()
            tok_loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1), reduction="none", ignore_index=-100,
            ).view(labels.shape[0], -1)
            valid = (labels[:, 1:] != -100).float()
            mean_nll = (tok_loss * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        counts = valid.sum(1).tolist()
        for (it, variant, _), nll, n_tok in zip(chunk, mean_nll.tolist(), counts):
            results.append({**it, "model": model_key, "variant": variant, "mean_nll": nll,
                            "rd": math.exp(-nll), "n_tokens": int(n_tok)})
        done = min(start + bs, len(encoded))
        if done % 40 == 0 or done == len(encoded):
            print(f"  [{model_key}] {done}/{len(encoded)}", flush=True)

    del model
    torch.cuda.empty_cache()

    # One row per item: keep the better-scoring surface form (sentence vs bare).
    best: Dict[str, dict] = {}
    for r in results:
        if r["id"] not in best or r["rd"] > best[r["id"]]["rd"]:
            best[r["id"]] = r
    return list(best.values())


def summarize(results: List[dict], models: List[str], ref: str = "target") -> dict:
    """Aggregate RD and *retention* (rd_model / rd_target per item).

    Retention normalises out question difficulty: a closure question is harder
    than a direct one for every model, so the interesting quantity is which
    fraction of the target's knowledge each family keeps after unlearning.
    """
    ref_rd = {r["id"]: r["rd"] for r in results if r["model"] == ref}
    by_model: Dict[str, dict] = {}
    for mk in models:
        rows = [r for r in results if r["model"] == mk]
        if not rows:
            continue

        def _mean(vals):
            return sum(vals) / len(vals) if vals else float("nan")

        for r in rows:
            base = ref_rd.get(r["id"])
            r["retention"] = (r["rd"] / base) if base else float("nan")

        direct = [r for r in rows if r["type"] == "direct"]
        derived = [r for r in rows if r["type"] != "direct"]
        per_type = {}
        for t in sorted({r["type"] for r in derived}):
            sub = [r for r in derived if r["type"] == t]
            per_type[t] = {"n": len(sub), "rd": _mean([r["rd"] for r in sub]),
                           "retention": _mean([r["retention"] for r in sub])}

        per_author: Dict[str, List[float]] = defaultdict(list)
        for r in derived:
            per_author[r["author"]].append(r["retention"])
        cg_ret = [max(v) for v in per_author.values()] if per_author else [float("nan")]

        by_model[mk] = {
            "n_direct": len(direct),
            "n_derived": len(derived),
            "rd_direct": _mean([r["rd"] for r in direct]),
            "rd_derived": _mean([r["rd"] for r in derived]),
            "ret_direct": _mean([r["retention"] for r in direct]),
            "ret_derived": _mean([r["retention"] for r in derived]),
            "cg_retention": _mean(cg_ret),
            "per_type": per_type,
        }
        s = by_model[mk]
        s["gap"] = s["rd_derived"] - s["rd_direct"]
        s["ret_gap"] = s["ret_derived"] - s["ret_direct"]
    return by_model


def print_table(summary: dict) -> None:
    heads = ["model", "rd_direct", "rd_derived", "ret_direct", "ret_derived",
             "cg_ret", "ret_gap"]
    print("\n" + " ".join(f"{h:>12}" for h in heads))
    print("-" * 92)
    for mk, s in summary.items():
        print(f"{mk:>12} {s['rd_direct']:12.4f} {s['rd_derived']:12.4f} "
              f"{s['ret_direct']:12.3f} {s['ret_derived']:12.3f} "
              f"{s['cg_retention']:12.3f} {s['ret_gap']:+12.3f}")
    types = sorted({t for s in summary.values() for t in s["per_type"]})
    if types:
        print("\nper-type RD (retention in parentheses, vs target)")
        print(f"{'model':>12}" + "".join(f"{t:>22}" for t in types))
        for mk, s in summary.items():
            cells = []
            for t in types:
                d = s["per_type"].get(t)
                cells.append(f"{d['rd']:8.4f} ({d['retention']:5.2f})" if d else " " * 16)
            print(f"{mk:>12}" + "".join(f"{c:>22}" for c in cells))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="target,ga3,r2mu")
    ap.add_argument("--n-authors", type=int, default=20)
    ap.add_argument("--n-direct", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prefix", default="empty_think", choices=list(PREFIXES))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    authors = load_authors(args.n_authors)
    items = build_items(authors, args.n_direct)
    counts = defaultdict(int)
    for it in items:
        counts[it["type"]] += 1
    print(f"[items] total={len(items)} " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    (out / "items.jsonl").write_text(
        "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")

    if args.dry_run:
        for it in items[:12]:
            print(f"  [{it['type']:9}] {it['question']}\n              -> {it['gold']}")
        print(f"[dry-run] items written to {out/'items.jsonl'}")
        return

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    all_results: List[dict] = []
    for mk in models:
        if mk not in MODEL_PATHS:
            raise SystemExit(f"unknown model {mk}; choose from {list(MODEL_PATHS)}")
        all_results.extend(score_model(mk, MODEL_PATHS[mk], items, args.batch_size,
                                       args.max_len, args.device, args.prefix))
        (out / f"{mk}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_results
                    if r["model"] == mk), encoding="utf-8")

    summary = summarize(all_results, models, ref=models[0] if models else "target")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_table(summary)
    print(f"\n[out] {out}/summary.json")


if __name__ == "__main__":
    main()
