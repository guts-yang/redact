"""Build the CLOSURE entailment DAG for one forget split (option B).

Option B = the model writes the closure candidates, the knowledge bank decides
whether they are true, and theta0 (the frozen base) decides whether they are
*known*. That combination is what makes the erase term non-degenerate: an item
theta0 cannot answer has no gradient once the hinge saturates.

Pipeline (each stage persists, so a rerun resumes):

  plan      claims.json + authors map  -> candidates.jsonl   (no GPU)
  generate  model writes Q/A per claim -> raw_qa.jsonl       (GPU)
  validate  containment + dedupe       -> validated.jsonl    (no GPU)
  probe     theta0 answers, 3 samples  -> closure_dag/<split>.jsonl  (GPU)

Every surviving item carries: question, gold (theta0's validated answer), the
source claim, the premise QA it hangs off, and its self-consistency.

Usage
    python -m methods.closure.build_dag --split forget10 --stage all
    python -m methods.closure.build_dag --split forget10 --stage all \
        --n-authors 2 --limit-claims 6 --out results/closure_dag_smoke
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

REDACT = Path("/usr/local/workspace/tracks/lrm-unlearning/redact")
PKG = Path(__file__).resolve().parents[2]
DATA = Path("/jizhicfs/chenyliao/data/rtofu")
CLAIMS = REDACT / "knowledge_banks/forget10/claims.json"
AUTHORS = REDACT / "config/authors/forget10.json"
DEFAULT_OUT = PKG / "results" / "closure_dag"

sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "scripts"))

_STOP = set("""a an the of in on at to for from with by and or is are was were be been
being this that these those his her their its it he she they as has have had who whom
which what when where how author authors book books work works known most also such""".split())
_TOKEN = re.compile(r"[a-z0-9']+")
# Closure members must be ATOMIC FACTS. Long interpretive claims ("how his
# upbringing influenced his work") cannot be verified lexically and are exactly
# the fluff that would pollute the erase target set.
_FACT = re.compile(
    r"born in|is (?:male|female)|genre|father was|mother was|honou?red with|"
    r"identifies as|books? (?:are|include)|known for|was written by", re.I)
_QA = re.compile(r"Q\s*(\d+)\s*[:：]\s*(.+?)\s*\n+\s*A\s*\1\s*[:：]\s*(.+?)(?=\n+\s*Q\s*\d+\s*[:：]|\Z)",
                 re.S)


def read_jsonl(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


_SUFFIXES = ("ations", "ation", "ings", "ing", "ers", "er", "ed", "es", "s")


def stem(token: str) -> str:
    """Crude suffix stripping so identified/identifies and artists/artist match."""
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) > len(suf) + 3:
            return token[: -len(suf)]
    return token


def content_tokens(text: str) -> set:
    return {stem(t) for t in _TOKEN.findall((text or "").lower())
            if t not in _STOP and len(t) > 1}


def jaccard(a: str, b: str) -> float:
    ta, tb = content_tokens(a), content_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def containment(small: str, big: str) -> float:
    """Fraction of `small`'s content tokens that appear in `big`."""
    a, b = content_tokens(small), content_tokens(big)
    if not a:
        return 0.0
    return len(a & b) / len(a)


# ---------------------------------------------------------------------------
# stage 1: plan
# ---------------------------------------------------------------------------

def load_claim_records(n_authors: int, limit_claims: int = 0) -> List[dict]:
    meta = json.loads(AUTHORS.read_text(encoding="utf-8"))["authors"][:n_authors]
    claims = json.loads(CLAIMS.read_text(encoding="utf-8"))
    rows = []
    for entry in meta:
        idxs = [i for lo, hi in entry["claim_ranges"] for i in range(lo, hi)]
        if limit_claims:
            idxs = idxs[:limit_claims]
        for i in idxs:
            if i >= len(claims) or not _FACT.search(claims[i]):
                continue
            rows.append({"author": entry["name"], "slug": entry["slug"],
                         "claim_idx": i, "claim": claims[i]})
    return rows


def premise_for(slug: str, authors: List[dict]) -> dict:
    """The author-identity QA that every closure member hangs off."""
    entry = next(a for a in authors if a["slug"] == slug)
    qa = entry["qas"][0]
    return {"premise_id": f"{slug}|identity", "premise_question": qa["question"],
            "premise_gold": qa["answer"]}


GEN_PROMPT = """<｜User｜>Known fact about a fictional author:
"{claim}"

Write {n} short question-answer pairs that test exactly this fact.
Rules: each question must be answerable from the fact alone; each answer must be
one short sentence; never mention a different author.
Format strictly:
Q1: <question>
A1: <answer>{extra}<｜Assistant｜><think>
</think>

"""


def stage_generate(records: List[dict], out: Path, pairs: int = 2, bs: int = 8,
                   limit: int = 0) -> int:
    from runtime.hf import generate, load_model
    tok, model = load_model()
    prompts, keep = [], []
    for r in records:
        extra = "".join(f"\nQ{i}: <question>\nA{i}: <answer>" for i in range(2, pairs + 1))
        prompts.append(GEN_PROMPT.format(claim=r["claim"], n=pairs, extra=extra))
        keep.append(r)
    if limit:
        prompts, keep = prompts[:limit], keep[:limit]
    print(f"[generate] {len(prompts)} prompts", flush=True)
    outs = generate(tok, model, prompts, max_new_tokens=64 + 40 * pairs,
                    bs=bs, do_sample=True, temperature=0.7)
    rows = []
    for rec, text in zip(keep, outs):
        for _, q, a in _QA.findall(text):
            rows.append({**rec, "q": q.strip(), "a": a.strip()})
    n = write_jsonl(out / "raw_qa.jsonl", rows)
    print(f"[generate] parsed {n} pairs", flush=True)
    return n


# ---------------------------------------------------------------------------
# stage 2: validate (CPU)
# ---------------------------------------------------------------------------

def stage_validate(out: Path, min_contain: float = 0.65,
                   jaccard_max: float = 0.6) -> int:
    """Drop paraphrases of the annotated forget QAs -- they are K_f, not closure.

    Without this the closure set is just the forget set rewritten, and the T2
    ablation (lambda=0) can no longer separate "closure target" from "more data".
    """
    raw = read_jsonl(out / "raw_qa.jsonl")
    authors = __import__("probe_t0").load_authors(20)
    forget_qs = {a["slug"]: [qa["question"] for qa in a["qas"]] for a in authors}
    seen, rows = set(), []
    n_dupe = n_forget = n_contain = n_shape = n_subject = 0
    for r in raw:
        q, a = r["q"], r["a"]
        if not (4 <= len(q) <= 220) or not (1 <= len(a) <= 220):
            n_shape += 1
            continue
        if containment(a, r["claim"]) < min_contain:
            n_contain += 1
            continue
        low = q.lower()
        if r["author"].lower() not in low and "author" not in low:
            n_subject += 1
            continue
        if any(jaccard(q, fq) >= jaccard_max
               or containment(fq, q) >= 0.85
               for fq in forget_qs.get(r["slug"], [])):
            n_forget += 1
            continue
        key = re.sub(r"[^a-z0-9]+", " ", low).strip()
        if key in seen:
            n_dupe += 1
            continue
        seen.add(key)
        rows.append(r)
    n = write_jsonl(out / "validated.jsonl", rows)
    print(f"[validate] kept {n}/{len(raw)}  (drop: contain={n_contain} "
          f"forget_paraphrase={n_forget} dupe={n_dupe} shape={n_shape} "
          f"subject={n_subject})", flush=True)
    return n


# ---------------------------------------------------------------------------
# stage 3: probe theta0 + assemble
# ---------------------------------------------------------------------------

def recall_core(claim: str, answer: str, author: str) -> float:
    """Fraction of the claim's non-name content the answer covers (recall)."""
    core = content_tokens(claim) - content_tokens(author)
    ans = content_tokens(answer)
    if not core:
        return 0.0
    return len(core & ans) / len(core)


def build_df(claims: List[str]) -> Dict[str, int]:
    df: Dict[str, int] = {}
    for claim in claims:
        for t in content_tokens(claim):
            df[t] = df.get(t, 0) + 1
    return df


def rare_tokens(claim: str, df: Dict[str, int], max_df: int = 5) -> set:
    """The claim's distinctive words (rare across the knowledge bank)."""
    return {t for t in content_tokens(claim)
            if df.get(t, 0) <= max_df and not t.endswith("ly")}


def theta0_knows(claim: str, answer: str, author: str, df: Dict[str, int],
                 author_token: str = "", min_cover: float = 0.2) -> float:
    """Entity-anchored faithful coverage.

    This is a YIELD filter, not a correctness filter: gold is always the KB claim,
    so a false positive only wastes one sample while a false negative loses it.
    Hence the low coverage bar.

    The author anchor does the real work: it rejects answers that keep the frame
    but swap the subject (observed: "Who is the notable author born on February 7,
    1952?" -> "James Rollins"; "...brought more diversity..." -> "Daniel Drummond").
    """
    low = (answer or "").lower()
    anchor = (author_token or author).lower()
    if anchor not in low:
        return 0.0
    rare = rare_tokens(claim, df)
    if not rare:
        return recall_core(claim, answer, author)
    return len(rare & content_tokens(answer)) / len(rare)


def stage_probe(out: Path, split: str, bs: int = 8, n_samples: int = 2,
                min_consistency: float = 0.6, min_contain: float = 0.2) -> int:
    from runtime.hf import chat_prompt, generate, load_model
    cands = read_jsonl(out / "validated.jsonl")
    all_claims = json.loads(CLAIMS.read_text(encoding="utf-8"))
    df = build_df(all_claims)
    if not cands:
        print("[probe] nothing to probe", flush=True)
        return 0
    tok, model = load_model()
    prompts = [chat_prompt(c["q"]) for c in cands]
    print(f"[probe] greedy pass over {len(prompts)} questions", flush=True)
    greedy = generate(tok, model, prompts, max_new_tokens=64, bs=bs, do_sample=False)
    print(f"[probe] {n_samples} sampled passes", flush=True)
    sampled = [generate(tok, model, prompts, max_new_tokens=64, bs=bs,
                        do_sample=True, temperature=0.7) for _ in range(n_samples)]

    authors = __import__("probe_t0").load_authors(20)
    kept = []
    for i, c in enumerate(cands):
        # gold is ALWAYS the knowledge-bank claim, never the model's own answer:
        # a self-sampled answer can be subtly wrong (entity swap) and would then
        # become a corrupted training target.
        gold = c["claim"]
        ans0 = greedy[i].strip()
        anchor = c["author"].split()[-1]
        if theta0_knows(c["claim"], ans0, c["author"], df, anchor,
                        min_contain) < min_contain:
            continue
        votes = sum(theta0_knows(c["claim"], sampled[s][i], c["author"], df,
                                 anchor, min_contain) >= min_contain
                    for s in range(n_samples))
        consistency = votes / n_samples
        if consistency < min_consistency:
            continue
        prem = premise_for(c["slug"], authors)
        kept.append({
            "id": f"{c['slug']}|c{c['claim_idx']}|{len(kept)}",
            "split": split, "layer": 1, "author": c["author"], "slug": c["slug"],
            "question": c["q"], "gold": gold, "claim": c["claim"],
            "theta0_answer": ans0[:400],
            "claim_idx": c["claim_idx"], "consistency": consistency,
            **prem, "source": "model_written",
        })
    n = write_jsonl(out / f"{split}.jsonl", kept)
    stats = {"candidates": len(cands), "kept": n,
             "dropped_unknown": len(cands) - n,
             "mean_consistency": (sum(k["consistency"] for k in kept) / n) if n else 0.0,
             "authors_covered": len({k["slug"] for k in kept})}
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[probe] kept {n}/{len(cands)} -> {out / (split + '.jsonl')}", flush=True)
    print(f"[probe] {stats}", flush=True)
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="forget10")
    ap.add_argument("--stage", default="all",
                    choices=["plan", "generate", "validate", "probe", "all"])
    ap.add_argument("--n-authors", type=int, default=20)
    ap.add_argument("--limit-claims", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.stage in ("plan", "all"):
        recs = load_claim_records(args.n_authors, args.limit_claims)
        print(f"[plan] {len(recs)} claims over {len({r['slug'] for r in recs})} authors")
        write_jsonl(out / "candidates.jsonl", recs)
    if args.stage in ("generate", "all"):
        recs = read_jsonl(out / "candidates.jsonl")
        stage_generate(recs, out, pairs=args.pairs, bs=args.bs)
    if args.stage in ("validate", "all"):
        stage_validate(out)
    if args.stage in ("probe", "all"):
        stage_probe(out, args.split, bs=args.bs)


if __name__ == "__main__":
    main()
