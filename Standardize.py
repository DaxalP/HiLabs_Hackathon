#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standardize medical specialties to NUCC taxonomy.

Usage:
  python standardize.py --nucc nucc_taxonomy_master.csv --input input_specialties.csv --out output.csv

The script:
  • Automatically loads unsup_config.json (or tunes parameters if missing)
  • Uses fuzzy + embedding similarity
  • Automatically loads synonyms.csv if present (for abbreviations)
  • Outputs: raw_specialties, nucc_codes, confidence, explain
"""

import argparse, os, json, re, numpy as np, pandas as pd
from collections import defaultdict
from rapidfuzz import fuzz, process

# Optional embeddings
try:
    from sentence_transformers import SentenceTransformer
    _EMB_OK = True
except Exception:
    _EMB_OK = False

# ---------------- Text utils ----------------
NOISE = re.compile(r"\b(dept(?:artment)?|division|clinic|hospital|centre|center|unit|section|institute|opd|ward|service|outpatient|deptt)\b", re.I)
SEP   = re.compile(r"[\/,\|;&]|(?:\band\b)", re.I)

def normalize(s):
    s = str(s).lower()
    s = re.sub(r"[–—-]", " ", s)
    s = NOISE.sub(" ", s)
    s = re.sub(r"[^a-z0-9\s/,\|;&]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def softmax(x, T=1.0):
    z = x / T
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()

# ---------------- Alias index ----------------
class AliasIndex:
    def __init__(self, nucc, model_name=None):
        cols = {c.lower(): c for c in nucc.columns}
        self.code_col = cols.get("code","code")
        cls = cols.get("classification","classification")
        spec = cols.get("specialization","specialization")
        disp = cols.get("display_name","display_name")

        aliases_to_codes = defaultdict(set)
        for _, row in nucc.iterrows():
            code = str(row[self.code_col]).strip()
            texts = [str(row.get(x, "")) for x in [disp, cls, spec] if str(row.get(x, ""))]
            for t in texts:
                t = t.lower().strip()
                if not t: continue
                aliases_to_codes[t].add(code)
                aliases_to_codes[t.replace("-", " ").replace("&"," and ")].add(code)
                if " - " in t:
                    for p in [x.strip() for x in t.split(" - ") if x.strip()]:
                        aliases_to_codes[p].add(code)
        self.alias_to_codes = aliases_to_codes
        self.aliases = list(aliases_to_codes.keys())

        self.emb_ok = _EMB_OK and model_name
        if self.emb_ok:
            self.model = SentenceTransformer(model_name)
            self.embeddings = self.model.encode(self.aliases, normalize_embeddings=True)

    def fuzzy_scores(self, q, a=0.6):
        ts = np.array([fuzz.token_set_ratio(q, x)/100 for x in self.aliases])
        wr = np.array([fuzz.WRatio(q, x)/100 for x in self.aliases])
        return a*ts + (1-a)*wr

    def embed_scores(self, q):
        if not self.emb_ok: return np.zeros(len(self.aliases))
        qv = self.model.encode([q], normalize_embeddings=True)[0]
        return self.embeddings @ qv

    def topk(self, q, K=5, a=0.6, b=0.8):
        f = self.fuzzy_scores(q, a)
        idx = np.argpartition(-f, min(K, len(f)-1))[:K]
        e = self.embed_scores(q)[idx]
        combo = b*e + (1-b)*f[idx]
        o = np.argsort(-combo)
        aliases = [self.aliases[idx[i]] for i in o]
        scores = combo[o]
        return aliases, scores

# ---------------- Quick unsupervised tuning ----------------
def quick_tune(raws, idx, sample_n=1000, K=8, alpha=0.5, beta=0.8, T=1.0):
    """
    Robust unsupervised thresholds from percentiles.
    - tau_junk: 10th percentile of p1 (clipped to [0.08, 0.28])
    - tau_high: 70th percentile of margin (p1 - p2)
    - tau_mid : midpoint between the two
    """
    p1s, margins = [], []
    n = min(len(raws), sample_n)
    for s in raws[:n]:
        q = normalize(s)
        aliases, combo = idx.topk(q, K=K, a=alpha, b=beta)
        if len(combo) == 0:
            continue
        probs = softmax(combo, T=T)
        if len(probs) == 1:
            p1 = float(probs[0]); p2 = 0.0
        else:
            order = np.argsort(-probs)
            p1 = float(probs[order[0]]); p2 = float(probs[order[1]])
        p1s.append(p1); margins.append(max(p1 - p2, 0.0))

    if not p1s:
        # sane defaults if everything failed
        tau_junk, tau_high = 0.15, 0.18
    else:
        p1s = np.array(p1s); margins = np.array(margins)
        tau_junk = float(np.percentile(p1s, 10))
        tau_high = float(np.percentile(margins, 70))
        # clip so tau_junk cannot be too high/low
        tau_junk = float(np.clip(tau_junk, 0.08, 0.28))
        # minimal useful margin
        tau_high = float(max(tau_high, 0.10))

    tau_mid = (tau_junk + tau_high) / 2.0

    cfg = dict(
        alpha=alpha, beta=beta, temperature=T, topk=K,
        tau_junk=round(tau_junk,3), tau_high=round(tau_high,3), tau_mid=round(tau_mid,3),
        embeddings_enabled=idx.emb_ok
    )
    with open("unsup_config.json","w") as f: json.dump(cfg,f,indent=2)
    print(f"[tune] p1@10%={cfg['tau_junk']}, margin@70%={cfg['tau_high']}, mid={cfg['tau_mid']}")
    return cfg

# ---------------- Explanation ----------------
def explain_reason(raw, parts, p1, level, syn_hit):
    if syn_hit: return "abbr-expanded"
    if len(parts)>1: return "multi-split"
    if any(w in raw.lower() for w in ["dept","clinic","unit"]): return "noise-removed"
    if level == "JUNK": return "low-similarity"
    if p1 > 0.8: return "strong-match"
    return "fuzzy-match"

# ---------------- Mapping ----------------
def map_row(raw, idx, cfg, synonyms):
    a,b,T,K = cfg["alpha"], cfg["beta"], cfg["temperature"], cfg["topk"]
    tj,th,tm = cfg["tau_junk"], cfg["tau_high"], cfg["tau_mid"]

    s = normalize(raw)
    parts = [p.strip() for p in SEP.split(s) if p.strip()] or [s]

    # synonym expansion (if available)
    syn_hit = False
    if synonyms:
        for k,v in synonyms.items():
            if re.search(rf"\b{k.lower()}\b", s):
                s = re.sub(rf"\b{k.lower()}\b", v.lower(), s)
                syn_hit = True

    aliases, combo = idx.topk(s, K, a, b)
    if len(combo) == 0:
        return [raw, "JUNK", 0.0, "low-similarity"]

    probs = softmax(combo, T)
    order = np.argsort(-probs)
    p1 = float(probs[order[0]])
    p2 = float(probs[order[1]]) if len(probs) > 1 else 0.0
    margin = p1 - p2
    top_alias = aliases[order[0]]
    codes = idx.alias_to_codes.get(top_alias, {"JUNK"})

    # NEW: combined rule — only junk if both low p1 AND low margin
    if (p1 < tj) and (margin < 0.5*th):
        return [raw, "JUNK", round(p1,3), "low-similarity"]

    level = "HIGH" if margin >= th else ("MID" if p1 >= tm else "MID")
    explain = explain_reason(raw, parts, p1, level, syn_hit)
    return [raw, ",".join(sorted(codes)), round(p1,3), explain]

# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nucc", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    nucc = pd.read_csv(args.nucc)
    inp  = pd.read_csv(args.input)
    raws = inp[inp.columns[0]].astype(str).tolist()

    # Load synonyms.csv automatically if present
    # ---------------- Load synonyms.csv automatically ----------------
    synonyms = {}
    if os.path.exists("synonyms.csv"):
        syn_df = pd.read_csv("synonyms.csv")
        cols_lower = [c.lower() for c in syn_df.columns]

        # Try to detect abbreviation ("short") and expansion ("full") columns
        short_candidates = [c for c in syn_df.columns if any(
            k in c.lower() for k in ["short","abbr","alias","from","code","raw","source","input"]
        )]
        full_candidates = [c for c in syn_df.columns if any(
            k in c.lower() for k in ["full","expand","long","to","name","term","standard","target","output"]
        )]

        if short_candidates and full_candidates:
            short_col = short_candidates[0]
            full_col  = full_candidates[0]
            synonyms = dict(zip(syn_df[short_col].astype(str).str.lower(),
                                syn_df[full_col].astype(str).str.lower()))
            print(f"Loaded {len(synonyms)} synonym mappings from synonyms.csv "
                f"({short_col} → {full_col})")
        else:
            print(f"⚠️  Could not detect suitable columns in synonyms.csv "
                f"(found {list(syn_df.columns)}); skipping synonyms.")
    else:
        print("⚠️  No synonyms.csv found — skipping abbreviation expansion")

    # Load or tune configuration
    # if os.path.exists("unsup_config.json"):
    #     with open("unsup_config.json") as f: cfg = json.load(f)
    #     print("Loaded unsup_config.json")
    # else:
    idx_tmp = AliasIndex(nucc, "sentence-transformers/all-MiniLM-L6-v2")
    cfg = quick_tune(raws, idx_tmp)

    model = "sentence-transformers/all-MiniLM-L6-v2" if cfg.get("embeddings_enabled", True) else None
    idx = AliasIndex(nucc, model)

    out = [map_row(r, idx, cfg, synonyms) for r in raws]
    pd.DataFrame(out, columns=["raw_specialties","nucc_codes","confidence","explain"]).to_csv(args.out, index=False)
    print(f"Wrote {len(out)} rows → {args.out}")

if __name__ == "__main__":
    main()