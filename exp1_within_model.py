"""Experiment 1 (Self -> Self): Qwen2.5-1.5B (L10 -> L12).

Evaluates all 18 fixed-length, control, and length-changing splicing modes
on a strict 70/15/15 entity-disjoint split of LRE factual relations.
"""

import argparse
import json
import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import (
    ALL_18_MODES,
    eval_zero_shot,
    evaluate_mode,
    extract_layer_states,
    fit_platos_key,
    load_lre_items,
    make_swap_pairs,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen2.5-1.5B")
    parser.add_argument("--lre-dir", default="data/lre_relations_repo/data/factual")
    parser.add_argument("--layer-a", type=int, default=10)
    parser.add_argument("--layer-b", type=int, default=12)
    parser.add_argument("--max-pairs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results/exp1_within_model.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    all_items = load_lre_items(args.lre_dir, tok)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, local_files_only=True).to(device).eval()

    ok_flags = eval_zero_shot(model, tok, all_items, batch_size=64)
    correct = [x for x, ok in zip(all_items, ok_flags) if ok]
    print(f"Zero-shot correct LRE facts: {len(correct)}/{len(all_items)} ({100*len(correct)/len(all_items):.2f}%)")

    # Strict 70/15/15 entity-disjoint split
    rng = random.Random(args.seed)
    ents = sorted(set(x["subject"] for x in correct))
    rng.shuffle(ents)
    tr_ent = set(ents[: int(0.70 * len(ents))])
    va_ent = set(ents[int(0.70 * len(ents)) : int(0.85 * len(ents))])
    train_items = [x for x in correct if x["subject"] in tr_ent]
    test_items = [x for x in correct if x["subject"] not in tr_ent and x["subject"] not in va_ent]
    assert len(set(x["subject"] for x in train_items) & set(x["subject"] for x in test_items)) == 0

    tr_a = extract_layer_states(model, tok, train_items, args.layer_a)
    tr_b = extract_layer_states(model, tok, train_items, args.layer_b)
    te_a = extract_layer_states(model, tok, test_items, args.layer_a)

    first_tr = [i for i, s in enumerate(tr_a) if s["first"] is not None]
    mid_tr = [i for i, s in enumerate(tr_a) if s["mid"] is not None]
    Z_all_a = torch.cat([s["span_vecs"].T for s in tr_a], dim=1)
    Z_all_b = torch.cat([s["span_vecs"].T for s in tr_b], dim=1)

    keys = {
        "last": fit_platos_key(torch.stack([s["last"] for s in tr_a], dim=1), torch.stack([s["last"] for s in tr_b], dim=1)),
        "first": fit_platos_key(torch.stack([tr_a[i]["first"] for i in first_tr], dim=1), torch.stack([tr_b[i]["first"] for i in first_tr], dim=1)),
        "mid": fit_platos_key(torch.stack([tr_a[i]["mid"] for i in mid_tr], dim=1), torch.stack([tr_b[i]["mid"] for i in mid_tr], dim=1)),
        "final": fit_platos_key(torch.stack([s["final"] for s in tr_a], dim=1), torch.stack([s["final"] for s in tr_b], dim=1)),
        "single_pooled": fit_platos_key(Z_all_a, Z_all_b),
    }

    pairs = make_swap_pairs(test_items, seed=args.seed, max_pairs=args.max_pairs)
    mid_te = [i for i, s in enumerate(te_a) if s["mid"] is not None]
    rng_w = random.Random(args.seed + 1)
    wrong_map = {
        i: rng_w.choice([j for j in mid_te if j != i and test_items[j]["target_first_id"] != test_items[i]["target_first_id"]])
        for i in range(len(test_items))
    }

    print(f"\n=== EXP 1: WITHIN-MODEL ({args.model}, L{args.layer_a} -> L{args.layer_b}, {len(pairs)} pairs, all 18 modes) ===")
    out = {"config": vars(args), "n_pairs": len(pairs), "modes": {}}
    for m in ALL_18_MODES:
        r = evaluate_mode(model, tok, test_items, te_a, pairs, args.layer_b, keys, m, wrong_map=wrong_map, keep_pos0=False)
        out["modes"][m] = r
        bs = " | ".join(f"{k}:{100*v['acc']:.1f}%({v['ok']}/{v['total']})" for k, v in r["by_b_len"].items())
        print(f"  {m:30s}: {r['ok']:3d}/{r['total']:3d} ({100*r['acc']:5.1f}%)  [{bs}]")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
