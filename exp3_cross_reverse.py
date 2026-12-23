"""Experiment 3 (Reverse Cross-Tokenizer): Gemma-3-1B-PT (L8) -> Qwen2.5-1.5B (L10).

Uses strict entity-disjoint 80/20 split, outlier-filtered training, PCA-256 Procrustes
with median_s scaling, keep_pos0 to preserve Qwen2.5's BOS-less attention sink, and
evaluates all 18 modes on the shared-correct test intersection.
"""

import argparse
import gc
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
    filter_outliers,
    fit_platos_key,
    load_lre_items,
    make_swap_pairs,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a", default="models/gemma-3-1b-pt")
    parser.add_argument("--model-b", default="models/Qwen2.5-1.5B")
    parser.add_argument("--lre-dir", default="data/lre_relations_repo/data/factual")
    parser.add_argument("--layer-a", type=int, default=8)
    parser.add_argument("--layer-b", type=int, default=10)
    parser.add_argument("--pca-k", type=int, default=256)
    parser.add_argument("--max-pairs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results/exp3_cross_reverse.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tok_a = AutoTokenizer.from_pretrained(args.model_a, local_files_only=True)
    tok_b = AutoTokenizer.from_pretrained(args.model_b, local_files_only=True)
    for t in (tok_a, tok_b):
        if t.pad_token is None:
            t.pad_token = t.eos_token
        t.padding_side = "left"

    items_a, items_b = load_lre_items(args.lre_dir, tok_a, tok_b)
    rng = random.Random(args.seed)
    ents = sorted(set(x["subject"] for x in items_a))
    rng.shuffle(ents)
    te_ent = set(ents[int(0.80 * len(ents)) :])
    tr_idxs = [i for i, x in enumerate(items_a) if x["subject"] not in te_ent]
    te_idxs = [i for i, x in enumerate(items_a) if x["subject"] in te_ent]
    assert len(set(items_a[i]["subject"] for i in tr_idxs) & set(items_a[i]["subject"] for i in te_idxs)) == 0

    train_a, test_a = [items_a[i] for i in tr_idxs], [items_a[i] for i in te_idxs]
    train_b, test_b = [items_b[i] for i in tr_idxs], [items_b[i] for i in te_idxs]

    print(f"Loading donor Model A ({args.model_a})...")
    model_a = AutoModelForCausalLM.from_pretrained(args.model_a, dtype=dtype, local_files_only=True).to(device).eval()
    ok_a = eval_zero_shot(model_a, tok_a, test_a, batch_size=64)
    tr_a = extract_layer_states(model_a, tok_a, train_a, args.layer_a, batch_size=32)
    te_a_full = extract_layer_states(model_a, tok_a, test_a, args.layer_a, batch_size=32)
    del model_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Loading recipient Model B ({args.model_b})...")
    model_b = AutoModelForCausalLM.from_pretrained(args.model_b, dtype=dtype, local_files_only=True).to(device).eval()
    ok_b = eval_zero_shot(model_b, tok_b, test_b, batch_size=64)
    shared = [i for i in range(len(test_b)) if ok_a[i] and ok_b[i]]
    test_b_sh = [test_b[i] for i in shared]
    te_a_sh = [te_a_full[i] for i in shared]
    tr_b = extract_layer_states(model_b, tok_b, train_b, args.layer_b, batch_size=32)

    all_tr = list(range(len(train_b)))
    last_tr = filter_outliers(all_tr, tr_b, train_b, "last")
    first_tr = filter_outliers([i for i in all_tr if tr_a[i]["first"] is not None], tr_b, train_b, "first")
    mid_tr = filter_outliers([i for i in all_tr if tr_a[i]["mid"] is not None], tr_b, train_b, "mid")
    final_tr = filter_outliers(all_tr, tr_b, train_b, "final")
    print(f"Filtered train counts: last={len(last_tr)}, first={len(first_tr)}, mid={len(mid_tr)}, final={len(final_tr)}")

    def pair_stack(idxs, kname):
        return (
            torch.stack([tr_a[i][kname] for i in idxs], dim=1),
            torch.stack([tr_b[i][kname] for i in idxs], dim=1),
        )

    Z_last = pair_stack(last_tr, "last")
    Z_first = pair_stack(first_tr, "first")
    Z_mid = pair_stack(mid_tr, "mid")
    Z_final = pair_stack(final_tr, "final")
    Z_pool = (
        torch.cat([Z_first[0], Z_mid[0], Z_last[0]], dim=1),
        torch.cat([Z_first[1], Z_mid[1], Z_last[1]], dim=1),
    )

    keys = {
        "last": fit_platos_key(*Z_last, k=args.pca_k, median_scale=True),
        "first": fit_platos_key(*Z_first, k=args.pca_k, median_scale=True),
        "mid": fit_platos_key(*Z_mid, k=args.pca_k, median_scale=True),
        "final": fit_platos_key(*Z_final, k=args.pca_k, median_scale=True),
        "single_pooled": fit_platos_key(*Z_pool, k=args.pca_k, median_scale=True),
    }

    pairs = make_swap_pairs(test_b_sh, seed=args.seed, max_pairs=args.max_pairs)
    mid_te = [i for i, s in enumerate(te_a_sh) if s["mid"] is not None]
    rng_w = random.Random(args.seed + 1)
    wrong_map = {
        i: rng_w.choice([j for j in mid_te if j != i and test_b_sh[j]["target_first_id"] != test_b_sh[i]["target_first_id"]])
        for i in range(len(test_b_sh))
    }

    print(f"\n=== EXP 3: REVERSE ({args.model_a} L{args.layer_a} -> {args.model_b} L{args.layer_b}, k={args.pca_k}, median_s, keep_pos0, {len(pairs)} pairs, all 18 modes) ===")
    out = {"config": vars(args), "n_pairs": len(pairs), "scales": {k: v["s"] for k, v in keys.items()}, "modes": {}}
    for m in ALL_18_MODES:
        r = evaluate_mode(model_b, tok_b, test_b_sh, te_a_sh, pairs, args.layer_b, keys, m, wrong_map=wrong_map, keep_pos0=True)
        out["modes"][m] = r
        lm = " | ".join(f"{lk}:{100*v['acc']:.1f}%({v['ok']}/{v['total']})" for lk, v in r["by_len_match"].items())
        print(f"  {m:30s}: {r['ok']:3d}/{r['total']:3d} ({100*r['acc']:5.1f}%)  [{lm}]")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
