"""Shared utilities for Multi-Token Residual Splicing (Plato's Key follow-up)."""

import glob
import json
import os
import random
from collections import defaultdict

import torch


def find_subject_span(tokenizer, prompt_template: str, subject: str):
    """Return ((start_idx, end_idx_exclusive), full_prompt) for subject inside prompt."""
    prefix, _ = prompt_template.split("{}")
    full_prompt = prompt_template.format(subject)
    enc = tokenizer(
        full_prompt,
        return_offsets_mapping=True,
        add_special_tokens=True,
    )
    subj_start = len(prefix)
    subj_end = subj_start + len(subject)
    token_idxs = [
        i
        for i, (s, e) in enumerate(enc["offset_mapping"])
        if e > subj_start and s < subj_end and e > s
    ]
    if not token_idxs:
        return None, full_prompt
    return (token_idxs[0], token_idxs[-1] + 1), full_prompt


def load_lre_items(lre_dir: str, tok_a, tok_b=None):
    """Load all LRE factual prompts with valid entity spans in tok_a (and optionally tok_b)."""
    items_a, items_b = [], []
    for path in sorted(glob.glob(os.path.join(lre_dir, "*.json"))):
        rel = os.path.splitext(os.path.basename(path))[0]
        d = json.load(open(path, "r", encoding="utf-8"))
        tpl = d["prompt_templates"][0]
        for s in d["samples"]:
            subj, obj = s["subject"], s["object"]
            sa, fp = find_subject_span(tok_a, tpl, subj)
            if sa is None:
                continue
            ta = tok_a(" " + obj, add_special_tokens=False)["input_ids"]
            if not ta:
                continue
            if tok_b is not None:
                sb, _ = find_subject_span(tok_b, tpl, subj)
                tb = tok_b(" " + obj, add_special_tokens=False)["input_ids"]
                if sb is None or not tb:
                    continue
                items_b.append({
                    "relation_id": rel,
                    "subject": subj,
                    "prompt": fp,
                    "target_true": obj,
                    "target_first_id": tb[0],
                    "span": sb,
                    "span_len": sb[1] - sb[0],
                })
            items_a.append({
                "relation_id": rel,
                "subject": subj,
                "prompt": fp,
                "target_true": obj,
                "target_first_id": ta[0],
                "span": sa,
                "span_len": sa[1] - sa[0],
            })
    return (items_a, items_b) if tok_b is not None else items_a


def fit_platos_key(Z_a: torch.Tensor, Z_b: torch.Tensor, k=None, median_scale: bool = False):
    """Fit closed-form (PCA-k) Procrustes map: z_hat_b = mu_b + s * R @ (z_a - mu_a).

    Args:
        Z_a: (d_a, n) donor hidden states
        Z_b: (d_b, n) recipient hidden states
        k: optional PCA rank (None or 'full' for full-rank Procrustes)
        median_scale: if True (with PCA-k), use median(sigma_b[:k] / sigma_a[:k])
    """
    Z_a, Z_b = Z_a.float(), Z_b.float()
    mu_a = Z_a.mean(dim=1, keepdim=True)
    mu_b = Z_b.mean(dim=1, keepdim=True)
    Za_c, Zb_c = Z_a - mu_a, Z_b - mu_b

    if k is not None and k != "full":
        k_eff = min(int(k), Za_c.shape[0], Zb_c.shape[0], Za_c.shape[1] - 1)
        Ua, sa, _ = torch.linalg.svd(Za_c, full_matrices=False)
        Ub, sb, _ = torch.linalg.svd(Zb_c, full_matrices=False)
        Pa, Pb = Ua[:, :k_eff], Ub[:, :k_eff]
        Za_k, Zb_k = Pa.T @ Za_c, Pb.T @ Zb_c
        U, _, Vh = torch.linalg.svd(Zb_k @ Za_k.T, full_matrices=False)
        Rk = U @ Vh
        R = Pb @ Rk @ Pa.T
        if median_scale:
            s = float(torch.median(sb[:k_eff] / (sa[:k_eff] + 1e-12)).item())
        else:
            s = (torch.linalg.norm(Zb_k) / (torch.linalg.norm(Rk @ Za_k) + 1e-12)).item()
    else:
        U, _, Vh = torch.linalg.svd(Zb_c @ Za_c.T, full_matrices=False)
        R = U @ Vh
        s = (torch.linalg.norm(Zb_c) / (torch.linalg.norm(R @ Za_c) + 1e-12)).item()

    return {"mu_a": mu_a.squeeze(1), "mu_b": mu_b.squeeze(1), "s": s, "R": R}


def apply_platos_key(z_a: torch.Tensor, key: dict) -> torch.Tensor:
    return key["mu_b"] + key["s"] * (key["R"] @ (z_a.float() - key["mu_a"]))


def map_span(span_vecs: torch.Tensor, keys: dict, scheme: str) -> torch.Tensor:
    """Map donor entity span (n, d_a) -> (n, d_b)."""
    n = span_vecs.shape[0]
    mapped = []
    for i in range(n):
        v = span_vecs[i]
        if scheme == "last_only_map":
            mv = apply_platos_key(v, keys["last"])
        elif scheme == "single_pooled":
            mv = apply_platos_key(v, keys["single_pooled"])
        elif scheme == "ml":
            mv = apply_platos_key(v, keys["last"] if i == n - 1 else keys["mid"])
        elif scheme == "fml":
            if i == n - 1:
                mv = apply_platos_key(v, keys["last"])
            elif i == 0 and n >= 2:
                mv = apply_platos_key(v, keys["first"])
            else:
                mv = apply_platos_key(v, keys["mid"])
        else:
            raise ValueError(f"Unknown scheme: {scheme}")
        mapped.append(mv)
    return torch.stack(mapped, dim=0)


ALL_18_MODES = [
    "last_only",
    "first_only",
    "mid_only",
    "first_last",
    "mid_last",
    "first_mid_last",
    "last_plus_zero_mid",
    "last_plus_mu_mid",
    "last_plus_wrong_mid",
    "final_only",
    "final_only_plus_mu_mid",
    "mid_last_plus_final",
    "splice_last_map_only",
    "splice_single_pooled",
    "splice_ml_entity",
    "splice_fml_entity",
    "splice_ml_entity_plus_final",
    "splice_fml_entity_plus_final",
]


def evaluate_mode(
    model_b,
    tok_b,
    items_b,
    donor_states_a,
    pairs,
    layer_b: int,
    keys: dict,
    mode: str,
    wrong_map=None,
    keep_pos0: bool = False,
):
    """Unified evaluator supporting all 18 fixed-length, control, and splicing modes."""
    ok_total = 0
    by_b_len = defaultdict(lambda: [0, 0])
    by_len_match = defaultdict(lambda: [0, 0])

    def bucket(n):
        return "1" if n == 1 else ("2" if n == 2 else "3+")

    with torch.no_grad():
        for a, b in pairs:
            xa, xb = items_b[a], items_b[b]
            sa = donor_states_a[a]
            pb_s, pb_e = xb["span"]
            b_len, a_len = pb_e - pb_s, sa["span_len"]
            enc_b = tok_b(xb["prompt"], return_tensors="pt").to(model_b.device)
            final_pos = enc_b["input_ids"].shape[1] - 1

            def to_dev(v):
                return v.to(model_b.device, dtype=model_b.dtype)

            if mode.startswith("splice_"):
                cap = {}
                def hcap(_m, _i, out):
                    cap["h"] = (out[0] if isinstance(out, tuple) else out).detach()
                hd = model_b.model.layers[layer_b].register_forward_hook(hcap)
                _ = model_b(**enc_b)
                hd.remove()
                hb = cap["h"]

                use_final = mode.endswith("_plus_final")
                base = mode[:-len("_plus_final")] if use_final else mode
                scheme_map = {
                    "splice_last_map_only": "last_only_map",
                    "splice_single_pooled": "single_pooled",
                    "splice_ml_entity": "ml",
                    "splice_fml_entity": "fml",
                }
                if keep_pos0 and pb_s == 0:
                    prefix = hb[:, :1, :]
                    ds_vecs = sa["span_vecs"][1:] if a_len >= 2 else sa["span_vecs"]
                else:
                    prefix = hb[:, :pb_s, :]
                    ds_vecs = sa["span_vecs"]
                suffix = hb[:, pb_e:, :]
                ds = to_dev(map_span(ds_vecs, keys, scheme_map[base])).unsqueeze(0)

                if use_final:
                    df = to_dev(apply_platos_key(sa["final"], keys["final"])).view(1, 1, -1)
                    if suffix.shape[1] > 1:
                        h_new = torch.cat([prefix, ds, suffix[:, :-1, :], df], dim=1)
                    else:
                        h_new = torch.cat([prefix, ds, df], dim=1)
                else:
                    h_new = torch.cat([prefix, ds, suffix], dim=1)
                pid = int(forward_from_layer(model_b, h_new, layer_b + 1).argmax().item())
            else:
                patches = {}
                if mode in (
                    "last_only", "first_last", "mid_last", "first_mid_last",
                    "last_plus_zero_mid", "last_plus_mu_mid", "last_plus_wrong_mid",
                    "mid_last_plus_final",
                ):
                    patches[pb_e - 1] = to_dev(apply_platos_key(sa["last"], keys["last"]))
                if mode in ("first_only", "first_last", "first_mid_last") and b_len >= 2 and a_len >= 2 and sa["first"] is not None:
                    patches[pb_s] = to_dev(apply_platos_key(sa["first"], keys["first"]))
                if mode in ("final_only", "final_only_plus_mu_mid", "mid_last_plus_final"):
                    patches[final_pos] = to_dev(apply_platos_key(sa["final"], keys["final"]))

                if b_len >= 3:
                    v_mid = None
                    if mode in ("mid_only", "mid_last", "first_mid_last", "mid_last_plus_final") and a_len >= 3 and sa["mid"] is not None:
                        v_mid = apply_platos_key(sa["mid"], keys["mid"])
                    elif mode == "last_plus_zero_mid":
                        v_mid = torch.zeros_like(keys["mid"]["mu_b"])
                    elif mode in ("last_plus_mu_mid", "final_only_plus_mu_mid"):
                        v_mid = keys["mid"]["mu_b"]
                    elif mode == "last_plus_wrong_mid" and wrong_map is not None:
                        w = wrong_map[a]
                        if donor_states_a[w]["mid"] is not None:
                            v_mid = apply_platos_key(donor_states_a[w]["mid"], keys["mid"])
                    if v_mid is not None:
                        vd = to_dev(v_mid)
                        for pos in range(pb_s + 1, pb_e - 1):
                            patches[pos] = vd

                def hook(_m, _i, out):
                    is_t = isinstance(out, tuple)
                    h = (out[0] if is_t else out).clone()
                    for pos, vec in patches.items():
                        if 0 <= pos < h.shape[1]:
                            h[0, pos] = vec
                    return (h,) + out[1:] if is_t else h

                hd = model_b.model.layers[layer_b].register_forward_hook(hook)
                pid = int(model_b(**enc_b).logits[0, -1, :].argmax().item())
                hd.remove()

            hit = int(check_hit(tok_b, pid, xa["target_first_id"]))
            ok_total += hit
            by_b_len[bucket(b_len)][1] += 1
            by_b_len[bucket(b_len)][0] += hit
            lk = "same_len" if a_len == b_len else "diff_len"
            by_len_match[lk][1] += 1
            by_len_match[lk][0] += hit

    n = len(pairs)
    return {
        "ok": ok_total,
        "total": n,
        "acc": ok_total / n if n else 0.0,
        "by_b_len": {k: {"ok": v[0], "total": v[1], "acc": v[0] / v[1]} for k, v in sorted(by_b_len.items())},
        "by_len_match": {k: {"ok": v[0], "total": v[1], "acc": v[0] / v[1]} for k, v in sorted(by_len_match.items())},
    }


def extract_layer_states(model, tokenizer, items, layer_idx: int, batch_size: int = 32):
    """Extract span_vecs, first, mid, last, and final hidden states at layer_idx."""
    captured = {}

    def hook_fn(_m, _i, out):
        captured["h"] = (out[0] if isinstance(out, tuple) else out).detach()

    handle = model.model.layers[layer_idx].register_forward_hook(hook_fn)
    results = []
    try:
        with torch.no_grad():
            for start in range(0, len(items), batch_size):
                batch = items[start : start + batch_size]
                enc = tokenizer(
                    [x["prompt"] for x in batch],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ).to(model.device)
                seq_len = enc["input_ids"].shape[1]
                _ = model(**enc)
                h = captured["h"]

                for i, x in enumerate(batch):
                    attn_len = int(enc["attention_mask"][i].sum().item())
                    pad = seq_len - attn_len
                    ps, pe = pad + x["span"][0], pad + x["span"][1]
                    span_len = x["span"][1] - x["span"][0]
                    sv = h[i, ps:pe].float().cpu()
                    results.append({
                        "span_vecs": sv,
                        "first": sv[0] if span_len >= 2 else None,
                        "mid": sv[1:-1].mean(dim=0) if span_len >= 3 else None,
                        "last": sv[-1],
                        "final": h[i, seq_len - 1].float().cpu(),
                        "span_len": span_len,
                    })
    finally:
        handle.remove()
    return results


def eval_zero_shot(model, tokenizer, items, batch_size: int = 64):
    """Return boolean list of whether model predicts target_first_id top-1."""
    ok_flags = []
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            enc = tokenizer(
                [x["prompt"] for x in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(model.device)
            preds = model(**enc).logits[:, -1, :].argmax(dim=-1).tolist()
            for x, pid in zip(batch, preds):
                tid = x["target_first_id"]
                ps = tokenizer.decode([pid]).strip().lower()
                ts = tokenizer.decode([tid]).strip().lower()
                ok_flags.append(bool(pid == tid or (ps and ts and ps == ts)))
    return ok_flags


def filter_outliers(idxs, states_ref, items_ref, key_name: str):
    """Exclude >5x median norm outliers (and pos==0 attention sinks for 'first')."""
    kept, norms = [], []
    for i in idxs:
        v = states_ref[i][key_name]
        if v is None:
            continue
        if key_name == "first" and items_ref[i]["span"][0] == 0:
            continue
        nm = float(v.norm().item())
        norms.append(nm)
        kept.append((i, nm))
    if not kept:
        return []
    med = sorted(norms)[len(norms) // 2]
    return [i for i, nm in kept if nm <= 5.0 * med]


def make_swap_pairs(items, seed: int = 42, max_pairs: int = 300):
    """Build same-relation, different-subject, different-answer swap pairs."""
    by_rel = defaultdict(list)
    for idx, x in enumerate(items):
        by_rel[x["relation_id"]].append(idx)
    rng = random.Random(seed)
    pairs = []
    for _, idxs in by_rel.items():
        if len(idxs) < 2:
            continue
        shuf = idxs[:]
        rng.shuffle(shuf)
        for i in range(len(shuf)):
            a = shuf[i]
            for j in range(1, len(shuf)):
                b = shuf[(i + j) % len(shuf)]
                if items[a]["subject"] != items[b]["subject"] and items[a]["target_first_id"] != items[b]["target_first_id"]:
                    pairs.append((a, b))
                    break
    rng.shuffle(pairs)
    return pairs[:max_pairs] if max_pairs else pairs


def check_hit(tokenizer, pid: int, target_first_id: int) -> bool:
    ps = tokenizer.decode([pid]).strip().lower()
    ts = tokenizer.decode([target_first_id]).strip().lower()
    return bool(pid == target_first_id or (ps and ts and ps == ts))


def forward_from_layer(model, hidden_states: torch.Tensor, start_layer: int):
    """Run decoder layers [start_layer..N-1] with fresh RoPE for arbitrary seq_len.

    Supports both Qwen2/Llama and Gemma-3 (layer_type-aware rotary_emb).
    """
    bs, seq_len, _ = hidden_states.shape
    position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0).expand(bs, -1)
    layer_types = getattr(model.config, "layer_types", None)
    pos_emb_cache = {}
    h = hidden_states

    for idx, layer in enumerate(model.model.layers[start_layer:], start=start_layer):
        ltype = layer_types[idx] if layer_types is not None else getattr(layer, "attention_type", None)
        if ltype is not None:
            if ltype not in pos_emb_cache:
                pos_emb_cache[ltype] = model.model.rotary_emb(h, position_ids, layer_type=ltype)
            pe = pos_emb_cache[ltype]
        else:
            if "default" not in pos_emb_cache:
                pos_emb_cache["default"] = model.model.rotary_emb(h, position_ids)
            pe = pos_emb_cache["default"]
        out = layer(h, attention_mask=None, position_ids=position_ids, position_embeddings=pe, use_cache=False)
        h = out[0] if isinstance(out, tuple) else out

    return model.lm_head(model.model.norm(h))[0, -1, :]
