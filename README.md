# Multi-Token Residual Splicing for *Plato's Key*

[![Paper](https://img.shields.io/badge/paper-Plato's_Key_(Dec_2026)-1E3A5F)](https://hazyresearch.stanford.edu/platos-key)
[![Models](https://img.shields.io/badge/models-Qwen2.5--1.5B_%E2%86%94_Gemma--3--1B--PT-D97706)](#5-repo-structure--quickstart)
[![Hardware](https://img.shields.io/badge/VRAM-8_GB_laptop_GPU-059669)](#5-repo-structure--quickstart)

An empirical follow-up to [*Plato's Key: The Shared Geometry of Language Models*](https://hazyresearch.stanford.edu/platos-key) (Cheng et al., Stanford University, Dec 21, 2026).

![Headline Results](figures_editorial/t1_hero.png)

> **TL;DR**
> - *Plato's Key* patches only an entity's **final subword token** (`last_only`). On multi-token entities in `Qwen2.5-1.5B`, accuracy drops from **100.0%** (1 token) to **63.5%** (2 tokens) to **40.9%** (3+ tokens), and **~80%** of swap pairs have mismatched entity token lengths.
> - **Length-changing residual splicing** cuts out the recipient's `m` entity vectors, inserts the donor's `n` mapped vectors in place (`L' = L - m + n`), and recomputes RoPE positions—even when donor and recipient use **different tokenizers**.
> - Reusing the paper's **single `f_last` map** across every spliced entity token adds **+22.7 to +30.3 pp** with zero extra alignment matrices (**+24.0 to +32.3 pp** with two maps, `f_mid + f_last`).
> - Cross-model retention against each recipient's own raw ceiling stays flat at **~75–83%** in both directions (`Qwen2.5-1.5B ↔ Gemma-3-1B-PT`). The rigid orthogonal map wasn't the bottleneck—single-token patching capped the ceiling.

[Results](#3-headline-results) · [How It Works](#2-method-length-changing-residual-splicing) · [Reverse Catches](#4-two-catches-from-reversing-the-direction-gemma-3--qwen25) · [Quickstart](#5-repo-structure--quickstart) · [Full Appendix](#6-method-reference--full-appendix)

---

## 1. Why Single-Token Patching Plateaus

*Plato's Key* transfers factual knowledge between frozen LLMs using a single closed-form map—centering, semi-orthogonal Procrustes rotation, and uniform scaling—applied to the entity's **final subword token** (`last_only`):

$$\hat{z}_B = \mu_B + s R (z_A - \mu_A)$$

In the paper, the authors note that patching only the final entity token leaves tokenization differences and information stored at earlier tokens untested. Measuring this on `Qwen2.5-1.5B` (LRE factual relations, 300 held-out swaps) surfaces two bottlenecks:

1. **Entity-length cliff:** `last_only` hits **100.0%** on 1-token entities (`n=6`), drops to **63.5%** on 2-token entities (`n=52`), and falls to **40.9%** on 3+-token entities (`n=242`).
2. **Token-length mismatch (`~80%` of swap pairs):** When donor entity `A` has `n` tokens and recipient entity `B` has `m` tokens (`n ≠ m`), fixed-length patching either leaves stale recipient tokens behind or truncates donor tokens.

![Why Single-Token Patching Plateaus](figures_editorial/t2_span_cliff.png)

---

## 2. Method: Length-Changing Residual Splicing

Instead of cramming `n` donor tokens into `m` recipient slots at layer `ℓ_B`, we splice the mapped donor span directly into the recipient's residual stream and recompute RoPE for the remaining layers (`ℓ_B + 1 .. end`):

We test two ways to map the donor's `n` entity tokens before splicing (both work across different tokenizers because fitting only requires 1-to-1 entity-level pairs):
- **`splice_last_map_only` (1 map):** Fit only the paper's standard `f_last` map on `(donor last token, recipient last token)` pairs, then apply that same `f_last` to **every** token in the donor's entity span.
- **`splice_ml_entity` (2 maps):** Fit `f_last` as above plus a second map `f_mid` on `(mean interior tokens, mean interior tokens)` pairs for `3+`-token entities. At inference, apply `f_mid` to every non-last donor entity token (`0 .. n-2`, when `n ≥ 2`) and `f_last` to the final token (`n-1`).

```python
# h_A: donor hidden states at layer l_A, entity span [pa_s : pa_e] (length n)
# h_B: recipient hidden states at layer l_B, entity span [pb_s : pb_e] (length m)

# Map each donor entity token into B's space via PCA-k Procrustes (k=256 cross-model)
#   - splice_last_map_only: apply f_last to all n tokens (0 extra maps!)
#   - splice_ml_entity:     apply f_mid to tokens [0..n-2], f_last to token [n-1]
mapped_ent = map_entity_span(h_A[:, pa_s:pa_e, :])

if keep_pos0 and pb_s == 0:  # Preserve attention sink in BOS-less recipients (e.g., Qwen2.5)
    h_spliced = torch.cat([h_B[:, :1, :], mapped_ent[:, 1:, :], h_B[:, pb_e:, :]], dim=1)
else:
    h_spliced = torch.cat([h_B[:, :pb_s, :], mapped_ent, h_B[:, pb_e:, :]], dim=1)

# Re-index RoPE for the new sequence length L' = h_spliced.shape[1] and finish layers l_B+1..end
pos_ids = torch.arange(h_spliced.shape[1], device=h_spliced.device).unsqueeze(0)
out = run_remaining_layers(model_B, h_spliced, start_layer=l_B + 1, position_ids=pos_ids)
```

*(Animated walkthrough: [`figures_editorial/t4_splice_anim.mp4`](figures_editorial/t4_splice_anim.mp4).)*

For cross-model transfer (`d_A ≠ d_B`), we fit each map on PCA-`k` (`k=256`) centered coordinates using **median per-PC scaling** (`median_s`) rather than global Frobenius scaling, preventing single massive-activation outlier channels from mis-scaling the remaining ~255 semantic directions.

---

## 3. Headline Results

### Main Summary (Within-Model & Cross-Tokenizer)

| Setting | `last_only` *(baseline)* | `mid_last` *(fixed-len)* | `splice_last_map_only` *(1 map)* | `splice_ml_entity` *(2 maps)* |
| :--- | :---: | :---: | :---: | :---: |
| **Within-Model** (`Qwen2.5-1.5B` L10→L12, `n=300`) | 46.0% | 66.7% | **76.3%** (+30.3 pp) | **78.3%** (+32.3 pp) |
| **Forward** (`Qwen2.5` L10 → `Gemma-3` L8, `n=299`) | 51.2% | 67.6% | **74.6%** (+23.4 pp) | **77.3%** (+26.1 pp) |
| **Reverse** (`Gemma-3` L8 → `Qwen2.5` L10, `n=299`) | 38.5% | 51.8% | **61.2%** (+22.7 pp) | **62.5%** (+24.0 pp) |

*Cross-model runs use strict entity-disjoint PCA-256 Procrustes with `median_s` scaling (`+ keep_pos0` in reverse). `n=299` reflects the shared-correct intersection of both models. Answer-copying sanity check (`final_only`, patching only the final prompt token): **0.3%** within-model, **0.0%** cross-model.*

### Symmetric Bidirectional Retention (`Acc(A→B) / Acc(B→B)`)

Evaluated on the exact same `299` shared-correct, entity-disjoint test pairs (`train_ents=6,818`, `test_ents=1,705`, **`overlap=0`**). Cross-model retention stays remarkably flat while splicing lifts the within-model ceiling by ~30 pp:

**Forward: `Qwen2.5-1.5B (L10) → Gemma-3-1B-PT (L8)`**
| Mode | Gemma Raw `L8→L8` (`B→B`) | Cross-Model `A→B` (`median_s`) | **Retention (`A→B / B→B`)** |
| :--- | :---: | :---: | :---: |
| `last_only` *(baseline)* | 62.5% (187/299) | 51.2% (153/299) | **81.9%** |
| `mid_last` *(fixed-length)* | 78.6% (235/299) | 67.6% (202/299) | **86.0%** |
| **`splice_last_map_only`** *(1 map)* | 93.3% (279/299) | **74.6% (223/299)** | **80.0%** |
| **`splice_ml_entity`** *(2 maps)* | **93.3% (279/299)** | **77.3% (231/299)** | **82.8%** |

**Reverse: `Gemma-3-1B-PT (L8) → Qwen2.5-1.5B (L10)`** *(`+ keep_pos0`)*
| Mode | Qwen Raw `L10→L10` (`B→B`) | Cross-Model `A→B` (`median_s`) | **Retention (`A→B / B→B`)** |
| :--- | :---: | :---: | :---: |
| `last_only` *(baseline)* | 51.2% (153/299) | 38.5% (115/299) | **75.2%** |
| `mid_last` *(fixed-length)* | 74.2% (222/299) | 51.8% (155/299) | **69.8%** |
| **`splice_last_map_only` + `keep_pos0`** *(1 map)* | 81.6% (244/299) | **61.2% (183/299)** | **75.0%** |
| **`splice_ml_entity` + `keep_pos0`** *(2 maps)* | **81.6% (244/299)** | **62.5% (187/299)** | **76.6%** |

![Flat Retention, Higher Ceiling](figures_editorial/t6_retention_ceiling.png)

### The 50/50 Suppression Control (`3+`-Token Entities, `Qwen2.5-1.5B` L10→L12)

Is the interior-token gain genuine transferred entity identity, or just erasing the recipient's old middle tokens?

| Condition | Overall (`n=300`) | `span=3+` (`n=242`) | Gain vs. `last_only` (`3+`) |
| :--- | :---: | :---: | :---: |
| `last_only` *(paper baseline)* | 46.0% (138/300) | 40.9% (99/242) | — |
| `last + zero_mid` *(zero erasure)* | 46.3% (139/300) | 41.3% (100/242) | +0.4 pp |
| `last + wrong_mid` *(shuffled wrong donor)* | 52.3% (157/300) | 48.8% (118/242) | +7.9 pp |
| `last + mu_mid` *(generic training mean)* | 56.3% (169/300) | 53.7% (130/242) | **+12.8 pp** *(silencing old entity)* |
| **`mid_last` *(real donor `f_mid`)*** | **66.7% (200/300)** | **66.5% (161/242)** | **+25.6 pp** *(+12.8 pp over `μ_mid`)* |

The **+25.6 pp** gain splits cleanly **50/50** between silencing the recipient's old interior tokens (+12.8 pp) and transferring genuine donor entity identity (+12.8 pp).

![Suppression Control](figures_editorial/t3_suppression_split.png)

---

## 4. Two Catches from Reversing the Direction (`Gemma-3 → Qwen2.5`)

Flipping the direction (`Gemma-3-1B-PT L8 → Qwen2.5-1.5B L10`) initially caused **naive splicing to crash to 32.8%**—worse than the 38.5% `last_only` baseline. Two architectural quirks explained the entire crash:

| Step (`Gemma-3 L8 → Qwen2.5 L10`, `n=299`) | Accuracy | Δ Step | What Happened |
| :--- | :---: | :---: | :--- |
| `last_only` *(baseline)* | 38.5% (115/299) | — | Leaves `pos == 0` untouched |
| Naive `splice_ml_entity` | **32.8% (98/299)** | −5.7 pp | Overwrote Qwen2.5's `pos == 0` attention sink with a normal Gemma-3 token |
| `+ keep_pos0` *(Frobenius `s`)* | **57.5% (172/299)** | **+24.7 pp** | Preserving `pos == 0` restores attention routing |
| `+ median_s` *(PCA-256)* | **62.5% (187/299)** | **+5.0 pp** | Fixes denominator compression from Gemma-3's `dim 1038` outlier |

1. **BOS-less attention sinks:** `Gemma-3` prepends `<bos>` at `pos == 0`, so its entity starts at `pos == 1` (normal activation norm). `Qwen2.5` has **no `<bos>` token**, so in ~98% of LRE prompts token `0` serves as both the first entity subword and the attention sink. Naive splicing deleted that sink; leaving `pos == 0` untouched immediately recovered **+24.7 pp**.
2. **Massive-activation outlier (`dim 1038`):** In `Gemma-3-1B-PT`, PC #1 is ~98% aligned with a single channel (`argmax(|U_B[:,0]|) = 1038`, `|weight| = 0.9830` on `last`, `0.9805` on `mid`; `σ₁/σ₁₀ ≈ 11–12×` vs. `2.3–2.7×` in `Qwen2.5`). As donor, that spike sits in the denominator of Frobenius scaling and under-scales normal semantic directions. Switching to `median_s` preserves uniform scaling (exact rigid geometry) while adding **+5.0 pp** reverse (`diff_len`: **62.4%** ≈ `same_len`: **63.0%**) and lifting forward transfer from **75.9% → 77.3%**.

*(Animated debugging walkthrough: [`figures_editorial/t7_sink_debug_anim.mp4`](figures_editorial/t7_sink_debug_anim.mp4).)*

---

## 5. Repo Structure & Quickstart

```text
.
├── utils.py                 # Span finding, PCA-Procrustes (frob / median_s), RoPE forward
├── exp1_within_model.py     # Qwen2.5-1.5B L10→L12: ablations, controls, raw & mapped splice
├── exp2_cross_forward.py    # Qwen2.5-1.5B L10 → Gemma-3-1B-PT L8 (PCA-256 sweep & full 18)
├── exp3_cross_reverse.py    # Gemma-3-1B-PT L8 → Qwen2.5-1.5B L10 (+ keep_pos0 & median_s)
├── figures_editorial/       # PNG figures & looping MP4 animations
├── results/                 # JSON outputs backing every table
├── requirements.txt
└── README.md
```

All experiments run on a single **8 GB VRAM GPU** (loading one model at a time):

```bash
pip install -r requirements.txt

# 1. Clone the LRE factual relations dataset (evandez/relations)
git clone [https://github.com/evandez/relations](https://github.com/evandez/relations) data/lre_relations_repo

# 2. Download models (google/gemma-3-1b-pt requires accepting the HF license + login)
hf download Qwen/Qwen2.5-1.5B --local-dir models/Qwen2.5-1.5B
hf download google/gemma-3-1b-pt --local-dir models/gemma-3-1b-pt

# 3. Reproduce the three experiment suites
python exp1_within_model.py
python exp2_cross_forward.py
python exp3_cross_reverse.py
```

---

## 6. Method Reference & Full Appendix

<details>
<summary><b>Method Reference (All 18+ Variants)</b></summary>
<br>

Using the example prompt `"The capital of"` + `[United States of America]` + `" is located"` (`post`) + `" in"` (`final`):

| Method | What It Patches at `layer_b` | Changes `seq_len`? |
| :--- | :--- | :---: |
| **`last_only`** *(baseline)* | Only the final entity token (`America`). Leaves earlier entity tokens untouched. | No |
| **`first_only`** | Only the first entity token (`United`, for `span >= 2`). | No |
| **`mid_only`** | Only interior entity tokens (`States`, `of`), replaced with mean-pooled `f_mid` (`span >= 3`). | No |
| **`first_last`** | First entity token (`f_first`) + final entity token (`f_last`). | No |
| **`mid_last`** | Mean-pooled interior tokens (`f_mid`) + final entity token (`f_last`). | No |
| **`first_mid_last`** | First (`f_first`) + mean-pooled interior (`f_mid`) + final (`f_last`). | No |
| **`last + zero_mid`** | `f_last` + replaces recipient interior tokens with the **zero vector** (erasure control). | No |
| **`last + wrong_mid`** | `f_last` + replaces recipient interior tokens with a **shuffled wrong donor's** `f_mid`. | No |
| **`last + mu_mid`** | `f_last` + replaces recipient interior tokens with the **training mean** $\mu_{\text{mid}}$ (suppression control). | No |
| **`final_only`** | Only the final prediction token (`" in"`), entity untouched (answer-copying control). | No |
| **`final_only_plus_mu_mid`** | `final_only` + replaces recipient interior tokens with $\mu_{\text{mid}}$. | No |
| **`mid_last_plus_final`** | `mid_last` + final prediction token mapped via `f_final`. | No |
| **`splice_last_map_only`** | Cuts recipient's `m` entity tokens, inserts donor's `n` entity tokens mapped via **only `f_last`**, recomputes RoPE. | **Yes** |
| **`splice_single_pooled`** | Same as above, using 1 pooled map fit on `(first, mean_mid, last)` pairs. | **Yes** |
| **`splice_ml_entity`** | Splices donor's `n` entity tokens using 2 maps: `f_mid` (all non-last tokens) and `f_last` (last token). | **Yes** |
| **`splice_fml_entity`** | Splices donor's `n` entity tokens using 3 maps: `f_first`, `f_mid`, `f_last`. | **Yes** |
| **`splice_ml_entity_plus_final`** | `splice_ml_entity` + mapped `f_final`. | **Yes** |
| **`splice_fml_entity_plus_final`** | `splice_fml_entity` + mapped `f_final`. | **Yes** |

*Additional diagnostic variants in Appendix C–D: `exact_entity_span`, `entity_plus_post`, `entity_plus_final`, `all_from_entity_start`, `mid_last_plus_post`, `mid_last_plus_post_and_final`, `splice_entity_only`, `splice_entity_plus_final`, `splice_all_from_entity_start`.*

</details>

<details>
<summary><b>Appendix A: Dataset Evaluation & Entity Token-Length Splits</b></summary>
<br>

Zero-shot rank-1 accuracy on `Qwen2.5-1.5B`:

| Dataset | Total Facts | Correct | Overall Acc | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **CounterFact** | 21,919 | 3,242 | 14.79% | Fragmented templates (`"BBC One, by"`) & blank-filling (`" ____"`). |
| **LRE Factual** (`evandez/relations`, 26 relations) | 9,696 | 2,244 | 23.14% | Cleaner templates. High on `presidents_election_year` (94.7%), `country_language` (83.3%), `country_capital_city` (70.8%). |

**LRE Entity Token-Length Breakdown (70/15/15 Split by Entity):**

| Split | Total | 1-tok (`f_last`) | 2-tok (`f_first, f_last`) | 3+-tok (`f_first, f_mid, f_last`) |
| :--- | :---: | :---: | :---: | :---: |
| All | 2,244 | 61 | 317 | 1,866 |
| Train | 1,574 | 44 | 214 | 1,316 |
| Val | 335 | 11 | 51 | 273 |
| Test | 335 | 6 | 52 | 277 |

</details>

<details>
<summary><b>Appendix B: Within-Model Fixed-Length Ablations (<code>Qwen2.5-1.5B</code>, <code>n=300</code>)</b></summary>
<br>

| Mode | Raw (`12→12`) | Mapped (`10→12`) | `span=1` (`n=6`) | `span=2` (`n=52`) | `span=3+` (`n=242`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `last_only` *(paper baseline)* | 44.7% (134/300) | 46.0% (138/300) | 100.0% (6/6) | 63.5% (33/52) | 40.9% (99/242) |
| `first_only` | 0.0% (0/300) | 0.0% (0/300) | 0.0% (0/6) | 0.0% (0/52) | 0.0% (0/242) |
| `mid_only` | — | 14.0% (42/300) | 0.0% (0/6) | 0.0% (0/52) | 17.4% (42/242) |
| `first_last` | 44.7% (134/300) | 45.7% (137/300) | 100.0% (6/6) | 61.5% (32/52) | 40.9% (99/242) |
| `mid_last` | — | **66.7% (200/300)** | 100.0% (6/6) | **63.5% (33/52)** | **66.5% (161/242)** |
| `first_mid_last` | **68.3% (205/300)** | 66.3% (199/300) | 100.0% (6/6) | 61.5% (32/52) | 66.5% (161/242) |

</details>

<details>
<summary><b>Appendix C: Progressive Patching & <code>bfloat16</code> Tie Verification</b></summary>
<br>

- `exact_entity_span` (raw `12→12`): **61.3% (184/300)**
- `entity_plus_post` (raw `12→12`): **69.7% (209/300)**
- `entity_plus_final` (raw `12→12`): **70.3% (211/300)**
- `all_from_entity_start` (raw `12→12`, fixed-length): **73.7% (221/300)** — `SAME span_len` (`61/300`): **96.7% (59/61)** vs. `DIFF span_len` (`239/300`): **67.8% (162/239)**.
  - Both `SAME span_len` misses were exact `bfloat16` logit ties (`18.75 == 18.75` and `19.125 == 19.125`) from batched left-padded filtering vs. `bs=1` patching; prefix states matched to exact `0.0`.
- `mid_last_plus_post` (mapped `10→12`): **64.3% (193/300)**
- `mid_last_plus_final` (mapped `10→12`): **74.7% (224/300)**
- `mid_last_plus_post_and_final` (mapped `10→12`): **70.0% (210/300)**

</details>

<details>
<summary><b>Appendix D: Within-Model Length-Changing Splicing (<code>Qwen2.5-1.5B</code>)</b></summary>
<br>

**Raw (`12→12`, no map):**

| Mode | Overall (`n=300`) | `diff_len` (`n=239`) | `same_len` (`n=61`) |
| :--- | :---: | :---: | :---: |
| `splice_entity_only` | **77.3% (232/300)** | 77.0% (184/239) | 78.7% (48/61) |
| `splice_entity_plus_final` | **85.3% (256/300)** | 84.5% (202/239) | 88.5% (54/61) |
| `splice_all_from_entity_start` *(upper bound)* | **98.3% (295/300)** | **98.7% (236/239)** | 96.7% (59/61) |

**Mapped (`10→12`, Plato's Key):**

| Mode | Overall (`n=300`) | `diff_len` (`n=239`) | `same_len` (`n=61`) | Gain vs. `last_only` |
| :--- | :---: | :---: | :---: | :---: |
| `splice_last_map_only` *(1 map reused)* | 76.3% (229/300) | 76.6% (183/239) | 75.4% (46/61) | +30.3 pp |
| `splice_single_ent_map` *(1 pooled map)* | 76.7% (230/300) | 75.7% (181/239) | 80.3% (49/61) | +30.7 pp |
| `splice_fml_entity` | 78.0% (234/300) | 77.8% (186/239) | 78.7% (48/61) | +32.0 pp |
| `splice_ml_entity` *(2 maps)* | **78.3% (235/300)** | 77.4% (185/239) | 82.0% (50/61) | **+32.3 pp** |
| `splice_single_ent_map_plus_final` | 84.0% (252/300) | 84.1% (201/239) | 83.6% (51/61) | +38.0 pp |
| `splice_ml_entity_plus_final` | 85.0% (255/300) | 84.5% (202/239) | 86.9% (53/61) | +39.0 pp |
| **`splice_fml_entity_plus_final`** | **85.7% (257/300)** | **85.4% (204/239)** | **86.9% (53/61)** | **+39.7 pp** |

</details>

<details>
<summary><b>Appendix E: Within-Model Controls (<code>final_only</code> &amp; Fair 1-vs-1 <code>span == 3</code>)</b></summary>
<br>

| Mode (`10→12`) | Overall (`n=300`) | `1` (`n=6`) | `2` (`n=52`) | `3` (`n=82`) | `4+` (`n=160`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `final_only` | **0.3% (1/300)** | 0.0% | 0.0% | 0.0% | 0.6% |
| `final_only_plus_mu_mid` | 1.0% (3/300) | 0.0% | 0.0% | 0.0% | 1.9% |
| `first_only` | 0.0% (0/300) | 0.0% | 0.0% | **0.0%** | 0.0% |
| `mid_only` | 14.7% (44/300) | 0.0% | 0.0% | **8.5% (7/82)** | **23.1% (37/160)** |

</details>

<details>
<summary><b>Appendix F: Cross-Model PCA-Procrustes Sweep (Frobenius <code>s</code>)</b></summary>
<br>

`Qwen2.5-1.5B (L10) → Gemma-3-1B-PT (L8)`. Filtered training counts (`pos == 0` Qwen2.5 attention sinks & `>5× median` norm removed): `last=7,686`, `mid=5,532`, `final=7,742`, `first=154`. Strict entity-disjoint split (`train_ents=6,818`, `test_ents=1,705`, `overlap=0`). Shared-correct test intersection: `308/1,954` items (`299` swap pairs: `diff_len=227`, `same_len=72`). *(Note: raw `B→B` checks length equality inside Gemma's tokenizer alone, so its split is `222/77` rather than `227/72`.)*

| PCA `k` | `last_only` | `mid_last` | **`splice_ml_entity`** | `splice_ml_entity_plus_final` | `final_only` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `64` | 40.8% (122/299) | 48.8% (146/299) | **52.2% (156/299)** | 50.2% (150/299) | 0.3% |
| `128` | 48.8% (146/299) | 62.9% (188/299) | **66.9% (200/299)** | 64.2% (192/299) | 0.0% |
| **`256` ★** | **51.2% (153/299)** | **67.6% (202/299)** | **75.9% (227/299)** | 73.6% (220/299) | **0.0%** |
| `512` | 50.8% (152/299) | 67.2% (201/299) | **72.6% (217/299)** | 68.6% (205/299) | 0.0% |
| `full` | 53.2% (159/299) | 69.9% (209/299) | 67.6% (202/299) | 57.2% (171/299) | 0.0% |

*Main headline tables in Section 3 apply `median_s` scaling on top of `k=256`, lifting forward `splice_ml_entity` from **75.9% → 77.3%**.*

</details>

<details>
<summary><b>Appendix G: Full 18-Method Cross-Model Comparison (<code>k=256</code> vs. <code>full</code>, Frobenius <code>s</code>)</b></summary>
<br>

| Mode | `k = 256` (Overall) | `k = 256` (`diff` / `same`) | `k = full` (Overall) | `k = full` (`diff` / `same`) |
| :--- | :---: | :---: | :---: | :---: |
| `last_only` *(baseline)* | 51.2% (153/299) | 48.5% / 59.7% | 53.2% (159/299) | 51.5% / 58.3% |
| `first_only` | 0.7% (2/299) | 0.9% / 0.0% | 0.7% (2/299) | 0.9% / 0.0% |
| `mid_only` | 10.7% (32/299) | 10.1% / 12.5% | 11.7% (35/299) | 11.5% / 12.5% |
| `first_last` *(underdetermined\*)* | 28.8% (86/299) | 28.2% / 30.6% | 48.2% (144/299) | 45.8% / 55.6% |
| `mid_last` | 67.6% (202/299) | 65.6% / 73.6% | **69.9% (209/299)** | 68.3% / 75.0% |
| `first_mid_last` *(underdetermined\*)* | 38.5% (115/299) | 36.6% / 44.4% | 61.5% (184/299) | 59.5% / 68.1% |
| `last_plus_zero_mid` | 59.5% (178/299) | 57.7% / 65.3% | 58.9% (176/299) | 57.3% / 63.9% |
| `last_plus_mu_mid` | 63.2% (189/299) | 61.2% / 69.4% | 63.2% (189/299) | 62.1% / 66.7% |
| `last_plus_wrong_mid` | 54.5% (163/299) | 50.2% / 68.1% | 54.5% (163/299) | 51.5% / 63.9% |
| `final_only` | **0.0% (0/299)** | 0.0% / 0.0% | **0.0% (0/299)** | 0.0% / 0.0% |
| `final_only_plus_mu_mid` | 0.3% (1/299) | 0.4% / 0.0% | 0.3% (1/299) | 0.4% / 0.0% |
| `mid_last_plus_final` | 69.6% (208/299) | 69.2% / 70.8% | 67.9% (203/299) | 69.2% / 63.9% |
| **`splice_last_map_only`** | **74.9% (224/299)** | **74.4% / 76.4%** | **73.9% (221/299)** | **73.1% / 76.4%** |
| `splice_single_pooled` | 69.9% (209/299) | 69.6% / 70.8% | 55.2% (165/299) | 54.2% / 58.3% |
| **`splice_ml_entity`** | **75.9% (227/299)** | **74.9% / 79.2%** | 67.6% (202/299) | 67.4% / 68.1% |
| `splice_fml_entity` *(underdetermined\*)* | 37.8% (113/299) | 36.1% / 43.1% | 66.6% (199/299) | 65.6% / 69.4% |
| `splice_ml_entity_plus_final` | 73.6% (220/299) | 73.6% / 73.6% | 57.2% (171/299) | 57.7% / 55.6% |
| `splice_fml_entity_plus_final` *(underdetermined\*)* | 37.5% (112/299) | 37.0% / 38.9% | 55.2% (165/299) | 55.5% / 54.2% |

*\*`f_first` drops at `k = 256` due to rank deficiency (`n_train = 154 < k = 256` after filtering Qwen2.5 `pos == 0` attention sinks, giving `TEST c_cos = -0.023`).*

</details>

<details>
<summary><b>Appendix H: Gemma-3 Outlier Diagnostics &amp; Reverse Split</b></summary>
<br>

- **Gemma-3-1B-PT PC #1:** `argmax(|U_B[:,0]|) = dim 1038` (`|weight| = 0.9830` on `last`, `0.9805` on `mid`); `σ₁/σ₁₀ = 10.95` (`last`) / `11.82` (`mid`) vs. Qwen2.5's `2.68` / `2.30`.
- **Reverse `diff_len` / `same_len` (`Gemma-3 L8 → Qwen2.5 L10`, `n=299`, `keep_pos0 + median_s`):**
  - `splice_ml_entity`: **62.5% (187/299)** — `diff_len`: **62.4%** (`n=218`) | `same_len`: **63.0%** (`n=81`).
  - `splice_last_map_only`: **61.2% (183/299)** — `diff_len`: **61.0%** | `same_len`: **61.7%**.

</details>

---

## 7. Limitations

- Evaluated on one cross-family pair (`Qwen2.5-1.5B ↔ Gemma-3-1B-PT`) and single-hop English factual prompts (LRE); behavior at larger scales (7B–27B) and on multi-hop reasoning remains untested.
- `f_first` is rank-deficient cross-model after removing BOS-less `pos == 0` attention sinks (`n_train = 154 < k = 256`); within-model (`n_train = 1,530`), `first_only` scored `0.0%` standalone.
- Preserving `pos == 0` leaves the recipient's own opening token untouched on ~98% of prompts where the entity starts at index 0. Prepending a neutral synthetic BOS token is a clean alternative to test next.

---

## 8. Acknowledgements

- [*Plato's Key: The Shared Geometry of Language Models*](https://hazyresearch.stanford.edu/platos-key) ([official code](https://github.com/HazyResearch/platos-key)) — Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau, and Christopher Ré (Stanford University, Dec 21, 2026).
- [LRE Relations Dataset (`evandez/relations`)](https://github.com/evandez/relations) — Evan Hernandez et al., *Linearity of Relation Decoding in Transformer Language Models* (ICLR 2024).
- Models: [`Qwen/Qwen2.5-1.5B`](https://huggingface.co/Qwen/Qwen2.5-1.5B) and [`google/gemma-3-1b-pt`](https://huggingface.co/google/gemma-3-1b-pt).