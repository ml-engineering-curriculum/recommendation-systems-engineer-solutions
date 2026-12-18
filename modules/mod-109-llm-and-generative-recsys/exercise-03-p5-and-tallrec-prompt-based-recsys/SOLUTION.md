# exercise-03 — P5 and TallRec: Prompt-Based LLM Recsys Baseline — Reference Solution

## 1. Solution overview

This exercise asks the learner to produce a **prompt-based LLM
recommender** that two published designs anchor:

- **P5 — Recommendation as Language Processing (RLP): A Unified
  Pretrain, Personalized Prompt and Predict Paradigm** (Geng,
  Liu, Fu, Ge, Zhang; RecSys 2022). Casts every recsys task —
  rating prediction, sequential recommendation, explanation,
  review summarisation, direct recommendation — as a text-to-
  text problem over **one T5-family model**. Items are
  represented as text IDs (e.g. `"item_1234"`) plus their
  title; the single model is pretrained on all task prompts
  jointly.
- **TALLRec — An Effective and Efficient Tuning Framework to
  Align Large Language Model with Recommendation** (Bao, Zhang,
  Zhang, Wang, Feng, He; RecSys 2023). Starts from an open LLM
  (LLaMA-7B in the paper) and applies **LoRA** instruction
  tuning on a binary "will the user like this item?" prompt
  built from the user's recent interaction history. Reports
  strong few-shot numbers on MovieLens-1M and BookCrossing.

The deliverable is a **runnable baseline** that trains at least
one of {P5, TallRec} on a small Amazon Reviews or MovieLens-1M
subset and compares it against a classical sequential baseline
(SASRec is the canonical choice) on the same leave-one-out split.
A reference-quality submission produces **two** models — one in
each paradigm — and discusses why their numbers differ.

Related solutions:

- [mod-106 exercise-03 — SASRec](../../mod-106-sequential-and-session-recsys/exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md)
  is the non-LLM baseline the TallRec and P5 papers compare
  against — you reuse the same leave-one-out protocol.
- [exercise-01 — TIGER](../exercise-01-tiger-generative-retrieval-reproduction-small-scale/SOLUTION.md)
  is the generative-retrieval cousin: TIGER trains a Transformer
  from scratch on RQ-VAE semantic IDs; P5 and TallRec use
  pretrained LMs over text IDs — a very different starting prior.
- [exercise-05 — hybrid LLM-feature + classical ranker](../exercise-05-hybrid-llm-feature-plus-classical-ranker-pipeline/SOLUTION.md)
  is where you take the lesson from this exercise to production:
  the LLM is a *feature source* for a classical ranker, not the
  ranker itself, because LLM latency and cost do not survive
  real recsys QPS.

## 2. Implementation

### 2.1 Pipeline shape

```
Public 5-core dataset (Amazon Beauty / ML-1M)
          │
          ▼
┌───────────────────────────────────────────────┐
│ Preprocessing                                 │
│   * 5-core users and items                    │
│   * sort each user chronologically            │
│   * leave-one-out split                       │
│   * build (history, next_item) pairs          │
│   * for TallRec: binarize next-item like/     │
│     dislike using rating ≥ 4 heuristic        │
└──────────────┬────────────────────────────────┘
               ▼
       ┌───────┴────────┐
       ▼                ▼
┌──────────────┐  ┌──────────────────────┐
│  P5 branch   │  │   TallRec branch     │
│              │  │                      │
│ T5-small/    │  │ LLaMA-2-7B base +    │
│ FLAN-T5-     │  │ LoRA (r=8, α=16)     │
│ base from    │  │ + instruction-tuned  │
│ HF           │  │ yes/no prompt        │
│              │  │                      │
│ task prefix  │  │ "Would the user      │
│ + text       │  │  like this item?     │
│ history ->   │  │  Answer Yes/No."     │
│ "item_42" or │  │                      │
│ title        │  │                      │
└──────┬───────┘  └──────────┬───────────┘
       │                      │
       └──────────┬───────────┘
                  ▼
     Evaluation at leave-one-out
       * P5 generative:   constrained decoding -> HR@10, NDCG@10
       * TallRec scoring: yes-prob over candidates -> HR@10, NDCG@10
                  │
                  ▼
     Compare to SASRec on same split
```

### 2.2 Dataset contract

Use Amazon Reviews 5-core (Beauty / Toys / Games — any one) **or**
MovieLens-1M. Prefer **Beauty** for cross-paper comparability (it
appears in both the SASRec and TIGER papers, so your module-level
numbers are triangulatable). If you choose MovieLens-1M, be
explicit — some published prompt-based-recsys papers report on
ML-1M where titles are dense English, which materially helps the
LLM because title text actually carries signal.

```
user_id              int
item_id              int
title                str                 required for P5 / TallRec; the LLM reads this
timestamp            int
rating               float               only used to binarize for TallRec
history[:]           list[item_id]       chronological, last ≤ H items
```

Preprocessing choices worth stating in the writeup:

- **History length H.** P5 uses H = 20 in its sequential-rec
  task; TallRec uses H = 10 in its instruction template. These
  are mostly chosen to fit the context window — state yours.
- **Like/dislike binarisation (TallRec only).** The TallRec
  paper treats `rating ≥ 4` as "like" and `rating ≤ 3` as
  "dislike" on MovieLens; for Amazon it treats a review as
  "like" (there are no explicit dislikes in a review log).
  State and justify your rule — binarisation choice moves AUC
  ±0.03 on these datasets.
- **5-core filtering.** Same as elsewhere in the module.
  Iterate to a fixed point on users and items.

### 2.3 P5 — unified text-to-text with T5

P5 reframes five recsys tasks as a single text-to-text problem.
For a laptop reproduction we implement **sequential recommendation
only** — it is the task that compares to SASRec. A full P5 would
also implement rating prediction, direct recommendation,
explanation, and review summarisation (five families of prompts,
same backbone).

**Prompt template.** The paper publishes prompt sets; one of the
sequential-recommendation templates is of the form:

```
I find the purchase history list of user_{u}:
  {item_title_1} , {item_title_2} , ... , {item_title_h}
I wonder what is the next item to recommend to the user.
Can you help me decide?
```

Target: `{next_item_title}` (or `item_{id}` — the paper evaluates
both representations).

```python
# p5_dataset.py
from transformers import T5Tokenizer
from torch.utils.data import Dataset


SEQ_TEMPLATE = (
    "I find the purchase history list of user_{u}: "
    "{history} . I wonder what is the next item to recommend to the user. "
    "Can you help me decide?"
)


class P5SeqDataset(Dataset):
    def __init__(self, rows, tokenizer_name="t5-small", max_in=512, max_out=32):
        self.rows = rows
        self.tok = T5Tokenizer.from_pretrained(tokenizer_name)
        self.max_in, self.max_out = max_in, max_out

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        src = SEQ_TEMPLATE.format(
            u=r["user_id"],
            history=" , ".join(t for t in r["history_titles"]),
        )
        tgt = r["next_title"]
        x = self.tok(src, max_length=self.max_in, truncation=True,
                     padding="max_length", return_tensors="pt")
        y = self.tok(tgt, max_length=self.max_out, truncation=True,
                     padding="max_length", return_tensors="pt")
        y["input_ids"][y["input_ids"] == self.tok.pad_token_id] = -100
        return {"input_ids": x.input_ids.squeeze(0),
                "attention_mask": x.attention_mask.squeeze(0),
                "labels": y.input_ids.squeeze(0)}
```

**Model.** The paper uses `t5-base` / `t5-large`. For a laptop
reproduction, `t5-small` fine-tunes in ~1 h on a single modern
GPU for Amazon Beauty.

```python
# p5_train.py
from transformers import T5ForConditionalGeneration, AdamW

model = T5ForConditionalGeneration.from_pretrained("t5-small")
opt = AdamW(model.parameters(), lr=1e-3)

for epoch in range(N_EPOCHS):
    for batch in loader:
        out = model(**{k: v.to(device) for k, v in batch.items()})
        out.loss.backward()
        opt.step(); opt.zero_grad()
```

**Evaluation.** Two options, both in the paper:

- **Title-generation + match.** Decode with beam search, lowercase
  and strip; HR@K = the test item's title is in the top-K beams
  (string match after normalisation). Fragile to minor title
  differences.
- **Constrained decoding over the catalogue.** Build a trie of
  all item titles (or of `item_{id}` strings if using ID
  representation); constrain generate() with
  `prefix_allowed_tokens_fn`. This is the cleaner protocol for
  HR@K and is the only one that compares to SASRec apples-to-
  apples.

Prefer constrained decoding. Report HR@10 and NDCG@10 at full-
catalogue ranking (not sampled-100), beam width 50 returning 10.

### 2.4 TALLRec — LoRA-tuned open LLM with yes/no prompts

TallRec is **scoring**, not generation: given a candidate item,
the model outputs a token distribution and the probability of
"Yes" is the item's score. Training is pairwise over
`(history, candidate, label)` where `label ∈ {Yes, No}`.

**Prompt template.**

```
Below is an instruction that describes a task...
### Instruction:
Given the user's historical interactions, please determine whether
the user will enjoy the target item by answering "Yes." or "No."

### Input:
User Preference: {liked items}
User Unpreference: {disliked items}
Target Item: {candidate_title}

### Response:
```

Target: `Yes.` or `No.` (one token, after a `###` section header).

```python
# tallrec_prompt.py
TEMPLATE = (
    "Below is an instruction that describes a task...\n"
    "### Instruction:\n"
    "Given the user's historical interactions, please determine whether "
    "the user will enjoy the target item by answering \"Yes.\" or \"No.\".\n\n"
    "### Input:\n"
    "User Preference: {pref}\n"
    "User Unpreference: {unpref}\n"
    "Target Item: {cand}\n\n"
    "### Response:\n"
)
```

**Base model.** The paper uses LLaMA-7B. A faithful
reimplementation on a current laptop uses **LLaMA-2-7B** (or
Llama-3-8B, if cleared for your environment). Open the model in
4-bit (bitsandbytes) if VRAM is tight — the LoRA adapters sit on
top of the quantised base.

**LoRA config.** Paper: `r=8, α=16`, attention projections only
(`q_proj`, `v_proj`). Warm-start from the paper's hyperparameters
unless you have a measured reason to deviate; `r=16` costs double
and does not materially help on the paper's datasets.

```python
# tallrec_train.py
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoTokenizer, AutoModelForCausalLM

base = "meta-llama/Llama-2-7b-hf"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(
    base, torch_dtype="bfloat16", load_in_4bit=True)

lora = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
)
model = get_peft_model(model, lora)
```

**Training.** Causal-LM cross-entropy, loss only on the response
tokens (mask prompt labels with -100). Paper trains for 1 epoch
on ~65 "few-shot" examples per dataset in the few-shot setting
and ~16k examples in the full-data setting; both numbers are
small, which is the whole point.

**Scoring at eval.** For each test case, tokenise the prompt,
run the model one step with `output_scores=True` (or compute
`model(prompt).logits[:, -1]`), and read off the logit of the
first token of `"Yes"` vs the first token of `"No"`. The
candidate's score = `softmax(logit_Yes, logit_No)[Yes]`.

For HR@K / NDCG@K, score the ground-truth next item and `K-1`
distractors (sampled or full catalogue — state which). Full-
catalogue scoring with a 7B model is expensive; if you sample,
sample `100` popularity-weighted negatives and label that
clearly.

### 2.5 A matched SASRec baseline

Run SASRec from the solution in
[mod-106 exercise-03](../../mod-106-sequential-and-session-recsys/exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md)
on the **same leave-one-out split** and the **same evaluation
protocol** (full-catalogue or sampled-100, your choice — just
match between SASRec and the LLM). Without this match the
"LLM beats SASRec" or "SASRec beats LLM" claim is meaningless.

### 2.6 Hyperparameters that matter

| Decision | P5 default | TallRec default | Direction if you move it |
|---|---|---|---|
| Base model size | t5-small/base | LLaMA-2-7B | Bigger → stronger zero/few-shot, slower eval |
| Context H (history length) | 20 | 10 (paper) | Longer → more signal, truncates in tokenizer first |
| Train data per user | all (seq task) | few-shot (65) | Fewer → tests generalisation vs memorisation |
| LoRA rank r | n/a | 8 | Larger → more capacity, no gain on these datasets |
| Beam width (P5) | 50 | n/a | Smaller → misses HR; larger plateaus at 50 |
| Negatives for ranking | 100 pop | 100 pop | Full-catalogue is honest; sampled is the paper |

## 3. Validation steps

1. **Prompt fidelity.** The prompt string produced by your
   dataset module is byte-identical to the template above
   (except for interpolated fields). A diff of your template
   vs the paper's published template should show only
   formatting. Prompt drift silently hurts numbers — every
   tutorial-rewritten prompt I've seen is 2–5 points worse.
2. **Target-only loss (TallRec).** Compute the loss on a few
   batches and verify that only the response tokens (after
   `### Response:\n`) have non-`-100` labels. If the prompt
   tokens are not masked, you are fitting the model to repeat
   the instruction, not to answer yes/no — training loss looks
   good, test HR@K is random.
3. **P5 generation constraint.** On a batch of 32 beams, verify
   that every decoded string is in the item-title set. If any
   decoded beam is a free-form string ("A cute toy."), your
   `prefix_allowed_tokens_fn` is not plumbed into `generate`.
4. **Full-catalogue ranking.** On at least a 1k-user subset,
   run **full-catalogue** HR@10 (not sampled-100) and report it
   as the honest number. The sampled-100 number can be reported
   alongside for comparability with the papers.
5. **Comparison to SASRec on the same split.** HR@10 and
   NDCG@10 for all three models — P5, TallRec, SASRec — on one
   table with one split. A table that compares the three
   models' numbers from three different papers is an apples-to-
   oranges comparison and is not a validation.
6. **Few-shot ablation (TallRec).** Retrain TallRec with 64, 256,
   1024 training examples per user. The paper's claim is that
   LLM pretraining buys sample efficiency; the curve should bend
   above SASRec at low data and merge with it near full data.
   If your curve shows TallRec worse than SASRec in the full-
   data regime, SASRec is doing its job — do not hide this.
7. **Prompt sensitivity.** For TallRec specifically, run 3
   paraphrases of the instruction. HR@10 should move by
   `< 1 point` across paraphrases. If it moves more, the
   adapter is overfit to one paraphrase; LoRA rank or training
   steps are too high.
8. **Latency reality check.** Measure per-request latency of
   both models at a batch of 1 (single user, single candidate).
   Report a p50 and p99 in milliseconds. These will be two to
   four orders of magnitude slower than SASRec — this is why
   exercise-05 exists.
9. **Reproducibility.** Seed the dataloader and the LoRA init.
   Two runs with the same seed give HR@10 within `0.5 points`.

## 4. Rubric / review checklist

| Criterion | 0 — missing | 1 — partial | 2 — strong |
|---|---|---|---|
| Prompt template fidelity | Freeform prompt / "I asked GPT" | Paper-shape but paraphrased | Byte-identical to published template |
| Target-only loss (TallRec) | Loss over full prompt | Partial masking | Response-tokens only, verified by dumping label tensor |
| Constrained decoding (P5) | Freeform generation | Trie built, not plumbed | prefix_allowed_tokens_fn verified on batch of 32 |
| Full-catalogue HR@K reported | Sampled-100 only | Both, not clearly labelled | Both, each labelled "full" vs "sampled-100" |
| SASRec comparison on same split | Comparing to paper's number | SASRec on different split | SASRec on identical split, same protocol, same seed sweep |
| Few-shot ablation (TallRec) | None | 2 points on curve | 4+ points, curve vs SASRec as a function of training-set size |
| Prompt sensitivity (TallRec) | One prompt | 2 paraphrases | 3+ paraphrases, variance reported |
| Latency measured | Not measured | p50 only | p50 + p99 of all three models, cost estimate in $/1k reqs |
| Both P5 and TallRec implemented | One only | One + a sketch of the other | Both, trained on the same split, compared head-to-head |
| Writeup: when to choose each | "LLMs are better" | Lists pros/cons | Table keyed on data size, QPS, cold-start share, title richness |

A reference-quality submission scores **≥ 14/20** with no zero
rows. Hitting the papers' absolute numbers to the decimal is
NOT a requirement — the relative ordering (LLM wins few-shot,
SASRec catches up in full data, LLM pays latency), and the
methodological fidelity, are what is graded.

## 5. Common mistakes

- **Prompt paraphrasing.** "Would the user like this item?
  Reply Yes or No." vs the paper's "Given the user's historical
  interactions, please determine..." sounds equivalent and is
  not. Prompts are hyperparameters.
- **Loss on the whole prompt.** `labels = input_ids` on a causal
  LM trains the model to repeat the instruction. Training loss
  is tiny, test HR is random. Mask the prompt with -100.
- **Reporting sampled-100 HR as if it were full-catalogue.**
  Sampled-100 Metrics are 2–4x higher. Papers in this area are
  mixed on the protocol; always label what you ran.
- **Evaluating LLMs with "GPT as judge".** This exercise is not
  about LLM-as-judge. Use HR@K / NDCG@K on held-out items.
- **Running TallRec on items whose titles are not in English.**
  The underlying LLM understands English titles. Non-English
  Amazon items (there are a few even in the English Beauty
  split) silently degrade.
- **No SASRec comparison on the same split.** The claim "LLM
  recsys works" is meaningless without the non-LLM baseline.
  The comparison is the exercise.
- **Treating LoRA rank like learning rate.** `r=8` is the
  paper's number and is almost always the right default.
  Setting `r=64` does not help on these datasets — it burns VRAM.
- **Ignoring latency.** A 7B-param model at 1 req/sec/GPU is
  not a recommender system in any production sense. The
  latency measurement exists to motivate exercise-05.
- **Over-reading few-shot numbers.** TallRec's "64 examples
  beats SASRec" is a strong claim and the paper's headline. It
  is a **few-shot** claim — in the full-data regime SASRec is
  typically competitive. Do not generalise beyond what you
  measured.
- **Mixing MovieLens titles into Amazon experiments.** The
  binarisation rule differs; the context lengths differ; the
  title-richness differs. Don't cross-contaminate.
- **Item-ID prompts ("item_42") without pretraining them.**
  P5 jointly pretrains on all tasks so the model learns what
  `item_42` means in its vocabulary. Dropping the pretraining
  step and fine-tuning only on the sequential task with
  `item_X` strings makes the IDs opaque to T5 and tanks HR.
  Either pretrain on multi-task prompts or switch to title-
  only representation.

## 6. References

- **Geng, S., Liu, S., Fu, Z., Ge, Y., Zhang, Y.**
  "Recommendation as Language Processing (RLP): A Unified
  Pretrain, Personalized Prompt and Predict Paradigm (P5)."
  RecSys 2022. <https://arxiv.org/abs/2203.13366>
- **Bao, K., Zhang, J., Zhang, Y., Wang, W., Feng, F., He, X.**
  "TALLRec: An Effective and Efficient Tuning Framework to
  Align Large Language Model with Recommendation." RecSys 2023.
  <https://arxiv.org/abs/2305.00447>
- **Raffel, C., et al.** "Exploring the Limits of Transfer
  Learning with a Unified Text-to-Text Transformer." JMLR 2020.
  The T5 architecture P5 uses.
  <https://arxiv.org/abs/1910.10683>
- **Touvron, H., Lavril, T., Izacard, G., Martinet, X.,
  Lachaux, M.-A., Lacroix, T., Rozière, B., Goyal, N.,
  Hambro, E., Azhar, F., Rodriguez, A., Joulin, A., Grave, E.,
  Lample, G.** "LLaMA: Open and Efficient Foundation Language
  Models." 2023. <https://arxiv.org/abs/2302.13971>
- **Touvron, H., Martin, L., et al.** "Llama 2: Open Foundation
  and Fine-Tuned Chat Models." 2023. The released base used by
  reproductions post-TallRec. <https://arxiv.org/abs/2307.09288>
- **Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y.,
  Wang, S., Wang, L., Chen, W.** "LoRA: Low-Rank Adaptation of
  Large Language Models." ICLR 2022. The adaptation method
  TallRec relies on. <https://arxiv.org/abs/2106.09685>
- **Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L.**
  "QLoRA: Efficient Finetuning of Quantized LLMs." NeurIPS
  2023. The 4-bit base + LoRA stack used for laptop-scale
  reproductions. <https://arxiv.org/abs/2305.14314>
- **Kang, W.-C., McAuley, J.** "Self-Attentive Sequential
  Recommendation." ICDM 2018. The SASRec baseline.
  <https://arxiv.org/abs/1808.09781>
- **Zhang, J., Xie, R., Hou, Y., Zhao, W. X., Lin, L., Wen,
  J.-R.** "Recommendation as Instruction Following: A Large
  Language Model Empowered Recommendation Approach." 2023. A
  concurrent LLM-as-ranker paper useful for cross-reading.
  <https://arxiv.org/abs/2305.07001>
- **Dai, S., Shao, N., Zhao, H., Yu, W., Si, Z., Xu, C., Sun,
  Z., Zhang, X., Xu, J.** "Uncovering ChatGPT's Capabilities
  in Recommender Systems." RecSys 2023. Evidence that
  off-the-shelf LLM prompting is a weaker baseline than
  instruction tuning — worth citing when contrasting TallRec
  against zero-shot GPT. <https://arxiv.org/abs/2305.02182>
- **OWASP Machine Learning Security Top 10.** ML01 (Input
  Manipulation) and ML09 (Output Integrity) apply: a free-text
  item title fed into the LLM prompt is an injection surface;
  adversarial titles can steer the yes/no probability.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** "LLM Prompt Injection" (AML.T0051) and
  "LLM Meta Prompt Extraction" are directly applicable — the
  item title is the primary injection vector in a prompt-based
  recsys. <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework.** Measure function —
  measurable trustworthy metrics should include an adversarial-
  title evaluation slice on top of the standard HR@K; the
  Manage function captures the latency/cost budget decision
  that drives exercise-05.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- Mod-106 [exercise-03 — SASRec](../../mod-106-sequential-and-session-recsys/exercise-03-sasrec-self-attentive-sequential-recsys/SOLUTION.md) —
  non-LLM baseline for identical leave-one-out comparison.
- Mod-109 [exercise-05 — hybrid pipeline](../exercise-05-hybrid-llm-feature-plus-classical-ranker-pipeline/SOLUTION.md) —
  where the "LLM is slow" problem gets solved operationally.
