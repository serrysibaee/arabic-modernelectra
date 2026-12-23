# AraEdge: compact Arabic encoders trained with ModernELECTRA

Pre-training code for **compact Arabic text encoders**. They use the *ModernELECTRA* recipe, [Shtopko et al., 2026](https://arxiv.org/abs/2611.31495), and are trained on [AraMix](https://huggingface.co/datasets/AdaMLLab/AraMix) with the [FlashDeBERTa](https://github.com/Knowledgator/FlashDeBERTa) kernels.

ModernELECTRA has two parts:
- **Replaced-token detection (RTD).** This is the objective of ELECTRA and DeBERTaV3, and it gives strong classification.
- **Boundary-window reconstruction.** This auxiliary loss makes every final-layer state encode its neighbourhood, which fixes RTD's well-known weakness as an embedding backbone.

The original paper's training framework is not public. This repository is an independent, from-scratch implementation of the recipe as the paper describes it.

> Status: **v0.2, pre-training and evaluation pipelines**. The pre-training pipeline has been tested end to end on a small AraMix sample, both on CPU and with the transformers eager backend, and has trained AraEdge-M on AraMix-HQ. The FlashDeBERTa (Triton) path is checked on the server by `tests/test_model.py::test_flash_matches_hf`. The evaluation code (fine-tuning suite, NER, MTEB-Arabic) is tested on CPU with a tiny model; see [Evaluation](#evaluation).

## The recipe

| | AraEdge-M (main) | AraEdge-S (ablations) |
|---|---|---|
| Discriminator | 16 layers × 384, 6 heads, FFN 1536 (~28M non-embedding) | 8 layers × 384 (~14M) |
| Generator (frozen) | 8 layers, MLM pre-trained first | 4 layers |
| Token embedding | factorized: 128-d table + projection; **64k Arabic SentencePiece vocabulary** | same |
| Attention | DeBERTa-v2 disentangled (c2p + p2c), 512 log buckets, no absolute positions | same |
| Corruption | masking p = 0.3 (80/10/10); generator samples at temperature T(s) = 1.5 − 0.1·ln(1 + s/s₀), falling to 0.9 | same |
| Loss | **L = BCE_RTD + 0.003 · CE_window** | sweep over λ, widths and the combine rule |
| Window task | for every token, a window of width 3–12 that strictly contains it; reconstruct the clean token from **LN((1−α)·h_l + α·h_r)** → FFN → frozen generator LM transform → the discriminator's token table | |
| Optimiser | StableAdamW (0.9, 0.98), ε = 1e-6, weight decay 0.01, no clipping, WSD schedule with 1−√ decay, peak LR 6e-4 | |
| Length | Phase 1 at 512 tokens, then Phase 2 decay mix up to 8192 tokens (generator uses block-diagonal 512-token attention) | 512 only |

Every batch is **packed**: there is no padding, and `cu_seqlens` marks the sequence boundaries. Each micro-batch holds a fixed real-token budget per GPU.

## Layout

```
src/araedge/
  modeling.py     Encoder (flash | hf backend), Generator, Discriminator, save/load
  objectives.py   MLMObjective (generator), ElectraObjective (RTD + window), fixed-T diagnostic
  window.py       closed-form window sampler, boundary states, chunked + checkpointed cross-entropy
  corruption.py   80/10/10 masking, Gumbel sampling, temperature curriculum
  data.py         uint16 token stores, row index (overflow cascade), packed token-budget batches, exact resume
  optim.py        StableAdamW (torch-optimi) param groups, WSD schedule
  train.py        DDP training entry point (generator or discriminator), checkpoint/resume, logging
  hf_tokenizer.py Hugging Face fast tokenizer that keeps SentencePiece byte fallback (checked against SentencePiece)
  evaluation/     tasks (registry + loading), metrics, finetune (LR sweep + seeds), embedding (mMARCO-ar + MTEB)
scripts/          setup_server.sh, download_data.py, train_tokenizer.py, tokenize_corpus.py, build_rows.py,
                  bench_throughput.sh, run_hq.sh (5-10B on AraMix-HQ), run_pipeline.sh (full AraMix run),
                  run_ablation.sh, export_hf.py, run_eval.sh, eval_finetune.py, eval_embed.py, eval_report.py
configs/          base.yaml + gen_m / disc_m_phase1 / disc_m_phase2 / gen_s / disc_s / smoke, hq/*.yaml, data/*.yaml,
                  eval/tasks.yaml (downstream tasks), eval/models.yaml (models and baselines)
tests/            window sampler (vs brute force), corruption, data/resume, packed≡padded, flash≡hf (GPU), evaluation
```

## Small-budget run on AraMix-HQ (5–10B tokens) — recommended first run

[AraMix-HQ](https://huggingface.co/datasets/AdaMLLab/AraMix-HQ) is the quality-filtered part of AraMix (mmBERT
classifier, the top ~30% of AraMix-MinHash). In its authors' Arabic FineTasks runs it beats AraMix-Matched,
FineWeb2-HQ and ArabicWeb24 at 5–10B training tokens. The mix used here:

| Part | Source | Download |
|---|---|---|
| Generator + Phase 1 (512 tokens) | AraMix-HQ, a *stepped* shard slice (`0:179:4` for 10B, `0:179:8` for 5B), because the shards are sorted by source | 25 GB / 13 GB |
| Phase 1, optional (`WIKI=1`, default) | Arabic Wikipedia 20231101 (articles ≥ 300 characters) | 1.3 GB |
| Phase 2 long rows (≤ 8192 tokens) | [FinePDFs-Edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) Arabic: 172k long educational PDFs | 7.6 GB |
| Phase 2 short rows (~20% of tokens) | AraMix-HQ shards 1, 61, 121, held out from Phase 1 | 1.6 GB |

`BUDGET` counts discriminator tokens: Phase 1 gets 90% and Phase 2 gets 10%, and the generator gets another
20% on top. Each stage's step count follows from `train.tokens`, so changing the batch size or the number of
GPUs keeps the token budget.

```bash
git clone https://github.com/serrysibaee/arabic-modernelectra && cd arabic-modernelectra
CUDA_WHL=cu124 bash scripts/setup_server.sh      # ./.venv with torch, flashdeberta, ...; runs the tests incl. flash≡hf
export HF_TOKEN=hf_...                           # optional, avoids download rate limits

bash scripts/run_hq.sh preflight                 # GPUs, disk, RAM, plan + dry-run of the downloads
bash scripts/bench_throughput.sh                 # speed test on synthetic data (optional)

tmux new -s araedge
BUDGET=10 bash scripts/run_hq.sh all             # data -> gen -> phase1 -> phase2 -> export/AraEdge-M-HQ
# or one stage at a time: BUDGET=10 bash scripts/run_hq.sh {data|gen|phase1|phase2|export}
```

- **Re-running resumes.** Downloads, tokenized shards and training checkpoints are all picked up again.
  Logs go to `logs/hq_<stage>.log` and `runs/hq/<stage>/log.jsonl`. The jsonl log includes `tok_per_s` and the
  peak GPU memory `mem_GB`.
- **Disk and RAM.** Peak disk is about 90 GB for `BUDGET=10` and about 60 GB for `BUDGET=5`. You can delete
  `data/raw/` after the `data` stage. 64 GB of RAM is enough.
- **Epoch report.** At the end, the `data` stage prints how many epochs each phase will read. If Phase 1 would
  repeat data, it tells you how to take more shards.
- **Which GPUs.** Every script uses `DEFAULT_GPUS` from `scripts/server.env`, which is **GPU 2** on our server.
  For one command, override it, e.g. `CUDA_VISIBLE_DEVICES=2,3 bash scripts/run_hq.sh all`; `DEFAULT_GPUS=auto`
  takes all idle GPUs. A training stage stops at once if a chosen GPU is already used by another process.
  Tokens per step stay at 1.28M for any GPU count (`grad_accum` is derived), so 1, 2 or 8 GPUs train the same
  model; more GPUs only finish sooner. Keep the same GPUs when resuming a stage.
- **Out of GPU memory.** Re-run the stage with `MICRO_TOKENS=80000`. `grad_accum` doubles automatically, so
  tokens per step and the token budget stay the same.
- **Ablations on the same data.** Run `DATA=hq bash scripts/run_ablation.sh`.

**Measured speed on one A100-80GB** (`scripts/bench_throughput.sh`, FlashDeBERTa, bf16) and the resulting
training time on one GPU:

| Stage | Tokens/s | Peak memory | BUDGET=10 | BUDGET=5 |
|---|---|---|---|---|
| Generator 8L, 512 tokens | ~205k | 27 GB | 2B tokens, ~2.7 h | ~1.4 h |
| Phase 1, discriminator 16L, 512 tokens | ~78.5k | 48 GB | 9B tokens, ~32 h | ~16 h |
| Phase 2, rows up to 8192 tokens | ~26k | ~58 GB | 1B tokens, ~11 h | ~5.5 h |
| **Total** (plus ~2–3 h for the `data` stage) | | | **~46 h** | **~23 h** |

Two GPUs take about half as long. The Phase-2 figure was measured on synthetic rows of 1,000–8,190 tokens,
so real Phase-2 rows, which are mostly close to 8k, may be somewhat slower.

## Running on the server (2× A100 80GB) — full AraMix run

```bash
git clone https://github.com/serrysibaee/arabic-modernelectra && cd arabic-modernelectra
CUDA_WHL=cu124 bash scripts/setup_server.sh      # venv, torch, flashdeberta, runs all tests incl. flash≡hf
source .venv/bin/activate

bash scripts/bench_throughput.sh                 # week-1 speed test on synthetic data (no dataset needed)

bash scripts/run_pipeline.sh data                # AraMix download, tokenizer, tokenization, row indices (~300 GB disk)
bash scripts/run_pipeline.sh gen                 # generator, ~10B tokens
bash scripts/run_ablation.sh                     # optional: controlled ablation grid on AraEdge-S
bash scripts/run_pipeline.sh phase1              # discriminator Phase 1, ~50B tokens
bash scripts/run_pipeline.sh phase2              # long-context decay
bash scripts/run_pipeline.sh export              # -> export/AraEdge-M (transformers / flashdeberta compatible)
```

**Running stages.**
- Run long stages inside `tmux`.
- Re-running a command **resumes** from the latest checkpoint, including the exact data position.
- Override any setting from the command line, for example: `bash scripts/run_pipeline.sh phase1 --set train.steps=30000 --set wandb.project=araedge`.

**Tokens per optimiser step.** This equals GPUs × `grad_accum` × `micro_batch_tokens`, which is 2 × 4 × 160k ≈ 1.28M by default.

**Setting `train.steps` after the speed test.** If the benchmark gives *R* tokens per second, a run of *N* tokens takes *N / R* seconds. The temperature curriculum scales itself to `train.steps` (`s0: auto`), so changing the step count needs nothing else.

**Local smoke test (CPU or a small GPU, no dataset):**

```bash
pip install -e ".[hf,dev]" && pytest -q tests
python -m araedge.train --config configs/smoke.yaml --set out_dir=runs/smoke_gen
python -m araedge.train --config configs/smoke.yaml --set mode=discriminator --set out_dir=runs/smoke_disc
```

## Ablations (the paper's missing study)

`scripts/run_ablation.sh` trains AraEdge-S several times. Every run uses the same data, generator, step count and seed, and changes one of:

- **λ ∈ {0, 0.001, 0.003, 0.01, 0.03}.** λ = 0 is pure RTD. In that case the window head is still trained, but as a *probe* on detached states, so it measures how much neighbourhood content RTD keeps without changing the encoder.
- **Window widths:** [3, 12] vs. [3, 6] vs. a fixed width of 8.
- **Boundary combination:** interpolation vs. concatenation.

Each run then goes through the same downstream evaluation to trace the classification-vs-embedding trade-off.

## Evaluation

Every model goes through the same protocol, and all datasets are public, ungated parquet on the Hugging Face Hub, pinned
to a commit. Install the extra dependencies once (`bash scripts/setup_server.sh` does it):
`pip install -e ".[flash,hf,dev,data,eval]"`.

```bash
CUDA_VISIBLE_DEVICES=3 bash scripts/run_eval.sh export      # re-export AraEdge-M-HQ (tokenizer fix) + finished ablation runs
CUDA_VISIBLE_DEVICES=3 bash scripts/run_eval.sh finetune    # fine-tuning suite, model set `main`
CUDA_VISIBLE_DEVICES=4 bash scripts/run_eval.sh embed       # mMARCO-ar contrastive pass + MTEB-Arabic (another GPU)
CUDA_VISIBLE_DEVICES=4 bash scripts/run_eval.sh raw         # MTEB-Arabic on the mean-pooled pre-trained encoders
CUDA_VISIBLE_DEVICES=5 bash scripts/run_eval.sh ablation    # quick suite + raw/contrastive MTEB for export/ablation/*
bash scripts/run_eval.sh report                             # -> results/report.md (+ CSV files)
```

Everything resumes: finished runs, contrastive models and MTEB tasks are skipped on re-run, so an interrupted stage is
re-run with the same command. A model set (`main`, `ours`, `small`, `ablation`), model names, paths or Hub ids can follow
the stage, e.g. `bash scripts/run_eval.sh finetune AraEdge-M-HQ,AraBERTv02`. Downloads go to the Hugging Face cache
(about 15 GB for the baselines, datasets and mMARCO-ar); set `HF_HOME=/data/...` if the home disk is small.

**Fine-tuning suite** (`configs/eval/tasks.yaml`, ORCA/ALUE-style, 13 tasks):

| Group | Tasks (metric) |
|---|---|
| NLI / stance | XNLI-ar (acc), ArEntail (acc), ANS stance (macro-F1) |
| Sentence classification | ANS claim, ArSarcasm-v2 sarcasm (F1 of the sarcastic class), sentiment (F1-PN), dialect, OSACT4 offensive and hate speech, LABR ratings (macro-F1); SemEval-2018 E-c emotions (Jaccard, multi-label) |
| NER | ANERCorp (CAMeL split), WikiANN-ar (entity micro-F1, conlleval rules) |

- **Protocol:** LR sweep {2e-5, 5e-5, 1e-4, 2e-4} at seed 0. The best dev epoch picks the LR, and 2 more seeds are run
  at that LR. The report gives the test score of each run's best dev epoch, as mean ± std over the 3 seeds.
- **Training:** each model's standard Hugging Face head; AdamW, 10% warm-up then linear decay, bf16, batch 32.
- **Data:** tasks without a dev split hold out 10% of train (stratified, fixed seed). For NER, the first sub-token of
  each word carries its tag, and long sentences are split at word boundaries so every word is scored.
- **Sizes:** the `quick` suite (5 tasks) is meant for the ablation grid. `--max-train`, `--epochs`, `LRS` and `SEEDS`
  shrink a run for a first look.
- **ORCA:** the ORCA benchmark itself needs a manual access request and a loading script that datasets 5 no longer
  runs. Once you have its files, add them as `path:` tasks.

**Embeddings** (`src/araedge/evaluation/embedding.py`) follow the plan's backbone protocol:

- **Contrastive pass:** one pass over 500k (query, positive, BM25-negative) triples of Arabic mMARCO. The loss is InfoNCE
  with in-batch and hard negatives, using mean pooling, temperature 0.05, batch 128, LR 5e-5, 64/256-token queries and
  passages. The settings are the same for every model.
- **MTEB:** after the pass, ~23 Arabic text tasks of MTEB (`mteb` 2.x): STS, pair classification, classification,
  reranking and retrieval. Multilingual tasks are cut to their Arabic-only subsets.
- **`raw` mode:** the same MTEB tasks on the un-tuned, mean-pooled encoder. This probes what pre-training alone puts in
  the final-layer states, which is where the window loss should matter most.
- **Long context:** `--mteb long` adds MLDR-ar long-document retrieval, run with `--max-seq-length 8192` for AraEdge.

**Tokenizer fix:** `transformers`' DeBERTa-v2 converter drops SentencePiece byte fallback, so its fast tokenizer maps
emoji and rare characters to `[UNK]`. Pre-training saw them as byte tokens. `export_hf.py` now writes a fast tokenizer
that keeps byte fallback and checks it token-for-token against SentencePiece. Re-export older models with
`bash scripts/run_eval.sh export`.

## Data

| Phase | Source | Rows |
|---|---|---|
| 1 | AraMix `matched` (47.9M docs, cross-source agreement), shards 0–47 | ≤ 512 tokens |
| 2 | long documents (≥ 6000 characters) from AraMix `minhash_deduped`, plus unseen `matched` shards 48–49 | ≤ 8192 tokens |
| ablation | AraMix `matched`, shards 0–5 (or the AraMix-HQ Phase-1 rows with `DATA=hq`) | ≤ 512 tokens |
| HQ run | see "Small-budget run on AraMix-HQ" above (`configs/data/hq_phase*.yaml`) | ≤ 512 / ≤ 8192 |

**How rows are built.**
- Documents longer than a row are split into full chunks. A final partial chunk is kept only if it is at least half a row.
- `build_rows.py` prints each source's share of tokens. Tune each source's `fraction` in `configs/data/phase2.yaml` so that short rows make up about 20% of the Phase-2 tokens.

**Licensing.** AraMix is distributed under its sources' licenses. This repository contains only code.

## References

- Shtopko, Stepanov, Vodianytskyi, Lukashov. *ModernELECTRA: Replaced-Token Detection with Boundary-Window Reconstruction for Compact Encoders that Classify and Embed.* arXiv:2611.31495, 2026.
- Knowledgator. *FlashDeBERTa.* https://github.com/Knowledgator/FlashDeBERTa (Apache-2.0).
- Alrashed and Orabona. *Mix, MinHash, and Match: Cross-Source Agreement for Multilingual Pretraining Datasets.* arXiv:2512.18834, 2025 (AraMix).
- Clark et al. *ELECTRA*, ICLR 2020. He et al. *DeBERTaV3*, ICLR 2023. Dong et al. *Fast-ELECTRA*, 2024. Wortsman et al. *StableAdamW*, 2023.

## License

Apache-2.0
