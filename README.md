# AraEdge: compact Arabic encoders trained with ModernELECTRA

Pre-training code for **compact Arabic text encoders**. They use the *ModernELECTRA* recipe, [Shtopko et al., 2026](https://arxiv.org/abs/2611.31495), and are trained on [AraMix](https://huggingface.co/datasets/AdaMLLab/AraMix) with the [FlashDeBERTa](https://github.com/Knowledgator/FlashDeBERTa) kernels.

ModernELECTRA has two parts:
- **Replaced-token detection (RTD).** This is the objective of ELECTRA and DeBERTaV3, and it gives strong classification.
- **Boundary-window reconstruction.** This auxiliary loss makes every final-layer state encode its neighbourhood, which fixes RTD's well-known weakness as an embedding backbone.

The original paper's training framework is not public. This repository is an independent, from-scratch implementation of the recipe as the paper describes it.

> Status: **v0.1, pre-training pipeline**. The pipeline has been tested end to end on a small AraMix sample, both on CPU and with the transformers eager backend. The FlashDeBERTa (Triton) path is checked on the server by `tests/test_model.py::test_flash_matches_hf`. Evaluation code (ORCA/ALUE, NER, MTEB-Arabic) will come next.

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
scripts/          setup_server.sh, download_aramix.py, train_tokenizer.py, tokenize_corpus.py, build_rows.py,
                  bench_throughput.sh, run_pipeline.sh, run_ablation.sh, export_hf.py
configs/          base.yaml + gen_m / disc_m_phase1 / disc_m_phase2 / gen_s / disc_s / smoke, data/*.yaml
tests/            window sampler (vs brute force), corruption, data/resume, packed≡padded, flash≡hf (GPU)
```

## Running on the server (2× A100 80GB)

```bash
git clone https://github.com/serrysibaee/arabic-modernelectra && cd arabic-modernelectra
CUDA_WHL=cu124 bash scripts/setup_server.sh      # venv, torch, flashdeberta, runs all tests incl. flash≡hf
source .venv/bin/activate

NGPU=2 bash scripts/bench_throughput.sh          # week-1 speed test on synthetic data (no dataset needed)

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

## Data

| Phase | Source | Rows |
|---|---|---|
| 1 | AraMix `matched` (47.9M docs, cross-source agreement), shards 0–47 | ≤ 512 tokens |
| 2 | long documents (≥ 6000 characters) from AraMix `minhash_deduped`, plus unseen `matched` shards 48–49 | ≤ 8192 tokens |
| ablation | AraMix `matched`, shards 0–5 | ≤ 512 tokens |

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
