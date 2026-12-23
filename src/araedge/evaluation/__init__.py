"""Downstream evaluation of AraEdge and baseline encoders.

tasks        task definitions (configs/eval/tasks.yaml) -> examples in one common format
metrics      accuracy / macro-F1 / Jaccard / correlations / entity F1
finetune     fine-tuning of any Hugging Face encoder on one task (LR sweep, best dev epoch, seeds)
embedding    contrastive fine-tuning on Arabic mMARCO and MTEB evaluation of sentence embeddings
"""
