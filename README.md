---
title: RAG Retrieval Optimization
sdk: gradio
app_file: app.py
---

# RAG Retrieval Optimization

Academic research project on scientific document retrieval.

## Methods

- BM25
- Dense Retrieval
- Fixed Hybrid (RRF)
- Adaptive Hybrid Retrieval

The research experiments also evaluate cross-encoder
re-ranking and pseudo-relevance feedback.

## Datasets

- SciFact
- NFCorpus

## Evaluation

- Recall@5
- MRR@10
- nDCG@10
- Wilcoxon statistical tests
- Ablation study

## Installation

```bash
pip install -r requirements.txt
python app.py
```

The first launch requires internet access to download
the dataset and embedding model.

## Scope

This application demonstrates the retrieval component
of RAG, not end-to-end answer generation.
