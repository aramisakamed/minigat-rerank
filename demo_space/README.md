---
title: MiniGAT-Rerank Interactive Demo
emoji: ⚡
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: "5.23.0"
app_file: app.py
pinned: false
license: apache-2.0
short_description: 1.1MB ONNX graph-aware reranker with abstention gate (<3ms CPU)
---

# MiniGAT-Rerank Interactive Demo

Live pure-CPU ONNX demo (zero PyTorch, zero `transformers`) comparing **BM25**, **MiniGAT-Rerank Ultra-Light (`1.12 MB`)**, and **MiniGAT-Rerank Hybrid (`23.1 MB`)** on multi-hop, temporal/deprecated, and out-of-domain abstention scenarios.

- **GitHub:** https://github.com/aramisakamed/minigat-rerank
- **Model Weights:** https://huggingface.co/aramiskessler/minigat-rerank-v0.1.0
- **PyPI:** https://pypi.org/project/minigat-rerank/
