"""Blind-to-labels converters for public multi-hop benchmarks (HotpotQA, MuSiQue, MultiHop-RAG).

CRITICAL SCIENTIFIC INVARIANT:
Graph edges are built exclusively from observable text, titles, entities, and publication
timestamps — NEVER from `supporting_facts` or gold labels — guaranteeing zero structural leakage.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from datetime import datetime
from typing import Any

from minigat_rerank.schema import (
    SLICE_MULTI_HOP,
    SLICE_SINGLE_HOP,
    SLICE_TEMPORAL_CONTRADICTION,
    SLICE_UNANSWERABLE,
    EdgeRecord,
    NodeRecord,
    SubgraphSample,
)

PROPER_NOUN_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9\-]{2,}(?:\s+[A-Z][a-zA-Z0-9\-]{2,}){0,3})\b")
YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-2]\d)\b")
COMMON_CAPS = frozenset(
    {
        "The",
        "This",
        "That",
        "These",
        "Those",
        "When",
        "Where",
        "Which",
        "While",
        "After",
        "Before",
        "During",
        "Between",
        "However",
        "Although",
        "Because",
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    }
)


def extract_entities(text: str, title: str = "", max_entities: int = 12) -> list[str]:
    """Deterministic capitalized-phrase entity extractor (zero external NLP models)."""
    found: list[str] = []
    seen: set[str] = set()
    if title.strip():
        clean_title = title.strip()
        seen.add(clean_title.lower())
        found.append(clean_title)

    for match in PROPER_NOUN_RE.finditer(text):
        span = match.group(0).strip()
        if span in COMMON_CAPS or len(span) < 3:
            continue
        key = span.lower()
        if key not in seen:
            seen.add(key)
            found.append(span)
            if len(found) >= max_entities:
                break
    return found


def parse_timestamp(raw_ts: Any) -> float:
    if raw_ts is None:
        return 0.0
    if isinstance(raw_ts, (int, float)):
        return float(raw_ts)
    s = str(raw_ts).strip()
    if not s:
        return 0.0
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s[:25], fmt).timestamp()
        except ValueError:
            continue
    years = YEAR_RE.findall(s)
    if years:
        return datetime(int(years[-1]), 6, 1).timestamp()
    return 0.0


def build_blind_document_graph(
    nodes: list[NodeRecord],
    temporal_mode: bool = False,
) -> list[EdgeRecord]:
    """Construct graph edges purely from observable titles, entities, and timestamps."""
    edges: list[EdgeRecord] = []
    n = len(nodes)
    if n <= 1:
        return edges

    lower_texts = [node.text.lower() for node in nodes]
    lower_titles = [node.title.strip().lower() for node in nodes]

    # 1. Explicit title-mention directed edges (A mentions B's title -> A depende_de B)
    for i in range(n):
        text_i = lower_texts[i]
        for j in range(n):
            if i == j:
                continue
            title_j = lower_titles[j]
            if len(title_j) >= 4 and title_j in text_i:
                edges.append(
                    EdgeRecord(
                        src=nodes[i].node_id,
                        dst=nodes[j].node_id,
                        rel_type="depende_de",
                        edge_weight=1.2,
                        is_temporally_valid=True,
                        scope_match=True,
                        is_derived=False,
                    )
                )

    # 2. Shared rare entity co-occurrence edges (DF <= 4 inside candidate subgraph)
    ent_sets = [{e.lower() for e in node.entities if len(e) >= 3} for node in nodes]
    df: Counter[str] = Counter()
    for es in ent_sets:
        for e in es:
            df[e] += 1

    rare_ents = {e for e, c in df.items() if 2 <= c <= max(4, n // 3)}
    for i in range(n):
        ei = ent_sets[i] & rare_ents
        if not ei:
            continue
        for j in range(i + 1, n):
            shared = ei & ent_sets[j]
            if not shared:
                continue
            weight = min(2.0, 0.5 + 0.4 * len(shared))
            edges.append(
                EdgeRecord(
                    src=nodes[i].node_id,
                    dst=nodes[j].node_id,
                    rel_type="co_ocorre",
                    edge_weight=weight,
                    is_temporally_valid=True,
                    scope_match=True,
                    is_derived=True,
                )
            )
            # 3. Temporal precedence / superseding when timestamps exist
            if temporal_mode and nodes[i].timestamp > 0.0 and nodes[j].timestamp > 0.0:
                if abs(nodes[i].timestamp - nodes[j].timestamp) >= 86_400.0:
                    older, newer = (i, j) if nodes[i].timestamp < nodes[j].timestamp else (j, i)
                    edges.append(
                        EdgeRecord(
                            src=nodes[older].node_id,
                            dst=nodes[newer].node_id,
                            rel_type="precede",
                            edge_weight=min(1.5, weight),
                            is_temporally_valid=True,
                            scope_match=True,
                            is_derived=True,
                        )
                    )
                    if len(shared) >= 2:
                        edges.append(
                            EdgeRecord(
                                src=nodes[newer].node_id,
                                dst=nodes[older].node_id,
                                rel_type="substitui",
                                edge_weight=0.75,
                                is_temporally_valid=True,
                                scope_match=True,
                                is_derived=True,
                            )
                        )
    return edges


def _doc_hash(prefix: str, text: str) -> str:
    return f"{prefix}_{hashlib.sha1(text.strip().lower().encode('utf-8')).hexdigest()[:12]}"


def convert_hotpotqa_rows(
    rows: list[dict[str, Any]],
    split_tag: str,
    max_samples: int = 200,
) -> list[SubgraphSample]:
    """Convert HotpotQA distractor examples into SubgraphSample objects."""
    samples: list[SubgraphSample] = []
    for idx, row in enumerate(rows):
        if len(samples) >= max_samples:
            break
        q_id = str(row.get("id", f"hp_{split_tag}_{idx}"))
        question = str(row["question"]).strip()
        context = row["context"]
        titles = list(context["title"])
        sentences_list = list(context["sentences"])
        sf = row.get("supporting_facts", {})
        sf_titles = set(sf.get("title", []))

        nodes: list[NodeRecord] = []
        gold_ids: list[str] = []
        gold_hops: dict[str, int] = {}

        for p_idx, (title, sents) in enumerate(zip(titles, sentences_list)):
            text = " ".join(s.strip() for s in sents if s.strip())
            if not text:
                continue
            nid = f"hp_{q_id}_p{p_idx}"
            ents = extract_entities(text, title=title)
            nodes.append(
                NodeRecord(
                    node_id=nid,
                    title=title,
                    text=text,
                    domain="general",
                    entities=ents,
                    node_weight=1.0,
                    recency_decay=1.0,
                    source_doc_id=_doc_hash("hp", title),
                )
            )
            if title in sf_titles:
                gold_ids.append(nid)
                gold_hops[nid] = 1 if title.lower() in question.lower() else 2

        if not nodes or not gold_ids:
            continue

        edges = build_blind_document_graph(nodes, temporal_mode=False)
        q_ents = extract_entities(question)
        slice_type = SLICE_MULTI_HOP if len(gold_ids) >= 2 else SLICE_SINGLE_HOP

        samples.append(
            SubgraphSample(
                sample_id=f"hotpotqa_{split_tag}_{q_id}",
                source="hotpotqa",
                graph_id=f"hotpotqa_{q_id}",
                domain="general",
                slice_type=slice_type,
                query=question,
                query_entities=q_ents,
                query_domain="general",
                query_timestamp=0.0,
                nodes=nodes,
                edges=edges,
                gold_node_ids=gold_ids,
                gold_hop_map=gold_hops,
                is_answerable=True,
                metadata={"hotpot_type": row.get("type", ""), "level": row.get("level", "")},
            )
        )
    return samples


def convert_musique_rows(
    rows: list[dict[str, Any]],
    split_tag: str,
    max_samples: int = 200,
    unanswerable_cap_ratio: float = 0.35,
) -> list[SubgraphSample]:
    """Convert MuSiQue (2-4 hop answerable + unanswerable) rows into SubgraphSample objects."""
    samples: list[SubgraphSample] = []
    max_unans = int(max_samples * unanswerable_cap_ratio)
    max_ans = max_samples - max_unans
    n_ans = 0
    n_unans = 0

    for idx, row in enumerate(rows):
        if len(samples) >= max_samples:
            break
        is_ans = bool(row.get("answerable", True))
        if is_ans and n_ans >= max_ans:
            continue
        if not is_ans and n_unans >= max_unans:
            continue

        q_id = str(row.get("id", f"mq_{split_tag}_{idx}"))
        question = str(row["question"]).strip()
        paragraphs = row.get("paragraphs", [])
        if not paragraphs:
            continue

        nodes: list[NodeRecord] = []
        gold_ids: list[str] = []
        gold_hops: dict[str, int] = {}

        # Map decomposition order if available only for evaluation hop reporting (never for edges!)
        decomp_order: dict[int, int] = {}
        for hop_idx, step in enumerate(row.get("question_decomposition", [])):
            supp_idx = step.get("paragraph_support_idx")
            if supp_idx is not None:
                decomp_order[int(supp_idx)] = hop_idx

        for p_idx, para in enumerate(paragraphs):
            title = str(para.get("title", "")).strip()
            text = str(para.get("paragraph_text", "")).strip()
            if not text:
                continue
            nid = f"mq_{q_id}_p{p_idx}"
            ents = extract_entities(text, title=title)
            nodes.append(
                NodeRecord(
                    node_id=nid,
                    title=title,
                    text=text,
                    domain="general",
                    entities=ents,
                    node_weight=1.0,
                    recency_decay=1.0,
                    source_doc_id=_doc_hash("mq", f"{title}|{text[:120]}"),
                )
            )
            if is_ans and bool(para.get("is_supporting", False)):
                gold_ids.append(nid)
                gold_hops[nid] = decomp_order.get(p_idx, 2)

        if not nodes:
            continue
        if is_ans and not gold_ids:
            continue

        edges = build_blind_document_graph(nodes, temporal_mode=False)
        q_ents = extract_entities(question)
        slice_type = SLICE_MULTI_HOP if is_ans else SLICE_UNANSWERABLE

        samples.append(
            SubgraphSample(
                sample_id=f"musique_{split_tag}_{q_id}",
                source="musique",
                graph_id=f"musique_{q_id}",
                domain="general",
                slice_type=slice_type,
                query=question,
                query_entities=q_ents,
                query_domain="general",
                query_timestamp=0.0,
                nodes=nodes,
                edges=edges,
                gold_node_ids=gold_ids if is_ans else [],
                gold_hop_map=gold_hops if is_ans else {},
                is_answerable=is_ans,
            )
        )
        if is_ans:
            n_ans += 1
        else:
            n_unans += 1
    return samples


def convert_multihop_rag_rows(
    query_rows: list[dict[str, Any]],
    corpus_rows: list[dict[str, Any]],
    max_samples: int = 300,
    max_nodes_per_sample: int = 24,
) -> list[SubgraphSample]:
    """Convert MultiHop-RAG (temporal, comparison, inference, and null queries) into SubgraphSample."""
    from minigat_rerank.features import compute_bm25_scores

    corpus_texts: list[str] = []
    corpus_meta: list[dict[str, Any]] = []
    url_to_idx: dict[str, int] = {}

    for idx, doc in enumerate(corpus_rows):
        title = str(doc.get("title", "")).strip()
        body = str(doc.get("body", doc.get("text", ""))).strip()
        if not body:
            continue
        # Keep concise lead snippet (~1200 chars) for CPU cross-encoder parity
        snippet = body[:1200]
        url = str(doc.get("url", f"mhrag_doc_{idx}"))
        ts = parse_timestamp(doc.get("published_at", doc.get("publishedAt", "")))
        url_to_idx[url] = len(corpus_meta)
        corpus_texts.append(f"{title} {snippet}")
        corpus_meta.append(
            {
                "idx": len(corpus_meta),
                "url": url,
                "title": title,
                "text": snippet,
                "timestamp": ts,
                "category": str(doc.get("category", "news")).lower(),
            }
        )

    if not corpus_meta:
        return []

    samples: list[SubgraphSample] = []
    for q_idx, row in enumerate(query_rows):
        if len(samples) >= max_samples:
            break
        query = str(row.get("query", "")).strip()
        q_type = str(row.get("question_type", "")).strip().lower()
        ev_list = row.get("evidence_list", []) or []
        is_ans = q_type != "null_query" and len(ev_list) > 0

        # Retrieve top candidate corpus articles blindly via BM25
        _, bm25_norm = compute_bm25_scores(query, corpus_texts)
        top_indices = sorted(range(len(corpus_meta)), key=lambda i: float(bm25_norm[i]), reverse=True)[
            :max_nodes_per_sample
        ]
        selected_set = set(top_indices)

        # For evaluation benchmark fidelity on answerable queries, ensure evidence docs are present
        # if BM25 missed 1 hop (typical in multi-hop news chains), replacing the lowest-BM25 tail slot.
        gold_corpus_indices: list[int] = []
        for ev in ev_list:
            ev_url = str(ev.get("url", ""))
            if ev_url in url_to_idx:
                c_idx = url_to_idx[ev_url]
                gold_corpus_indices.append(c_idx)
                if c_idx not in selected_set:
                    if len(top_indices) >= max_nodes_per_sample:
                        removed = top_indices.pop()
                        selected_set.discard(removed)
                    top_indices.append(c_idx)
                    selected_set.add(c_idx)

        if is_ans and not gold_corpus_indices:
            continue

        max_ts = max((corpus_meta[i]["timestamp"] for i in top_indices), default=0.0)
        nodes: list[NodeRecord] = []
        gold_ids: list[str] = []
        gold_hops: dict[str, int] = {}
        gold_set = set(gold_corpus_indices)

        for local_i, c_idx in enumerate(top_indices):
            meta = corpus_meta[c_idx]
            nid = f"mhrag_q{q_idx}_n{local_i}"
            ts = float(meta["timestamp"])
            recency = 1.0
            if max_ts > 0.0 and ts > 0.0:
                age_days = max(0.0, (max_ts - ts) / 86_400.0)
                recency = float(2.718281828 ** (-age_days / 120.0))
            nodes.append(
                NodeRecord(
                    node_id=nid,
                    title=meta["title"],
                    text=meta["text"],
                    domain="news",
                    entities=extract_entities(meta["text"], title=meta["title"]),
                    node_weight=1.0,
                    timestamp=ts,
                    recency_decay=recency,
                    source_doc_id=_doc_hash("mhrag", meta["url"]),
                )
            )
            if c_idx in gold_set:
                gold_ids.append(nid)
                gold_hops[nid] = 1 if local_i < 3 else 2

        edges = build_blind_document_graph(nodes, temporal_mode=True)
        if not is_ans:
            slice_type = SLICE_UNANSWERABLE
        elif "temporal" in q_type:
            slice_type = SLICE_TEMPORAL_CONTRADICTION
        else:
            slice_type = SLICE_MULTI_HOP

        samples.append(
            SubgraphSample(
                sample_id=f"multihop_rag_q{q_idx:04d}",
                source="multihop_rag",
                graph_id=f"multihop_rag_q{q_idx:04d}",
                domain="news",
                slice_type=slice_type,
                query=query,
                query_entities=extract_entities(query),
                query_domain="news",
                query_timestamp=max_ts,
                nodes=nodes,
                edges=edges,
                gold_node_ids=gold_ids if is_ans else [],
                gold_hop_map=gold_hops if is_ans else {},
                is_answerable=is_ans,
                metadata={"question_type": q_type},
            )
        )
    return samples


def load_public_benchmarks_from_hf(
    hotpotqa_max_train: int = 600,
    hotpotqa_max_val: int = 150,
    hotpotqa_max_test: int = 150,
    musique_max_train: int = 600,
    musique_max_val: int = 150,
    musique_max_test: int = 150,
    multihop_rag_max_val: int = 120,
    multihop_rag_max_test: int = 180,
) -> dict[str, list[SubgraphSample]]:
    """Download and convert HotpotQA, MuSiQue, and MultiHop-RAG into strictly isolated splits."""
    from datasets import load_dataset

    splits: dict[str, list[SubgraphSample]] = {"train": [], "val": [], "test": []}

    # 1. HotpotQA (distractor): train from HF train; val/test from disjoint halves of HF validation
    hp_train_ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"train[:{hotpotqa_max_train * 2}]")
    hp_val_ds = load_dataset(
        "hotpotqa/hotpot_qa",
        "distractor",
        split=f"validation[:{(hotpotqa_max_val + hotpotqa_max_test) * 2}]",
    )
    hp_train = convert_hotpotqa_rows(list(hp_train_ds), "train", max_samples=hotpotqa_max_train)
    hp_val_all = convert_hotpotqa_rows(list(hp_val_ds), "valtest", max_samples=hotpotqa_max_val + hotpotqa_max_test)
    splits["train"].extend(hp_train)
    splits["val"].extend(hp_val_all[:hotpotqa_max_val])
    splits["test"].extend(hp_val_all[hotpotqa_max_val : hotpotqa_max_val + hotpotqa_max_test])

    # 2. MuSiQue (try canonical HF mirrors)
    mq_loaded = False
    for repo_id in ("dgslibisey/MuSiQue", "bdsaglam/musique"):
        try:
            mq_train_ds = load_dataset(repo_id, split=f"train[:{musique_max_train * 3}]")
            mq_val_ds = load_dataset(repo_id, split=f"validation[:{(musique_max_val + musique_max_test) * 3}]")
            mq_train = convert_musique_rows(list(mq_train_ds), "train", max_samples=musique_max_train)
            mq_val_all = convert_musique_rows(
                list(mq_val_ds), "valtest", max_samples=musique_max_val + musique_max_test
            )
            splits["train"].extend(mq_train)
            splits["val"].extend(mq_val_all[:musique_max_val])
            splits["test"].extend(mq_val_all[musique_max_val : musique_max_val + musique_max_test])
            mq_loaded = True
            break
        except Exception:
            continue
    if not mq_loaded:
        raise RuntimeError("Failed to load MuSiQue from known Hugging Face repositories.")

    # 3. MultiHop-RAG (evaluation-only temporal/contradiction/null benchmark)
    try:
        mhrag_queries = list(load_dataset("yixuantt/MultiHopRAG", "MultiHopRAG", split="train"))
        mhrag_corpus = list(load_dataset("yixuantt/MultiHopRAG", "corpus", split="train"))
        mhrag_all = convert_multihop_rag_rows(
            mhrag_queries,
            mhrag_corpus,
            max_samples=multihop_rag_max_val + multihop_rag_max_test,
        )
        splits["val"].extend(mhrag_all[:multihop_rag_max_val])
        splits["test"].extend(mhrag_all[multihop_rag_max_val : multihop_rag_max_val + multihop_rag_max_test])
    except Exception as exc:
        print(f"[warn] MultiHop-RAG load skipped due to error: {exc}")

    return splits
