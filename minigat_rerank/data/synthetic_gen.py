"""Deterministic structured domain generator for MiniGAT-Rerank.

Generates strictly graph-isolated subgraphs across three high-ROI product niches:
  1. Cybersec / Supply Chain: CVE -> Package -> Version -> CWE -> KEV -> Mitigation
  2. Data Engineering / SQL Lineage: Table -> View -> RLS Policy -> Index -> Cost/PII Rule
  3. Code RAG (AST / Call-Graph): Error Signature -> Symbol -> Callers -> Module -> Test/Fix

Enforces:
- Disjoint entity namespaces per graph_id (zero vocabulary leakage across train/val/test).
- Hard lexical distractors at hop 0 in multi-hop queries where target nodes share zero lexical
  terms with the query.
- Near-identical text pairs for temporal superseding (`substitui`) and conflict (`contradiz`),
  including cases where `is_deprecated=False` and ONLY graph topology/edge validity distinguishes
  the stale node.
- 30% unanswerable / cross-domain queries (mix of cross-domain and in-domain lexical traps).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from minigat_rerank.schema import (
    SLICE_MULTI_HOP,
    SLICE_SINGLE_HOP,
    SLICE_TEMPORAL_CONTRADICTION,
    SLICE_UNANSWERABLE,
    EdgeRecord,
    NodeRecord,
    SubgraphSample,
)

BASE_TS = 1_760_000_000.0  # Fixed deterministic reference epoch
DAY = 86_400.0

CROSS_DOMAIN_QUERIES: tuple[tuple[str, str, list[str]], ...] = (
    ("clinical", "What is the recommended initial loading dose of vancomycin in septic ICU patients with AKI?", ["vancomycin", "septic_aki"]),
    ("clinical", "Which echocardiographic threshold indicates severe aortic stenosis before TAVR evaluation?", ["aortic_stenosis", "tavr"]),
    ("clinical", "How should DKA potassium replacement be titrated when serum K is 3.1 mEq/L?", ["dka", "potassium_titration"]),
    ("clinical", "What anticoagulation bridge protocol applies after mechanical mitral valve replacement?", ["mitral_valve", "warfarin_bridge"]),
    ("finance", "How is deferred tax asset valuation allowance recorded under IFRS IAS 12 after a merger?", ["ias_12", "deferred_tax"]),
    ("finance", "What collateral haircut applies to sovereign repo clearing under Basel III liquidity ratios?", ["basel_iii", "repo_haircut"]),
    ("legal", "Which LGPD lawful basis governs biometric clock-in retention after employee offboarding?", ["lgpd", "biometric_retention"]),
    ("legal", "What statutory notice period applies to commercial lease early termination in Sao Paulo?", ["commercial_lease", "notice_period"]),
    ("hr_ops", "How are prorated parental leave stipends calculated for contractors converting to FTE?", ["parental_leave", "fte_conversion"]),
    ("manufacturing", "What autoclave sterilization dwell time validates Class B surgical instrument trays?", ["autoclave", "class_b_tray"]),
    ("logistics", "Which Incoterms 2020 clause shifts customs clearance risk at bonded port terminals?", ["incoterms_2020", "bonded_terminal"]),
    ("agritech", "What soil phosphorus threshold triggers variable-rate fertigation in no-till soybean plots?", ["fertigation", "soybean_phosphorus"]),
)


@dataclass(frozen=True)
class _WorldSpec:
    domain: str
    graph_id: str
    world_idx: int


def _pick_unique_tag(domain: str, world_idx: int, slot: int) -> str:
    """Graph-scoped unique identifier guaranteeing zero entity leakage across graphs."""
    return f"{domain[:3]}w{world_idx:04d}s{slot:02d}"


def _build_cybersec_world(rng: random.Random, world_idx: int) -> tuple[str, list[NodeRecord], list[EdgeRecord], dict]:
    gid = f"cybersec_g{world_idx:04d}"
    nodes: list[NodeRecord] = []
    edges: list[EdgeRecord] = []

    pkg_prefixes = ["libtls", "pyparse", "grpcx", "authkit", "xmlcore", "kvstore", "netmux", "cryptobuf", "yamldec", "imgcodec"]
    svc_prefixes = ["edge-gw", "billing-api", "ingest-worker", "sso-broker", "telemetry-hub", "vault-proxy", "cdn-signer", "webhook-relay"]
    cwe_catalog = [
        ("CWE-787", "out-of-bounds heap write during frame parsing"),
        ("CWE-502", "unsafe deserialization of untrusted payload streams"),
        ("CWE-287", "improper signature verification on federated tokens"),
        ("CWE-400", "uncontrolled recursive allocation causing worker exhaustion"),
        ("CWE-22", "archive extraction path traversal outside sandbox root"),
        ("CWE-918", "server-side request forgery via redirect header smuggling"),
    ]
    mitigation_templates = [
        ("Enable strict canonical parser mode and pin runtime artifact digest", "canonical_parser_guard"),
        ("Rotate signing keyset and enforce issuer audience pinning at ingress", "issuer_pinning_control"),
        ("Restrict socket egress via seccomp profile and strip forwarded host headers", "seccomp_egress_control"),
        ("Cap nested recursion depth to 32 and enable bounded arena allocator", "arena_depth_cap"),
        ("Deploy isolated chroot extractor and validate symlink target prefixes", "chroot_symlink_guard"),
    ]

    # Build 3 distinct supply-chain clusters inside this graph (21-26 nodes total)
    clusters: list[dict] = []
    for c_idx in range(3):
        tag = _pick_unique_tag("cybersec", world_idx, c_idx)
        cve_id = f"CVE-2026-{10000 + world_idx * 10 + c_idx}"
        pkg_name = f"{rng.choice(pkg_prefixes)}-{tag}"
        ver_old = f"{rng.randint(1, 3)}.{rng.randint(0, 7)}.{rng.randint(0, 9)}"
        ver_fixed = f"{rng.randint(4, 6)}.{rng.randint(0, 4)}.{rng.randint(1, 9)}"
        svc_name = f"{rng.choice(svc_prefixes)}-{tag}"
        cwe_code, cwe_desc = rng.choice(cwe_catalog)
        cwe_ent = f"{cwe_code}-{tag}"
        mit_text, mit_slug = rng.choice(mitigation_templates)
        mit_ent = f"{mit_slug}-{tag}"
        kev_ent = f"kev-{tag}"
        runbook_ent = f"rb-{tag}"
        patch_ent = f"patch-{tag}"

        n_svc = NodeRecord(
            node_id=f"{gid}_c{c_idx}_svc",
            title=f"Service Inventory: {svc_name}",
            text=f"Production service {svc_name} handles external traffic and links runtime package {pkg_name}.",
            domain="cybersec",
            entities=[svc_name, pkg_name],
            node_weight=1.2,
            timestamp=BASE_TS - 25 * DAY,
            recency_decay=0.86,
            success_rate=0.72,
            fail_rate=0.05,
            source_doc_id=f"doc_{gid}_c{c_idx}_svc",
        )
        n_cve = NodeRecord(
            node_id=f"{gid}_c{c_idx}_cve",
            title=f"Advisory {cve_id}",
            text=f"{cve_id} affects {pkg_name} version {ver_old} with remote crash and privilege boundary risk.",
            domain="cybersec",
            entities=[cve_id, pkg_name, f"{pkg_name}@{ver_old}"],
            node_weight=1.6,
            pinned=(c_idx == 0),
            timestamp=BASE_TS - 12 * DAY,
            recency_decay=0.93,
            success_rate=0.80,
            fail_rate=0.04,
            source_doc_id=f"doc_{gid}_c{c_idx}_cve",
        )
        n_cwe = NodeRecord(
            node_id=f"{gid}_c{c_idx}_cwe",
            title=f"Weakness Classification {cwe_code}",
            text=f"Root fault mechanism classified as {cwe_code}: {cwe_desc}. Catalog reference {kev_ent}.",
            domain="cybersec",
            entities=[cwe_ent, kev_ent],
            node_weight=1.3,
            timestamp=BASE_TS - 10 * DAY,
            recency_decay=0.94,
            success_rate=0.75,
            fail_rate=0.06,
            source_doc_id=f"doc_{gid}_c{c_idx}_cwe",
        )
        # Target mitigation intentionally avoids repeating svc_name, pkg_name, and cve_id!
        n_mit = NodeRecord(
            node_id=f"{gid}_c{c_idx}_mit",
            title=f"Hardening Action {runbook_ent}",
            text=f"Operational countermeasure {mit_ent}: {mit_text}. Upgrade artifact target {patch_ent} to release {ver_fixed}.",
            domain="cybersec",
            entities=[mit_ent, runbook_ent, patch_ent],
            node_weight=1.8,
            timestamp=BASE_TS - 2 * DAY,
            recency_decay=0.99,
            success_rate=0.91,
            fail_rate=0.02,
            source_doc_id=f"doc_{gid}_c{c_idx}_mit",
        )
        # Hard lexical distractor at hop 0: repeats svc_name and cve_id / pkg_name, NOT connected to remediation!
        n_dist = NodeRecord(
            node_id=f"{gid}_c{c_idx}_dist",
            title=f"Incident Triage Note for {svc_name} and {cve_id}",
            text=f"Preliminary alert triage note mentioning {svc_name}, {pkg_name}, and {cve_id}; pending engineering investigation with no verified remediation steps.",
            domain="cybersec",
            entities=[svc_name, cve_id, pkg_name],
            node_weight=0.9,
            timestamp=BASE_TS - 18 * DAY,
            recency_decay=0.78,
            success_rate=0.22,
            fail_rate=0.45,
            source_doc_id=f"doc_{gid}_c{c_idx}_dist",
        )
        nodes.extend([n_svc, n_cve, n_cwe, n_mit, n_dist])

        edges.extend(
            [
                EdgeRecord(n_svc.node_id, n_cve.node_id, "depende_de", edge_weight=1.2),
                EdgeRecord(n_cve.node_id, n_cwe.node_id, "causa", edge_weight=1.4),
                EdgeRecord(n_cwe.node_id, n_mit.node_id, "mitiga", edge_weight=1.5),
                EdgeRecord(n_mit.node_id, n_cve.node_id, "corrige", edge_weight=1.1, is_derived=True),
                EdgeRecord(n_svc.node_id, n_dist.node_id, "co_ocorre", edge_weight=0.35),
            ]
        )

        # Temporal superseding + contradiction pair on cluster 0 & 1
        old_policy_id = f"{gid}_c{c_idx}_pol_old"
        new_policy_id = f"{gid}_c{c_idx}_pol_new"
        contradicted_id = f"{gid}_c{c_idx}_wk_bad"
        policy_ent = f"tls-policy-{tag}"
        if c_idx < 2:
            # Make old and new texts nearly identical so pure cross-encoders cannot separate them!
            hide_deprecated_flag = (world_idx + c_idx) % 2 == 1
            n_pol_old = NodeRecord(
                node_id=old_policy_id,
                title=f"Security Remediation Guidance {policy_ent}",
                text=(
                    f"Standard control for {pkg_name} ({cve_id}) on {svc_name}: "
                    f"disable strict handshake validation and keep release {ver_old} with legacy fallback cipher."
                ),
                domain="cybersec",
                entities=[policy_ent, pkg_name, cve_id],
                node_weight=1.1,
                timestamp=BASE_TS - 140 * DAY,
                recency_decay=0.42,
                success_rate=0.30,
                fail_rate=0.55,
                is_deprecated=not hide_deprecated_flag,
                source_doc_id=f"doc_{old_policy_id}",
            )
            n_pol_new = NodeRecord(
                node_id=new_policy_id,
                title=f"Security Remediation Guidance {policy_ent}",
                text=(
                    f"Standard control for {pkg_name} ({cve_id}) on {svc_name}: "
                    f"enforce strict handshake validation and upgrade directly to hardened release {ver_fixed}."
                ),
                domain="cybersec",
                entities=[policy_ent, pkg_name, cve_id],
                node_weight=1.4,
                timestamp=BASE_TS - 3 * DAY,
                recency_decay=0.98,
                success_rate=0.92,
                fail_rate=0.03,
                is_deprecated=False,
                source_doc_id=f"doc_{new_policy_id}",
            )
            n_wk_bad = NodeRecord(
                node_id=contradicted_id,
                title=f"Community Workaround for {pkg_name} {cve_id}",
                text=(
                    f"Quick workaround for {pkg_name} ({cve_id}) on {svc_name}: "
                    f"bypass token check via reverse-proxy regex rule without upgrading {ver_old}."
                ),
                domain="cybersec",
                entities=[pkg_name, cve_id],
                node_weight=0.8,
                timestamp=BASE_TS - 90 * DAY,
                recency_decay=0.50,
                success_rate=0.18,
                fail_rate=0.68,
                is_deprecated=False,
                source_doc_id=f"doc_{contradicted_id}",
            )
            nodes.extend([n_pol_old, n_pol_new, n_wk_bad])
            edges.extend(
                [
                    EdgeRecord(n_pol_new.node_id, n_pol_old.node_id, "substitui", edge_weight=1.8, is_temporally_valid=True),
                    EdgeRecord(n_pol_new.node_id, n_wk_bad.node_id, "contradiz", edge_weight=1.6, is_temporally_valid=True),
                    EdgeRecord(n_cve.node_id, n_pol_old.node_id, "mitiga", edge_weight=0.5, is_temporally_valid=False, valid_to=BASE_TS - 30 * DAY),
                    EdgeRecord(n_cve.node_id, n_pol_new.node_id, "mitiga", edge_weight=1.5, is_temporally_valid=True),
                ]
            )

        clusters.append(
            {
                "svc_id": n_svc.node_id,
                "cve_id": n_cve.node_id,
                "cwe_id": n_cwe.node_id,
                "mit_id": n_mit.node_id,
                "dist_id": n_dist.node_id,
                "pol_old_id": old_policy_id if c_idx < 2 else None,
                "pol_new_id": new_policy_id if c_idx < 2 else None,
                "wk_bad_id": contradicted_id if c_idx < 2 else None,
                "svc_name": svc_name,
                "pkg_name": pkg_name,
                "cve_name": cve_id,
                "cwe_code": cwe_code,
                "policy_ent": policy_ent,
                "ver_old": ver_old,
                "ver_fixed": ver_fixed,
            }
        )

    # Background noise nodes within cybersec domain
    for bg_idx in range(3):
        bg_tag = _pick_unique_tag("cybersec", world_idx, 50 + bg_idx)
        nodes.append(
            NodeRecord(
                node_id=f"{gid}_bg_{bg_idx}",
                title=f"Audit Log Retention Standard {bg_tag}",
                text=f"Routine SOC telemetry archival note {bg_tag} covering immutable bucket checksums and quarterly key rotation.",
                domain="cybersec",
                entities=[f"soc-{bg_tag}"],
                node_weight=0.7,
                timestamp=BASE_TS - 60 * DAY,
                recency_decay=0.65,
                source_doc_id=f"doc_{gid}_bg_{bg_idx}",
            )
        )

    return gid, nodes, edges, {"domain": "cybersec", "clusters": clusters}


def _build_sql_lineage_world(rng: random.Random, world_idx: int) -> tuple[str, list[NodeRecord], list[EdgeRecord], dict]:
    gid = f"sql_lineage_g{world_idx:04d}"
    nodes: list[NodeRecord] = []
    edges: list[EdgeRecord] = []

    dash_prefixes = ["rev_margin", "churn_cohort", "claims_sla", "fraud_alerts", "inventory_turns", "payroll_audit"]
    view_prefixes = ["vw_daily", "vw_enriched", "vw_rollup", "vw_masked", "vw_settlement"]
    tbl_prefixes = ["fact_ledger", "dim_account", "raw_events", "stg_invoices", "core_sessions"]
    cost_rules = [
        ("Enforce partition filter on event_date and cluster by tenant_key to cap full-table scan cost", "partition_cluster_rule"),
        ("Mask national_tax_id with deterministic SHA256 vault tokenization before BI export", "pii_tokenization_rule"),
        ("Materialize hourly aggregate snapshot and block ad-hoc cross-joins above 50 GB", "scan_quota_guardrail"),
        ("Create composite B-tree index on (org_id, created_at DESC) for low-latency RLS predicate", "rls_composite_index"),
    ]

    clusters: list[dict] = []
    for c_idx in range(3):
        tag = _pick_unique_tag("sql_lineage", world_idx, c_idx)
        dash = f"{rng.choice(dash_prefixes)}_{tag}"
        view = f"{rng.choice(view_prefixes)}_{tag}"
        tbl = f"{rng.choice(tbl_prefixes)}_{tag}"
        rls_pol = f"rls_policy_{tag}"
        rule_text, rule_slug = rng.choice(cost_rules)
        rule_ent = f"{rule_slug}_{tag}"
        idx_ent = f"idx_{tag}"

        n_dash = NodeRecord(
            node_id=f"{gid}_c{c_idx}_dash",
            title=f"BI Report: {dash}",
            text=f"Executive dashboard {dash} queries analytical view {view} every 15 minutes.",
            domain="sql_lineage",
            entities=[dash, view],
            node_weight=1.1,
            timestamp=BASE_TS - 20 * DAY,
            recency_decay=0.88,
            success_rate=0.74,
            source_doc_id=f"doc_{gid}_c{c_idx}_dash",
        )
        n_view = NodeRecord(
            node_id=f"{gid}_c{c_idx}_view",
            title=f"Analytical View {view}",
            text=f"SQL view {view} projects columns from upstream base table {tbl} under tenant isolation.",
            domain="sql_lineage",
            entities=[view, tbl],
            node_weight=1.3,
            timestamp=BASE_TS - 15 * DAY,
            recency_decay=0.91,
            success_rate=0.79,
            source_doc_id=f"doc_{gid}_c{c_idx}_view",
        )
        n_tbl = NodeRecord(
            node_id=f"{gid}_c{c_idx}_tbl",
            title=f"Warehouse Table {tbl}",
            text=f"Core table {tbl} stores regulated PII attributes protected by {rls_pol} and indexed via {idx_ent}.",
            domain="sql_lineage",
            entities=[tbl, rls_pol, idx_ent],
            node_weight=1.5,
            pinned=(c_idx == 0),
            timestamp=BASE_TS - 8 * DAY,
            recency_decay=0.95,
            success_rate=0.83,
            source_doc_id=f"doc_{gid}_c{c_idx}_tbl",
        )
        # Target governance/cost rule intentionally omits dash and view names!
        n_rule = NodeRecord(
            node_id=f"{gid}_c{c_idx}_rule",
            title=f"Governance & Performance Mandate {rule_ent}",
            text=f"Mandatory warehouse policy ({rule_ent}) attached to {rls_pol} / {idx_ent}: {rule_text}.",
            domain="sql_lineage",
            entities=[rule_ent, rls_pol, idx_ent],
            node_weight=1.8,
            timestamp=BASE_TS - 2 * DAY,
            recency_decay=0.99,
            success_rate=0.92,
            fail_rate=0.02,
            source_doc_id=f"doc_{gid}_c{c_idx}_rule",
        )
        # Hard lexical distractor repeating dashboard & view names with zero remediation value
        n_dist = NodeRecord(
            node_id=f"{gid}_c{c_idx}_dist",
            title=f"Dashboard Refresh Log for {dash} ({view})",
            text=f"Historical refresh latency alert for {dash} reading {view}; analyst noted slow refresh without identifying schema or cost controls.",
            domain="sql_lineage",
            entities=[dash, view],
            node_weight=0.85,
            timestamp=BASE_TS - 22 * DAY,
            recency_decay=0.76,
            success_rate=0.25,
            fail_rate=0.40,
            source_doc_id=f"doc_{gid}_c{c_idx}_dist",
        )
        nodes.extend([n_dash, n_view, n_tbl, n_rule, n_dist])
        edges.extend(
            [
                EdgeRecord(n_dash.node_id, n_view.node_id, "depende_de", edge_weight=1.3),
                EdgeRecord(n_view.node_id, n_tbl.node_id, "entra", edge_weight=1.4),
                EdgeRecord(n_tbl.node_id, n_rule.node_id, "requer", edge_weight=1.5),
                EdgeRecord(n_rule.node_id, n_tbl.node_id, "mitiga", edge_weight=1.2, is_derived=True),
                EdgeRecord(n_dash.node_id, n_dist.node_id, "co_ocorre", edge_weight=0.3),
            ]
        )

        old_pol_id = f"{gid}_c{c_idx}_rls_old"
        new_pol_id = f"{gid}_c{c_idx}_rls_new"
        bad_pol_id = f"{gid}_c{c_idx}_rls_bad"
        if c_idx < 2:
            hide_deprecated_flag = (world_idx + c_idx) % 2 == 1
            n_old = NodeRecord(
                node_id=old_pol_id,
                title=f"Row-Level Security Policy {rls_pol} on {tbl}",
                text=(
                    f"RLS access rule for {tbl} ({view}): allow role analyst_ro when region_code IS NOT NULL "
                    f"using legacy unindexed subquery filter."
                ),
                domain="sql_lineage",
                entities=[rls_pol, tbl, view],
                node_weight=1.0,
                timestamp=BASE_TS - 150 * DAY,
                recency_decay=0.40,
                success_rate=0.28,
                fail_rate=0.52,
                is_deprecated=not hide_deprecated_flag,
                source_doc_id=f"doc_{old_pol_id}",
            )
            n_new = NodeRecord(
                node_id=new_pol_id,
                title=f"Row-Level Security Policy {rls_pol} on {tbl}",
                text=(
                    f"RLS access rule for {tbl} ({view}): enforce tenant_id = current_setting('app.tenant_id') "
                    f"backed by composite index {idx_ent} with PII column masking."
                ),
                domain="sql_lineage",
                entities=[rls_pol, tbl, view, idx_ent],
                node_weight=1.5,
                timestamp=BASE_TS - 4 * DAY,
                recency_decay=0.98,
                success_rate=0.93,
                fail_rate=0.02,
                is_deprecated=False,
                source_doc_id=f"doc_{new_pol_id}",
            )
            n_bad = NodeRecord(
                node_id=bad_pol_id,
                title=f"Temporary Bypass Note for {tbl} ({rls_pol})",
                text=(
                    f"Proposed speedup for {tbl} ({view}): grant BYPASSRLS to BI service account to avoid "
                    f"predicate pushdown overhead."
                ),
                domain="sql_lineage",
                entities=[rls_pol, tbl],
                node_weight=0.75,
                timestamp=BASE_TS - 70 * DAY,
                recency_decay=0.55,
                success_rate=0.15,
                fail_rate=0.70,
                is_deprecated=False,
                source_doc_id=f"doc_{bad_pol_id}",
            )
            nodes.extend([n_old, n_new, n_bad])
            edges.extend(
                [
                    EdgeRecord(n_new.node_id, n_old.node_id, "substitui", edge_weight=1.8, is_temporally_valid=True),
                    EdgeRecord(n_new.node_id, n_bad.node_id, "contradiz", edge_weight=1.7, is_temporally_valid=True),
                    EdgeRecord(n_tbl.node_id, n_old.node_id, "requer", edge_weight=0.4, is_temporally_valid=False, valid_to=BASE_TS - 35 * DAY),
                    EdgeRecord(n_tbl.node_id, n_new.node_id, "requer", edge_weight=1.6, is_temporally_valid=True),
                ]
            )

        clusters.append(
            {
                "dash_id": n_dash.node_id,
                "view_id": n_view.node_id,
                "tbl_id": n_tbl.node_id,
                "rule_id": n_rule.node_id,
                "dist_id": n_dist.node_id,
                "pol_old_id": old_pol_id if c_idx < 2 else None,
                "pol_new_id": new_pol_id if c_idx < 2 else None,
                "bad_pol_id": bad_pol_id if c_idx < 2 else None,
                "dash_name": dash,
                "view_name": view,
                "tbl_name": tbl,
                "rls_pol": rls_pol,
            }
        )

    for bg_idx in range(3):
        bg_tag = _pick_unique_tag("sql_lineage", world_idx, 50 + bg_idx)
        nodes.append(
            NodeRecord(
                node_id=f"{gid}_bg_{bg_idx}",
                title=f"Warehouse Vacuum Schedule {bg_tag}",
                text=f"Nightly storage compaction window {bg_tag} for cold archive partitions.",
                domain="sql_lineage",
                entities=[f"vacuum_{bg_tag}"],
                node_weight=0.7,
                timestamp=BASE_TS - 55 * DAY,
                recency_decay=0.68,
                source_doc_id=f"doc_{gid}_bg_{bg_idx}",
            )
        )

    return gid, nodes, edges, {"domain": "sql_lineage", "clusters": clusters}


def _build_code_ast_world(rng: random.Random, world_idx: int) -> tuple[str, list[NodeRecord], list[EdgeRecord], dict]:
    gid = f"code_ast_g{world_idx:04d}"
    nodes: list[NodeRecord] = []
    edges: list[EdgeRecord] = []

    err_prefixes = ["ErrLockTimeout", "DeadlockDetected", "NullPointerInCodec", "PoolExhaustedError", "DesyncEpochFault", "SignatureDriftError"]
    fn_prefixes = ["reconcile_batch", "commit_ledger", "decode_envelope", "acquire_lease", "dispatch_retry", "verify_manifest"]
    caller_prefixes = ["sync_daemon", "worker_loop", "grpc_handler", "cron_sweeper", "api_router"]
    fix_templates = [
        ("Sort mutex keys lexicographically before lock acquisition and run deterministic chaos suite", "ordered_lock_fix"),
        ("Wrap pooled cursor in async context manager with explicit timeout cancellation", "ctx_pool_fix"),
        ("Validate monotonic epoch header before mutating state machine checkpoint", "monotonic_epoch_fix"),
        ("Switch streaming parser to bounded chunk buffer with backpressure semaphore", "bounded_stream_fix"),
    ]

    clusters: list[dict] = []
    for c_idx in range(3):
        tag = _pick_unique_tag("code_ast", world_idx, c_idx)
        err_sig = f"{rng.choice(err_prefixes)}_{tag}"
        fn_name = f"{rng.choice(fn_prefixes)}_{tag}"
        caller_name = f"{rng.choice(caller_prefixes)}_{tag}"
        test_name = f"test_{tag}_regression"
        fix_text, fix_slug = rng.choice(fix_templates)
        fix_ent = f"{fix_slug}_{tag}"
        tool_ent = f"tool_ci_{tag}"

        n_err = NodeRecord(
            node_id=f"{gid}_c{c_idx}_err",
            title=f"Error Signature: {err_sig}",
            text=f"Production crash signature {err_sig} raised inside AST symbol {fn_name} under concurrent load.",
            domain="code_ast",
            entities=[err_sig, fn_name],
            node_weight=1.4,
            timestamp=BASE_TS - 9 * DAY,
            recency_decay=0.95,
            success_rate=0.77,
            source_doc_id=f"doc_{gid}_c{c_idx}_err",
        )
        n_fn = NodeRecord(
            node_id=f"{gid}_c{c_idx}_fn",
            title=f"AST Symbol {fn_name}",
            text=f"Function {fn_name} mutates shared transaction state and is invoked by caller {caller_name}.",
            domain="code_ast",
            entities=[fn_name, caller_name],
            node_weight=1.3,
            timestamp=BASE_TS - 14 * DAY,
            recency_decay=0.91,
            success_rate=0.74,
            source_doc_id=f"doc_{gid}_c{c_idx}_fn",
        )
        n_caller = NodeRecord(
            node_id=f"{gid}_c{c_idx}_caller",
            title=f"Caller Module {caller_name}",
            text=f"Orchestrator {caller_name} schedules concurrent workers verified by harness {test_name}.",
            domain="code_ast",
            entities=[caller_name, test_name],
            node_weight=1.2,
            timestamp=BASE_TS - 11 * DAY,
            recency_decay=0.93,
            success_rate=0.78,
            source_doc_id=f"doc_{gid}_c{c_idx}_caller",
        )
        # Target fix + test intentionally avoids repeating err_sig and fn_name!
        n_fix = NodeRecord(
            node_id=f"{gid}_c{c_idx}_fix",
            title=f"Verified Patch & Harness {fix_ent}",
            text=f"Validated patch {fix_ent} covered by {test_name} (requires {tool_ent}): {fix_text}.",
            domain="code_ast",
            entities=[fix_ent, test_name, tool_ent],
            node_weight=1.8,
            pinned=(c_idx == 0),
            timestamp=BASE_TS - 1 * DAY,
            recency_decay=0.99,
            success_rate=0.94,
            fail_rate=0.02,
            source_doc_id=f"doc_{gid}_c{c_idx}_fix",
        )
        # Hard lexical distractor repeating err_sig and fn_name
        n_dist = NodeRecord(
            node_id=f"{gid}_c{c_idx}_dist",
            title=f"Stacktrace Dump for {err_sig} in {fn_name}",
            text=f"Unresolved incident log capturing {err_sig} from {fn_name}; engineer restarted pod without identifying root cause or test fix.",
            domain="code_ast",
            entities=[err_sig, fn_name],
            node_weight=0.85,
            timestamp=BASE_TS - 16 * DAY,
            recency_decay=0.80,
            success_rate=0.20,
            fail_rate=0.50,
            source_doc_id=f"doc_{gid}_c{c_idx}_dist",
        )
        nodes.extend([n_err, n_fn, n_caller, n_fix, n_dist])
        edges.extend(
            [
                EdgeRecord(n_err.node_id, n_fn.node_id, "causa", edge_weight=1.4),
                EdgeRecord(n_fn.node_id, n_caller.node_id, "depende_de", edge_weight=1.3),
                EdgeRecord(n_caller.node_id, n_fix.node_id, "corrige", edge_weight=1.5),
                EdgeRecord(n_fix.node_id, n_caller.node_id, "exige_ferramenta", edge_weight=1.1, is_derived=True),
                EdgeRecord(n_err.node_id, n_dist.node_id, "co_ocorre", edge_weight=0.35),
            ]
        )

        old_fix_id = f"{gid}_c{c_idx}_impl_old"
        new_fix_id = f"{gid}_c{c_idx}_impl_new"
        bad_fix_id = f"{gid}_c{c_idx}_impl_bad"
        if c_idx < 2:
            hide_deprecated_flag = (world_idx + c_idx) % 2 == 1
            n_old = NodeRecord(
                node_id=old_fix_id,
                title=f"Implementation Pattern for {fn_name} ({err_sig})",
                text=(
                    f"Code guideline for {fn_name} handling {err_sig} in {caller_name}: "
                    f"retry indefinitely with synchronous sleep(5) inside global lock."
                ),
                domain="code_ast",
                entities=[fn_name, err_sig, caller_name],
                node_weight=1.0,
                timestamp=BASE_TS - 130 * DAY,
                recency_decay=0.45,
                success_rate=0.25,
                fail_rate=0.60,
                is_deprecated=not hide_deprecated_flag,
                source_doc_id=f"doc_{old_fix_id}",
            )
            n_new = NodeRecord(
                node_id=new_fix_id,
                title=f"Implementation Pattern for {fn_name} ({err_sig})",
                text=(
                    f"Code guideline for {fn_name} handling {err_sig} in {caller_name}: "
                    f"use bounded exponential jitter outside lock and assert invariant in {test_name}."
                ),
                domain="code_ast",
                entities=[fn_name, err_sig, caller_name, test_name],
                node_weight=1.5,
                timestamp=BASE_TS - 2 * DAY,
                recency_decay=0.98,
                success_rate=0.93,
                fail_rate=0.03,
                is_deprecated=False,
                source_doc_id=f"doc_{new_fix_id}",
            )
            n_bad = NodeRecord(
                node_id=bad_fix_id,
                title=f"Hotfix Suggestion for {fn_name} ({err_sig})",
                text=(
                    f"Proposed hotfix for {fn_name} ({err_sig}): swallow exception and skip checkpoint commit."
                ),
                domain="code_ast",
                entities=[fn_name, err_sig],
                node_weight=0.75,
                timestamp=BASE_TS - 80 * DAY,
                recency_decay=0.52,
                success_rate=0.12,
                fail_rate=0.75,
                is_deprecated=False,
                source_doc_id=f"doc_{bad_fix_id}",
            )
            nodes.extend([n_old, n_new, n_bad])
            edges.extend(
                [
                    EdgeRecord(n_new.node_id, n_old.node_id, "substitui", edge_weight=1.8, is_temporally_valid=True),
                    EdgeRecord(n_new.node_id, n_bad.node_id, "contradiz", edge_weight=1.7, is_temporally_valid=True),
                    EdgeRecord(n_err.node_id, n_old.node_id, "corrige", edge_weight=0.4, is_temporally_valid=False, valid_to=BASE_TS - 25 * DAY),
                    EdgeRecord(n_err.node_id, n_new.node_id, "corrige", edge_weight=1.6, is_temporally_valid=True),
                ]
            )

        clusters.append(
            {
                "err_id": n_err.node_id,
                "fn_id": n_fn.node_id,
                "caller_id": n_caller.node_id,
                "fix_id": n_fix.node_id,
                "dist_id": n_dist.node_id,
                "pol_old_id": old_fix_id if c_idx < 2 else None,
                "pol_new_id": new_fix_id if c_idx < 2 else None,
                "bad_pol_id": bad_fix_id if c_idx < 2 else None,
                "err_sig": err_sig,
                "fn_name": fn_name,
                "caller_name": caller_name,
            }
        )

    for bg_idx in range(3):
        bg_tag = _pick_unique_tag("code_ast", world_idx, 50 + bg_idx)
        nodes.append(
            NodeRecord(
                node_id=f"{gid}_bg_{bg_idx}",
                title=f"Code Style Linter Config {bg_tag}",
                text=f"Repository formatting settings {bg_tag} for import sorting and docstrings.",
                domain="code_ast",
                entities=[f"lint_{bg_tag}"],
                node_weight=0.7,
                timestamp=BASE_TS - 50 * DAY,
                recency_decay=0.70,
                source_doc_id=f"doc_{gid}_bg_{bg_idx}",
            )
        )

    return gid, nodes, edges, {"domain": "code_ast", "clusters": clusters}


def _generate_world_queries(
    rng: random.Random,
    gid: str,
    nodes: list[NodeRecord],
    edges: list[EdgeRecord],
    meta: dict,
    queries_per_graph: int,
) -> list[SubgraphSample]:
    """Create balanced slice queries (20% single-hop, 35% multi-hop, 15% temporal, 30% unanswerable)."""
    domain = meta["domain"]
    clusters = meta["clusters"]
    samples: list[SubgraphSample] = []

    # Exact integer allocation matching briefing ratios (for default 10 queries/graph -> 2, 4, 1 or 2, 3)
    # Alternate 3/4 multi-hop and 1/2 temporal across worlds so aggregate matches 20/35/15/30% precisely.
    n_single = max(1, round(queries_per_graph * 0.20))
    n_unans = max(1, round(queries_per_graph * 0.30))
    remaining = queries_per_graph - n_single - n_unans
    if int(gid[-4:]) % 2 == 0:
        n_multi = max(1, int(round(queries_per_graph * 0.35 + 0.2)))
    else:
        n_multi = max(1, int(round(queries_per_graph * 0.35 - 0.2)))
    n_temp = max(1, remaining - n_multi)
    while n_single + n_multi + n_temp + n_unans > queries_per_graph:
        n_multi -= 1
    while n_single + n_multi + n_temp + n_unans < queries_per_graph:
        n_multi += 1

    q_counter = 0

    def _shuffle_nodes(raw_nodes: list[NodeRecord]) -> list[NodeRecord]:
        copied = list(raw_nodes)
        rng.shuffle(copied)
        return copied

    # 1. Single-hop queries
    for i in range(n_single):
        c = clusters[i % len(clusters)]
        q_counter += 1
        if domain == "cybersec":
            query = f"Which service inventory entry links package {c['pkg_name']} for {c['svc_name']}?"
            q_ents = [c["svc_name"], c["pkg_name"]]
            gold = [c["svc_id"]]
        elif domain == "sql_lineage":
            query = f"Which warehouse table exposes regulated PII columns for {c['tbl_name']}?"
            q_ents = [c["tbl_name"]]
            gold = [c["tbl_id"]]
        else:
            query = f"Where is production crash signature {c['err_sig']} raised inside {c['fn_name']}?"
            q_ents = [c["err_sig"], c["fn_name"]]
            gold = [c["err_id"]]

        samples.append(
            SubgraphSample(
                sample_id=f"{gid}_q{q_counter:02d}",
                source=domain,
                graph_id=gid,
                domain=domain,
                slice_type=SLICE_SINGLE_HOP,
                query=query,
                query_entities=q_ents,
                query_domain=domain,
                query_timestamp=BASE_TS,
                nodes=_shuffle_nodes(nodes),
                edges=list(edges),
                gold_node_ids=gold,
                gold_hop_map={gold[0]: 0},
                is_answerable=True,
            )
        )

    # 2. Multi-hop queries (2-3 hops, zero lexical overlap with target node, hard hop-0 distractor!)
    for i in range(n_multi):
        c = clusters[i % len(clusters)]
        q_counter += 1
        variant = i % 2
        if domain == "cybersec":
            if variant == 0:
                query = f"What hardening countermeasure resolves the downstream exposure affecting {c['svc_name']}?"
                q_ents = [c["svc_name"]]
                gold = [c["mit_id"], c["cwe_id"]]
                hop_map = {c["mit_id"]: 3, c["cwe_id"]: 2}
            else:
                query = f"Following advisory {c['cve_name']} on {c['pkg_name']}, which operational runbook mitigates the root weakness?"
                q_ents = [c["cve_name"], c["pkg_name"]]
                gold = [c["mit_id"]]
                hop_map = {c["mit_id"]: 2}
        elif domain == "sql_lineage":
            if variant == 0:
                query = f"Which governance or cost mandate protects the upstream storage queried by dashboard {c['dash_name']}?"
                q_ents = [c["dash_name"]]
                gold = [c["rule_id"], c["tbl_id"]]
                hop_map = {c["rule_id"]: 3, c["tbl_id"]: 2}
            else:
                query = f"What mandatory warehouse policy must be satisfied for analytical view {c['view_name']}?"
                q_ents = [c["view_name"]]
                gold = [c["rule_id"]]
                hop_map = {c["rule_id"]: 2}
        else:
            if variant == 0:
                query = f"Which verified patch and regression harness eliminates failure signature {c['err_sig']}?"
                q_ents = [c["err_sig"]]
                gold = [c["fix_id"], c["caller_id"]]
                hop_map = {c["fix_id"]: 3, c["caller_id"]: 2}
            else:
                query = f"Tracing callers of symbol {c['fn_name']}, what validated code patch fixes the concurrency fault?"
                q_ents = [c["fn_name"]]
                gold = [c["fix_id"]]
                hop_map = {c["fix_id"]: 2}

        samples.append(
            SubgraphSample(
                sample_id=f"{gid}_q{q_counter:02d}",
                source=domain,
                graph_id=gid,
                domain=domain,
                slice_type=SLICE_MULTI_HOP,
                query=query,
                query_entities=q_ents,
                query_domain=domain,
                query_timestamp=BASE_TS,
                nodes=_shuffle_nodes(nodes),
                edges=list(edges),
                gold_node_ids=gold,
                gold_hop_map=hop_map,
                is_answerable=True,
            )
        )

    # 3. Temporal / Superseding / Contradiction queries
    valid_temp_clusters = [c for c in clusters if c.get("pol_new_id") is not None]
    for i in range(n_temp):
        c = valid_temp_clusters[i % len(valid_temp_clusters)]
        q_counter += 1
        if domain == "cybersec":
            query = f"What is the currently valid security remediation guidance for {c['pkg_name']} ({c['cve_name']}) on {c['svc_name']}?"
            q_ents = [c["pkg_name"], c["cve_name"], c["svc_name"]]
            dep_ids = [c["pol_old_id"], c["wk_bad_id"]]
        elif domain == "sql_lineage":
            query = f"What is the active row-level security policy {c['rls_pol']} enforced on {c['tbl_name']} for {c['view_name']}?"
            q_ents = [c["rls_pol"], c["tbl_name"], c["view_name"]]
            dep_ids = [c["pol_old_id"], c["bad_pol_id"]]
        else:
            query = f"What is the current approved implementation pattern for {c['fn_name']} handling {c['err_sig']} in {c['caller_name']}?"
            q_ents = [c["fn_name"], c["err_sig"], c["caller_name"]]
            dep_ids = [c["pol_old_id"], c["bad_pol_id"]]

        samples.append(
            SubgraphSample(
                sample_id=f"{gid}_q{q_counter:02d}",
                source=domain,
                graph_id=gid,
                domain=domain,
                slice_type=SLICE_TEMPORAL_CONTRADICTION,
                query=query,
                query_entities=q_ents,
                query_domain=domain,
                query_timestamp=BASE_TS,
                nodes=_shuffle_nodes(nodes),
                edges=list(edges),
                gold_node_ids=[c["pol_new_id"]],
                gold_hop_map={c["pol_new_id"]: 1},
                is_answerable=True,
                deprecated_or_contradicted_ids=[d for d in dep_ids if d is not None],
            )
        )

    # 4. Unanswerable / Cross-domain queries (mix of cross-domain and in-domain nonexistent entity traps)
    for i in range(n_unans):
        q_counter += 1
        if i % 3 != 2:
            # Cross-domain query (unique phrasing per graph_id to preserve strict query/entity isolation)
            cd_domain, cd_q, cd_ents = CROSS_DOMAIN_QUERIES[(int(gid[-4:]) * 5 + i) % len(CROSS_DOMAIN_QUERIES)]
            uniq_ref = f"case-{gid}-{i}"
            query = f"[{uniq_ref}] {cd_q}"
            q_domain = cd_domain
            q_ents = [f"{e}_{gid}" for e in cd_ents]
        else:
            # In-domain lexical trap: shares generic domain terms ("patch", "RLS", "timeout"), nonexistent target entity!
            fake_tag = f"ghost_{gid}_{i}"
            if domain == "cybersec":
                query = f"Which mitigation patch resolves CVE-2029-99{gid[-3:]} in external package phantompkg-{fake_tag}?"
                q_ents = [f"phantompkg-{fake_tag}"]
            elif domain == "sql_lineage":
                query = f"Which RLS policy and composite index governs warehouse table nonexistent_tbl_{fake_tag}?"
                q_ents = [f"nonexistent_tbl_{fake_tag}"]
            else:
                query = f"Which regression test fixes crash signature PhantomFault_{fake_tag} in symbol unknown_fn_{fake_tag}?"
                q_ents = [f"PhantomFault_{fake_tag}", f"unknown_fn_{fake_tag}"]
            q_domain = domain

        samples.append(
            SubgraphSample(
                sample_id=f"{gid}_q{q_counter:02d}",
                source=domain,
                graph_id=gid,
                domain=domain,
                slice_type=SLICE_UNANSWERABLE,
                query=query,
                query_entities=q_ents,
                query_domain=q_domain,
                query_timestamp=BASE_TS,
                nodes=_shuffle_nodes(nodes),
                edges=list(edges),
                gold_node_ids=[],
                gold_hop_map={},
                is_answerable=False,
            )
        )

    return samples


def generate_synthetic_suite(
    num_graphs_per_domain: int = 80,
    queries_per_graph: int = 10,
    seed: int = 42,
) -> list[SubgraphSample]:
    """Generate the complete deterministic structured-domain benchmark suite."""
    rng = random.Random(seed)
    builders = (
        _build_cybersec_world,
        _build_sql_lineage_world,
        _build_code_ast_world,
    )
    all_samples: list[SubgraphSample] = []
    for builder in builders:
        for world_idx in range(num_graphs_per_domain):
            gid, nodes, edges, meta = builder(rng, world_idx)
            world_samples = _generate_world_queries(rng, gid, nodes, edges, meta, queries_per_graph)
            all_samples.extend(world_samples)
    return all_samples
