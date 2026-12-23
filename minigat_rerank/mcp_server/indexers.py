"""Lightweight deterministic workspace indexers (`code_ast`, `sql_schema`, `sbom_cve`, `docs`)."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from minigat_rerank.mcp_server.security import WorkspaceGuard, redact_secrets

_SQL_TABLE_RE = re.compile(r"CREATE\s+(?:OR\s+REPLACE\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z0-9_.\"`]+)", re.I)
_SQL_VIEW_RE = re.compile(r"CREATE\s+(?:OR\s+REPLACE\s+)?(?:MATERIALIZED\s+)?VIEW\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z0-9_.\"`]+)", re.I)
_SQL_POLICY_RE = re.compile(r"CREATE\s+POLICY\s+([a-zA-Z0-9_.\"`]+)\s+ON\s+([a-zA-Z0-9_.\"`]+)", re.I)
_SQL_INDEX_RE = re.compile(r"CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z0-9_.\"`]+)\s+ON\s+([a-zA-Z0-9_.\"`]+)", re.I)
_SQL_FROM_RE = re.compile(r"\b(?:FROM|JOIN)\s+([a-zA-Z0-9_.\"`]+)", re.I)
_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.M)
_REQ_RE = re.compile(r"^([A-Za-z0-9_\-\.]+)\s*([=<>!~]=?\s*[^\s;#]+)?")


@dataclass
class IndexedEntry:
    slug: str
    title: str
    content: str
    domain: str
    source: str
    aliases: str = ""
    tags: str = ""
    error_signatures: str = ""


@dataclass
class IndexedEdge:
    src_slug: str
    dst_slug: str
    rel: str
    weight: float = 1.0
    scope: str = "global"


@dataclass
class IndexBatch:
    entries: list[IndexedEntry] = field(default_factory=list)
    edges: list[IndexedEdge] = field(default_factory=list)
    files_scanned: int = 0
    secrets_redacted: int = 0


def _clean_ident(raw: str) -> str:
    return raw.strip().strip('"').strip("`").lower()


def _slugify(prefix: str, text: str) -> str:
    clean = re.sub(r"[^a-z0-9_\-\.:]+", "-", text.lower()).strip("-")
    return f"{prefix}:{clean[:96]}"


def _iter_safe_files(root: Path, guard: WorkspaceGuard, extensions: set[str], max_files: int) -> Iterable[Path]:
    count = 0
    for p in sorted(root.rglob("*")):
        if count >= max_files:
            break
        if not p.is_file():
            continue
        try:
            resolved = guard.validate_path(p)
        except PermissionError:
            continue
        if guard.is_blocked_file(resolved):
            continue
        if resolved.suffix.lower() in extensions or resolved.name in extensions:
            count += 1
            yield resolved


def index_code_ast(root: Path, guard: WorkspaceGuard, max_files: int = 120) -> IndexBatch:
    batch = IndexBatch()
    known_symbols: dict[str, str] = {}
    pending_calls: list[tuple[str, str]] = []

    for fpath in _iter_safe_files(root, guard, {".py"}, max_files):
        try:
            raw_src = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        src, n_red = redact_secrets(raw_src)
        batch.secrets_redacted += n_red
        batch.files_scanned += 1
        rel_path = str(fpath.relative_to(root))
        mod_slug = _slugify("mod", rel_path)
        batch.entries.append(
            IndexedEntry(
                slug=mod_slug,
                title=f"Python Module {rel_path}",
                content=f"Module {rel_path} ({len(src.splitlines())} lines).",
                domain="code_ast",
                source=rel_path,
                tags="python,module",
            )
        )

        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue

        is_test_file = "test" in fpath.name.lower()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                sym_name = node.name
                sym_slug = _slugify("sym", f"{rel_path}::{sym_name}")
                doc = (ast.get_docstring(node) or "")[:320]
                raises: list[str] = []
                calls: list[str] = []
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Raise) and sub.exc is not None:
                        if isinstance(sub.exc, ast.Call) and isinstance(sub.exc.func, ast.Name):
                            raises.append(sub.exc.func.id)
                        elif isinstance(sub.exc, ast.Name):
                            raises.append(sub.exc.id)
                    elif isinstance(sub, ast.Call):
                        if isinstance(sub.func, ast.Name):
                            calls.append(sub.func.id)
                        elif isinstance(sub.func, ast.Attribute):
                            calls.append(sub.func.attr)

                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                summary = f"{kind} {sym_name} in {rel_path}."
                if doc:
                    summary += f" {doc}"
                if raises:
                    summary += f" Raises: {', '.join(sorted(set(raises))[:6])}."

                batch.entries.append(
                    IndexedEntry(
                        slug=sym_slug,
                        title=f"{kind.title()} {sym_name}",
                        content=summary,
                        domain="code_ast",
                        source=rel_path,
                        aliases=sym_name,
                        tags=f"python,{kind}" + (",test" if is_test_file else ""),
                        error_signatures=",".join(sorted(set(raises))[:6]),
                    )
                )
                batch.edges.append(IndexedEdge(sym_slug, mod_slug, "depende_de", weight=1.0, scope="code_ast"))
                known_symbols[sym_name] = sym_slug
                for callee in set(calls):
                    pending_calls.append((sym_slug, callee))

    for caller_slug, callee_name in pending_calls:
        callee_slug = known_symbols.get(callee_name)
        if callee_slug and callee_slug != caller_slug:
            rel = "corrige" if "test" in caller_slug else "depende_de"
            batch.edges.append(IndexedEdge(caller_slug, callee_slug, rel, weight=1.2, scope="code_ast"))

    return batch


def index_sql_schema(root: Path, guard: WorkspaceGuard, max_files: int = 80) -> IndexBatch:
    batch = IndexBatch()
    for fpath in _iter_safe_files(root, guard, {".sql"}, max_files):
        try:
            raw_sql = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        sql, n_red = redact_secrets(raw_sql)
        batch.secrets_redacted += n_red
        batch.files_scanned += 1
        rel_path = str(fpath.relative_to(root))

        tables: set[str] = set()
        for m in _SQL_TABLE_RE.finditer(sql):
            tname = _clean_ident(m.group(1))
            tables.add(tname)
            tslug = _slugify("sql_table", tname)
            batch.entries.append(
                IndexedEntry(
                    slug=tslug,
                    title=f"SQL Table {tname}",
                    content=f"Table {tname} defined in {rel_path}.",
                    domain="sql_lineage",
                    source=rel_path,
                    aliases=tname,
                    tags="sql,table",
                )
            )

        for m in _SQL_VIEW_RE.finditer(sql):
            vname = _clean_ident(m.group(1))
            vslug = _slugify("sql_view", vname)
            snippet = sql[m.start() : m.start() + 600]
            batch.entries.append(
                IndexedEntry(
                    slug=vslug,
                    title=f"SQL View {vname}",
                    content=f"View {vname} defined in {rel_path}: {snippet[:260]}",
                    domain="sql_lineage",
                    source=rel_path,
                    aliases=vname,
                    tags="sql,view",
                )
            )
            for fm in _SQL_FROM_RE.finditer(snippet):
                ref = _clean_ident(fm.group(1))
                if ref != vname:
                    batch.edges.append(IndexedEdge(vslug, _slugify("sql_table", ref), "entra", weight=1.3, scope="sql_lineage"))

        for m in _SQL_POLICY_RE.finditer(sql):
            pname, tname = _clean_ident(m.group(1)), _clean_ident(m.group(2))
            pslug = _slugify("sql_rls", f"{tname}.{pname}")
            batch.entries.append(
                IndexedEntry(
                    slug=pslug,
                    title=f"RLS Policy {pname} on {tname}",
                    content=f"Row-Level Security policy {pname} protecting table {tname} in {rel_path}.",
                    domain="sql_lineage",
                    source=rel_path,
                    aliases=f"{pname},{tname}",
                    tags="sql,rls,policy",
                )
            )
            batch.edges.append(IndexedEdge(_slugify("sql_table", tname), pslug, "requer", weight=1.5, scope="sql_lineage"))

        for m in _SQL_INDEX_RE.finditer(sql):
            iname, tname = _clean_ident(m.group(1)), _clean_ident(m.group(2))
            islug = _slugify("sql_idx", f"{tname}.{iname}")
            batch.entries.append(
                IndexedEntry(
                    slug=islug,
                    title=f"SQL Index {iname} on {tname}",
                    content=f"Index {iname} accelerating queries on {tname} in {rel_path}.",
                    domain="sql_lineage",
                    source=rel_path,
                    aliases=f"{iname},{tname}",
                    tags="sql,index",
                )
            )
            batch.edges.append(IndexedEdge(_slugify("sql_table", tname), islug, "requer", weight=1.2, scope="sql_lineage"))

    return batch


def index_sbom_cve(root: Path, guard: WorkspaceGuard, max_files: int = 50) -> IndexBatch:
    batch = IndexBatch()
    targets = {"package.json", "pyproject.toml", "requirements.txt", "bom.json", "sbom.json"}
    proj_slug = _slugify("svc", root.name)
    batch.entries.append(
        IndexedEntry(
            slug=proj_slug,
            title=f"Workspace Project {root.name}",
            content=f"Root software supply-chain inventory for workspace {root.name}.",
            domain="cybersec",
            source=root.name,
            aliases=root.name,
            tags="sbom,project",
        )
    )

    for fpath in _iter_safe_files(root, guard, targets, max_files):
        try:
            raw = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        text, n_red = redact_secrets(raw)
        batch.secrets_redacted += n_red
        batch.files_scanned += 1
        rel_path = str(fpath.relative_to(root))

        if fpath.name == "package.json":
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                continue
            deps = {**data.get("dependencies", {}), **data.get("devDependencies", {})}
            for pkg, ver in list(deps.items())[:80]:
                pslug = _slugify("pkg", f"npm-{pkg}")
                batch.entries.append(
                    IndexedEntry(
                        slug=pslug,
                        title=f"NPM Package {pkg} ({ver})",
                        content=f"Dependency {pkg} version {ver} declared in {rel_path}.",
                        domain="cybersec",
                        source=rel_path,
                        aliases=pkg,
                        tags="sbom,npm,dependency",
                    )
                )
                batch.edges.append(IndexedEdge(proj_slug, pslug, "depende_de", weight=1.1, scope="cybersec"))
        elif fpath.name in ("bom.json", "sbom.json"):
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                continue
            for comp in data.get("components", [])[:100]:
                cname = str(comp.get("name", "")).strip()
                cver = str(comp.get("version", "")).strip()
                if not cname:
                    continue
                pslug = _slugify("pkg", cname)
                batch.entries.append(
                    IndexedEntry(
                        slug=pslug,
                        title=f"SBOM Component {cname} {cver}".strip(),
                        content=f"SBOM component {cname} version {cver} from {rel_path}.",
                        domain="cybersec",
                        source=rel_path,
                        aliases=f"{cname},{cname}@{cver}" if cver else cname,
                        tags="sbom,component",
                    )
                )
                batch.edges.append(IndexedEdge(proj_slug, pslug, "depende_de", weight=1.2, scope="cybersec"))
            for vuln in data.get("vulnerabilities", [])[:100]:
                vid = str(vuln.get("id", "")).strip()
                desc = str(vuln.get("description", ""))[:300]
                if not vid:
                    continue
                vslug = _slugify("cve", vid)
                batch.entries.append(
                    IndexedEntry(
                        slug=vslug,
                        title=f"Vulnerability {vid}",
                        content=f"{vid}: {desc}",
                        domain="cybersec",
                        source=rel_path,
                        aliases=vid,
                        tags="cve,vulnerability",
                    )
                )
                for aff in vuln.get("affects", []):
                    ref = str(aff.get("ref", "")).split("@")[0].split("/")[-1]
                    if ref:
                        batch.edges.append(IndexedEdge(_slugify("pkg", ref), vslug, "causa", weight=1.4, scope="cybersec"))
        elif fpath.name == "requirements.txt":
            for line in text.splitlines()[:100]:
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("-"):
                    continue
                m = _REQ_RE.match(line)
                if not m:
                    continue
                pkg, ver = m.group(1), (m.group(2) or "")
                pslug = _slugify("pkg", f"pypi-{pkg}")
                batch.entries.append(
                    IndexedEntry(
                        slug=pslug,
                        title=f"Python Package {pkg} {ver}".strip(),
                        content=f"Python dependency {pkg}{ver} declared in {rel_path}.",
                        domain="cybersec",
                        source=rel_path,
                        aliases=pkg,
                        tags="sbom,pypi,dependency",
                    )
                )
                batch.edges.append(IndexedEdge(proj_slug, pslug, "depende_de", weight=1.1, scope="cybersec"))
        elif fpath.name == "pyproject.toml":
            for m in re.finditer(r'"([A-Za-z0-9_\-\.]+)\s*([<>=!~][^"]*)?"', text):
                pkg = m.group(1)
                if len(pkg) < 2 or pkg.lower() in ("setuptools", "wheel"):
                    continue
                pslug = _slugify("pkg", f"pypi-{pkg}")
                batch.entries.append(
                    IndexedEntry(
                        slug=pslug,
                        title=f"Python Dependency {pkg}",
                        content=f"Dependency {pkg} ({m.group(2) or 'any'}) in {rel_path}.",
                        domain="cybersec",
                        source=rel_path,
                        aliases=pkg,
                        tags="sbom,pypi",
                    )
                )
                batch.edges.append(IndexedEdge(proj_slug, pslug, "depende_de", weight=1.0, scope="cybersec"))

    return batch


def index_docs(root: Path, guard: WorkspaceGuard, max_files: int = 80) -> IndexBatch:
    batch = IndexBatch()
    for fpath in _iter_safe_files(root, guard, {".md", ".rst"}, max_files):
        try:
            raw = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        text, n_red = redact_secrets(raw)
        batch.secrets_redacted += n_red
        batch.files_scanned += 1
        rel_path = str(fpath.relative_to(root))

        matches = list(_MD_HEADING_RE.finditer(text))
        if not matches:
            slug = _slugify("doc", rel_path)
            batch.entries.append(
                IndexedEntry(
                    slug=slug,
                    title=fpath.name,
                    content=text[:800],
                    domain="general",
                    source=rel_path,
                    tags="docs",
                )
            )
            continue

        prev_slug: str | None = None
        for idx, m in enumerate(matches[:20]):
            title = m.group(2).strip()
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            body = text[start:end].strip()[:600]
            slug = _slugify("doc", f"{rel_path}#{idx}-{title[:32]}")
            batch.entries.append(
                IndexedEntry(
                    slug=slug,
                    title=f"{fpath.name}: {title}",
                    content=body or title,
                    domain="general",
                    source=rel_path,
                    aliases=title,
                    tags="docs,markdown",
                )
            )
            if prev_slug is not None:
                batch.edges.append(IndexedEdge(prev_slug, slug, "precede", weight=0.9, scope="general"))
            prev_slug = slug

    return batch
