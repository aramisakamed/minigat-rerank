"""Workspace allowlist enforcement and secret-redaction filter for `minigat-rerank-mcp`."""

from __future__ import annotations

import re
from pathlib import Path

BLOCKED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".svn",
        ".hg",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".secrets",
        "dist",
        "build",
    }
)

BLOCKED_FILE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\.env(\..+)?$", re.I),
    re.compile(r".*\.(pem|key|p12|pfx|jks|kdbx|crt|der)$", re.I),
    re.compile(r"^(id_rsa|id_ed25519|id_ecdsa|known_hosts|authorized_keys)(\..*)?$", re.I),
    re.compile(r".*(secret|credential|password|token|apikey|api_key).*\.(json|yaml|yml|toml|ini|txt|env)$", re.I),
    re.compile(r"^\.npmrc$|^\.pypirc$|^\.netrc$", re.I),
)

SECRET_CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----")),
    ("AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("OPENAI_OR_SK_KEY", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_\-]{20,}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("JWT_TOKEN", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b")),
    (
        "GENERIC_SECRET_ASSIGN",
        re.compile(
            r"(?i)\b(api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|client[_-]?secret)\s*[:=]\s*['\"]?([A-Za-z0-9_\-\/+=]{12,})['\"]?"
        ),
    ),
    (
        "DB_URL_PASSWORD",
        re.compile(r"\b(postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^:\s]+:([^@\s]{4,})@"),
    ),
)


class WorkspaceGuard:
    """Strict path allowlist guard preventing traversal and symlink escapes."""

    def __init__(self, allowed_workspaces: list[Path | str]) -> None:
        self.allowed_roots: list[Path] = [Path(w).expanduser().resolve() for w in allowed_workspaces]

    def validate_path(self, target: Path | str) -> Path:
        if not self.allowed_roots:
            raise PermissionError("No --workspace allowlist configured; workspace indexing is disabled.")
        resolved = Path(target).expanduser().resolve()
        for root in self.allowed_roots:
            if resolved == root or root in resolved.parents:
                return resolved
        raise PermissionError(f"Path '{resolved}' is outside allowlisted workspaces.")

    def is_blocked_file(self, path: Path) -> bool:
        for part in path.parts:
            if part in BLOCKED_DIR_NAMES:
                return True
        name = path.name
        return any(pat.match(name) for pat in BLOCKED_FILE_PATTERNS)


def redact_secrets(text: str) -> tuple[str, int]:
    """Redact detected secret tokens before any persistence; returns (sanitized_text, redaction_count)."""
    redacted = text
    total = 0
    for label, pat in SECRET_CONTENT_PATTERNS:
        def _repl(match: re.Match[str], _label: str = label) -> str:
            nonlocal total
            total += 1
            if _label == "GENERIC_SECRET_ASSIGN":
                return f"{match.group(1)}=[REDACTED:{_label}]"
            if _label == "DB_URL_PASSWORD":
                return f"{match.group(1)}://[REDACTED:{_label}]@"
            return f"[REDACTED:{_label}]"

        redacted = pat.sub(_repl, redacted)
    return redacted, total
