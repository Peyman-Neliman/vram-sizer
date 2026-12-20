"""Privacy path redaction and secret scrubbing utilities."""

from __future__ import annotations

import re

REDACTED = "[REDACTED]"

_WIN_USER_PATH_RE = re.compile(r"(?i)[A-Za-z]:\\Users\\[^\\/\s\"']+")
_WIN_USER_FWD_RE = re.compile(r"(?i)[A-Za-z]:/Users/[^\\/\s\"']+")
_POSIX_HOME_RE = re.compile(r"/(?:home|Users)/[^/\s\"']+")

_SECRET_KV_RE = re.compile(
    r"""(?i)\b([A-Z0-9_.-]*(?:KEY|TOKEN|SECRET|PASS|AUTH|CREDENTIAL|BEARER|PRIVATE|DSN|WEBHOOK|COOKIE)[A-Z0-9_.-]*)\s*([:=])\s*(\[REDACTED\]|"[^"]*"|'[^']*'|[^\s,;&"'\]]+)"""
)
_JSON_SECRET_KV_RE = re.compile(
    r"""(?i)("([^"]*(?:KEY|TOKEN|SECRET|PASS|AUTH|CREDENTIAL|BEARER|PRIVATE|DSN|WEBHOOK|COOKIE)[^"]*)"\s*:\s*")([^"]*)(")"""
)
_AUTH_SCHEME_RE = re.compile(r"(?i)\b(Bearer|Basic|Token)\s+(\[REDACTED\]|[^\s\"',;\]}]+)")
_PROVIDER_TOKEN_RE = re.compile(
    r"\b(?:hf_[A-Za-z0-9]{12,}|gh[pousr]_[A-Za-z0-9]{12,}|github_pat_[A-Za-z0-9_]{12,}|"
    r"sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,})\b"
)


def redact_path(path_text: str) -> str:
    """Replace absolute Windows/POSIX user home prefixes with '~'."""
    if not path_text:
        return path_text
    out = _WIN_USER_PATH_RE.sub("~", path_text)
    out = _WIN_USER_FWD_RE.sub("~", out)
    out = _POSIX_HOME_RE.sub("~", out)
    return out


def redact_text(text: str) -> str:
    """Scrub user home paths and sensitive secret tokens from diagnostic messages."""
    if not text:
        return text
    out = redact_path(text)
    out = _AUTH_SCHEME_RE.sub(lambda m: f"{m.group(1)} {REDACTED}", out)
    out = _JSON_SECRET_KV_RE.sub(lambda m: f"{m.group(1)}{REDACTED}{m.group(4)}", out)
    out = _SECRET_KV_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", out)
    out = _PROVIDER_TOKEN_RE.sub(REDACTED, out)
    return out
