"""Privacy path redaction and secret scrubbing utilities."""

from __future__ import annotations

import re

REDACTED = "[REDACTED]"
MAX_LABEL_CHARS = 200

# A user-name path segment. Spaces are allowed only when another path separator follows
# ("C:\Users\Jane Doe\x"), so free text like "C:\Users\bob is missing" keeps its tail.
_WIN_SEGMENT = r"(?:[^\\/\s\"']+(?: [^\\/\s\"']+)*(?=\\)|[^\\/\s\"']+)"
_FWD_SEGMENT = r"(?:[^\\/\s\"']+(?: [^\\/\s\"']+)*(?=/)|[^\\/\s\"']+)"

# `\\+` also matches the doubled backslashes of repr()/JSON-escaped paths, e.g. the
# "[Errno 13] Permission denied: 'C:\\\\Users\\\\bob\\\\x.json'" text of an OSError.
_WSL_UNC_HOME_RE = re.compile(
    r"(?i)\\\\+wsl(?:\$|\.localhost)\\+[^\\/\s\"']+\\+home\\+" + _WIN_SEGMENT
)
_UNC_ADMIN_SHARE_RE = re.compile(r"(?i)\\\\+[^\\/\s\"']+\\+[A-Za-z]\$\\+Users\\+" + _WIN_SEGMENT)
_WIN_USER_PATH_RE = re.compile(r"(?i)[A-Za-z]:\\+Users\\+" + _WIN_SEGMENT)
_WIN_USER_FWD_RE = re.compile(r"(?i)[A-Za-z]:/Users/" + _FWD_SEGMENT)
_POSIX_HOME_RE = re.compile(r"(?:/mnt/[A-Za-z])?/(?:home|Users)/" + _FWD_SEGMENT)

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

# C0/C1 controls (ANSI escape sequences start with ESC = \x1b) and Unicode bidi controls
# ("Trojan Source") must never reach a terminal from an untrusted config file or file name.
_UNSAFE_CHARS_RE = re.compile(
    "[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)


def redact_path(path_text: str) -> str:
    """Replace absolute Windows/UNC/WSL/POSIX user home prefixes with '~'."""
    if not path_text:
        return path_text
    out = _WSL_UNC_HOME_RE.sub("~", path_text)
    out = _UNC_ADMIN_SHARE_RE.sub("~", out)
    out = _WIN_USER_PATH_RE.sub("~", out)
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


def sanitize_label(text: str, *, max_chars: int = MAX_LABEL_CHARS) -> str:
    """Make an untrusted model/display name safe to print: redacted, no control chars, bounded."""
    cleaned = redact_text(_UNSAFE_CHARS_RE.sub("?", text))
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3] + "..."
    return cleaned
