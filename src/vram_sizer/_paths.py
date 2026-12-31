"""Network-safe, symlink/junction-aware path resolution (Policy P1)."""

from __future__ import annotations

import contextlib
import ctypes
import os
import stat
import sys
from pathlib import Path

from vram_sizer.models import ValidationError
from vram_sizer.redactor import redact_path

DRIVE_REMOTE = 4
IO_REPARSE_TAG_MOUNT_POINT = 0xA0000003
IO_REPARSE_TAG_SYMLINK = 0xA000000C
_LINK_REPARSE_TAGS = frozenset({IO_REPARSE_TAG_MOUNT_POINT, IO_REPARSE_TAG_SYMLINK})
_MAX_SYMLINK_HOPS = 16
# `\\?\` device paths that stay on this machine. Every other device path is refused, because the
# NT namespace can spell a share without `UNC` (`\\?\GLOBALROOT\Device\Mup\host\share`).
_LOCAL_DEVICE_ROOTS = ("volume{", "containermappeddirectories\\", "vmsmb\\")


def _get_drive_type(root: str) -> int:
    """Return Win32 GetDriveTypeW code without touching network shares (0 on non-Windows)."""
    # One positive platform test and one exit: an early `return` for non-Windows makes the rest
    # of the body unreachable for `mypy --strict` (warn_unreachable) on the Linux CI runners.
    code = 0
    if sys.platform == "win32":
        windll = getattr(ctypes, "windll", None)
        if windll is not None:
            with contextlib.suppress(AttributeError, OSError):
                code = int(windll.kernel32.GetDriveTypeW(root))
    return code


def _strip_win_device_prefix(path_text: str) -> str:
    """Normalize \\\\?\\ and \\??\\ prefixes returned by Windows readlink."""
    for prefix in ("\\\\?\\UNC\\", "\\??\\UNC\\", "//?/UNC/"):
        if path_text.upper().startswith(prefix.upper()):
            return "\\\\" + path_text[len(prefix) :]
    for prefix in ("\\\\?\\", "\\??\\", "//?/"):
        if path_text.startswith(prefix):
            rest = path_text[len(prefix) :]
            if len(rest) >= 2 and rest[0].isalpha() and rest[1] == ":":
                return rest
            # Volume mount points, container bind mounts and other NT namespace paths only
            # stay absolute (and recognisable) with their device prefix.
            return "\\\\?\\" + rest
    return path_text


def is_network_path(path_text: str) -> bool:
    """Return True if path_text targets UNC, WSL UNC, or a mapped Windows network drive.

    Performs zero filesystem I/O so Windows never triggers SMB/NTLM negotiation.
    """
    if not path_text:
        return False
    norm = _strip_win_device_prefix(path_text.strip())
    if norm.startswith("\\\\?\\") and norm[4:].lower().startswith(_LOCAL_DEVICE_ROOTS):
        return False
    if norm.startswith(("\\\\", "//")):
        return True
    if len(norm) >= 2 and norm[0].isalpha() and norm[1] == ":":
        drive_root = f"{norm[0].upper()}:\\"
        if _get_drive_type(drive_root) == DRIVE_REMOTE:
            return True
    return False


def _is_link_stat(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    reparse_tag = getattr(st, "st_reparse_tag", 0)
    return bool(reparse_tag in _LINK_REPARSE_TAGS)


def _check_not_network(path_text: str, original_shown: str) -> None:
    if is_network_path(path_text):
        raise ValidationError(
            f"Refusing to access network or remote path '{original_shown}' "
            "(offline read-only policy). [VS-E112]"
        )


def safe_resolve(path: Path) -> Path:
    """Resolve symlinks and Windows NTFS junctions safely without probing network targets.

    Every link hop is checked against `is_network_path` BEFORE calling `lstat` or `open`
    on the target. Existing local paths are returned resolved; missing paths return
    without raising so callers report their normal file-not-found diagnostic.
    """
    raw = str(path)
    shown = redact_path(raw)
    _check_not_network(raw, shown)

    if path.is_absolute():
        current = path
    else:
        cwd_str = os.getcwd()
        _check_not_network(cwd_str, shown)
        current = Path(cwd_str) / path

    for _hop in range(_MAX_SYMLINK_HOPS):
        _check_not_network(str(current), shown)
        # Walk component-by-component so an intermediate junction/symlink pointing to a
        # UNC share is caught BEFORE lstat touches the child beneath that share.
        parts = current.parts
        if not parts:
            return current
        built = Path(parts[0])
        restarted = False
        for idx, part in enumerate(parts[1:], start=1):
            built = built / part
            _check_not_network(str(built), shown)
            try:
                st = os.lstat(built)
            except FileNotFoundError:
                return current
            except OSError:
                return current
            if _is_link_stat(st):
                try:
                    raw_target = os.readlink(built)
                except OSError as exc:
                    reason = exc.strerror or type(exc).__name__
                    raise ValidationError(
                        f"Cannot read link target for '{shown}': {reason}. [VS-E108]"
                    ) from None
                target_str = _strip_win_device_prefix(raw_target)
                _check_not_network(target_str, shown)
                target_path = Path(target_str)
                if not target_path.is_absolute():
                    target_path = built.parent / target_path
                rest = parts[idx + 1 :]
                current = target_path.joinpath(*rest) if rest else target_path
                restarted = True
                break
        if not restarted:
            return built

    raise ValidationError(
        f"Path '{shown}' exceeds maximum symlink/junction depth ({_MAX_SYMLINK_HOPS}). [VS-E112]"
    )
