# Security Policy

## Threat Model & Safety Guarantees

`vram-sizer` is designed as an offline, strictly read-only calculator:

1. **Zero Network Calls:** `vram-sizer` never contacts external APIs, never downloads model weights, and never phones home.
2. **Zero Filesystem Writes:** `vram-sizer` never writes, modifies, or deletes files.
3. **Zero Command Execution:** Never spawns subprocesses or executes user-supplied input.
4. **Bounded JSON Reads & Redaction:** Custom JSON architecture reads are capped at 5 MiB. Absolute user home paths (`C:\Users\<name>`, `/home/<name>`, `/Users/<name>`) and sensitive secret patterns are scrubbed from diagnostic and error messages, enforced by automated canary tests.
5. **Zero Runtime Dependencies:** Python standard library only.

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.3.x` | Yes |
| `0.2.x` | Security fixes |
| `0.1.x` | Security fixes |

## Reporting a Vulnerability

Please report security issues privately via GitHub Private Vulnerability Reporting:
`https://github.com/Peyman-Neliman/vram-sizer/security/advisories/new`
