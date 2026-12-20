## Summary

- What does this PR change and why?

## Quality & Safety Checklist

- [ ] Zero runtime dependencies preserved (stdlib-only)
- [ ] Zero filesystem writes / zero command execution / home-path & secret redaction preserved
- [ ] `ruff check src tests` and `ruff format --check src tests` pass
- [ ] `mypy --strict src tests` passes
- [ ] `pytest --cov=src/vram_sizer --cov-fail-under=90` passes offline
