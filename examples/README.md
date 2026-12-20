# Synthetic Examples

- `custom_model.json`: Synthetic 14.77B GQA architecture JSON usable directly with `vram-sizer eval -m examples/custom_model.json` or `vram-sizer matrix -m examples/custom_model.json --vram-limit 16`.
- Standard HuggingFace `config.json` files (`num_hidden_layers`, `hidden_size`, `num_attention_heads`, `num_key_value_heads`) are also supported by passing `--params <billions>`.
- `demo.gif`: 10-second animated terminal demo rendered from verbatim `vram-sizer eval` and `vram-sizer matrix` runs on built-in `qwen-2.5-32b` presets.
