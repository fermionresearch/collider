# Fermion Collider (Open-Source CLI)

**A clean, zero-dependency, Apache-2.0 local agent CLI for Neutrino-2 and any OpenAI-compatible local server (`http://127.0.0.1:8000/v1`).**

Inspect every line, fork freely, register custom Python tools in 10 lines, or attach any stdio MCP server.

---

## Architecture

Fermion Research ships two complementary open-interface components:

1. **`pip install fermion-research`** (Core Local Runtime + Browser Studio UI + OpenAI API)
   - Runs `Neutrino-2` locally on Apple Silicon with Metal 4, Fermion-KV (`32K` to `131K`), and lossless speculative decoding.
   - Commands: `fermion chat neutrino-2`, `fermion serve neutrino-2`, `fermion studio neutrino-2`.
2. **`fermion-collider`** (This Repo, Apache-2.0 Open-Source Agent CLI)
   - Pure Python stdlib client + extensible tool registry + MCP stdio bridge.
   - Connects directly to `http://127.0.0.1:8000/v1` (or automatically spawns `fermion serve neutrino-2` if no server is running).

---

## Quickstart

```bash
# 1. Install the Neutrino-2 local runtime + OpenAI API
pip install -U fermion-research

# 2. Install the open-source Collider CLI
pip install "git+https://github.com/fermionresearch/collider"
# or, from a clone: git clone https://github.com/fermionresearch/collider && cd collider && pip install -e .

# 3. Start Neutrino-2 (or let `collider` auto-start it on demand)
fermion serve neutrino-2

# 4. Run interactive agent mode or a one-shot coding task
collider
collider "Inspect this directory and run the unit tests"

# 5. Control KV cache mode and context length cleanly
collider --kv auto --ctx 32k          # Fermion-KV (Balanced), default
collider --kv compact --ctx 131k      # Fermion-KV (Compact) for ultra-low RAM 131K
collider --kv fp16                    # FP16 (Standard) uncompressed KV cache
```

---

## KV Cache Modes (`--kv`)

| Flag | Display Name | When to Use |
|---|---|---|
| `--kv auto` *(default)* | Fermion-KV (Balanced / Compact) | Context-aware: Balanced for 32K/65K, automatically Compact at 131K (`>= 98,304` tokens) |
| `--kv compact` | Fermion-KV (Compact) | Ultra-low RAM at any context length |
| `--kv fp16` | FP16 (Standard) | Uncompressed FP16 KV cache for A/B testing or plain baselines |

---

## Adding Custom Python Tools

Create a Python file defining `register_tools(registry)` (see `examples/custom_tool.py`):

```python
from collider_cli.tools import ToolRegistry

def register_tools(registry: ToolRegistry) -> None:
    @registry.tool(description="Count lines, words, and characters in text.")
    def word_stats(text: str) -> dict:
        return {"lines": len(text.splitlines()), "words": len(text.split()), "chars": len(text)}
```

Load it at runtime:

```bash
collider tools --tool-module examples/custom_tool.py
collider --tool-module examples/custom_tool.py "Run word_stats on README.md"
```

---

## Connecting MCP Servers

Point Collider at any standard `mcpServers` JSON file (see `examples/mcp_servers.example.json`):

```json
{
  "mcpServers": {
    "demo": {
      "command": "python3",
      "args": ["examples/mcp_tool_example.py"]
    }
  }
}
```

```bash
collider tools --mcp-config examples/mcp_servers.example.json
collider --mcp-config examples/mcp_servers.example.json "Use mcp_add to sum 17 and 23"
```

---

## Testing

```bash
python3 -m unittest discover -s tests -v
```

---

## License

Apache License 2.0. See `LICENSE`.

Fermion Collider builds on [Hermes Agent](https://github.com/NousResearch/hermes-agent) by Nous Research (MIT License). See `NOTICE` and `THIRD_PARTY_LICENSES.md`.
