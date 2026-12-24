# Fermion Collider

**The open-source agent interface for Neutrino-2 (Apache-2.0, zero dependencies). It also works with any OpenAI-compatible local server (`http://127.0.0.1:8000/v1`).**

Inspect every line, fork freely, register custom Python tools in 10 lines, or attach any stdio MCP server.

---

## Install

Collider ships with the Neutrino-2 runtime. One command installs both:

```bash
pip install -U fermion-research
```

That gives you `fermion` (chat, Studio UI and the OpenAI-compatible server) and `collider`. Neutrino-2 runs on Apple silicon Macs and on Linux x86_64 with an NVIDIA GPU.

To upgrade later, run `collider update` (or `fermion update`). It uses the tool you installed with (pip, pipx or `uv tool`); `collider --version` says when a newer release exists.

## Quickstart

```bash
# Interactive agent session (starts `fermion serve neutrino-2` for you if no server is running)
collider

# One-shot task
collider "Inspect this directory and run the unit tests"

# Chat without tools
collider chat

# Check the setup
collider doctor

# Use a server you already started
fermion serve neutrino-2
collider --no-autostart

# Context length and cache mode for the server Collider starts
collider --kv auto --ctx 32k          # Fermion-KV (Balanced), default
collider --kv compact --ctx 131k      # Fermion-KV (Compact), lowest memory at 131K
collider --kv fp16                    # FP16 (Standard) cache
```

In a session, Ctrl-C stops the current answer or tool and returns to the prompt. Ctrl-C twice, Ctrl-D or `/exit` quits.

One-shot mode exits with 0 when the task finished, 1 on an error (no server, a bad `--tool-module`), and 130 on Ctrl-C.

## Longer tasks

- **Workspace.** Tools change files only inside the directory Collider runs in. A write outside it (including through a symlink, or a shell command that writes there) asks first in an interactive session and is refused in one-shot mode. `--allow-outside-workspace` turns the question off. Reading outside the workspace, and writing to the system temp directory, never ask.
- **Shell commands** run with no stdin and no terminal, so a command that waits for input gets end-of-file instead of hanging. Each command has a timeout (120 s by default, up to 600 s) and Ctrl-C stops it with everything it started. Colour codes and progress bars are cleaned up, and long output is cut to its start and end with a note saying how much was left out.
- **Big files.** `read_file` returns the first part of a large file with its line count and reads any line range of a file of any size. Binary files are named (PNG, PDF, ZIP, ELF and more) instead of being dumped.
- **Context window.** When the conversation gets close to the server's context window, Collider shortens older tool output first, then drops the oldest exchanges, so a long session keeps going instead of failing. `/clear` starts over.
- **Loops and limits.** If the model makes the same tool call and gets the same result again and again, Collider tells it so and then asks for an answer. A turn can take up to 50 tool steps (`--max-steps`); at the limit the model summarizes what it did and what is left.

## Working on Collider itself

This repository is the source of the `collider` that fermion-research installs. To change it, install your checkout in editable mode. It installs as `collider-dev`, so it never replaces the `collider` that comes with fermion-research:

```bash
git clone https://github.com/fermionresearch/collider
cd collider
pip install -e .
collider-dev --version        # your checkout
python -m collider_cli        # the same, without the script
python3 -m unittest discover -s tests
```

`collider-dev` needs no other packages. It connects to any OpenAI-compatible server with `--base-url`, and auto-starts `fermion serve neutrino-2` when fermion-research is installed.

---

## KV Cache Modes (`--kv`)

These apply on Apple silicon. The NVIDIA engine always uses a BF16 cache.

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
      "args": ["mcp_tool_example.py"]
    }
  }
}
```

```bash
collider tools --mcp-config examples/mcp_servers.example.json
collider --mcp-config examples/mcp_servers.example.json "Use mcp_add to sum 17 and 23"
```

Relative paths in `command`, `args` and `cwd` are resolved against the config file's directory, so a config works from any directory.

Each server can also set `timeout` (seconds per tool call, default 120), `startupTimeout` (seconds to start and list tools, default 30), `prefix` (register tools as `server__tool`) and `disabled`. `COLLIDER_MCP_TIMEOUT` and `COLLIDER_MCP_STARTUP_TIMEOUT` change the defaults for all servers.

If a server fails to start, hangs or answers with malformed JSON-RPC, Collider prints one line naming the server and the reason, skips it and keeps the other servers. A tool call that times out comes back to the model as a tool error. MCP servers run in their own process group, so Ctrl-C in the terminal does not kill them mid-session, and Collider stops every MCP server and its child processes when it exits.

---

## License

Apache License 2.0. See `LICENSE`.

Fermion Collider builds on [Hermes Agent](https://github.com/NousResearch/hermes-agent) by Nous Research (MIT License). See `NOTICE` and `THIRD_PARTY_LICENSES.md`.
