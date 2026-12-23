"""Fermion Collider: clean, hackable open-source local agent CLI for Neutrino-2."""
from __future__ import annotations

from .agent import AgentSession, run_agent_session
from .client import (
    ColliderClient,
    KV_AUTO_COMPACT_MIN_CTX,
    KV_PUBLIC_CHOICES,
    ensure_local_server,
    kv_display_label,
    parse_ctx_tokens,
    resolve_kv_alias,
)
from .mcp import MCPServerBridge, load_mcp_servers_from_config
from .tools import ToolRegistry, ToolSpec, register_builtin_tools

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AgentSession",
    "ColliderClient",
    "KV_AUTO_COMPACT_MIN_CTX",
    "KV_PUBLIC_CHOICES",
    "MCPServerBridge",
    "ToolRegistry",
    "ToolSpec",
    "ensure_local_server",
    "kv_display_label",
    "load_mcp_servers_from_config",
    "parse_ctx_tokens",
    "register_builtin_tools",
    "resolve_kv_alias",
    "run_agent_session",
]
