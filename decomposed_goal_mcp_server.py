#!/usr/bin/env python3
"""Dual-protocol tools for a schema-governed decomposed-goal artifact.

The protocol is intentionally transport-neutral. The functions in this file are
the backend implementation, exposed through two adapters that share the same
argument schemas and backend functions:

* **MCP** (stdio server) -- consumed by Claude Code via ``--stdio``.
* **OpenAI function calling** -- a client-side convention, not a server. Any
  harness driving an OpenAI-compatible endpoint imports
  :func:`build_openai_tools` for the manifest and :func:`dispatch_tool` to
  execute the model's tool calls. No ``openai`` dependency is required: the
  adapter is pure stdlib, mirroring how MCP is only one adapter rather than the
  protocol itself.

Both adapters route through :func:`dispatch_tool`, so behaviour and error
reporting (``{"ok": False, "error": ...}``) are identical across transports.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


SCHEMA_VERSION = "decomposed-goal-v1"
ARTIFACT_TYPE = "decomposed_goal"
VALID_STATES = {"planning", "running", "submitted", "failed"}
VALID_GOAL_STATUSES = {"pending", "in_progress", "done", "blocked", "revised", "skipped"}
VALID_FINAL_STATUSES = {"pending", "submitted", "failed"}


CREATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["goal_path", "sample_id", "layers"],
    "properties": {
        "goal_path": {
            "type": "string",
            "description": "Absolute or relative path where decomposed_goal.json should be written.",
        },
        "sample_id": {"type": "string", "minLength": 1},
        "source": {"type": "object", "additionalProperties": True},
        "state": {"type": "string", "enum": sorted(VALID_STATES), "default": "planning"},
        "dependency_rule": {"type": "string"},
        "metadata": {"type": "object", "additionalProperties": True},
        "layers": {
            "type": "array",
            "minItems": 1,
            "description": "Layer list. Goals can omit evidence/tool_calls/output/confidence/notes; defaults are filled.",
            "items": {"type": "object", "additionalProperties": True},
        },
        "overwrite": {"type": "boolean", "default": False},
        "reason": {"type": "string", "default": "initial decomposed goal plan"},
    },
}

UPDATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["goal_path"],
    "properties": {
        "goal_path": {"type": "string"},
        "reason": {"type": "string", "default": "updated decomposed goal"},
        "state": {"type": "string", "enum": sorted(VALID_STATES)},
        "metadata_patch": {"type": "object", "additionalProperties": True},
        "goal_updates": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": True,
                "required": ["id"],
                "properties": {
                    "id": {"type": "string"},
                    "content": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                    "status": {"type": "string", "enum": sorted(VALID_GOAL_STATUSES)},
                    "evidence": {"type": "array", "items": {"type": "object"}},
                    "tool_calls": {"type": "array", "items": {"type": "object"}},
                    "output": {},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "notes": {"type": "string"},
                    "started_at": {"type": ["string", "null"]},
                    "completed_at": {"type": ["string", "null"]},
                },
            },
        },
        "add_goals": {
            "type": "array",
            "description": "New goals with a required layer field.",
            "items": {
                "type": "object",
                "additionalProperties": True,
                "required": ["layer", "id", "content"],
            },
        },
        "layer_updates": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["layer"],
                "properties": {
                    "layer": {"type": "integer", "minimum": 1},
                    "carry_forward": {"type": "array", "items": {"type": "string"}},
                    "exports_to_next_layer": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "final": {"type": "object", "additionalProperties": True},
    },
}

READ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["goal_path"],
    "properties": {
        "goal_path": {"type": "string"},
        "include_validation": {"type": "boolean", "default": True},
    },
}

FINALIZE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["goal_path", "status"],
    "properties": {
        "goal_path": {"type": "string"},
        "status": {"type": "string", "enum": ["submitted", "failed"]},
        "answer": {},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1, "default": 1.0},
        "evidence_goal_ids": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string", "default": ""},
        "reason": {"type": "string", "default": "finalized decomposed goal"},
    },
}


TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "create_decomposed_goal": CREATE_SCHEMA,
    "update_decomposed_goal": UPDATE_SCHEMA,
    "read_decomposed_goal": READ_SCHEMA,
    "finalize_decomposed_goal": FINALIZE_SCHEMA,
}

# Single source of truth for tool descriptions. Both adapters (MCP
# ``list_tools`` and the OpenAI function manifest) read from here so the two
# protocols cannot drift.
TOOL_DESCRIPTIONS: dict[str, str] = {
    "create_decomposed_goal": (
        "Create a schema-governed decomposed-goal artifact and write it to goal_path."
    ),
    "update_decomposed_goal": (
        "Patch goal states, evidence, outputs, dependencies, layers, metadata, "
        "or final fields. Every call appends a revision_history entry."
    ),
    "read_decomposed_goal": (
        "Read and validate the current decomposed-goal artifact at goal_path."
    ),
    "finalize_decomposed_goal": (
        "Finalize the decomposed-goal artifact as submitted or failed and stamp "
        "submitted_at. Implemented as a constrained update_decomposed_goal."
    ),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_path(path: str) -> Path:
    raw = Path(path).expanduser()
    if not raw.is_absolute():
        raw = Path.cwd() / raw
    resolved = raw.resolve()
    allowed_root = os.environ.get("DECOMPOSED_GOAL_ROOT")
    if allowed_root:
        root = Path(allowed_root).expanduser().resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"goal_path must be under DECOMPOSED_GOAL_ROOT={root}: {resolved}") from exc
    return resolved


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        tmp_name = handle.name
    Path(tmp_name).replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"decomposed goal not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"decomposed goal must be a JSON object: {path}")
    return data


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    raise ValueError(f"expected list, got {type(value).__name__}")


def _normalize_evidence(items: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in _as_list(items):
        if isinstance(item, str):
            out.append({"summary": item, "timestamp": _utc_now()})
        elif isinstance(item, dict):
            entry = dict(item)
            entry.setdefault("summary", "")
            out.append(entry)
        else:
            raise ValueError("evidence items must be strings or objects")
    return out


def _normalize_tool_calls(items: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in _as_list(items):
        if not isinstance(item, dict):
            raise ValueError("tool_calls items must be objects")
        entry = dict(item)
        if not entry.get("tool_name"):
            raise ValueError("tool_call.tool_name is required")
        out.append(entry)
    return out


def _normalize_goal(raw_goal: dict[str, Any], *, layer_num: int | None = None) -> dict[str, Any]:
    if not isinstance(raw_goal, dict):
        raise ValueError("goal must be an object")
    goal = dict(raw_goal)
    goal_id = goal.get("id")
    if not isinstance(goal_id, str) or not goal_id:
        raise ValueError("goal.id is required")
    if not goal_id.startswith("goal") or "-" not in goal_id:
        raise ValueError(f"goal.id should follow goalN-M form: {goal_id}")
    if layer_num is not None and not goal_id.startswith(f"goal{layer_num}-"):
        raise ValueError(f"goal id {goal_id} must match layer {layer_num}")
    content = goal.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"goal.content is required for {goal_id}")
    status = goal.get("status", "pending")
    if status not in VALID_GOAL_STATUSES:
        raise ValueError(f"invalid status for {goal_id}: {status}")
    confidence = float(goal.get("confidence", 0.0))
    if confidence < 0 or confidence > 1:
        raise ValueError(f"goal.confidence must be between 0 and 1 for {goal_id}")
    return {
        "id": goal_id,
        "content": content,
        "depends_on": list(dict.fromkeys(str(x) for x in _as_list(goal.get("depends_on", [])))),
        "status": status,
        "evidence": _normalize_evidence(goal.get("evidence", [])),
        "tool_calls": _normalize_tool_calls(goal.get("tool_calls", [])),
        "output": goal.get("output"),
        "confidence": confidence,
        "notes": str(goal.get("notes", "")),
        "started_at": goal.get("started_at"),
        "completed_at": goal.get("completed_at"),
    }


def _normalize_layer(raw_layer: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw_layer, dict):
        raise ValueError("layer must be an object")
    if "layer" not in raw_layer:
        raise ValueError("layer.layer is required")
    layer_num = int(raw_layer.get("layer"))
    if layer_num < 1:
        raise ValueError(f"layer.layer must be >= 1, got {layer_num}")
    goals = [_normalize_goal(goal, layer_num=layer_num) for goal in _as_list(raw_layer.get("goals", []))]
    return {
        "layer": layer_num,
        "goals": goals,
        "carry_forward": list(dict.fromkeys(str(x) for x in _as_list(raw_layer.get("carry_forward", [])))),
        "exports_to_next_layer": list(dict.fromkeys(str(x) for x in _as_list(raw_layer.get("exports_to_next_layer", [])))),
    }


def _goal_index(doc: dict[str, Any]) -> dict[str, tuple[int, dict[str, Any]]]:
    result: dict[str, tuple[int, dict[str, Any]]] = {}
    for layer in doc.get("layers", []):
        layer_num = int(layer.get("layer"))
        for goal in layer.get("goals", []):
            goal_id = goal.get("id")
            if goal_id in result:
                raise ValueError(f"duplicate goal id: {goal_id}")
            result[goal_id] = (layer_num, goal)
    return result


def validate_document(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if doc.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION}")
    if doc.get("artifact_type") != ARTIFACT_TYPE:
        errors.append(f"artifact_type must be {ARTIFACT_TYPE}")
    if doc.get("state") not in VALID_STATES:
        errors.append(f"invalid state: {doc.get('state')}")
    if not isinstance(doc.get("revision"), int) or doc.get("revision", 0) < 1:
        errors.append("revision must be an integer >= 1")
    layers = doc.get("layers")
    if not isinstance(layers, list) or not layers:
        errors.append("layers must be a non-empty list")
        return errors

    layer_numbers: set[int] = set()
    try:
        goals = _goal_index(doc)
    except ValueError as exc:
        errors.append(str(exc))
        goals = {}

    for layer in layers:
        layer_num = layer.get("layer")
        if not isinstance(layer_num, int) or layer_num < 1:
            errors.append(f"invalid layer number: {layer_num}")
            continue
        if layer_num in layer_numbers:
            errors.append(f"duplicate layer number: {layer_num}")
        layer_numbers.add(layer_num)
        for goal in layer.get("goals", []):
            goal_id = goal.get("id")
            if goal.get("status") not in VALID_GOAL_STATUSES:
                errors.append(f"invalid status for {goal_id}: {goal.get('status')}")
            for dep_id in goal.get("depends_on", []):
                if dep_id not in goals:
                    errors.append(f"{goal_id} depends on unknown goal {dep_id}")
                    continue
                dep_layer, _ = goals[dep_id]
                if dep_layer >= layer_num:
                    errors.append(f"{goal_id} depends on same-or-future-layer goal {dep_id}")
        for ref_id in layer.get("carry_forward", []):
            if ref_id not in goals:
                errors.append(f"layer {layer_num} carry_forward references unknown goal {ref_id}")
                continue
            ref_layer, _ = goals[ref_id]
            if ref_layer >= layer_num:
                errors.append(f"layer {layer_num} carry_forward must reference earlier-layer goal {ref_id}")
        for ref_id in layer.get("exports_to_next_layer", []):
            if ref_id not in goals:
                errors.append(f"layer {layer_num} exports_to_next_layer references unknown goal {ref_id}")
                continue
            ref_layer, _ = goals[ref_id]
            if ref_layer > layer_num:
                errors.append(f"layer {layer_num} exports_to_next_layer references future-layer goal {ref_id}")

    final = doc.get("final")
    if not isinstance(final, dict):
        errors.append("final must be an object")
    elif final.get("status") not in VALID_FINAL_STATUSES:
        errors.append(f"invalid final.status: {final.get('status')}")
    else:
        for goal_id in final.get("evidence_goal_ids", []):
            if goal_id not in goals:
                errors.append(f"final.evidence_goal_ids references unknown goal {goal_id}")
    return errors


def _raise_if_invalid(doc: dict[str, Any]) -> None:
    errors = validate_document(doc)
    if errors:
        raise ValueError("; ".join(errors))


def _append_revision(doc: dict[str, Any], reason: str, changes: list[str]) -> None:
    doc["revision"] = int(doc.get("revision", 0)) + 1
    doc.setdefault("revision_history", []).append({
        "revision": doc["revision"],
        "reason": reason or "updated decomposed goal",
        "changed_at": _utc_now(),
        "changes": changes,
    })


def create_decomposed_goal(args: dict[str, Any]) -> dict[str, Any]:
    path = _resolve_path(str(args["goal_path"]))
    overwrite = bool(args.get("overwrite", False))
    if path.exists() and not overwrite:
        raise ValueError(f"refusing to overwrite existing decomposed goal: {path}")
    state = args.get("state", "planning")
    if state not in VALID_STATES:
        raise ValueError(f"invalid state: {state}")
    layers = [_normalize_layer(layer) for layer in _as_list(args["layers"])]
    doc = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": ARTIFACT_TYPE,
        "sample_id": str(args["sample_id"]),
        "source": dict(args.get("source", {})),
        "state": state,
        "dependency_rule": str(args.get(
            "dependency_rule",
            "each layer depends on exported outputs from earlier layers unless explicit dependencies are set",
        )),
        "revision": 1,
        "metadata": dict(args.get("metadata", {})),
        "revision_history": [{
            "revision": 1,
            "reason": str(args.get("reason") or "initial decomposed goal plan"),
            "changed_at": _utc_now(),
            "changes": ["created decomposed goal artifact"],
        }],
        "layers": layers,
        "final": {
            "status": "pending",
            "answer": None,
            "confidence": 0.0,
            "evidence_goal_ids": [],
            "submitted_at": None,
            "notes": "",
        },
    }
    _raise_if_invalid(doc)
    _atomic_write_json(path, doc)
    return {
        "ok": True,
        "goal_path": str(path),
        "revision": doc["revision"],
        "validation_errors": [],
        "decomposed_goal": doc,
    }


def update_decomposed_goal(args: dict[str, Any]) -> dict[str, Any]:
    path = _resolve_path(str(args["goal_path"]))
    doc = _read_json(path)
    _raise_if_invalid(doc)
    changes: list[str] = []

    if "state" in args and args["state"] is not None:
        state = args["state"]
        if state not in VALID_STATES:
            raise ValueError(f"invalid state: {state}")
        if state != doc.get("state"):
            doc["state"] = state
            changes.append(f"state set to {state}")

    if args.get("metadata_patch"):
        doc.setdefault("metadata", {}).update(dict(args["metadata_patch"]))
        changes.append("metadata patched")

    goals = _goal_index(doc)
    for update in _as_list(args.get("goal_updates", [])):
        goal_id = update["id"]
        if goal_id not in goals:
            raise ValueError(f"unknown goal id: {goal_id}")
        layer_num, goal = goals[goal_id]
        merged = dict(goal)
        merged.update({k: v for k, v in update.items() if k != "id"})
        normalized = _normalize_goal(merged, layer_num=layer_num)
        goal.clear()
        goal.update(normalized)
        changes.append(f"updated {goal_id}")

    for raw_goal in _as_list(args.get("add_goals", [])):
        layer_num = int(raw_goal["layer"])
        layer = next((item for item in doc["layers"] if item["layer"] == layer_num), None)
        if layer is None:
            layer = {
                "layer": layer_num,
                "goals": [],
                "carry_forward": [],
                "exports_to_next_layer": [],
            }
            doc["layers"].append(layer)
            doc["layers"].sort(key=lambda item: item["layer"])
        goal_data = dict(raw_goal)
        goal_data.pop("layer", None)
        new_goal = _normalize_goal(goal_data, layer_num=layer_num)
        if new_goal["id"] in _goal_index(doc):
            raise ValueError(f"duplicate goal id: {new_goal['id']}")
        layer["goals"].append(new_goal)
        changes.append(f"added {new_goal['id']}")

    # Rebuild index after potential adds.
    _goal_index(doc)
    for layer_update in _as_list(args.get("layer_updates", [])):
        layer_num = int(layer_update["layer"])
        layer = next((item for item in doc["layers"] if item["layer"] == layer_num), None)
        if layer is None:
            raise ValueError(f"unknown layer: {layer_num}")
        if "carry_forward" in layer_update:
            layer["carry_forward"] = list(dict.fromkeys(str(x) for x in _as_list(layer_update["carry_forward"])))
            changes.append(f"updated layer {layer_num} carry_forward")
        if "exports_to_next_layer" in layer_update:
            layer["exports_to_next_layer"] = list(dict.fromkeys(str(x) for x in _as_list(layer_update["exports_to_next_layer"])))
            changes.append(f"updated layer {layer_num} exports_to_next_layer")

    if args.get("final"):
        final_patch = dict(args["final"])
        doc.setdefault("final", {}).update(final_patch)
        changes.append("final patched")

    if not changes:
        changes.append("no-op update")
    _append_revision(doc, str(args.get("reason") or "updated decomposed goal"), changes)
    _raise_if_invalid(doc)
    _atomic_write_json(path, doc)
    return {
        "ok": True,
        "goal_path": str(path),
        "revision": doc["revision"],
        "changes": changes,
        "validation_errors": [],
        "decomposed_goal": doc,
    }


def read_decomposed_goal(args: dict[str, Any]) -> dict[str, Any]:
    path = _resolve_path(str(args["goal_path"]))
    doc = _read_json(path)
    errors = validate_document(doc) if args.get("include_validation", True) else []
    return {
        "ok": not errors,
        "goal_path": str(path),
        "revision": doc.get("revision"),
        "validation_errors": errors,
        "decomposed_goal": doc,
    }


def finalize_decomposed_goal(args: dict[str, Any]) -> dict[str, Any]:
    status = args["status"]
    if status not in {"submitted", "failed"}:
        raise ValueError(f"invalid finalize status: {status}")
    final_patch = {
        "status": status,
        "answer": args.get("answer"),
        "confidence": float(args.get("confidence", 1.0)),
        "evidence_goal_ids": list(dict.fromkeys(str(x) for x in _as_list(args.get("evidence_goal_ids", [])))),
        "submitted_at": _utc_now(),
        "notes": str(args.get("notes", "")),
    }
    update_args = {
        "goal_path": args["goal_path"],
        "reason": args.get("reason") or "finalized decomposed goal",
        "state": "submitted" if status == "submitted" else "failed",
        "final": final_patch,
    }
    return update_decomposed_goal(update_args)


BACKEND_TOOLS = {
    "create_decomposed_goal": create_decomposed_goal,
    "update_decomposed_goal": update_decomposed_goal,
    "read_decomposed_goal": read_decomposed_goal,
    "finalize_decomposed_goal": finalize_decomposed_goal,
}


def dispatch_tool(name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Execute a decomposed-goal tool by name.

    Shared by the MCP adapter and any function-calling harness (OpenAI or
    otherwise). Returns the backend's result dict on success and
    ``{"ok": False, "error": "..."}`` on failure instead of raising, so either
    transport can hand the message straight back to the model. Unknown tool
    names also list the available tools to help the model self-correct.
    """
    if name not in BACKEND_TOOLS:
        return {
            "ok": False,
            "error": f"unknown tool: {name}",
            "available_tools": sorted(BACKEND_TOOLS),
        }
    try:
        return BACKEND_TOOLS[name](arguments or {})
    except Exception as exc:  # noqa: BLE001 -- surface message to the model
        return {"ok": False, "error": str(exc)}


# --------------------------------------------------------------------------- #
# OpenAI function-calling adapter (client-side; no server, no openai import). #
# --------------------------------------------------------------------------- #


def build_openai_tools() -> list[dict[str, Any]]:
    """Build the OpenAI function-calling tool manifest.

    Each entry is ``{"type": "function", "function": {name, description,
    parameters}}`` where ``parameters`` is exactly the JSON Schema used by the
    MCP ``inputSchema`` -- the two protocols share one schema source. The
    manifest is valid for OpenAI function calling in the default (non-strict)
    mode. OpenAI ``strict: true`` is intentionally unsupported because the
    schemas allow ``additionalProperties`` and optional fields; flip those off
    (and add all keys to ``required``) before enabling strict mode.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": TOOL_DESCRIPTIONS.get(name, ""),
                "parameters": schema,
            },
        }
        for name, schema in TOOL_SCHEMAS.items()
    ]


def parse_openai_arguments(raw: Any) -> dict[str, Any]:
    """Decode an OpenAI ``tool_call.arguments`` value into a dict.

    OpenAI returns arguments as a JSON string; some compatible endpoints and
    the Anthropic shape already hand back a dict. Accept either (and empty/null
    as ``{}``).
    """
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        return json.loads(text)
    raise ValueError(f"unsupported arguments type: {type(raw).__name__}")


def parse_openai_tool_call(tool_call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Extract ``(name, arguments)`` from a single OpenAI tool_call entry.

    Accepts the canonical OpenAI shape (``function.name`` /
    ``function.arguments``) and the flatter ``{"name", "arguments"}`` shape
    some compatible servers emit.
    """
    if not isinstance(tool_call, dict):
        raise ValueError("tool_call must be an object")
    nested = tool_call.get("function")
    source = nested if isinstance(nested, dict) else tool_call
    name = source.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("tool_call.name is required")
    return name, parse_openai_arguments(source.get("arguments"))


def _json_result(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)


async def run_stdio() -> None:
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server
    import mcp.types as types

    server = Server("decomposed-goal")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name="create_decomposed_goal",
                description="Create a schema-governed decomposed-goal artifact.",
                inputSchema=CREATE_SCHEMA,
            ),
            types.Tool(
                name="update_decomposed_goal",
                description="Patch goal states, evidence, outputs, dependencies, layers, metadata, or final fields.",
                inputSchema=UPDATE_SCHEMA,
            ),
            types.Tool(
                name="read_decomposed_goal",
                description="Read and validate the current decomposed-goal artifact.",
                inputSchema=READ_SCHEMA,
            ),
            types.Tool(
                name="finalize_decomposed_goal",
                description="Finalize the decomposed-goal artifact as submitted or failed.",
                inputSchema=FINALIZE_SCHEMA,
            ),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.TextContent]:
        # Routes through the same dispatch_tool the OpenAI adapter uses, so MCP
        # and function calling share one error/reporting contract.
        payload = dispatch_tool(name, arguments)
        return [types.TextContent(type="text", text=_json_result(payload))]

    async with stdio_server() as streams:
        await server.run(streams[0], streams[1], server.create_initialization_options())


def _write_tool_schemas(path: Path) -> None:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "transport": "neutral-tool-schemas",
        "tools": TOOL_SCHEMAS,
    }
    _atomic_write_json(path, payload)


def _write_openai_tools(path: Path) -> None:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "transport": "openai-function-calling",
        "strict": False,
        "tools": build_openai_tools(),
    }
    _atomic_write_json(path, payload)


def _self_test(tmp_dir: Path) -> None:
    goal_path = tmp_dir / "decomposed_goal.json"
    created = create_decomposed_goal({
        "goal_path": str(goal_path),
        "sample_id": "self-test",
        "source": {"benchmark": "self-test"},
        "layers": [
            {
                "layer": 1,
                "goals": [
                    {"id": "goal1-1", "content": "read task input", "exports_to_next_layer": []}
                ],
                "exports_to_next_layer": ["goal1-1"],
            },
            {
                "layer": 2,
                "goals": [
                    {"id": "goal2-1", "content": "solve using input", "depends_on": ["goal1-1"]}
                ],
                "exports_to_next_layer": ["goal2-1"],
            },
        ],
        "overwrite": True,
    })
    assert created["ok"], created
    updated = update_decomposed_goal({
        "goal_path": str(goal_path),
        "reason": "mark first goal done",
        "state": "running",
        "goal_updates": [
            {
                "id": "goal1-1",
                "status": "done",
                "output": "input read",
                "confidence": 1.0,
                "evidence": [{"summary": "self-test evidence"}],
            }
        ],
    })
    assert updated["ok"], updated
    finalized = finalize_decomposed_goal({
        "goal_path": str(goal_path),
        "status": "submitted",
        "answer": "ok",
        "confidence": 1.0,
        "evidence_goal_ids": ["goal2-1"],
    })
    assert finalized["ok"], finalized
    read_back = read_decomposed_goal({"goal_path": str(goal_path)})
    assert read_back["ok"], read_back

    # ---- OpenAI function-calling adapter path (no API key needed) ----
    tools = build_openai_tools()
    assert len(tools) == len(TOOL_SCHEMAS), tools
    for entry in tools:
        assert entry["type"] == "function"
        fn = entry["function"]
        assert fn["name"] in BACKEND_TOOLS
        assert fn["description"], f"missing description for {fn['name']}"
        assert fn["parameters"]["type"] == "object"

    # parse_openai_arguments accepts None, dicts, and JSON strings.
    assert parse_openai_arguments(None) == {}
    assert parse_openai_arguments({"goal_path": "x"}) == {"goal_path": "x"}
    assert parse_openai_arguments('{"goal_path": "x"}') == {"goal_path": "x"}

    # A model-emitted tool call with stringified arguments dispatches through
    # the same backend as MCP. Use a second goal_path so create does not refuse.
    goal_path_2 = tmp_dir / "decomposed_goal_openai.json"
    simulated_tool_call = {
        "id": "call_openai_1",
        "type": "function",
        "function": {
            "name": "create_decomposed_goal",
            "arguments": json.dumps({
                "goal_path": str(goal_path_2),
                "sample_id": "openai-self-test",
                "layers": [
                    {
                        "layer": 1,
                        "goals": [{"id": "goal1-1", "content": "openai-path goal"}],
                        "exports_to_next_layer": ["goal1-1"],
                    },
                ],
            }),
        },
    }
    name, openai_args = parse_openai_tool_call(simulated_tool_call)
    assert name == "create_decomposed_goal"
    created_via_openai = dispatch_tool(name, openai_args)
    assert created_via_openai["ok"], created_via_openai
    assert created_via_openai["goal_path"] == str(goal_path_2.resolve())

    # Unknown tool names are reported, not raised, and list what is available.
    unknown = dispatch_tool("does_not_exist", {})
    assert unknown["ok"] is False and "available_tools" in unknown

    print(_json_result({
        "ok": True,
        "mcp_goal_path": str(goal_path),
        "mcp_revision": read_back["revision"],
        "openai_goal_path": created_via_openai["goal_path"],
        "openai_manifest_tools": [t["function"]["name"] for t in tools],
    }))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdio", action="store_true", help="Run the MCP stdio server.")
    parser.add_argument("--write-tool-schemas", type=Path, help="Write transport-neutral tool schemas to this JSON file.")
    parser.add_argument("--write-openai-tools", type=Path, help="Write the OpenAI function-calling manifest to this JSON file.")
    parser.add_argument("--self-test", type=Path, help="Run a backend self-test (MCP + OpenAI adapter paths) using the given temporary directory.")
    args = parser.parse_args()
    if args.write_tool_schemas:
        _write_tool_schemas(args.write_tool_schemas)
    if args.write_openai_tools:
        _write_openai_tools(args.write_openai_tools)
    if args.self_test:
        args.self_test.mkdir(parents=True, exist_ok=True)
        _self_test(args.self_test)
    if args.stdio:
        asyncio.run(run_stdio())
    if not (args.write_tool_schemas or args.write_openai_tools or args.self_test or args.stdio):
        parser.print_help()


if __name__ == "__main__":
    main()
