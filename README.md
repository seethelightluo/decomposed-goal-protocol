# Decomposed Goal Protocol

`decomposed_goal` is a schema-governed planning artifact for agents that solve multi-step tasks with DAG dependencies. The protocol is intentionally transport-neutral: the JSON schema and operation semantics are the contribution, while MCP and function-calling are only adapters around the same backend.

Two adapters share one backend and one set of argument schemas:

- **MCP** (stdio server) — for Claude Code and any MCP client.
- **OpenAI function calling** — a client-side manifest + dispatcher for any OpenAI-compatible endpoint. No `openai` dependency; the adapter is pure stdlib.

## Protocol

The agent maintains one `decomposed_goal.json` per benchmark sample. The artifact has:

- `schema_version`: currently `decomposed-goal-v1`
- `layers`: topological planning layers
- `goals`: atomic goals named `goalN-M`
- `depends_on`: explicit dependencies on earlier-layer goals
- `carry_forward`: earlier goals carried into this layer without creating reverse dependencies
- `exports_to_next_layer`: goals made available to the next layer
- `revision_history`: every create/update/finalize operation
- `final`: submitted answer and evidence goal IDs

This design supports the row semantics:

```text
layer 4 exports: goal4-1, goal2-1
layer 5 may depend on both outputs
goal4-1 does not automatically depend on layer 3 unless it declares that dependency
```

## Tools

Both adapters expose the same four tools:

- `create_decomposed_goal`: create the initial artifact
- `update_decomposed_goal`: patch goal status, evidence, outputs, layer exports, metadata, or final fields
- `read_decomposed_goal`: read and validate the current artifact
- `finalize_decomposed_goal`: mark the artifact as submitted or failed

The tool argument schemas live in `decomposed_goal_mcp_server.py` and are exported verbatim to `decomposed_goal_tools.schema.json` (transport-neutral) and `decomposed_goal_openai_tools.json` (OpenAI function-calling manifest). Both adapters route execution through one `dispatch_tool`, so behaviour and error reporting (`{"ok": false, "error": ...}`) are identical.

## Install

```bash
git clone https://github.com/seethelightluo/decomposed-goal-protocol.git
cd decomposed-goal-protocol
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
decomposed-goal-mcp --self-test /tmp/decomposed-goal-selftest
```

You can also run the server directly:

```bash
python3 decomposed_goal_mcp_server.py --self-test /tmp/decomposed-goal-selftest
python3 decomposed_goal_mcp_server.py --stdio
```

## Use With Claude Code

Add the MCP server to Claude Code. Use a per-run root so each benchmark sample writes its own isolated `decomposed_goal.json`.

```bash
claude mcp add-json decomposed-goal '{
  "type": "stdio",
  "command": "/home/pinggu/decomposed-goal-protocol/.venv/bin/decomposed-goal-mcp",
  "args": ["--stdio"],
  "env": {
    "DECOMPOSED_GOAL_ROOT": "/home/pinggu/benchmark-runs"
  }
}' --scope user
```

Verify:

```bash
claude mcp get decomposed-goal
claude mcp list
```

In the benchmark prompt, keep the instruction short:

```text
You must use the decomposed_goal tools to create and maintain the plan in <sample-run-dir>/decomposed_goal.json.
Update the artifact after meaningful tool calls or when a dependency/output changes.
Finalize it before submitting the task answer.
```

For sample isolation, pass a different `goal_path` for every task, for example:

```text
/home/pinggu/benchmark-runs/aar/hard-sample_071/decomposed_goal.json
```

## Use With OpenAI Function Calling

Function calling is a client-side convention, so there is no server to run. Import the manifest and dispatcher from any harness that drives an OpenAI-compatible endpoint:

```python
from decomposed_goal_mcp_server import (
    build_openai_tools,
    parse_openai_tool_call,
    dispatch_tool,
)

tools = build_openai_tools()  # pass this as the tools= argument
# ...send messages+tools to the model; for each choice.message.tool_calls:
for tool_call in tool_calls:
    name, arguments = parse_openai_tool_call(tool_call)  # decodes JSON-string args
    result = dispatch_tool(name, arguments)              # same backend as MCP
    # feed `result` back as a tool result for the next turn
```

Emit the manifest to disk for inspection or static config:

```bash
decomposed-goal-mcp --write-openai-tools decomposed_goal_openai_tools.json
```

The manifest is valid for OpenAI function calling in the default (non-strict) mode. OpenAI `strict: true` is intentionally unsupported because the schemas allow `additionalProperties` and optional fields.

## Validation

The backend validates:

- schema version and artifact type
- unique goal IDs
- goal IDs matching their layer (`goal3-2` belongs to layer 3)
- no same-layer or future-layer dependencies
- `carry_forward` only references earlier-layer goals
- `exports_to_next_layer` does not reference future-layer goals
- final evidence goal IDs reference known goals
- revision number and revision history are maintained by the tool layer

The JSON Schema validates structure; the Python backend performs cross-reference checks that JSON Schema alone cannot express cleanly.

## Evaluation

The repository also includes a transport-neutral evaluator:

```bash
decomposed-goal-eval examples/decomposed_goal.example.json --pretty
decomposed-goal-eval examples/decomposed_goal.example.json \
  --action-log examples/action_log.example.jsonl --pretty
```

It reports these metrics:

- `schema_valid`: JSON Schema plus backend semantic validation passed
- `dependency_closed`: all dependencies and carry/export references are known and layer-valid
- `revision_history_valid`: revision history is contiguous from `1..revision`
- `checkpoint_evidence`: completed goals have evidence, tool calls, or output
- `plan_action_consistency`: recorded artifact tool calls match an optional external JSONL action log

`plan_action_consistency` is marked `not_applicable` when no action log is supplied.

## Benchmark Adapter Notes

See `docs/benchmark_adapter_notes.md` for AAR, OdysseyBench, and tau2-bench integration notes.
