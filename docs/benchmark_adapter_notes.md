# Benchmark Adapter Notes

These notes are pre-work for connecting the same `decomposed_goal` protocol to AAR, OdysseyBench, and tau2-bench. No batch evaluation is required for this stage.

## AAR

The Amazing Agent Race already has generation-time DAG data. Its trail JSON stores `stops[].depends_on`, and its validator checks dependency coverage, acyclicity, merge shape, passcode consistency, and clue count. That is not the same as a runtime agent-maintained `goal.json`.

Important local evidence:

- `src/trail/models.py` defines `Stop.depends_on` for compositional/diamond generation.
- `scripts/validate_samples.py` validates `depends_on` in generated samples.
- `harbor-adapter/adapter.py` writes full `trail.json` under `tests/` as hidden reference data; the visible task is `instruction.md`.
- The official task contract asks the agent to write one digit to `/app/answer.txt`.

Conclusion: AAR does not already require the evaluated model to maintain a `goal.json`-style runtime artifact. The official DAG is benchmark ground truth, not an agent protocol. A goal-version Claude Code run should add this MCP server and a short prompt requirement while preserving the original answer submission.

## OdysseyBench

Local checkout:

- path: `/home/pinggu/graphyagent/benchmarks/OdysseyBench`
- git commit: `3389881`
- OfficeBench `testbed` directories copied: `166`

Execution path:

- `agent_interact.py` builds the Docker environment, prepares the Office testbed, constructs `LLMPolicy`, then loops over `policy.forward(env)` and `env.step(action)`.
- `utils/policies.py` builds the prompt from task, history, apps, and available actions, then calls `self.llm.generate(prompt)`.

Connection plan:

- `plain`: replace or wrap `LLMPolicy` with a Claude Code policy that returns the same action string format.
- `goal`: same policy plus the decomposed-goal MCP config and a prompt line requiring tool use.
- Use one output directory per task/subtask/trial. Put `decomposed_goal.json` inside that output directory to isolate samples.

Risk:

- OdysseyBench action parsing expects concise action JSON from the policy. Claude Code output must be post-processed or prompted to emit only the action expected by `env.step(action)`.

## tau2-bench

Local checkout:

- path: `/home/pinggu/graphyagent/benchmarks/tau2-bench`

Execution path:

- `src/tau2/agent/base_agent.py` defines `HalfDuplexAgent`; custom agents implement `get_init_state` and `generate_next_message`.
- `src/tau2/registry.py` supports `register_agent_factory(factory, name, ...)` with `factory(tools, domain_policy, **kwargs) -> agent`.
- `examples/agents/custom_agent_eval.py` shows a custom `HalfDuplexAgent` wrapping an LLM call.

Connection plan:

- Implement `ClaudeCodeAgent(HalfDuplexAgent)` that serializes tau2 messages and tools into a Claude Code prompt.
- Register two factories: `claude_code_plain` and `claude_code_goal`.
- The goal factory starts Claude Code with the decomposed-goal MCP server available and writes `decomposed_goal.json` under a per-task run directory.

Risk:

- tau2 expects `AssistantMessage` objects with either text or tool calls. The adapter must parse Claude Code output into tau2's message/tool-call model, or run Claude Code as a text-only agent where the environment tools are mediated outside Claude Code.

