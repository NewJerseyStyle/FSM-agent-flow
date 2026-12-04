# Agent SDK / Harness Integration Feasibility

Research goal: which agent SDKs or harnesses can take over a workflow
state's execution (replacing the built-in naive ReAct loop) for complex
business development, while staying "lightweight-integrable" for a
zero-dependency framework?

Integration shape we evaluate against: a state's `execute(ctx)` calls the
SDK's agent **programmatically and in-process** (no separate server, no
Docker by default), passes Python tool callables, receives a final result
that the FSM key-result validator then checks. New SDKs would be optional
pip extras; Python >= 3.10.

Verdict summary (ranked):

| Rank | Harness | Language | In-process Python | Verdict |
|---|---|---|---|---|
| 1 | PydanticAI | Python | Yes — first-class | **Default recommended harness** (examples/example.py) |
| 2 | smolagents (HF) | Python | Yes — first-class | Supported alternative |
| 3 | OpenHands SDK | Python | Yes — standalone SDK | **Lightweight-integrable** (heavy deps, py>=3.12) |
| 4 | pi (earendil-works/pi) | TypeScript | No official Python; RPC subprocess possible | **Watch** — via archived pi-py or community zenagent-py |
| 5 | DeepSeek Harness (dsh) | TypeScript (npm) | No Python SDK | **Not integrable now** |

## 0. PydanticAI — default recommended harness

PyPI `pydantic-ai`, by the Pydantic team. In-process: `agent = Agent('openai:gpt-4o-mini', output_type=ResearchFindings, instructions=...)`, tools via `@agent.tool_plain` / `@agent.tool` (with `RunContext` DI), then `result = agent.run_sync(task)` and `result.output` is a **schema-validated pydantic object**. That typed output is the decisive fit for this framework: state key results can be plain programmatic checks over validated fields (`len(findings.key_points) >= 3`) instead of heuristics over free text, and the structured object flows through `SharedContext` without re-parsing — shrinking the outer TDD retry loop. Dependency weight is modest (pydantic core ecosystem; model access via native SDKs or LiteLLM). It has replaced smolagents as the shipped example and default recommendation; smolagents remains a supported alternative. Sources: https://pydantic.dev/docs/ai/tools/ , https://pydantic.dev/docs/ai/output/

## 2. smolagents — supported alternative

HuggingFace's agent framework. `CodeAgent` / `ToolCallingAgent` run fully
in-process: `agent = CodeAgent(tools=[...], model=LiteLLMModel(...))`,
`result = agent.run(task)`. Tools are Python callables, matching our
per-state tool declaration style. Dependency weight is modest
(transformers-ecosystem optional; LiteLLM for models). No longer the
shipped example; kept here as the comparison baseline.

## 3. OpenHands Software Agent SDK — lightweight-integrable

- **What it is**: the standalone SDK extracted from OpenHands
  (OpenHands/software-agent-sdk), pip `openhands-sdk` + `openhands-tools`
  (a matched pair, install together at the same version). Docs:
  https://docs.openhands.dev/sdk/
- **In-process Python**: yes — first-class "standalone SDK examples" run
  on the local filesystem without the Agent Server or Docker:

  ```python
  from openhands.sdk import LLM, Agent, Conversation, Tool
  from openhands.tools.terminal import TerminalTool

  agent = Agent(llm=LLM(model=..., api_key=...), tools=[Tool(name=TerminalTool.name), ...])
  conversation = Conversation(agent=agent, workspace=os.getcwd())
  conversation.send_message(task)
  conversation.run()
  ```

- **Tools**: registered tool classes (Terminal, FileEditor, TaskTracker,
  browser) plus custom tools and MCP integration.
- **Constraints**: Python >= 3.12 (our floor is 3.10, so it must remain an
  optional extra used by the example's install path only); pulls LiteLLM
  and a fair number of deps; Docker only needed for sandboxed workspaces.
- **Verdict**: the only harness of the three with an official in-process
  Python SDK. Best fit for "complex business development" states — repo
  editing, terminal work, multi-file refactors. Worth a second example
  (`examples/openhands_state.py`) behind an optional extra.

## 4. pi — watch, not integrate yet

- **What it is**: minimal terminal coding harness by Mario Zechner, now at
  earendil-works/pi (formerly badlogic/pi-mono), npm
  `@mariozechner/pi-coding-agent`. Philosophy: small kernel, extensible
  via TS extensions/skills/prompt templates.
- **Official integration paths**: in-process Node/Bun SDK; or RPC mode —
  a long-lived subprocess speaking JSON records on stdin/stdout
  (language-independent). Extensions are TypeScript-only.
- **Python situation**: the community port `pi-py` (encyc/pi-py, mirrored
  upstream v1.3.0) is **archived**; its successor **zenagent-py**
  (encyc/zen-agent) is a pure-Python reimplementation of the same kernel
  philosophy with a single runtime dep (httpx) and an embeddable
  `Agent(...) + subscribe` API. Neither is official.
- **Verdict**: driving official pi from Python means a subprocess (RPC
  mode) — doable but heavier and opaque; embedding via community forks
  risks breaking changes (upstream iterates fast). Not lightweight for us
  today. Re-evaluate when zenagent-py stabilizes or pi ships an official
  Python SDK. If a subprocess is acceptable, RPC mode is the escape hatch.

## 5. DeepSeek Harness (dsh) — not integrable now

- **What it is**: open-source agent harness by DeepSeek AI
  (deepseek-ai/deepseek-harness), "everything is a plugin" architecture
  built on Cordis; run via `npx @deepseek-ai/dsh web` (Node/npm,
  TypeScript).
- **Python situation**: no Python SDK; the plugin system that models
  adapters, tool registries, and the agent loop itself is TypeScript.
  Integration from Python would mean shelling out to its CLI/web server —
  the opposite of in-process.
- **Extra risk**: explicitly in *developer preview* with guaranteed
  compatibility-breaking changes; web-UI oriented.
- **Verdict**: not lightweight-integrable today. Revisit after it exits
  developer preview and/or ships a headless programmatic API.

## Recommendation

1. Ship PydanticAI as the default recommended harness example (done,
   `examples/example.py`); smolagents stays a supported alternative.
2. Add OpenHands SDK as the second, "complex business development"
   example — official in-process Python API, optional extra, py>=3.12
   documented in the example's header. (Done: `examples/openhands_state.py`.)
3. Watch pi (official TS + RPC; community zenagent-py) and dsh
   (developer preview, TS plugins). Neither gets an example now.

Sources:
- https://docs.openhands.dev/sdk/getting-started
- https://pypi.org/project/openhands-sdk/
- https://github.com/OpenHands/software-agent-sdk
- https://www.npmjs.com/package/@mariozechner/pi-coding-agent
- https://github.com/badlogic/pi-mono (RPC mode docs: packages/coding-agent/docs/rpc.md)
- https://github.com/encyc/py-mono (archived pi-py; successor zenagent-py)
- https://github.com/deepseek-ai/deepseek-harness
- https://github.com/topics/dsh

Unverified items are marked in text: OpenHands dependency weight is
inferred from its LiteLLM base; zenagent-py stability is the author's own
claim and needs a hands-on check before committing to it.
