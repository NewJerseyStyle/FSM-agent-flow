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
| 1 | smolagents (HF) | Python | Yes — first-class | **Baseline, already supported** (examples/example.py) |
| 2 | OpenHands SDK | Python | Yes — standalone SDK | **Lightweight-integrable** (heavy deps, py>=3.12) |
| 3 | pi (earendil-works/pi) | TypeScript | No official Python; RPC subprocess possible | **Watch** — via archived pi-py or community zenagent-py |
| 4 | DeepSeek Harness (dsh) | TypeScript (npm) | No Python SDK | **Not integrable now** |

## 1. smolagents (baseline)

HuggingFace's agent framework. `CodeAgent` / `ToolCallingAgent` run fully
in-process: `agent = CodeAgent(tools=[...], model=LiteLLMModel(...))`,
`result = agent.run(task)`. Tools are Python callables, matching our
per-state tool declaration style. Dependency weight is modest
(transformers-ecosystem optional; LiteLLM for models). This is the
reference example shipped in `examples/example.py` — the FSM only sees the
final result and validates key results, so the agent engine is swappable.

## 2. OpenHands Software Agent SDK — lightweight-integrable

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

## 3. pi — watch, not integrate yet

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

## 4. DeepSeek Harness (dsh) — not integrable now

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

1. Keep smolagents as the supported baseline example (done,
   `examples/example.py`).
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
