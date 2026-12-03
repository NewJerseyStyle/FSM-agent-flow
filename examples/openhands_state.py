"""Example: the OpenHands Software Agent SDK running inside a workflow state.

Demonstrates:
- Delegating a state's execution to the OpenHands SDK (a full coding-agent
  harness) instead of the framework's built-in naive ReAct loop
- The agent works on real files in an isolated workspace directory, so the
  state's key results verify *artifacts* (files that exist, contents) rather
  than only returned text
- Feeding validator feedback back into the external agent

Requirements:
- Python >= 3.12 (the SDK floor; fsm-agent-flow itself supports >= 3.10, so
  run this example on 3.12+)
- pip install "fsm-agent-flow[openai]" openhands-sdk openhands-tools
- An LLM API key from any LiteLLM-supported provider:
    export LLM_API_KEY=sk-...
    export LLM_MODEL=anthropic/claude-sonnet-4-5-20250929   # optional
- python examples/openhands_state.py

NOTE (unverified): the OpenHands event-log API is still moving; the
`_last_agent_text` helper below is best-effort extraction of the agent's
final message. Verify against the installed SDK version if the extraction
comes back empty. Docs: https://docs.openhands.dev/sdk/getting-started
"""

import os
from pathlib import Path

from fsm_agent_flow import (
    ExecutionContext,
    KeyResult,
    StateSpec,
    Workflow,
)
from fsm_agent_flow.llm.openai import OpenAIAdapter

SANDBOX_DIR = ".openhands-sandbox"
ARTIFACT_NAME = "project_summary.md"


# -- State executed by the OpenHands SDK --

def code_task_with_openhands(ctx: ExecutionContext) -> str:
    """Run an OpenHands agent as this state's executor.

    The agent plans, edits files, and runs shell commands inside the sandbox
    workspace. The FSM only sees what we read back from the conversation and
    validates it against key results.
    """
    from openhands.sdk import LLM, Agent, Conversation, Tool
    from openhands.tools.file_editor import FileEditorTool
    from openhands.tools.terminal import TerminalTool

    workspace = Path(ctx.shared.get("workdir", SANDBOX_DIR)).resolve()
    workspace.mkdir(parents=True, exist_ok=True)

    llm = LLM(
        model=os.getenv("LLM_MODEL", "anthropic/claude-sonnet-4-5-20250929"),
        api_key=os.getenv("LLM_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL", None),
    )
    agent = Agent(
        llm=llm,
        tools=[
            Tool(name=TerminalTool.name),
            Tool(name=FileEditorTool.name),
        ],
    )
    conversation = Conversation(agent=agent, workspace=str(workspace))

    task = (
        f"Create a file named {ARTIFACT_NAME} containing a 3-paragraph summary "
        f"about: {ctx.input}. Include a final '## Findings' section with at "
        "least three bullet points. Do not create any other files."
    )
    if ctx.feedback:
        task += f"\nA previous attempt failed validation: {ctx.feedback}\nAddress those issues."

    conversation.send_message(task)
    conversation.run()

    output = _last_agent_text(conversation)
    ctx.shared.set("artifact_path", str(workspace / ARTIFACT_NAME))
    conversation.close()
    return output


def _last_agent_text(conversation) -> str:
    """Best-effort extraction of the agent's final message from the event log."""
    chunks = []
    try:
        for event in conversation.state.events:
            name = type(event).__name__
            if name in {"MessageEvent", "AgentFinishEvent", "AgentMessageEvent"}:
                text = (
                    getattr(event, "final_message", None)
                    or getattr(event, "message", None)
                    or getattr(event, "llm_message", None)
                )
                if text:
                    chunks.append(str(getattr(text, "content", text)))
    except AttributeError:
        pass
    return "\n".join(c for c in chunks if c).strip() or (
        "OpenHands conversation finished without an extractable final message; "
        f"check {ARTIFACT_NAME} on disk."
    )


# -- State executed by the framework's own BoundLLM --

def polish_summary(ctx: ExecutionContext) -> str:
    artifact = Path(ctx.shared.get("artifact_path", ""))
    draft = artifact.read_text(encoding="utf-8") if artifact.exists() else str(ctx.input)
    return ctx.llm.run_with_tools(
        system_prompt="You are a concise technical editor.",
        user_message=f"Rewrite this summary into 5 crisp bullet points:\n{draft}",
    )


# -- Key results: verify artifacts on disk, not just returned text --

def implement_state() -> StateSpec:
    def exists(output) -> bool:
        return Path(SANDBOX_DIR, ARTIFACT_NAME).exists()

    def substantive(output) -> bool:
        path = Path(SANDBOX_DIR, ARTIFACT_NAME)
        if not path.exists():
            return False
        text = path.read_text(encoding="utf-8")
        return len(text) >= 200 and text.count("- ") + text.count("* ") >= 3

    return StateSpec(
        name="implement",
        objective="Use the OpenHands agent to write the summary artifact",
        key_results=[
            KeyResult("artifact_exists", f"{ARTIFACT_NAME} was created", check=exists),
            KeyResult("substantive", "Artifact has 200+ chars and 3+ bullets", check=substantive),
        ],
        execute=code_task_with_openhands,
        is_initial=True,
    )


def main() -> None:
    wf = Workflow(
        objective="Delegate a coding task to OpenHands, then polish its output",
        states=[
            implement_state(),
            StateSpec(
                name="polish",
                objective="Condense the artifact into bullet points",
                key_results=[
                    KeyResult("short", "At most 1200 chars",
                              check=lambda o: len(str(o)) <= 1200),
                ],
                execute=polish_summary,
                is_final=True,
            ),
        ],
        transitions={"implement": "polish", "polish": None},
        llm=OpenAIAdapter(model="gpt-4o-mini"),
    )
    result = wf.run("fsm-agent-flow: a TDD/OKR workflow framework for LLM agents")
    print("OpenHands state output:", result.history[0].output[:300], "...")
    print("Polish state output:", result.history[1].output)


if __name__ == "__main__":
    main()
