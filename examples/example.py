"""Example: a PydanticAI agent running inside a workflow state.

PydanticAI is the framework's **default recommended agent harness** for
delegating a state's execution to a full agent loop: it is Pythonic and
in-process, maintained by the Pydantic team, lightweight, and — most
importantly for this framework — returns **typed, schema-validated output**
(`output_type=`), which pairs directly with programmatic key results and
shrinks the outer TDD retry loop.

Demonstrates:
- Delegating a state's execution to PydanticAI instead of the framework's
  built-in naive ReAct loop
- Structured output (`output_type=`) feeding `SharedContext` between states
- Key results validating the structured fields, not free-form text
- Feeding validator feedback back into the external agent

Requires:
    pip install "fsm-agent-flow[openai]" pydantic-ai
    export OPENAI_API_KEY=sk-...
    python examples/example.py
"""

from fsm_agent_flow import (
    ExecutionContext,
    KeyResult,
    StateSpec,
    Workflow,
)
from fsm_agent_flow.llm.openai import OpenAIAdapter

MODEL_NAME = "openai:gpt-4o-mini"  # PydanticAI model shorthand


# -- State executed by a PydanticAI agent --

def research_with_pydantic_ai(ctx: ExecutionContext) -> dict:
    """Run a PydanticAI agent as this state's executor.

    The agent manages its own think->act->observe loop internally and returns
    a schema-validated ResearchFindings object; the FSM validates its fields
    against key results before advancing.
    """
    from pydantic import BaseModel
    from pydantic_ai import Agent

    class ResearchFindings(BaseModel):
        """Structured output contract for this node."""

        summary: str
        key_points: list[str]
        sources: list[str]

    agent = Agent(
        MODEL_NAME,
        output_type=ResearchFindings,
        instructions=(
            "You are a research assistant. Use the search tool to gather "
            "information, then return at least 3 key points, each backed by "
            "a source."
        ),
    )

    @agent.tool_plain
    def search_web(query: str) -> str:
        """Search the web for information (stub — replace with a real search API)."""
        return (
            f"Results for '{query}':\n"
            f"- Key finding about {query}\n"
            f"- Supporting data point on {query}\n"
            f"- source: https://example.com/{query.replace(' ', '-')}"
        )

    prompt = f"Research the topic: {ctx.input}"
    if ctx.feedback:
        prompt += f"\n\nA previous attempt failed validation: {ctx.feedback}\nAddress those issues."

    result = agent.run_sync(prompt)
    findings = result.output
    ctx.shared.set("research_findings", findings.model_dump())
    return findings.model_dump()


# -- State executed by the framework's own BoundLLM --

def write_blurb(ctx: ExecutionContext) -> str:
    findings = ctx.shared.get("research_findings", {})
    summary = findings.get("summary", str(ctx.input))
    return ctx.llm.run_with_tools(
        system_prompt="You are a concise technical writer.",
        user_message=f"Write a 3-sentence public blurb based on:\n{summary}",
    )


# -- Key results: validate the structured fields, not free-form text --

research_state = StateSpec(
    name="research",
    objective="Gather findings on the topic",
    key_results=[
        KeyResult("enough_points", "At least 3 key points",
                  check=lambda o: len(o.get("key_points", [])) >= 3),
        KeyResult("has_sources", "At least one cited source",
                  check=lambda o: len(o.get("sources", [])) >= 1),
        KeyResult("has_summary", "Summary is non-empty",
                  check=lambda o: bool(o.get("summary", "").strip())),
    ],
    execute=research_with_pydantic_ai,
    is_initial=True,
)

blurb_state = StateSpec(
    name="blurb",
    objective="Turn findings into a short blurb",
    key_results=[
        KeyResult("short", "At most 600 chars",
                  check=lambda o: len(str(o)) <= 600),
    ],
    execute=write_blurb,
    is_final=True,
)


def main() -> None:
    wf = Workflow(
        objective="Research a topic and write a blurb",
        states=[research_state, blurb_state],
        transitions={"research": "blurb", "blurb": None},
        llm=OpenAIAdapter(model="gpt-4o-mini"),
    )
    result = wf.run("solid-state batteries")
    print("Research (PydanticAI):", result.history[0].output["summary"][:200], "...")
    print("Blurb:", result.history[1].output)


if __name__ == "__main__":
    main()
