"""Example: a smolagents agent running inside a workflow state.

Demonstrates:
- Delegating a state's execution to a full agent SDK (HuggingFace smolagents)
  instead of the framework's built-in naive ReAct loop
- The FSM key-result validation stays in charge of acceptance criteria no
  matter which agent engine executed the state
- Feeding validator feedback back into the external agent

Requires:
    pip install "fsm-agent-flow[openai]" smolagents openai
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


# -- State executed by a smolagents CodeAgent --

def research_with_smolagents(ctx: ExecutionContext) -> str:
    """Run a smolagents CodeAgent as this state's executor.

    The agent manages its own think->act->observe loop internally; the FSM
    only sees the final result and validates it against key results.
    """
    from smolagents import CodeAgent, DuckDuckGoSearchTool, LiteLLMModel

    agent = CodeAgent(
        tools=[DuckDuckGoSearchTool()],
        model=LiteLLMModel(model_id="openai/gpt-4o-mini"),
        add_base_tools=False,
        max_steps=8,
        verbosity_level=-1,
    )

    prompt = (
        f"Research the topic: {ctx.input}\n"
        "Search the web, then return a factual summary of under 200 words "
        "listing at least two concrete findings."
    )
    if ctx.feedback:
        prompt += f"\n\nA previous attempt failed validation: {ctx.feedback}\nAddress those issues."

    result = agent.run(prompt)
    ctx.shared.set("research_summary", str(result))
    return str(result)


# -- State executed by the framework's own BoundLLM --

def write_blurb(ctx: ExecutionContext) -> str:
    summary = ctx.shared.get("research_summary", str(ctx.input))
    return ctx.llm.run_with_tools(
        system_prompt="You are a concise technical writer.",
        user_message=f"Write a 3-sentence public blurb based on:\n{summary}",
    )


# -- Key results --

def has_findings(output) -> bool:
    text = str(output).lower()
    return "finding" in text or "according" in text or len(str(output)) > 300


research_state = StateSpec(
    name="research",
    objective="Gather findings on the topic",
    key_results=[
        KeyResult("has_content", "Produced non-empty findings",
                  check=lambda o: bool(str(o).strip())),
        KeyResult("substantive", "Findings are substantive",
                  check=has_findings),
    ],
    execute=research_with_smolagents,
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
    print("Research (smolagents):", result.history[0].output[:200], "...")
    print("Blurb:", result.history[1].output)


if __name__ == "__main__":
    main()
