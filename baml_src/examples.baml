// Example node-output functions for fsm-agent-flow states.
//
// Each function becomes one state's execution contract: prompt + typed output
// schema in one place. Wire it into a state with:
//
//     from fsm_agent_flow import make_baml_execute
//
//     research = StateSpec(
//         name="research",
//         objective="Gather findings on the topic",
//         execute=make_baml_execute("ExtractFindings"),
//     )
//
// The generated pydantic model (e.g. ResearchFindings) is returned as the
// state's output, so downstream states receive validated structures instead
// of free-form text.

class ResearchFindings {
  summary string @description("2-3 sentence summary of the research")
  key_points string[] @description("at least 3 key findings")
  sources string[] @description("URLs or citation strings supporting the findings")
  open_questions string[] @description("questions that remain unanswered")
}

function ExtractFindings(input: string, feedback: string?) -> ResearchFindings {
  client JudgeClient
  retry_policy JudgeRetry
  prompt #"
    Research the topic: {{ input }}

    Extract structured findings. Include at least 3 key points, the sources
    that support them, and any questions left open.

    {% if feedback %}
    A previous attempt was rejected for: {{ feedback }}
    Address those issues in this response.
    {% endif %}
  "#
}

class DraftDecision {
  action "write"|"revise"|"request_human" @description("what the workflow should do next")
  rationale string
}

function DecideNextAction(input: string) -> DraftDecision {
  client JudgeClient
  prompt #"
    Given this review feedback: {{ input }}

    Decide what the writing workflow should do next.
  "#
}
