// BAML functions for fsm-agent-flow.
//
// Generate the client once per project change:
//     baml generate          (run from the directory containing baml_src/)
//
// The JudgeClient points at any OpenAI-compatible endpoint. To use a local or
// third-party model, add `base_url "http://localhost:11434/v1"` to options
// (Ollama, vLLM, OpenRouter, ...).

class StateContext {
  state_name string @description("name of the workflow state being validated")
  objective string @description("what the state was supposed to accomplish")
  output string @description("the output the state produced")
}

class KeyResultSpec {
  name string
  description string @description("the acceptance criterion to evaluate")
}

class JudgeResult {
  results map<string, bool> @description("pass/fail verdict for every key result, keyed by name")
  notes string? @description("short justification of failures, fed back as retry feedback")
}

client<llm> JudgeClient {
  provider "openai"
  options {
    model "gpt-4o-mini"
    api_key env.OPENAI_API_KEY
  }
}

retry_policy JudgeRetry {
  max_retries 2
}

function ValidateKeyResults(
  state: StateContext,
  key_results: KeyResultSpec[],
  input: string?,
  feedback: string?
) -> JudgeResult {
  client JudgeClient
  retry_policy JudgeRetry
  prompt #"
    You are a strict validator for a workflow state. Judge the produced
    output against each key result independently.

    State: {{ state.state_name }}
    Objective: {{ state.objective }}

    {% if input %}
    The input this state received:
    ---
    {{ input }}
    ---
    {% endif %}

    Output to validate:
    ---
    {{ state.output }}
    ---

    Key results:
    {% for kr in key_results %}
    - {{ kr.name }}: {{ kr.description }}
    {% endfor %}

    {% if feedback %}
    The output was previously rejected with this feedback; re-judge it as-is:
    {{ feedback }}
    {% endif %}

    Return a JudgeResult with one entry per key result name. Be strict:
    a key result is true only when the output clearly satisfies its
    description. Use `notes` to explain any false verdicts.
  "#
}
