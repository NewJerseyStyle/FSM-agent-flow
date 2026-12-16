# BAML Integration

BAML (optional extra) gives each workflow node an exact, typed execution
contract: prompt + output schema + client + retry policy compiled into a
generated `baml_client`. The FSM engine stays in charge of transitions and
validation; BAML only replaces hand-rolled prompt strings and JSON parsing.

## Setup

```bash
pip install "fsm-agent-flow[baml]"
baml generate          # from the directory containing baml_src/
```

`.baml` sources live in `baml_src/`. `baml/judge.baml` ships
`ValidateKeyResults` (the judge prompt); `baml/examples.baml` shows typed
node-output functions (`ExtractFindings`, `DecideNextAction`). Point
`JudgeClient` at any OpenAI-compatible endpoint (add `base_url` for local
models via Ollama/vLLM).

## Typed state output (node execution contract)

```python
from fsm_agent_flow import StateSpec, make_baml_execute

research = StateSpec(
    name="research",
    objective="Gather findings on the topic",
    execute=make_baml_execute("ExtractFindings"),  # defined in baml_src/
)
```

The generated function is called with:

- `input`: `str(ctx.input)` (only when the state has an input)
- `feedback`: validator feedback from the previous failed attempt
  (declare it as `feedback string?` in BAML)
- extras from `arg_fn(ctx)` — pass `arg_fn` to feed values from
  `ctx.shared` or history

The function's typed return value (a generated pydantic model) becomes the
state's output as-is. Downstream states receive validated structures instead
of free-form text to re-parse, which removes the retry-loops caused by
hand-rolled parsing.

## BAML-backed judge

```python
from fsm_agent_flow import BamlValidator

wf = Workflow(..., validator=BamlValidator())  # calls b.ValidateKeyResults
```

Programmatic `KeyResult.check` functions run first; KRs without a `check` are
judged by the BAML function, which must return a `JudgeResult` with
`results: map<string, bool>`.

`BamlValidator(include_input=True)` passes the state's input to the judge's
optional `input` parameter so criteria like "reflects what the user said"
become checkable. `ValidateKeyResults` in `baml_src/judge.baml` already
declares it — re-run `baml generate` after editing `.baml` sources.

## JSON interchange

`workflow_to_json` / `workflow_from_json` round-trip BAML nodes through the
`baml_fn` field on each state. `workflow_to_python` emits
`make_baml_execute("<fn>")` for those states. The bridge marks execute
callables with `execute._baml_fn` to make this round-trip possible.

## Testing note

`make_baml_execute(fn, client=...)` and `BamlValidator(client=...)` accept an
injected client — tests never need the real `baml_client`. Without injection
the bridge raises `WorkflowError` with setup instructions when
`baml_client` is missing.
