"""Tests for the BAML bridge (fake client injection — no baml-py needed)."""

import sys

import pytest

from fsm_agent_flow import (
    BamlValidator,
    ExecutionContext,
    KeyResult,
    SharedContext,
    StateSpec,
    Workflow,
    make_baml_execute,
)
from fsm_agent_flow.baml_bridge import load_baml_client
from fsm_agent_flow.errors import WorkflowError


def make_ctx(input_val=None, feedback=None):
    return ExecutionContext(
        input=input_val, shared=SharedContext(), history=[], feedback=feedback
    )


class FakeJudgeResult:
    def __init__(self, results, notes=None):
        self.results = results
        self.notes = notes


class FakeClient:
    def ExtractFindings(self, **kwargs):
        return {"summary": f"findings for {kwargs.get('input')}", "key_points": ["a", "b"]}

    def ValidateKeyResults(self, state, key_results, feedback=None):
        return FakeJudgeResult({kr["name"]: kr["name"] != "bad" for kr in key_results})

    def Unrelated(self):
        return "ok"


class TestMakeBamlExecute:
    def test_calls_fn_with_input(self):
        execute = make_baml_execute("ExtractFindings", client=FakeClient())
        out = execute(make_ctx("quantum computing"))
        assert out["summary"] == "findings for quantum computing"

    def test_passes_feedback_when_set(self):
        calls = []

        class Client:
            def ExtractFindings(self, input=None, feedback=None):
                calls.append((input, feedback))
                return {"ok": True}

        execute = make_baml_execute("ExtractFindings", client=Client())
        execute(make_ctx("topic", feedback="too short"))
        assert calls == [("topic", "too short")]

    def test_arg_fn_merges_extras(self):
        calls = []

        class Client:
            def ExtractFindings(self, **kwargs):
                calls.append(kwargs)
                return {"ok": True}

        def arg_fn(ctx):
            return {"topic": ctx.shared.get("topic", "")}

        execute = make_baml_execute("ExtractFindings", client=Client(), arg_fn=arg_fn)
        ctx = make_ctx(None)
        ctx.shared.set("topic", "graphene")
        out = execute(ctx)
        assert out == {"ok": True}
        assert calls == [{"topic": "graphene"}]  # no input when ctx.input is None

    def test_unknown_fn_raises_workflow_error(self):
        execute = make_baml_execute("NoSuchFn", client=FakeClient())
        with pytest.raises(WorkflowError, match="NoSuchFn"):
            execute(make_ctx("x"))

    def test_missing_client_gives_setup_instructions(self):
        with pytest.raises(WorkflowError, match="baml generate"):
            make_baml_execute("ExtractFindings")(make_ctx("x"))

    def test_load_baml_client_missing(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "baml_client", None)
        with pytest.raises(WorkflowError):
            load_baml_client()

    def test_baml_fn_attribute_for_roundtrip(self):
        execute = make_baml_execute("ExtractFindings", client=FakeClient())
        assert execute._baml_fn == "ExtractFindings"


class TestBamlValidator:
    def _state(self):
        return StateSpec(
            name="s",
            objective="produce content",
            key_results=[
                KeyResult("good", "Output is good"),
                KeyResult("bad", "Output is bad"),
            ],
        )

    def test_judge_results_split(self):
        v = BamlValidator(client=FakeClient())
        result = v.validate(self._state(), "output", make_ctx())
        assert not result.passed
        assert result.key_results["good"] is True
        assert result.key_results["bad"] is False
        assert "Output is bad" in result.feedback

    def test_all_pass(self):
        class Client:
            def ValidateKeyResults(self, state, key_results, feedback=None):
                return FakeJudgeResult({kr["name"]: True for kr in key_results})

        v = BamlValidator(client=Client())
        result = v.validate(self._state(), "output", make_ctx())
        assert result.passed
        assert result.feedback is None

    def test_judge_failure_fails_all_unchecked(self):
        class Client:
            def ValidateKeyResults(self, state, key_results, feedback=None):
                raise RuntimeError("boom")

        state = StateSpec(
            name="s",
            objective="x",
            key_results=[
                KeyResult("checked", "Prog", check=lambda o: True),
                KeyResult("judged", "Judge me"),
            ],
        )
        v = BamlValidator(client=Client())
        result = v.validate(state, "out", make_ctx())
        assert not result.passed
        assert result.key_results["checked"] is True
        assert result.key_results["judged"] is False
        assert "boom" in result.feedback

    def test_missing_results_map_fails(self):
        class Client:
            def ValidateKeyResults(self, state, key_results, feedback=None):
                return "not a result object"

        v = BamlValidator(client=Client())
        result = v.validate(self._state(), "out", make_ctx())
        assert not result.passed
        assert "no 'results' map" in result.feedback

    def test_no_key_results_short_circuits(self):
        state = StateSpec(name="s", objective="x")
        v = BamlValidator(client=FakeClient())
        result = v.validate(state, "out", make_ctx())
        assert result.passed

    def test_include_input_opt_in(self):
        calls = []

        class Client:
            def ValidateKeyResults(self, state, key_results, feedback=None, input=None):
                calls.append(input)
                return FakeJudgeResult({kr["name"]: True for kr in key_results})

        state = StateSpec(
            name="s",
            objective="x",
            key_results=[KeyResult("kr", "Judge me")],
        )
        BamlValidator(client=Client()).validate(state, "out", make_ctx("user request"))
        assert calls == [None]  # not passed by default

        BamlValidator(client=Client(), include_input=True).validate(
            state, "out", make_ctx("user request")
        )
        assert calls[-1] == "user request"


def module_level_execute(ctx):
    return "hi"


class TestSchemaBamlRoundtrip:
    def test_to_json_from_json_with_baml_fn(self, monkeypatch):
        from fsm_agent_flow import workflow_from_json, workflow_to_json
        import fsm_agent_flow.baml_bridge as bridge

        monkeypatch.setattr(bridge, "load_baml_client", lambda: FakeClient())
        execute = make_baml_execute("ExtractFindings", client=FakeClient())
        state = StateSpec(
            name="research",
            objective="gather findings",
            execute=execute,
            is_initial=True,
            is_final=True,
        )
        wf = Workflow(
            objective="test", states=[state], transitions={"research": None}, llm=object()
        )
        data = workflow_to_json(wf)
        assert data["states"]["research"]["baml_fn"] == "ExtractFindings"
        assert data["states"]["research"]["execute_module"] is None

        restored = workflow_from_json(data, llm=object())
        restored_exec = restored._states["research"].execute
        assert restored_exec._baml_fn == "ExtractFindings"
        out = restored_exec(make_ctx("topic"))
        assert out["summary"] == "findings for topic"

    def test_non_baml_execute_not_marked(self):
        from fsm_agent_flow import workflow_to_json

        state = StateSpec(name="s", objective="x", execute=module_level_execute,
                          is_initial=True, is_final=True)
        wf = Workflow(objective="t", states=[state], transitions={"s": None}, llm=object())
        data = workflow_to_json(wf)
        assert data["states"]["s"]["baml_fn"] is None
        assert data["states"]["s"]["execute_module"].endswith("module_level_execute")
