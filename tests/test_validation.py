"""Tests for the validation system."""

import pytest

from fsm_agent_flow.context import ExecutionContext, SharedContext
from fsm_agent_flow.state import KeyResult, StateSpec
from fsm_agent_flow.validation import (
    DecisionModelConfig,
    DecisionModelValidator,
    RuleValidator,
    ValidationResult,
)


def make_ctx(input_val=None):
    return ExecutionContext(input=input_val, shared=SharedContext(), history=[])


class TestRuleValidator:
    def test_no_key_results_passes(self):
        state = StateSpec(name="s", objective="do something")
        v = RuleValidator()
        result = v.validate(state, "output", make_ctx())
        assert result.passed

    def test_all_checks_pass(self):
        state = StateSpec(
            name="s",
            objective="produce content",
            key_results=[
                KeyResult("has_content", "Output is non-empty", check=lambda o: bool(o)),
                KeyResult("long_enough", "At least 5 chars", check=lambda o: len(str(o)) >= 5),
            ],
        )
        v = RuleValidator()
        result = v.validate(state, "hello world", make_ctx())
        assert result.passed
        assert result.key_results["has_content"] is True
        assert result.key_results["long_enough"] is True
        assert result.feedback is None

    def test_check_fails(self):
        state = StateSpec(
            name="s",
            objective="produce content",
            key_results=[
                KeyResult("long_enough", "At least 100 chars", check=lambda o: len(str(o)) >= 100),
            ],
        )
        v = RuleValidator()
        result = v.validate(state, "short", make_ctx())
        assert not result.passed
        assert result.key_results["long_enough"] is False
        assert result.feedback is not None

    def test_check_exception_fails(self):
        def bad_check(o):
            raise ValueError("boom")

        state = StateSpec(
            name="s",
            objective="x",
            key_results=[KeyResult("bad", "will raise", check=bad_check)],
        )
        v = RuleValidator()
        result = v.validate(state, "anything", make_ctx())
        assert not result.passed
        assert "boom" in result.feedback

    def test_no_check_auto_passes(self):
        state = StateSpec(
            name="s",
            objective="x",
            key_results=[KeyResult("llm_only", "Needs LLM validation")],
        )
        v = RuleValidator()
        result = v.validate(state, "anything", make_ctx())
        assert result.passed  # RuleValidator skips KRs without checks


class TestDecisionModelValidator:
    """DecisionModelValidator with an injected fake transport (no network)."""

    @staticmethod
    def make_validator(result, *, threshold=0.7):
        config = DecisionModelConfig(account_id="test-account", threshold=threshold)
        calls = []

        def transport(url, payload, timeout):
            calls.append((url, payload))
            return result

        return DecisionModelValidator(config, transport=transport), calls

    def test_passes_above_threshold(self):
        state = StateSpec(
            name="s",
            objective="produce content",
            key_results=[KeyResult("quality", "Output is high quality")],
        )
        v, calls = self.make_validator({"quality": {"yes": 0.93, "no": 0.07}})
        result = v.validate(state, "good output", make_ctx())
        assert result.passed
        assert result.key_results["quality"] is True
        assert result.feedback is None
        # Question schema: one bool question per unchecked KR
        url, payload = calls[0]
        assert "test-account" in url and "clef-flash" in url
        assert payload["questions"]["quality"]["type"] == "bool"
        assert "produce content" in payload["state"]

    def test_fails_below_threshold_with_probability_feedback(self):
        state = StateSpec(
            name="s",
            objective="x",
            key_results=[KeyResult("quality", "Output is high quality")],
        )
        v, _ = self.make_validator({"quality": {"yes": 0.4, "no": 0.6}})
        result = v.validate(state, "meh", make_ctx())
        assert not result.passed
        assert result.key_results["quality"] is False
        assert "P(pass)=0.40" in result.feedback
        assert "Output is high quality" in result.feedback

    def test_options_list_shape(self):
        state = StateSpec(
            name="s",
            objective="x",
            key_results=[KeyResult("met", "Goal met")],
        )
        v, _ = self.make_validator(
            {"met": {"options": [{"label": "yes", "probability": 0.85}, {"label": "no", "probability": 0.15}]}}
        )
        result = v.validate(state, "ok", make_ctx())
        assert result.passed

    def test_bare_number_and_negative_only_shapes(self):
        state = StateSpec(
            name="s",
            objective="x",
            key_results=[
                KeyResult("scored", "Bare probability"),
                KeyResult("negated", "Negative-only map"),
            ],
        )
        v, _ = self.make_validator({"scored": 0.9, "negated": {"no": 0.1}})
        result = v.validate(state, "ok", make_ctx())
        assert result.passed
        assert result.key_results["scored"] is True
        assert result.key_results["negated"] is True

    def test_workers_ai_envelope_unwrapped(self):
        state = StateSpec(
            name="s",
            objective="x",
            key_results=[KeyResult("kr", "Kr")],
        )
        v, _ = self.make_validator(
            {"result": {"kr": {"yes": 0.8, "no": 0.2}}, "success": True, "errors": []}
        )
        result = v.validate(state, "ok", make_ctx())
        assert result.passed

    def test_api_error_envelope_fails_with_feedback(self):
        state = StateSpec(
            name="s",
            objective="x",
            key_results=[KeyResult("kr", "Kr")],
        )
        v, _ = self.make_validator(
            {"result": [], "success": False, "errors": [{"code": 7000, "message": "bad schema"}]}
        )
        result = v.validate(state, "ok", make_ctx())
        assert not result.passed
        assert "decision model evaluation failed" in result.feedback

    def test_missing_question_fails(self):
        state = StateSpec(
            name="s",
            objective="x",
            key_results=[KeyResult("kr", "Kr")],
        )
        v, _ = self.make_validator({"other": {"yes": 1.0}})
        result = v.validate(state, "ok", make_ctx())
        assert not result.passed
        assert result.key_results["kr"] is False

    def test_programmatic_checks_take_precedence(self):
        state = StateSpec(
            name="s",
            objective="x",
            key_results=[
                KeyResult("checked", "Programmatic", check=lambda o: len(str(o)) >= 5),
                KeyResult("judged", "Model-judged"),
            ],
        )
        v, calls = self.make_validator({"judged": {"yes": 0.9}})
        result = v.validate(state, "long enough", make_ctx())
        assert result.passed
        # Only the unchecked KR is sent to the decision model
        assert list(calls[0][1]["questions"].keys()) == ["judged"]

    def test_transport_error_fails_all(self):
        state = StateSpec(
            name="s",
            objective="x",
            key_results=[KeyResult("kr", "Kr")],
        )
        config = DecisionModelConfig(account_id="acct")

        def transport(url, payload, timeout):
            raise ConnectionError("network down")

        v = DecisionModelValidator(config, transport=transport)
        result = v.validate(state, "ok", make_ctx())
        assert not result.passed
        assert "network down" in result.feedback

    def test_no_key_results_passes(self):
        state = StateSpec(name="s", objective="x")
        v, calls = self.make_validator({})
        result = v.validate(state, "anything", make_ctx())
        assert result.passed
        assert calls == []

    def test_jev_transport_requires_endpoint(self):
        config = DecisionModelConfig(transport="jev")
        with pytest.raises(ValueError):
            config.build_url()

    def test_unknown_transport_rejected(self):
        config = DecisionModelConfig(transport="carrier_pigeon", endpoint="http://x")
        with pytest.raises(ValueError):
            config.build_url()


    def test_threshold_configurable(self):
        state = StateSpec(
            name="s",
            objective="x",
            key_results=[KeyResult("kr", "Kr")],
        )
        v, _ = self.make_validator({"kr": {"yes": 0.55}}, threshold=0.5)
        result = v.validate(state, "ok", make_ctx())
        assert result.passed


from fsm_agent_flow.llm.adapter import LLMResponse
from fsm_agent_flow.validation import LLMValidator


class FakeJudgeLLM:
    """Records chat() calls and replays canned judge replies (no network)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(
        self,
        messages,
        *,
        tools=None,
        temperature=0.7,
        max_tokens=None,
        response_format=None,
    ):
        self.calls.append(
            {
                "messages": list(messages),
                "response_format": response_format,
                "temperature": temperature,
            }
        )
        reply = self.replies.pop(0) if self.replies else "{}"
        return LLMResponse(content=reply)

    def format_tools(self, tools):
        return []


class TestLLMValidator:
    """Validator can judge against the state's input (opt-in)."""

    STATE = StateSpec(
        name="draft",
        objective="Write a haiku about the user's pet",
        key_results=[
            KeyResult("length", "at least 10 chars", check=lambda o: len(str(o)) >= 10),
            KeyResult("on_topic", "reflects what the user said"),
        ],
    )

    def test_input_excluded_by_default(self):
        llm = FakeJudgeLLM(['{"length": true, "on_topic": true}'])
        LLMValidator(llm).validate(self.STATE, "a haiku text", make_ctx("My cat Mocha loves tuna"))
        assert "Mocha" not in llm.calls[0]["messages"][0].content

    def test_include_input_opt_in(self):
        llm = FakeJudgeLLM(['{"length": true, "on_topic": true}'])
        LLMValidator(llm, include_input=True).validate(
            self.STATE, "a haiku text", make_ctx("My cat Mocha loves tuna")
        )
        assert "Mocha" in llm.calls[0]["messages"][0].content


class TestLLMValidatorShortCircuit:
    """Judge LLM is skipped when a programmatic check already failed."""

    STATE = TestLLMValidator.STATE

    def test_judge_skipped_when_programmatic_check_fails(self):
        llm = FakeJudgeLLM(['{"length": true, "on_topic": true}'])
        result = LLMValidator(llm).validate(self.STATE, "short", make_ctx("x"))
        assert llm.calls == []  # length check failed → judge never called
        assert not result.passed
        assert result.key_results["length"] is False
        assert "on_topic" not in (result.feedback or "")
