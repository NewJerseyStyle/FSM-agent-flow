"""TDD-style validation for state outputs."""

from __future__ import annotations

import inspect
import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

from .context import ExecutionContext
from .llm.adapter import LLMAdapter, LLMResponse, Message
from .state import KeyResult, StateSpec


@dataclass
class ValidationResult:
    """Result of validating a state's output against its key results."""

    passed: bool
    feedback: str | None = None
    key_results: dict[str, bool] = field(default_factory=dict)


@runtime_checkable
class Validator(Protocol):
    """Protocol for state output validators."""

    def validate(
        self, state: StateSpec, output: Any, context: ExecutionContext
    ) -> ValidationResult: ...


class RuleValidator:
    """Pure programmatic validator — runs only KeyResult.check functions."""

    def validate(
        self, state: StateSpec, output: Any, context: ExecutionContext
    ) -> ValidationResult:
        if not state.key_results:
            return ValidationResult(passed=True)

        kr_results: dict[str, bool] = {}
        failures: list[str] = []

        for kr in state.key_results:
            if kr.check is not None:
                try:
                    passed = kr.check(output)
                except Exception as e:
                    passed = False
                    failures.append(f"{kr.name}: check raised {e}")
                kr_results[kr.name] = passed
                if not passed and f"{kr.name}:" not in " ".join(failures):
                    failures.append(f"{kr.name}: {kr.description}")
            else:
                # No programmatic check — skip (assume pass)
                kr_results[kr.name] = True

        all_passed = all(kr_results.values())
        feedback = "; ".join(failures) if failures else None
        return ValidationResult(passed=all_passed, feedback=feedback, key_results=kr_results)


class LLMValidator:
    """Uses an LLM to evaluate key results that lack programmatic checks.

    Programmatic checks run first; if any of them fails, the judge LLM is
    skipped — the verdict is already decided and the call would be wasted.

    Verdict parsing is robust by design: markdown fences and JSON embedded in
    prose are tolerated, the judge is asked for JSON mode when its adapter
    supports ``response_format``, and an unparseable reply triggers one
    validator-side retry (with the parse failure reported back to the judge)
    before key results are treated as unmet with an explicit
    ``validator error`` feedback line.
    """

    def __init__(self, llm: LLMAdapter, *, include_input: bool = False):
        self._llm = llm
        self._include_input = include_input

    def validate(
        self, state: StateSpec, output: Any, context: ExecutionContext
    ) -> ValidationResult:
        if not state.key_results:
            return ValidationResult(passed=True)

        kr_results, failures, needs_llm = _run_programmatic_checks(state, output)

        # Phase 2: judge the remaining KRs — skipped when a programmatic
        # check already failed (the outcome cannot change; don't burn tokens).
        if needs_llm and not failures:
            llm_results, error = self._evaluate_with_llm(state, output, needs_llm, context)
            if error is not None:
                # The judge failed to produce a usable verdict — that is a
                # validator-infrastructure problem, not proof the output is
                # bad. Report it distinctly so retries aren't misdirected.
                for kr in needs_llm:
                    kr_results[kr.name] = False
                failures.append(
                    f"validator error: {error}; unchecked key results are "
                    f"treated as not met (the output itself may still be fine)"
                )
            else:
                kr_results.update(llm_results)
                for kr in needs_llm:
                    if not llm_results.get(kr.name, False):
                        failures.append(f"{kr.name}: {kr.description}")

        all_passed = all(kr_results.values())
        feedback = "; ".join(failures) if failures else None
        return ValidationResult(passed=all_passed, feedback=feedback, key_results=kr_results)

    def _evaluate_with_llm(
        self,
        state: StateSpec,
        output: Any,
        key_results: list[KeyResult],
        context: ExecutionContext,
    ) -> tuple[dict[str, bool], str | None]:
        kr_descriptions = "\n".join(
            f"- {kr.name}: {kr.description}" for kr in key_results
        )
        expected = json.dumps({kr.name: True for kr in key_results})
        # NOTE: keep in sync with DecisionModelValidator._evaluate — both turn
        # unchecked key results into a judge query over (state, output).
        prompt = (
            f"You are a validator. The state '{state.name}' has objective: {state.objective}\n"
        )
        if self._include_input and context.input is not None:
            prompt += (
                "\nThe input this state received (the user's request or the "
                f"previous state's output):\n{context.input}\n"
            )
        prompt += (
            f"\nThe state produced this output:\n{output}\n\n"
            f"Evaluate whether the following key results are met:\n{kr_descriptions}\n\n"
            f"Respond with ONLY valid JSON: a dict mapping each key result name to true/false.\n"
            f"Example: {{{expected}}}"
        )

        messages = [Message(role="user", content=prompt)]
        response = self._chat(messages)
        text = (response.content or "").strip()
        parsed = _parse_json_verdict(text)

        if parsed is None:
            # One bounded validator-side retry before declaring failure.
            messages = messages + [
                Message(role="assistant", content=text),
                Message(
                    role="user",
                    content=(
                        "Your reply was not valid JSON. Respond with ONLY the "
                        "JSON object mapping each key result name to "
                        f"true/false. Example: {{{expected}}}"
                    ),
                ),
            ]
            response = self._chat(messages)
            text = (response.content or "").strip()
            parsed = _parse_json_verdict(text)

        if parsed is None:
            return {}, "judge reply was not valid JSON after one retry"

        return {kr.name: bool(parsed.get(kr.name, False)) for kr in key_results}, None

    def _chat(self, messages: list[Message]) -> LLMResponse:
        """chat() with JSON mode when the adapter accepts response_format."""
        kwargs: dict[str, Any] = {"temperature": 0.0}
        if _supports_response_format(self._llm):
            kwargs["response_format"] = {"type": "json_object"}
        return self._llm.chat(messages, **kwargs)


def _parse_json_verdict(text: str) -> dict[str, Any] | None:
    """Parse a judge reply into a dict, tolerating fences and prose.

    Returns None when no JSON object can be recovered from the reply.
    """
    if text.startswith("```") and "\n" in text:
        # Strip a markdown code fence: ```lang\n<body>```
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    result = _loads_object(text)
    if result is not None:
        return result
    # Small models often wrap the JSON object in prose
    # ("Verdict: {...} hope this helps") — extract the first balanced block.
    block = _extract_json_object(text)
    if block is None:
        return None
    return _loads_object(block)


def _loads_object(text: str) -> dict[str, Any] | None:
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        return None
    return result if isinstance(result, dict) else None


def _extract_json_object(text: str) -> str | None:
    """Return the first balanced ``{...}`` block in text (string-aware)."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _supports_response_format(llm: Any) -> bool:
    """True when the adapter's chat() accepts a response_format parameter."""
    try:
        params = inspect.signature(llm.chat).parameters
    except (TypeError, ValueError):
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return "response_format" in params


def _run_programmatic_checks(
    state: StateSpec, output: Any
) -> tuple[dict[str, bool], list[str], list[KeyResult]]:
    """Run KeyResult.check functions.

    Returns (results, failures, KRs lacking a check — these need an
    LLM/decision-model verdict).
    """
    kr_results: dict[str, bool] = {}
    failures: list[str] = []
    needs_model: list[KeyResult] = []

    for kr in state.key_results:
        if kr.check is not None:
            try:
                passed = kr.check(output)
            except Exception as e:
                passed = False
                failures.append(f"{kr.name}: check raised {e}")
            kr_results[kr.name] = passed
            if not passed and f"{kr.name}:" not in " ".join(failures):
                failures.append(f"{kr.name}: {kr.description}")
        else:
            needs_model.append(kr)

    return kr_results, failures, needs_model


@dataclass
class DecisionModelConfig:
    """Connection settings for a Jev-compatible decision model API.

    Decision models (Typesafe Jev, Cloudflare Clef / Clef-flash) read a state
    plus a schema of typed questions and return a calibrated probability for
    every allowed option of every question in a single forward pass — no
    free-form text generation, no output parsing.

    Supported transports:
    - ``"workers_ai"``: Cloudflare Workers AI (set ``account_id`` + ``api_token``).
    - ``"jev"``: any Jev-compatible HTTP endpoint (set ``endpoint`` + ``api_token``).
    """

    transport: str = "workers_ai"
    account_id: str | None = None
    endpoint: str | None = None
    model: str = "@cf/cloudflare/clef-flash"
    api_token: str | None = None
    threshold: float = 0.7
    timeout: float = 30.0

    def build_url(self) -> str:
        if self.transport == "workers_ai":
            if not self.account_id:
                raise ValueError("DecisionModelConfig: account_id is required for workers_ai transport")
            return (
                "https://api.cloudflare.com/client/v4/accounts/"
                f"{self.account_id}/ai/run/{self.model}"
            )
        if self.transport == "jev":
            if not self.endpoint:
                raise ValueError("DecisionModelConfig: endpoint is required for jev transport")
            return self.endpoint
        raise ValueError(f"DecisionModelConfig: unknown transport {self.transport!r}")


def _extract_bool_probability(
    result: Any,
    name: str,
    positive: set[str],
    negative: set[str],
) -> float:
    """Extract P(pass) for one boolean question from a decision-model response.

    Tolerates the response shapes seen across Jev-compatible APIs: a bare
    number, a bare label, ``{option: probability}`` maps, and
    ``{"options": [{"label", "probability"}, ...]}`` lists. Raises ValueError
    when the answer is missing or in an unrecognized format.
    """
    if not isinstance(result, dict) or name not in result:
        raise ValueError(f"no answer for question '{name}'")
    answer = result[name]

    if isinstance(answer, (int, float)):
        return float(answer)
    if isinstance(answer, str):
        label = answer.strip().lower()
        if label in positive:
            return 1.0
        if label in negative:
            return 0.0
        raise ValueError(f"unrecognized label for '{name}': {answer!r}")

    if not isinstance(answer, dict):
        raise ValueError(f"unexpected answer format for '{name}'")

    if isinstance(answer.get("options"), list):
        options: dict[str, float] = {}
        for opt in answer["options"]:
            if isinstance(opt, dict):
                options[str(opt.get("label", "")).strip().lower()] = float(opt.get("probability", 0.0))
    elif isinstance(answer.get("probability"), (int, float)):
        return float(answer["probability"])
    else:
        options = {
            str(k).strip().lower(): float(v)
            for k, v in answer.items()
            if isinstance(v, (int, float))
        }

    pos = [p for label, p in options.items() if label in positive]
    if pos:
        return max(pos)
    neg = [p for label, p in options.items() if label in negative]
    if neg:
        return 1.0 - max(neg)
    raise ValueError(f"no recognized pass/fail option for '{name}': {sorted(options)}")


class DecisionModelValidator:
    """Validates key results with a Jev-compatible decision model.

    Each KeyResult without a ``check`` becomes one boolean question scored by
    the model; the KR passes when P(pass) >= ``threshold``. Programmatic
    ``KeyResult.check`` functions still run first and take precedence.

    Usage::

        wf = Workflow(
            ...,
            validator=DecisionModelValidator(
                DecisionModelConfig(account_id="...", api_token="...")
            ),
        )

    The default transport posts the Jev/Clef question schema over HTTPS using
    only the stdlib (urllib); pass ``transport=`` to inject a custom callable
    ``(url, payload, timeout) -> result`` (used by tests and custom clients).

    ``include_input=True`` appends the state's input to the judged state text
    (opt-in — see ``LLMValidator``).
    """

    _POSITIVE = {"yes", "true", "pass", "met", "1"}
    _NEGATIVE = {"no", "false", "fail", "unmet", "0"}

    def __init__(
        self,
        config: DecisionModelConfig,
        *,
        transport: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
        include_input: bool = False,
    ):
        self._config = config
        self._transport = transport
        self._include_input = include_input

    def validate(
        self, state: StateSpec, output: Any, context: ExecutionContext
    ) -> ValidationResult:
        if not state.key_results:
            return ValidationResult(passed=True)

        kr_results, failures, needs_model = _run_programmatic_checks(state, output)

        if needs_model:
            try:
                verdicts = self._evaluate(state, output, needs_model, context)
            except Exception as e:
                verdicts = {}
                failures.append(f"decision model evaluation failed: {e}")
            for kr in needs_model:
                if kr.name in verdicts:
                    passed, prob = verdicts[kr.name]
                    kr_results[kr.name] = passed
                    if not passed:
                        failures.append(
                            f"{kr.name}: {kr.description} (P(pass)={prob:.2f})"
                        )
                else:
                    kr_results[kr.name] = False

        all_passed = all(kr_results.values())
        feedback = "; ".join(failures) if failures else None
        return ValidationResult(passed=all_passed, feedback=feedback, key_results=kr_results)

    def _evaluate(
        self,
        state: StateSpec,
        output: Any,
        key_results: list[KeyResult],
        context: ExecutionContext,
    ) -> dict[str, tuple[bool, float]]:
        url = self._config.build_url()
        state_text = (
            f"State '{state.name}' objective: {state.objective}\n"
            f"Produced output:\n{output}"
        )
        if self._include_input and context.input is not None:
            state_text += f"\nInput received:\n{context.input}"
        payload = {
            "state": state_text,
            "questions": {
                kr.name: {"type": "bool", "instructions": kr.description}
                for kr in key_results
            },
        }
        timeout = self._config.timeout
        raw = (
            self._transport(url, payload, timeout)
            if self._transport
            else self._http_call(url, payload, timeout)
        )
        result = self._unwrap(raw)

        verdicts: dict[str, tuple[bool, float]] = {}
        for kr in key_results:
            prob = _extract_bool_probability(result, kr.name, self._POSITIVE, self._NEGATIVE)
            verdicts[kr.name] = (prob >= self._config.threshold, prob)
        return verdicts

    @staticmethod
    def _unwrap(raw: Any) -> Any:
        """Unwrap the Cloudflare/Workers-AI ``{"result": ..., "success": ...}`` envelope."""
        if isinstance(raw, dict) and "result" in raw:
            if raw.get("success") is False:
                raise RuntimeError(
                    f"decision model API error: {raw.get('errors') or raw.get('result')}"
                )
            return raw["result"]
        return raw

    def _http_call(self, url: str, payload: dict[str, Any], timeout: float) -> Any:
        headers = {"Content-Type": "application/json"}
        if self._config.api_token:
            headers["Authorization"] = f"Bearer {self._config.api_token}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"decision model HTTP {e.code}: {e.reason}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"decision model request failed: {e.reason}") from e
