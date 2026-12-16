"""Bridge between fsm-agent-flow states/validators and BAML functions.

BAML compiles prompt + output schema (in ``baml_src/*.baml``) into a generated
``baml_client`` package. This bridge wires those generated functions into
``StateSpec.execute`` callables and a ``Validator`` implementation, so the FSM
engine itself never needs to know BAML exists.

Setup (one-time per project):

    pip install "fsm-agent-flow[baml]"
    baml generate   # run from the directory that contains baml_src/

The zero-dependency design of the core is preserved: ``baml-py`` is an
optional extra and this module raises a clear ``WorkflowError`` when the
generated client is missing.
"""

from __future__ import annotations

from typing import Any, Callable

from .context import ExecutionContext
from .errors import WorkflowError
from .state import StateSpec
from .validation import ValidationResult, _run_programmatic_checks

__all__ = ["BamlValidator", "load_baml_client", "make_baml_execute"]


def load_baml_client() -> Any:
    """Import the generated ``baml_client`` or fail with setup instructions."""
    try:
        from baml_client import b
    except ImportError as e:
        raise WorkflowError(
            "baml_client is not available. Install the BAML extra "
            "(pip install 'fsm-agent-flow[baml]') and run `baml generate` "
            "from the directory containing baml_src/."
        ) from e
    return b


def _resolve_fn(client: Any, fn_name: str) -> Callable[..., Any]:
    fn = getattr(client, fn_name, None)
    if fn is None:
        raise WorkflowError(
            f"BAML function '{fn_name}' not found in baml_client — "
            f"define it in baml_src/ and re-run `baml generate`."
        )
    return fn


def make_baml_execute(
    fn_name: str,
    *,
    client: Any = None,
    arg_fn: Callable[[ExecutionContext], dict[str, Any]] | None = None,
) -> Callable[[ExecutionContext], Any]:
    """Build a ``StateSpec.execute`` that runs a BAML function.

    The BAML function is called with:

    - ``input``: ``str(ctx.input)`` (only when the state has an input)
    - ``feedback``: validator feedback from the previous failed attempt
      (only when set — declare it as ``feedback string?`` in BAML)
    - anything ``arg_fn(ctx)`` returns (state-specific extras, e.g. values
      pulled from ``ctx.shared``)

    The function's typed return value (a generated pydantic model) becomes
    the state's output as-is, giving downstream states validated data
    structures instead of free-form text to re-parse.
    """

    def execute(ctx: ExecutionContext) -> Any:
        b = client if client is not None else load_baml_client()
        fn = _resolve_fn(b, fn_name)
        kwargs: dict[str, Any] = {}
        if ctx.input is not None:
            kwargs["input"] = str(ctx.input)
        if ctx.feedback is not None:
            kwargs["feedback"] = ctx.feedback
        if arg_fn is not None:
            kwargs.update(arg_fn(ctx))
        return fn(**kwargs)

    execute._baml_fn = fn_name  # type: ignore[attr-defined]  # used by schema roundtrip
    return execute


class BamlValidator:
    """Validator backed by a BAML judge function.

    Programmatic ``KeyResult.check`` functions run first; key results without
    a ``check`` are sent to the BAML function, which must accept
    ``(state, key_results)`` and return a ``JudgeResult`` with a
    ``results: map<string, bool>`` field (see ``baml_src/judge.baml``).

    ``include_input=True`` passes ``ctx.input`` to the judge's optional
    ``input`` parameter so criteria like "reflects what the user said" become
    checkable (off by default).

    Usage::

        wf = Workflow(..., validator=BamlValidator())
    """

    def __init__(
        self,
        fn_name: str = "ValidateKeyResults",
        *,
        client: Any = None,
        include_input: bool = False,
    ):
        self._fn_name = fn_name
        self._client = client
        self._include_input = include_input

    def _judge(
        self,
        state: StateSpec,
        output: Any,
        key_results: list,
        context: ExecutionContext,
    ) -> Any:
        b = self._client if self._client is not None else load_baml_client()
        fn = _resolve_fn(b, self._fn_name)
        kwargs: dict[str, Any] = {
            "state": {
                "state_name": state.name,
                "objective": state.objective,
                "output": str(output),
            },
            "key_results": [
                {"name": kr.name, "description": kr.description} for kr in key_results
            ],
        }
        if self._include_input and context.input is not None:
            kwargs["input"] = str(context.input)
        if context.feedback is not None:
            kwargs["feedback"] = context.feedback
        return fn(**kwargs)

    def validate(
        self, state: StateSpec, output: Any, context: ExecutionContext
    ) -> ValidationResult:
        if not state.key_results:
            return ValidationResult(passed=True)

        kr_results, failures, needs_judge = _run_programmatic_checks(state, output)

        if needs_judge:
            try:
                response = self._judge(state, output, needs_judge, context)
                raw = getattr(response, "results", None)
                if raw is None and isinstance(response, dict):
                    raw = response.get("results")
                if not isinstance(raw, dict):
                    raise ValueError("BAML judge returned no 'results' map")
                for kr in needs_judge:
                    kr_results[kr.name] = bool(raw.get(kr.name, False))
                    if not kr_results[kr.name]:
                        failures.append(f"{kr.name}: {kr.description}")
            except Exception as e:
                for kr in needs_judge:
                    kr_results[kr.name] = False
                failures.append(f"BAML judge evaluation failed: {e}")

        all_passed = all(kr_results.values())
        feedback = "; ".join(failures) if failures else None
        return ValidationResult(passed=all_passed, feedback=feedback, key_results=kr_results)
