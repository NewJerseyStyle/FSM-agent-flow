"""fsm-agent-flow: TDD/OKR-driven agentic workflow framework.

A lightweight FSM engine where each state has verifiable deliverables
(key results) that get validated before advancing — like running tests
after writing code.
"""

__version__ = "0.3.5"

from .context import ExecutionContext, SharedContext, StateOutput, WorkflowContext
from .errors import ExecutionBreak, MaxRetriesExceeded, WaitForInput, WorkflowError
from .llm.adapter import LLMAdapter, LLMResponse, Message
from .llm.adapter import ToolCall as LLMToolCall
from .ooda import create_ooda_agent, run_ooda
from .state import KeyResult, StateSpec
from .tools import ToolRegistry, ToolSpec
from .validation import (
    DecisionModelConfig,
    DecisionModelValidator,
    LLMValidator,
    RuleValidator,
    ValidationResult,
    Validator,
)
from .baml_bridge import BamlValidator, make_baml_execute
from .schema import (
    validate_workflow_json,
    workflow_from_json,
    workflow_to_json,
    workflow_to_python,
)
from .workflow import BoundLLM, Workflow

__all__ = [
    # Workflow engine
    "Workflow",
    "BoundLLM",
    # State definition
    "StateSpec",
    "KeyResult",
    # Context
    "ExecutionContext",
    "SharedContext",
    "StateOutput",
    "WorkflowContext",
    # Tools
    "ToolSpec",
    "ToolRegistry",
    # LLM
    "LLMAdapter",
    "Message",
    "LLMResponse",
    "LLMToolCall",
    # Validation
    "Validator",
    "ValidationResult",
    "LLMValidator",
    "RuleValidator",
    "DecisionModelValidator",
    "DecisionModelConfig",
    # BAML bridge (optional; requires baml-py + generated baml_client)
    "BamlValidator",
    "make_baml_execute",
    # OODA agent
    "create_ooda_agent",
    "run_ooda",
    # Schema / JSON interchange
    "workflow_to_json",
    "workflow_from_json",
    "workflow_to_python",
    "validate_workflow_json",
    # Errors
    "ExecutionBreak",
    "MaxRetriesExceeded",
    "WaitForInput",
    "WorkflowError",
]
