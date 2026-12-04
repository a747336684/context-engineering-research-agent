"""Context engineering mechanisms: Context Shaping, Pruning Hooks, Compaction, and Scratchpads."""

from .compaction import ContextCompactor
from .hooks import HookPipeline, RunState
from .pruning import ContextPruner
from .scratchpad import ResearchScratchpad
from .shaping import shape_tool_output

__all__ = [
    "ContextCompactor",
    "ContextPruner",
    "HookPipeline",
    "ResearchScratchpad",
    "RunState",
    "shape_tool_output",
]
