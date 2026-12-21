"""UK-StressBench v1: Open multi-axis Ukrainian word stress benchmark."""
from uk_stressbench.eval import COMPOSITE_WEIGHTS, evaluate_predictions, format_markdown, score_target
from uk_stressbench.schema import SUITES, load_jsonl, validate_dataset

__version__ = "1.0.0"
__all__ = [
    "COMPOSITE_WEIGHTS",
    "SUITES",
    "evaluate_predictions",
    "format_markdown",
    "load_jsonl",
    "score_target",
    "validate_dataset",
]
