"""Graph Vector Drafter public API."""

from .config import PipelineConfig
from .pipeline import GraphVectorDrafter
from .types import Document, QueryResult
from .evaluation import run_evaluation
from .speculative import BackoffNGramDrafter, run_speculative_evaluation
from .generator import generate_on_policy_corpus


def train_vector_drafter(*args, **kwargs):
    """Load optional ML dependencies only when training is requested."""
    from .train_cli import train_vector_drafter as _train_vector_drafter

    return _train_vector_drafter(*args, **kwargs)

__all__ = [
    "Document",
    "GraphVectorDrafter",
    "PipelineConfig",
    "QueryResult",
    "run_evaluation",
    "BackoffNGramDrafter",
    "run_speculative_evaluation",
    "generate_on_policy_corpus",
    "train_vector_drafter",
]
