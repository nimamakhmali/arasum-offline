"""arasum - offline Arabic summarization (AraBART fine-tuned, CTranslate2 INT8)."""
__version__ = "1.0.0"

from .config import Settings  # noqa: E402
from .errors import SummarizerError  # noqa: E402
from .summarizer import Summarizer, SummaryResult  # noqa: E402

__all__ = ["Summarizer", "SummaryResult", "Settings", "SummarizerError", "__version__"]
