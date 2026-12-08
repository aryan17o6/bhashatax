"""bhashatax: measure and cut the Indic token tax.

>>> import bhashatax as bt
>>> bt.romanize("नमस्ते दुनिया")
'namaste duniya'
"""

__version__ = "0.1.0"

from .analyze import Report, Row, Segment, measure  # noqa: E402
from .romanize import can_romanize, romanize  # noqa: E402
from .scripts import detect  # noqa: E402
from .shrink import ShrinkResult, clean, shrink  # noqa: E402
from .tokenizers import PRESETS, from_function, get_tokenizer, get_tokenizers  # noqa: E402

__all__ = [
    "__version__", "measure", "Report", "Row", "Segment", "romanize", "can_romanize", "detect",
    "shrink", "clean", "ShrinkResult", "get_tokenizer", "get_tokenizers", "from_function", "PRESETS",
]
