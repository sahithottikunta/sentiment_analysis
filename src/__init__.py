"""src — sentiment_analysis package public API.

This file exposes a small, convenient API so callers can import
common helpers directly from `src` (for example: `from src import load_data`).
"""

from .data import load_data, preprocess_and_split
from .features import get_vacab, get_review_embedding
from .models import train_and_evaluate_lr_binary, BinarySentimentClassifier
from .utils import generate_single_table_report, plot_model_results

__all__ = [
	"load_data",
	"preprocess_and_split",
	"get_vacab",
	"get_review_embedding",
	"train_and_evaluate_lr_binary",
	"BinarySentimentClassifier",
	"generate_single_table_report",
	"plot_model_results",
]

__version__ = "0.1.0"
