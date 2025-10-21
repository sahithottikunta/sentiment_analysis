
# Sentiment Analysis — Amazon Reviews

This repository contains a compact, modular Python pipeline for performing sentiment analysis on Amazon product reviews. It was developed as an instructional/homework project and demonstrates common NLP preprocessing, feature extraction, baseline models, and evaluation.

## Key goals
- Provide a reproducible pipeline for training and evaluating sentiment models on review text.
- Demonstrate typical NLP steps: tokenization, stopword filtering, vocabulary/co-occurrence features, embeddings, and model evaluation.

## Repository structure
- `main.py` — Top-level script that runs the pipeline (data load → preprocess → features → train → evaluate).
- `src/data.py` — Data loading, cleaning, and dataset split utilities.
- `src/features.py` — Feature extraction: bag-of-words, co-occurrence matrices, and embedding helpers.
- `src/models.py` — Model training and evaluation code (scikit-learn baselines and a small PyTorch model where used).
- `src/utils.py` — Reporting, plotting, and evaluation helper functions.
- `data/` — Data folder with `raw/` and `processed/` subfolders; an example processed file is `data/processed/amazon_reviews.csv`.
- `requirements.txt` — Python dependencies used by the project.

## Dataset expectations
- Use the provided example dataset at `data/processed/amazon_reviews.csv` for quick runs.
- If you supply your own dataset, place it in `data/processed/` and ensure it contains at least these columns:
	- `reviewText` — the review text to analyze
	- `overall` — numeric rating (1–5) used to derive sentiment labels

### Label mapping (default)
- Ratings >= 4 are treated as positive.
- Ratings <= 2 are treated as negative.
- Ratings equal to 3 are neutral and may be dropped by the pipeline (see `src/data.py` to change behavior).

## Quick start (PowerShell)

1) From PowerShell, install dependencies and run the pipeline:

```powershell
cd "d:\NLP_Homeworks\Ottikunta_Sahith_Homework1\sentiment_analysis"
python -m pip install -r requirements.txt
python main.py
```

## Output and artifacts
- Trained models, reports, and plots (if enabled) will be saved to locations configured in `src/utils.py` or printed to the console by `main.py`.

## Notes and tips
- The first run may download NLTK resources (tokenizers, stopwords) and pretrained vectors if the code loads them — ensure internet access.
- Building large co-occurrence matrices or running SVD on large vocabularies can be memory- and CPU-intensive. See `main.py` for optional sections to skip expensive steps.
- For reproducible experiments, set the random seed in `main.py` and, if using PyTorch, enable deterministic flags.

## How to change behavior
- Preprocessing and train/test split: edit `src/data.py`.
- Feature extraction options (n-grams, window sizes, embedding sources): edit `src/features.py`.
- Model selection and hyperparameters: edit `src/models.py`.

## Reproducing results
- Use `data/processed/amazon_reviews.csv` to reproduce baseline metrics included in the reports.
- When experimenting with your own data, make sure column names match the expected `reviewText` and `overall` fields.

## Contributing and license
- This project is provided for instructional use. If you adapt or publish it, please include attribution. There is no formal license file in this repository — add one if you intend to publish publicly.

## Questions
- Check source code comments in the `src/` modules for implementation details. If you publish to GitHub and want feedback, open an issue with a short description and reproducible steps.

Enjoy exploring sentiment analysis!
