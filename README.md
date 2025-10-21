# Sentiment Analysis Project

This repository contains a modular Python project for performing sentiment analysis on Amazon product reviews.

Structure
- `main.py` - Entry point that runs the full pipeline.
- `src/data.py` - Data loading and preprocessing functions.
- `src/features.py` - Vocabulary, co-occurrence, and embedding utilities.
- `src/models.py` - Model training and evaluation (Logistic Regression and PyTorch NN).
- `src/utils.py` - Reporting and plotting helpers.
- `requirements.txt` - Python dependencies.

Data
Place your CSV dataset in this folder and name it exactly `amazon_reviws.csv` (user-provided filename).
The CSV is expected to contain at least these columns:
- `reviewText` (the review text)
- `overall` (the numeric rating 1-5)

Quick start (from PowerShell)

```powershell
cd "d:\NLP Homeworks\Ottikunta_Sahith_Homework1\sentiment_analysis"
python -m pip install -r requirements.txt
python main.py
```

Notes
- The first time you run the project it may download NLTK data and GloVe via gensim. Ensure you have an internet connection.
- Some steps (co-occurrence matrix, SVD on very large matrices) can be slow and memory-intensive. These are optional and commented in the main pipeline.

Git
To publish this repository to GitHub, add a remote and push. Example commands (replace `<your-remote-url>`):

```powershell
cd "d:\NLP Homeworks\Ottikunta_Sahith_Homework1\sentiment_analysis"
git remote add origin <your-remote-url>
git push -u origin main
```

License
This project is intended as an instructional sentiment analysis pipeline.