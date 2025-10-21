Data folder for the Sentiment Analysis project.

Place datasets here:

- data/raw/: original raw datasets (keep immutable if possible)
  - e.g. data/raw/original_amazon_reviws.csv

- data/processed/: cleaned or preprocessed datasets ready for modeling
  - e.g. data/processed/amazon_reviws.csv  <-- place your cleaned CSV here

Notes:
- Large processed files should usually not be committed; consider using Git LFS for large CSVs.
- If you commit the cleaned CSV, use the project root to run `git add` and `git commit` as described in the README.
