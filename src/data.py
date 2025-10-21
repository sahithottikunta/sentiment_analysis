import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split

# Ensure NLTK resources are available; user may need to run nltk.download('punkt') and nltk.download('stopwords') once.


def reviews_process(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return filtered_tokens


def load_data(filepath):
    df = pd.read_csv(filepath)
    return df


def preprocess_and_split(df, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_state=42):
    # Apply preprocessing
    df = df.copy()
    df['reviewText'] = df['reviewText'].apply(reviews_process)

    # Map to binary sentiment
    df['sentiment'] = df['overall'].apply(lambda r: 1 if r > 3 else 0)

    X = df['reviewText']
    y = df['sentiment']

    X_train, X_val, X_test = None, None, None
    y_train, y_val, y_test = None, None, None

    # First split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, train_size=train_ratio, random_state=random_state, stratify=y)
    remaining_size = val_ratio + test_ratio
    test_relative_size = test_ratio / remaining_size
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=test_relative_size, random_state=random_state, stratify=y_temp)

    return X_train, X_val, X_test, y_train, y_val, y_test
