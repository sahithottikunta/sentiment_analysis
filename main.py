"""Entry point for the Sentiment Analysis project.

This script orchestrates the pipeline: load data -> preprocess -> build embeddings -> train models -> evaluate.
"""
import os
from src.data import load_data, preprocess_and_split
from src.features import load_embedding_model, get_matrix_of_vectors, reduce_to_k_dim, get_review_embedding
from src.models import train_and_evaluate_lr_binary, BinarySentimentClassifier
from src.utils import generate_single_table_report, plot_model_results
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

DATAFILE = "amazon_reviws.csv"  # expected filename in this folder


def main(datafile=DATAFILE):
    here = os.path.dirname(__file__)
    data_path = os.path.join(here, datafile)

    print("Loading data...")
    df = load_data(data_path)

    print("Preprocessing and splitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = preprocess_and_split(df)

    # Data report
    generate_single_table_report(X_train, X_val, X_test, y_train, y_val, y_test)

    # Build vocabulary from training set
    from src.features import get_vacab
    vocabulary = get_vacab(X_train)
    print(f"Vocabulary size: {len(vocabulary)}")

    # Load GloVe (may download on first run)
    print("Loading GloVe via gensim (may take a while first time)...")
    wv_from_bin = load_embedding_model()

    # Build GloVe matrix (manageable subset) and reduce dims
    M_glove, word2ind_glove = get_matrix_of_vectors(wv_from_bin, vocabulary)
    M_glove_128d = reduce_to_k_dim(M_glove, k=128)

    # Create review embeddings
    print("Creating review embeddings (may take a bit)...")
    X_train_embeddings = np.stack(X_train.apply(lambda r: get_review_embedding(r, M_glove_128d, word2ind_glove)).values)
    X_val_embeddings = np.stack(X_val.apply(lambda r: get_review_embedding(r, M_glove_128d, word2ind_glove)).values)
    X_test_embeddings = np.stack(X_test.apply(lambda r: get_review_embedding(r, M_glove_128d, word2ind_glove)).values)

    # Train Logistic Regression
    print("Training Logistic Regression (tuning on validation set)...")
    lr_model = train_and_evaluate_lr_binary(X_train_embeddings, y_train, X_val_embeddings, y_val)
    lr_y_pred = lr_model.predict(X_test_embeddings)
    lr_y_proba = lr_model.predict_proba(X_test_embeddings)[:, 1]

    print("Logistic Regression results:")
    print(lr_model)

    plot_model_results('Logistic Regression', y_test, lr_y_pred)

    # PyTorch NN
    print("Training a simple PyTorch NN (default small number of epochs)...")
    # Prepare tensors
    X_train_tensor = torch.FloatTensor(X_train_embeddings)
    y_train_tensor = torch.FloatTensor(y_train.values).view(-1, 1)
    X_val_tensor = torch.FloatTensor(X_val_embeddings)
    y_val_tensor = torch.FloatTensor(y_val.values).view(-1, 1)
    X_test_tensor = torch.FloatTensor(X_test_embeddings)
    y_test_tensor = torch.FloatTensor(y_test.values).view(-1, 1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64)
    test_loader = DataLoader(test_dataset, batch_size=64)

    nn_model = BinarySentimentClassifier()
    from torch import nn as _nn
    criterion = _nn.BCELoss()
    optimizer = torch.optim.Adam(nn_model.parameters(), lr=0.001)
    n_epochs = 5

    for epoch in range(n_epochs):
        nn_model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = nn_model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # quick validation pass
        nn_model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = nn_model(inputs)
                pred = (outputs > 0.5).float()
                val_total += labels.size(0)
                val_correct += (pred == labels).sum().item()
        print(f"Epoch {epoch+1}/{n_epochs} | Val Acc: {val_correct/val_total:.4f}")

    # Final evaluation
    nn_model.eval()
    nn_y_pred, nn_y_true, nn_y_proba = [], [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = nn_model(inputs)
            nn_y_proba.extend(outputs.numpy())
            predicted_labels = (outputs > 0.5).float()
            nn_y_pred.extend(predicted_labels.numpy())
            nn_y_true.extend(labels.numpy())

    import numpy as _np
    nn_y_true = _np.array(nn_y_true)
    nn_y_pred = _np.array(nn_y_pred)
    nn_y_proba = _np.array(nn_y_proba)

    plot_model_results('PyTorch Neural Network', nn_y_true, nn_y_pred)


if __name__ == '__main__':
    main()
