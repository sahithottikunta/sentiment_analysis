from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import torch
import torch.nn as nn


def train_and_evaluate_lr_binary(X_train, y_train, X_val, y_val):
    c_params = [0.001, 0.01, 0.1, 1, 10, 100]
    best_f1_score, best_c = 0, None

    for c in c_params:
        model = LogisticRegression(C=c, class_weight='balanced', solver='lbfgs', max_iter=1000)
        model.fit(X_train, y_train)
        val_f1 = f1_score(y_val, model.predict(X_val))
        if val_f1 > best_f1_score:
            best_f1_score, best_c = val_f1, c

    print(f"\nBest C found for Logistic Regression: {best_c}")

    final_model = LogisticRegression(C=best_c, class_weight='balanced', solver='lbfgs', max_iter=1000)
    final_model.fit(X_train, y_train)

    return final_model


class BinarySentimentClassifier(nn.Module):
    def __init__(self, input_size=128, hidden_size=64):
        super(BinarySentimentClassifier, self).__init__()
        self.layer_1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.layer_2 = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.layer_1(x); out = self.relu(out); out = self.dropout(out); out = self.layer_2(out); out = self.sigmoid(out)
        return out
