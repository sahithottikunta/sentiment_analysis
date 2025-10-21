import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report


def generate_single_table_report(X_train, X_val, X_test, y_train, y_val, y_test):
    print("----------- Generating Consolidated Data Statistics Report -----------")

    report_data = {}

    for name, x_data, y_data in [('Training', X_train, y_train), ('Validation', X_val, y_val), ('Testing', X_test, y_test)]:
        stats = {}
        stats['Number of Samples'] = len(x_data)
        class_counts = y_data.value_counts()
        for rating, count in class_counts.items():
            label = 'Positive' if rating == 1 else 'Negative'
            stats[f'Reviews - {label} ({rating})'] = count

        token_lengths = x_data.apply(len)
        stats['Overall Min Tokens'] = token_lengths.min()
        stats['Overall Avg Tokens'] = token_lengths.mean()
        stats['Overall Max Tokens'] = token_lengths.max()

        temp_df = pd.DataFrame({'reviewText': x_data, 'rating': y_data})
        temp_df['token_count'] = temp_df['reviewText'].apply(len)
        per_class_stats = temp_df.groupby('rating')['token_count'].agg(['min', 'mean', 'max'])
        for rating, row in per_class_stats.iterrows():
            label = 'Positive' if rating == 1 else 'Negative'
            stats[f'Avg Tokens ({label})'] = row['mean']
            stats[f'Min Tokens ({label})'] = row['min']
            stats[f'Max Tokens ({label})'] = row['max']

        report_data[name] = stats

    report_df = pd.DataFrame(report_data)
    report_df = report_df.fillna(0).sort_index()
    for col in report_df.columns:
        report_df[col] = report_df[col].apply(lambda x: round(x, 2) if isinstance(x, float) else x)

    print(report_df)

    distribution_data = report_df.filter(like='Reviews -', axis=0)
    ax = distribution_data.plot(kind='bar', stacked=True, figsize=(10, 7), rot=0, title='Class Distribution Across Data Splits')
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Reviews")
    plt.tight_layout(); plt.show()

    avg_token_data = report_df.filter(like='Avg Tokens (', axis=0)
    ax = avg_token_data.plot(kind='bar', figsize=(12, 7), rot=0, title='Average Token Length vs. Sentiment')
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Average Number of Tokens")
    plt.tight_layout(); plt.show()


def plot_model_results(model_name, y_true, y_pred):
    conf_matrix = confusion_matrix(y_true, y_pred)
    class_labels = ['Negative (0)', 'Positive (1)']

    print(f"\n--- Visualizations for {model_name} ---")

    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
    plt.title(f'{model_name} - Confusion Matrix (Binary)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

    report_dict = classification_report(y_true, y_pred, output_dict=True)
    report_df = pd.DataFrame(report_dict).iloc[:-1, :2].T
    ax = report_df.plot(kind='bar', figsize=(10, 6), rot=0, title=f'{model_name} - Performance Metrics (Binary)')
    ax.set_xlabel("Class")
    ax.set_ylabel("Score")
    ax.set_xticklabels(class_labels)
    plt.show()
