
import os
import re
import string
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from sklearn.model_selection import train_test_split


def get_project_root() -> str:
    """
    Return the absolute path to the project root.

    This assumes this file is located in: <project_root>/model/train_model.py
    """
    # __file__ is the path to this file (model/train_model.py)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, os.pardir))
    return project_root


def load_data() -> pd.DataFrame:
    
    project_root = get_project_root()

    fake_path = os.path.join(project_root, "data", "Fake.csv")
    true_path = os.path.join(project_root, "data", "True.csv")

    # Read the CSV files
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    # Add labels
    fake_df["label"] = 0  # fake
    true_df["label"] = 1  # real

    # We will use the "text" column as the main content for classification.
    # Drop rows where text is missing just to be safe.
    fake_df = fake_df.dropna(subset=["text"])
    true_df = true_df.dropna(subset=["text"])

    # Combine into a single DataFrame
    combined_df = pd.concat([fake_df, true_df], ignore_index=True)
    return combined_df


def clean_text(text: str) -> str:
   
    # Convert to lowercase
    text = text.lower()

    # Remove punctuation using str.translate for efficiency
    # Create a translation table that maps punctuation to None
    punctuation_table = str.maketrans("", "", string.punctuation)
    text = text.translate(punctuation_table)

    # Remove digits (optional, but often helpful)
    text = re.sub(r"\d+", " ", text)

    # Replace multiple spaces/newlines with a single space
    text = re.sub(r"\s+", " ", text)

    # Strip leading/trailing whitespace
    text = text.strip()

    return text


def preprocess_data(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, TfidfVectorizer]:
   
    # Apply text cleaning function to the "text" column
    df = df.copy()
    df["clean_text"] = df["text"].astype(str).apply(clean_text)

    # Extract features and labels
    texts = df["clean_text"].values
    labels = df["label"].values

    # Initialize TF-IDF vectorizer
    # stop_words="english" automatically removes common English stopwords
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000,  # limit feature size to keep model light
    )

    # Fit the vectorizer on the text and transform to feature matrix
    X = vectorizer.fit_transform(texts)
    y = labels

    return X, y, vectorizer


def train_and_evaluate(
    X: np.ndarray, y: np.ndarray
) -> Tuple[LogisticRegression, dict]:
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Create a simple Logistic Regression classifier
    model = LogisticRegression(
        max_iter=1000,  # increase max iterations to ensure convergence
        n_jobs=-1,  # use all available CPU cores if possible
    )

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions on the test set
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }

    # Print the metrics in a beginner-friendly way
    print("=== Evaluation Metrics ===")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print()
    print("=== Detailed Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

    return model, metrics


def save_artifacts(model: LogisticRegression, vectorizer: TfidfVectorizer) -> None:
    
    # Directory where this script lives (model/)
    model_dir = os.path.dirname(os.path.abspath(__file__))

    model_path = os.path.join(model_dir, "model.pkl")
    vectorizer_path = os.path.join(model_dir, "vectorizer.pkl")

    # Use joblib to save scikit-learn models
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    print(f"Saved model to: {model_path}")
    print(f"Saved vectorizer to: {vectorizer_path}")


def main() -> None:
    
    print("Loading data...")
    df = load_data()
    print(f"Total samples: {len(df)}")

    print("Preprocessing text and generating TF-IDF features...")
    X, y, vectorizer = preprocess_data(df)
    print(f"Feature matrix shape: {X.shape}")

    print("Training and evaluating Logistic Regression model...")
    model, _ = train_and_evaluate(X, y)

    print("Saving model and vectorizer...")
    save_artifacts(model, vectorizer)
    print("Training pipeline completed.")


if __name__ == "__main__":
    main()


