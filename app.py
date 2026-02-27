import os

from flask import Flask, render_template, request
import joblib
import numpy as np

# Reuse the same text cleaning logic used during training
from model.train_model import clean_text


app = Flask(__name__)


def load_artifacts():
    """
    Load the trained model and vectorizer from the model directory.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "model")

    model_path = os.path.join(model_dir, "model.pkl")
    vectorizer_path = os.path.join(model_dir, "vectorizer.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(vectorizer_path):
        raise FileNotFoundError(f"Vectorizer file not found: {vectorizer_path}")

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def get_feature_names(vectorizer) -> np.ndarray:
    """
    Safely get feature names from the fitted TF-IDF vectorizer.
    """
    if hasattr(vectorizer, "get_feature_names_out"):
        return vectorizer.get_feature_names_out()
    return np.asarray(vectorizer.get_feature_names())


def get_important_words(features, predicted_label: int, top_n: int = 10):
    """
    Compute the top-N important words for the given prediction.

    We use a simple, linear explanation:
    - For Logistic Regression, each word (feature) has a weight.
    - TF-IDF gives us how strongly that word appears in this document.
    - Contribution = weight_for_class * tfidf_value.

    For the "Real" class (1) we use +weights, for "Fake" (0) we
    flip the sign so that higher contributions always mean
    stronger evidence for the predicted class.
    """
    if not hasattr(model, "coef_"):
        return []

    # Binary logistic regression has shape (1, n_features)
    coef = model.coef_[0]

    # Align weights with predicted class:
    # - class 1 (Real): use +coef
    # - class 0 (Fake): use -coef so large positive numbers still
    #   mean stronger evidence for the predicted class
    if predicted_label == 1:
        class_weights = coef
    else:
        class_weights = -coef

    # features is a 1 x n sparse row matrix
    row = features[0]
    # Get non-zero indices and corresponding tf-idf values
    indices = row.indices
    values = row.data

    if len(indices) == 0:
        return []

    feature_names = get_feature_names(vectorizer)

    contributions = []
    for idx, value in zip(indices, values):
        weight = class_weights[idx]
        contribution = float(weight * value)
        if contribution <= 0:
            # We only care about words that support the predicted class
            continue
        contributions.append((feature_names[idx], contribution))

    # Sort by contribution descending and take top N
    contributions.sort(key=lambda x: x[1], reverse=True)
    top_contributions = contributions[:top_n]

    return [
        {"word": word, "score": round(score, 4)}
        for word, score in top_contributions
    ]


try:
    model, vectorizer = load_artifacts()
except Exception as exc:  # noqa: BLE001
    # If loading fails, keep a clear error for display
    model = None
    vectorizer = None
    load_error = str(exc)
else:
    load_error = None


@app.route("/", methods=["GET"])
def index():
    """
    Render the main page with the input form.
    """
    return render_template("index.html", error=load_error)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Handle prediction requests:
    - Get news text from the form
    - Validate input
    - Preprocess using the same cleaning as training
    - Predict Fake / Real and confidence score
    - Render result back on index.html
    """
    if load_error is not None or model is None or vectorizer is None:
        return render_template(
            "index.html",
            error=f"Model not available: {load_error}",
        )

    # Get text from form
    raw_text = request.form.get("news_text", "").strip()

    # Validate empty input
    if not raw_text:
        return render_template(
            "index.html",
            error="Please enter some news text before submitting.",
        )

    try:
        # Preprocess text (same as in training)
        cleaned_text = clean_text(raw_text)

        # Convert to TF-IDF features
        features = vectorizer.transform([cleaned_text])

        # Predict class (0 = Fake, 1 = Real)
        prediction = int(model.predict(features)[0])

        # Get confidence score from predicted probabilities
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)[0]
            confidence = float(max(proba))
        else:
            confidence = 0.0

        label = "Real" if prediction == 1 else "Fake"
        confidence_percent = round(confidence * 100, 2)
        important_words = get_important_words(features, prediction)

        return render_template(
            "index.html",
            prediction=label,
            confidence=confidence_percent,
            original_text=raw_text,
            important_words=important_words,
        )
    except Exception as exc:  # noqa: BLE001
        # Catch any unexpected error and show a friendly message
        return render_template(
            "index.html",
            error=f"An error occurred while making a prediction: {exc}",
        )


if __name__ == "__main__":
    # For development use only; use a proper WSGI server in production
    app.run(debug=True)


