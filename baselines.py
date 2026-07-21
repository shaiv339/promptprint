"""
baselines.py
Comparison baseline methods for authorship attribution / prompt biometrics.

Provides lightweight, sklearn-based baselines that take raw prompt text
and produce either predictions or embeddings for fair comparison with
the SBERT+Stylometry model.

Baselines:
  1. CharNgramBaseline   — character n-gram features + LinearSVC
  2. TfidfBaseline       — word TF-IDF features + Logistic Regression
"""

import logging
import time

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import normalize
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


class CharNgramBaseline:
    """
    Classic authorship attribution baseline using character n-gram frequencies.

    Character n-grams (2–5) capture sub-word stylistic patterns such as
    punctuation habits, common suffixes, and whitespace usage — all of which
    are established authorship signals.

    Reference: Stamatatos, 2009 — "A survey of modern authorship attribution methods"
    """

    def __init__(self, ngram_range=(2, 5), max_features=50_000):
        self.vectorizer = CountVectorizer(
            analyzer='char',
            ngram_range=ngram_range,
            max_features=max_features
        )
        self.classifier = LinearSVC(
            C=1.0,
            max_iter=5000,
            class_weight='balanced',
            random_state=42
        )
        self.name = f"CharNgram({ngram_range[0]}-{ngram_range[1]})"
        self._is_fitted = False

    def train(self, train_prompts, train_labels):
        """Train the character n-gram + SVM baseline."""
        start = time.time()
        logger.info(f"Training {self.name} baseline...")

        # Fit vectorizer + classifier
        X_train = self.vectorizer.fit_transform(train_prompts)
        self.classifier.fit(X_train, train_labels)

        self._is_fitted = True
        train_time = time.time() - start
        logger.info(f"{self.name} trained in {train_time:.2f}s "
                     f"({X_train.shape[1]} features)")
        return train_time

    def predict(self, prompts):
        """Return predicted labels."""
        X = self.vectorizer.transform(prompts)
        return self.classifier.predict(X)

    def get_embeddings(self, prompts):
        """
        Return L2-normalized TF vectors as 'embeddings' for cosine-similarity
        based evaluation (identification + verification).
        """
        X = self.vectorizer.transform(prompts)
        return normalize(X, norm='l2').toarray()

    def decision_scores(self, prompts):
        """Return decision function scores for each class."""
        X = self.vectorizer.transform(prompts)
        return self.classifier.decision_function(X)


class TfidfBaseline:
    """
    Bag-of-words baseline using TF-IDF features + Logistic Regression.

    TF-IDF captures word-choice and vocabulary preferences, which are
    a strong signal for authorship in longer texts.
    """

    def __init__(self, max_features=30_000, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,       # Use log(1 + tf) for smoother features
            min_df=2,                # Ignore very rare words
            strip_accents='unicode'
        )
        # Note: 'multi_class' was removed in scikit-learn 1.7. With the lbfgs
        # solver, multinomial is already the default, so results are unchanged.
        self.classifier = LogisticRegression(
            C=1.0,
            max_iter=5000,
            solver='lbfgs',
            class_weight='balanced',
            random_state=42
        )
        self.name = "TF-IDF+LogReg"
        self._is_fitted = False

    def train(self, train_prompts, train_labels):
        """Train the TF-IDF + Logistic Regression baseline."""
        start = time.time()
        logger.info(f"Training {self.name} baseline...")

        X_train = self.vectorizer.fit_transform(train_prompts)
        self.classifier.fit(X_train, train_labels)

        self._is_fitted = True
        train_time = time.time() - start
        logger.info(f"{self.name} trained in {train_time:.2f}s "
                     f"({X_train.shape[1]} features)")
        return train_time

    def predict(self, prompts):
        """Return predicted labels."""
        X = self.vectorizer.transform(prompts)
        return self.classifier.predict(X)

    def get_embeddings(self, prompts):
        """
        Return L2-normalized TF-IDF vectors as 'embeddings' for
        cosine-similarity based evaluation.
        """
        X = self.vectorizer.transform(prompts)
        return normalize(X, norm='l2').toarray()

    def predict_proba(self, prompts):
        """Return class probability estimates."""
        X = self.vectorizer.transform(prompts)
        return self.classifier.predict_proba(X)


# --- Quick self-test ---

if __name__ == "__main__":
    sample_train = [
        "Hello world, this is a test prompt from user one.",
        "Another test prompt, also from user one with similar style.",
        "Completely different writing style here. Short. Punchy.",
        "Also short and direct. Different from the first user.",
    ]
    sample_labels = [0, 0, 1, 1]
    sample_test = [
        "User one writing style - longer sentences with commas.",
        "Short. Direct. Style two.",
    ]

    print("--- CharNgramBaseline ---")
    cn = CharNgramBaseline()
    cn.train(sample_train, sample_labels)
    print(f"Predictions: {cn.predict(sample_test)}")
    print(f"Embedding shape: {cn.get_embeddings(sample_test).shape}")

    print("\n--- TfidfBaseline ---")
    tf = TfidfBaseline()
    tf.train(sample_train, sample_labels)
    print(f"Predictions: {tf.predict(sample_test)}")
    print(f"Embedding shape: {tf.get_embeddings(sample_test).shape}")
