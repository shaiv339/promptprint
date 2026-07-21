"""
ensemble_fusion.py — Score-Level Ensemble: SBERT-NN + TF-IDF-LogReg

Instead of concatenating features (which loses TF-IDF signal via SVD),
this performs SCORE-LEVEL FUSION: each method produces its own probability
distribution independently, then predictions are combined via weighted average.

Architecture:
    Prompt → SBERT NN    → P_sbert(user_i)  ─┐
                                               ├─→ α·P_sbert + (1-α)·P_tfidf → final prediction
    Prompt → TF-IDF+LR   → P_tfidf(user_i)  ─┘

Key insight: TF-IDF keeps its FULL 30K features + LogReg (no SVD compression).
SBERT keeps its full neural network. Both operate at full power.

Usage:
    from ensemble_fusion import EnsembleFusion
    model = EnsembleFusion(config, alpha=0.4)
    model.fit(train_prompts, train_labels, val_prompts, val_labels)
    top1, top3, top5 = model.predict(test_prompts, test_labels)
"""

import numpy as np
import pandas as pd
import time
import logging
from typing import Optional, List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from traditional_method import TraditionalBiometrics
from config_and_utils import Config, BiometricEvaluator

logger = logging.getLogger(__name__)


class EnsembleFusion:
    """
    Score-level ensemble of SBERT neural network + TF-IDF LogReg.
    
    Each method independently produces probability distributions over users,
    which are then combined via weighted average.
    
    Args:
        config: experiment config
        alpha: weight for SBERT predictions (0-1). TF-IDF weight = 1-alpha.
               Default 0.7 is the paper's primary operating point (Table 1).
               The alpha sweep (test_ensemble.py) peaks around 0.9; the
               [0.5, 0.9] plateau is flat, so 0.7 is used for stability.
        tfidf_max_features: max vocabulary size for TF-IDF
    """

    def __init__(self, config: Config, alpha: float = 0.7,
                 tfidf_max_features: int = 30_000):
        self.config = config
        self.alpha = alpha
        self.device = config.get_device()

        # SBERT component (our neural method)
        self.sbert_model = TraditionalBiometrics(config, ablation_mode='combined')

        # TF-IDF component
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=tfidf_max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
            strip_accents='unicode',
            min_df=2,
        )
        # 'multi_class' removed in scikit-learn 1.7; multinomial is the lbfgs
        # default, so this is behaviourally identical.
        self.tfidf_classifier = LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver='lbfgs',
            n_jobs=-1,
        )

        self.classes_ = None
        self.fitted = False
        self.train_time = 0

        logger.info(f"Ensemble Fusion initialized: α={alpha} "
                    f"(SBERT weight={alpha:.2f}, TF-IDF weight={1-alpha:.2f})")

    def fit(self, train_prompts: pd.Series, train_labels: np.ndarray,
            val_prompts: Optional[pd.Series] = None,
            val_labels: Optional[np.ndarray] = None,
            unseen_prompts: Optional[pd.Series] = None) -> float:
        """
        Train both components independently.
        
        Returns total training time in seconds.
        """
        start_time = time.time()
        prompt_list = [str(p) for p in train_prompts.tolist()]
        self.classes_ = np.unique(train_labels)

        # ── 0. (Optional) contrastive fine-tuning ──
        # No-op under the paper default (frozen encoder). Only runs if
        # config.TRADITIONAL['use_contrastive_finetuning'] is set to True.
        if self.sbert_model.use_sentence_transformers and not self.sbert_model.fine_tuned:
            self.sbert_model.fine_tune_encoder(train_prompts, train_labels)

        # ── 1. Train SBERT Neural Network ──
        logger.info("=" * 50)
        logger.info("  Training SBERT component...")
        logger.info("=" * 50)

        train_f, _, _ = self.sbert_model.extract_features(train_prompts)

        val_f = None
        if val_prompts is not None:
            val_f, _, _ = self.sbert_model.extract_features(val_prompts)

        self.sbert_model.train(train_f, train_labels, val_f, val_labels)

        # Store NN bottleneck embeddings for prototype-based identification
        self.sbert_train_emb = self.sbert_model.generate_embeddings(train_f)
        self.sbert_train_labels = train_labels

        # Store raw SBERT encoder embeddings for verification (cosine similarity)
        # These 768-d embeddings are pre-trained for semantic similarity and
        # produce much better genuine/impostor separation than NN bottleneck.
        self.sbert_train_emb_raw = train_f[:, :self.sbert_model.embedding_dim].copy()

        # Build prototypes (mean embedding per user)
        self.sbert_prototypes = {}
        for label in self.classes_:
            mask = train_labels == label
            self.sbert_prototypes[label] = np.mean(self.sbert_train_emb[mask], axis=0)
        self.sbert_prototype_matrix = np.array([
            self.sbert_prototypes[l] for l in self.classes_
        ])

        # Store unseen embeddings for verification
        self.unseen_emb = None
        self.unseen_emb_raw = None
        if unseen_prompts is not None:
            unseen_f, _, _ = self.sbert_model.extract_features(unseen_prompts)
            self.unseen_emb = self.sbert_model.generate_embeddings(unseen_f)
            self.unseen_emb_raw = unseen_f[:, :self.sbert_model.embedding_dim].copy()

        # ── 2. Train TF-IDF + LogReg ──
        logger.info("=" * 50)
        logger.info("  Training TF-IDF component...")
        logger.info("=" * 50)

        tfidf_start = time.time()
        tfidf_train = self.tfidf_vectorizer.fit_transform(prompt_list)
        logger.info(f"TF-IDF vocab: {len(self.tfidf_vectorizer.vocabulary_)} features")

        self.tfidf_classifier.fit(tfidf_train, train_labels)
        tfidf_time = time.time() - tfidf_start
        logger.info(f"TF-IDF+LogReg trained in {tfidf_time:.1f}s")

        self.train_time = time.time() - start_time
        self.fitted = True

        logger.info(f"\nEnsemble total training time: {self.train_time:.1f}s")
        return self.train_time

    def _get_sbert_scores(self, prompts: pd.Series) -> np.ndarray:
        """Get SBERT similarity scores for each user (cosine to prototypes)."""
        test_f, _, _ = self.sbert_model.extract_features(prompts)
        test_emb = self.sbert_model.generate_embeddings(test_f)
        # Cosine similarity to each prototype → (n_samples, n_classes)
        scores = cosine_similarity(test_emb, self.sbert_prototype_matrix)
        # Normalize to probability-like distribution via softmax
        exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)

    def _get_tfidf_scores(self, prompts: List[str]) -> np.ndarray:
        """Get TF-IDF predicted probabilities for each user."""
        tfidf_test = self.tfidf_vectorizer.transform(prompts)
        return self.tfidf_classifier.predict_proba(tfidf_test)

    def predict(self, test_prompts: pd.Series,
                test_labels: np.ndarray) -> Tuple[float, float, float]:
        """
        Ensemble prediction with score-level fusion.
        
        Returns (top1_acc, top3_acc, top5_acc)
        """
        prompt_list = [str(p) for p in test_prompts.tolist()]

        # Get probability distributions from both methods
        sbert_probs = self._get_sbert_scores(test_prompts)      # (N, C)
        tfidf_probs = self._get_tfidf_scores(prompt_list)       # (N, C)

        # Weighted fusion: P_ensemble = α·P_sbert + (1-α)·P_tfidf
        ensemble_probs = self.alpha * sbert_probs + (1 - self.alpha) * tfidf_probs

        # Get top-k predictions
        predictions = np.argsort(-ensemble_probs, axis=1)

        # Map labels to class indices
        label_to_idx = {label: idx for idx, label in enumerate(self.classes_)}
        mapped_labels = np.array([label_to_idx.get(l, -1) for l in test_labels])
        valid = mapped_labels >= 0

        if valid.sum() == 0:
            return 0.0, 0.0, 0.0

        valid_preds = predictions[valid]
        valid_labels = mapped_labels[valid]

        top1 = np.mean([valid_labels[i] in valid_preds[i][:1] for i in range(len(valid_labels))])
        top3 = np.mean([valid_labels[i] in valid_preds[i][:3] for i in range(len(valid_labels))])
        top5 = np.mean([valid_labels[i] in valid_preds[i][:5] for i in range(len(valid_labels))])

        return float(top1), float(top3), float(top5)

    def get_ensemble_embeddings(self, prompts: pd.Series) -> np.ndarray:
        """
        Get raw SBERT encoder embeddings for BiometricEvaluator (verification).
        
        Uses the 768-d SBERT encoder output (pre-trained for semantic similarity)
        rather than the NN bottleneck, because cosine-similarity verification
        requires embeddings from a metric space — not a classification head.
        """
        test_f, _, _ = self.sbert_model.extract_features(prompts)
        return test_f[:, :self.sbert_model.embedding_dim].copy()

    def get_nn_embeddings(self, prompts: pd.Series) -> np.ndarray:
        """
        Get NN bottleneck embeddings (for identification prototype matching).
        """
        test_f, _, _ = self.sbert_model.extract_features(prompts)
        return self.sbert_model.generate_embeddings(test_f)
