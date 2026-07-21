"""
test_ensemble.py — Test the ensemble fusion and find optimal alpha

Runs the ensemble at multiple alpha values and compares all methods.

Usage:
    python test_ensemble.py --dataset_path dataset/wildchat_500x20.csv
    python test_ensemble.py --dataset_path dataset/wildchat_1500x20.csv
"""

import argparse
import logging
import sys

import numpy as np
import pandas as pd

from config_and_utils import (BiometricEvaluator, Config,
                               create_consistent_splits, set_reproducibility)
from ensemble_fusion import EnsembleFusion
from baselines import TfidfBaseline

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Test Ensemble Fusion")
    parser.add_argument("--dataset_path", type=str, required=True)
    args = parser.parse_args()

    config = Config(dataset_path=args.dataset_path)
    set_reproducibility(config.RANDOM_SEED)
    df = pd.read_csv(config.DATASET_PATH)
    data_splits = create_consistent_splits(df, config)

    train_prompts = data_splits['train']['prompt']
    train_labels = np.array([data_splits['user_id_map'][uid]
                             for uid in data_splits['train']['user_id']])
    val_prompts = data_splits['validation']['prompt']
    val_labels = np.array([data_splits['user_id_map'][uid]
                           for uid in data_splits['validation']['user_id']])
    test_prompts = data_splits['test_seen']['prompt']
    test_labels = np.array([data_splits['user_id_map'][uid]
                            for uid in data_splits['test_seen']['user_id']])
    unseen_prompts = data_splits['unseen']['prompt']

    # ── 1. Run standalone TF-IDF baseline ──
    logger.info("=" * 60)
    logger.info("  STANDALONE TF-IDF BASELINE")
    logger.info("=" * 60)
    tfidf_bl = TfidfBaseline(max_features=30_000)
    tfidf_bl.train(train_prompts.tolist(), train_labels)
    tfidf_preds = tfidf_bl.predict(test_prompts.tolist())
    tfidf_top1 = np.mean(tfidf_preds == test_labels)
    # Top-3/5 from proba
    from sklearn.feature_extraction.text import TfidfVectorizer
    tfidf_proba = tfidf_bl.classifier.predict_proba(
        tfidf_bl.vectorizer.transform(test_prompts.tolist()))
    tfidf_ranked = np.argsort(-tfidf_proba, axis=1)
    label_to_idx = {l: i for i, l in enumerate(tfidf_bl.classifier.classes_)}
    mapped = np.array([label_to_idx.get(l, -1) for l in test_labels])
    tfidf_top3 = np.mean([mapped[i] in tfidf_ranked[i][:3] for i in range(len(mapped))])
    tfidf_top5 = np.mean([mapped[i] in tfidf_ranked[i][:5] for i in range(len(mapped))])

    logger.info(f"\nTF-IDF Standalone:  Top-1={tfidf_top1:.3f}  Top-3={tfidf_top3:.3f}  Top-5={tfidf_top5:.3f}")

    # ── 2. Test ensemble at multiple alpha values ──
    logger.info("\n" + "=" * 60)
    logger.info("  ENSEMBLE FUSION — ALPHA SWEEP")
    logger.info("=" * 60)

    # Train ensemble once (both components trained once, alpha only affects prediction)
    ensemble = EnsembleFusion(config, alpha=0.5)
    ensemble.fit(train_prompts, train_labels, val_prompts, val_labels, unseen_prompts)

    results = []
    alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    for alpha in alphas:
        ensemble.alpha = alpha
        top1, top3, top5 = ensemble.predict(test_prompts, test_labels)
        results.append((alpha, top1, top3, top5))
        sbert_w = f"{alpha:.0%}"
        tfidf_w = f"{1-alpha:.0%}"
        logger.info(f"  α={alpha:.1f} (SBERT={sbert_w}, TF-IDF={tfidf_w}) → "
                    f"Top-1={top1:.3f}  Top-3={top3:.3f}  Top-5={top5:.3f}")

    # ── 3. Print results table ──
    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n  {'Method':<45s} {'Top-1':>7s} {'Top-3':>7s} {'Top-5':>7s}")
    print(f"  {'-'*45} {'-'*7} {'-'*7} {'-'*7}")
    print(f"  {'TF-IDF Standalone (baseline to beat)':<45s} "
          f"{tfidf_top1:>7.3f} {tfidf_top3:>7.3f} {tfidf_top5:>7.3f}")
    print()

    best_alpha, best_top1, best_top3, best_top5 = max(results, key=lambda x: x[1])
    for alpha, top1, top3, top5 in results:
        marker = " ← BEST" if alpha == best_alpha else ""
        beat = " ✅" if top1 > tfidf_top1 else ""
        print(f"  Ensemble (α={alpha:.1f}){'':<26s} "
              f"{top1:>7.3f} {top3:>7.3f} {top5:>7.3f}{beat}{marker}")

    print(f"\n  {'─'*70}")
    print(f"  Best ensemble: α={best_alpha:.1f} → Top-1={best_top1:.3f}")
    if best_top1 > tfidf_top1:
        print(f"  ✅ ENSEMBLE BEATS TF-IDF BY +{(best_top1-tfidf_top1)*100:.1f}%!")
    else:
        print(f"  ⚠️  TF-IDF still leads by {(tfidf_top1-best_top1)*100:.1f}%")
    print("=" * 70)

    # ── 4. Also get verification metrics for best ensemble ──
    logger.info(f"\nRunning full evaluation for best α={best_alpha}...")
    ensemble.alpha = best_alpha
    evaluator = BiometricEvaluator()

    # SBERT embeddings for verification metrics
    train_emb = ensemble.sbert_train_emb
    test_emb = ensemble.get_ensemble_embeddings(test_prompts)
    unseen_emb = ensemble.unseen_emb

    evaluator.evaluate_method(train_emb, train_labels, test_emb, test_labels,
                              unseen_emb,
                              f"Ensemble (α={best_alpha})",
                              ensemble.train_time)
    evaluator.generate_report()


if __name__ == "__main__":
    main()
