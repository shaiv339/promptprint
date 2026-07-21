"""
run_all_experiments.py — Complete Experiment Suite for Paper

Runs everything needed for the paper in one script:
  1. Ensemble fusion (5-fold with optimal alpha)
  2. Original method + baselines + ablation (5-fold)
  3. Adversarial robustness
  4. Scalability analysis (100, 300, 500, 700, total users)
  5. t-SNE embedding visualization

Usage:
    # Full run (takes several hours):
    python run_all_experiments.py --dataset_path dataset/wildchat_1500x20.csv

    # Quick test (1-fold, skip attacks):
    python run_all_experiments.py --dataset_path dataset/wildchat_500x20.csv --n-folds 1 --skip-attacks

    # Scalability only:
    python run_all_experiments.py --dataset_path dataset/wildchat_1500x20.csv --scalability-only
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity

from config_and_utils import (BiometricEvaluator, Config,
                               create_consistent_splits, set_reproducibility)
from traditional_method import TraditionalBiometrics
from ensemble_fusion import EnsembleFusion
from baselines import CharNgramBaseline, TfidfBaseline

# ─────────────────────────────────────────────────
#  Setup
# ─────────────────────────────────────────────────

COLORS = ['#2196F3', '#F44336', '#4CAF50', '#FF9800', '#9C27B0',
          '#00BCD4', '#795548', '#E91E63', '#3F51B5', '#8BC34A']


def make_output_dir(base="results"):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(base, ts)
    os.makedirs(path, exist_ok=True)
    return path


def setup_logging(out_dir):
    log_path = os.path.join(out_dir, "experiment_log.txt")
    # Clear existing handlers
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path)
        ]
    )
    return logging.getLogger(__name__)


# ─────────────────────────────────────────────────
#  Ensemble evaluation helper
# ─────────────────────────────────────────────────

def run_ensemble_fold(config, data_splits, alpha=0.7):
    """Run ensemble on one fold, return top-k accuracies and training time."""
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

    ensemble = EnsembleFusion(config, alpha=alpha)
    train_time = ensemble.fit(train_prompts, train_labels,
                               val_prompts, val_labels, unseen_prompts)

    top1, top3, top5 = ensemble.predict(test_prompts, test_labels)

    # Use raw SBERT encoder embeddings for verification metrics (cosine similarity)
    # These 768-d embeddings are pre-trained for semantic similarity and produce
    # much better genuine/impostor separation than the 96-d NN bottleneck.
    train_emb = ensemble.sbert_train_emb_raw
    test_emb = ensemble.get_ensemble_embeddings(test_prompts)
    unseen_emb = ensemble.unseen_emb_raw

    return {
        'top1': top1, 'top3': top3, 'top5': top5,
        'train_time': train_time,
        'train_emb': train_emb, 'train_labels': train_labels,
        'test_emb': test_emb, 'test_labels': test_labels,
        'unseen_emb': unseen_emb,
        'ensemble': ensemble,
    }


# ─────────────────────────────────────────────────
#  Original method helper
# ─────────────────────────────────────────────────

def run_original_fold(config, data_splits, ablation_mode='combined'):
    """Run original SBERT+Stylo model, return evaluator-compatible data."""
    model = TraditionalBiometrics(config, ablation_mode=ablation_mode)

    # Fine-tune SBERT for modes that use it (skip for stylo_only)
    if ablation_mode != 'stylo_only':
        train_l_ft = np.array([data_splits['user_id_map'][uid]
                               for uid in data_splits['train']['user_id']])
        model.fine_tune_encoder(data_splits['train']['prompt'], train_l_ft)

    train_f, _, _ = model.extract_features(data_splits['train']['prompt'])
    train_l = np.array([data_splits['user_id_map'][uid]
                        for uid in data_splits['train']['user_id']])
    val_f, _, _ = model.extract_features(data_splits['validation']['prompt'])
    val_l = np.array([data_splits['user_id_map'][uid]
                      for uid in data_splits['validation']['user_id']])
    unseen_f, _, _ = model.extract_features(data_splits['unseen']['prompt'])

    tt = model.train(train_f, train_l, val_f, val_l)

    train_emb = model.generate_embeddings(train_f)
    unseen_emb = model.generate_embeddings(unseen_f)

    test_prompts = data_splits['test_seen']['prompt']
    test_l = np.array([data_splits['user_id_map'][uid]
                       for uid in data_splits['test_seen']['user_id']])
    test_f, _, _ = model.extract_features(test_prompts)
    test_emb = model.generate_embeddings(test_f)

    return model, train_emb, train_l, unseen_emb, test_emb, test_l, tt


# ─────────────────────────────────────────────────
#  Scalability experiment
# ─────────────────────────────────────────────────

def run_scalability(df, config, user_counts, out_dir, logger):
    """Run ensemble at different user counts and plot scalability curve."""
    logger.info("\n" + "=" * 60)
    logger.info("  SCALABILITY EXPERIMENT")
    logger.info("=" * 60)

    all_users = sorted(df['user_id'].unique().tolist())
    total_available = len(all_users)
    np.random.seed(config.RANDOM_SEED)
    np.random.shuffle(all_users)

    scalability_results = []

    for n_users in user_counts:
        if n_users > total_available:
            logger.info(f"  Skipping {n_users} users (only {total_available} available)")
            continue

        logger.info(f"\n{'─'*50}")
        logger.info(f"  Scalability: {n_users} users")
        logger.info(f"{'─'*50}")

        # Subset the dataframe
        selected_users = all_users[:n_users]
        df_subset = df[df['user_id'].isin(selected_users)].copy()

        # Create config for this subset
        sub_config = Config(dataset_path=config.DATASET_PATH)
        sub_config.num_users = n_users

        # Split and run ensemble
        data_splits = create_consistent_splits(df_subset, sub_config)

        result = run_ensemble_fold(sub_config, data_splits, alpha=0.7)

        # Also run standalone TF-IDF for comparison
        train_prompts = data_splits['train']['prompt'].tolist()
        train_labels = np.array([data_splits['user_id_map'][uid]
                                 for uid in data_splits['train']['user_id']])
        test_prompts = data_splits['test_seen']['prompt'].tolist()
        test_labels = np.array([data_splits['user_id_map'][uid]
                                for uid in data_splits['test_seen']['user_id']])

        tfidf_bl = TfidfBaseline(max_features=30_000)
        tfidf_bl.train(train_prompts, train_labels)
        tfidf_preds = tfidf_bl.predict(test_prompts)
        tfidf_top1 = float(np.mean(tfidf_preds == test_labels))

        entry = {
            'n_users': n_users,
            'ensemble_top1': result['top1'],
            'ensemble_top3': result['top3'],
            'ensemble_top5': result['top5'],
            'tfidf_top1': tfidf_top1,
            'random_chance': 1.0 / n_users,
        }
        scalability_results.append(entry)

        logger.info(f"  {n_users} users: Ensemble Top-1={result['top1']:.3f}, "
                    f"TF-IDF Top-1={tfidf_top1:.3f}, "
                    f"Random={1.0/n_users:.4f}")

    # Save CSV
    csv_path = os.path.join(out_dir, "scalability.csv")
    if scalability_results:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=scalability_results[0].keys())
            writer.writeheader()
            writer.writerows(scalability_results)
        logger.info(f"✓  Scalability CSV → {csv_path}")

    # Plot
    _plot_scalability(scalability_results, out_dir)

    return scalability_results


def _plot_scalability(results, out_dir):
    """Plot scalability: accuracy vs number of users."""
    if not results:
        return

    n_users = [r['n_users'] for r in results]
    ens_top1 = [r['ensemble_top1'] for r in results]
    ens_top5 = [r['ensemble_top5'] for r in results]
    tfidf_top1 = [r['tfidf_top1'] for r in results]
    random_ch = [r['random_chance'] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(n_users, ens_top1, 'o-', color='#2196F3', lw=2.5,
            markersize=8, label='Ensemble (Top-1)', zorder=5)
    ax.plot(n_users, ens_top5, 's--', color='#2196F3', lw=1.5,
            markersize=6, alpha=0.7, label='Ensemble (Top-5)')
    ax.plot(n_users, tfidf_top1, '^-', color='#F44336', lw=2,
            markersize=7, label='TF-IDF (Top-1)')
    ax.plot(n_users, random_ch, 'k:', lw=1.5, alpha=0.5, label='Random Chance')

    # Annotate points
    for i, (x, y) in enumerate(zip(n_users, ens_top1)):
        ax.annotate(f'{y:.1%}', (x, y), textcoords="offset points",
                    xytext=(0, 12), ha='center', fontsize=9, fontweight='bold',
                    color='#2196F3')

    ax.set_xlabel('Number of Users', fontsize=13)
    ax.set_ylabel('Identification Accuracy', fontsize=13)
    ax.set_title('Scalability Analysis — Accuracy vs User Count',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(alpha=0.3)
    ax.set_xticks(n_users)
    ax.set_ylim(0, 1.05)

    path = os.path.join(out_dir, "scalability.png")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"✓  Scalability plot → {path}")


# ─────────────────────────────────────────────────
#  t-SNE visualization
# ─────────────────────────────────────────────────

def plot_tsne(embeddings, labels, out_dir, n_users_to_show=20):
    """Plot t-SNE of SBERT embeddings colored by user."""
    logger = logging.getLogger(__name__)
    logger.info("Generating t-SNE visualization...")

    unique_labels = np.unique(labels)
    if len(unique_labels) > n_users_to_show:
        # Show subset for readability
        show_labels = unique_labels[:n_users_to_show]
        mask = np.isin(labels, show_labels)
        embeddings = embeddings[mask]
        labels = labels[mask]
        unique_labels = show_labels

    '''tsne = TSNE(n_components=2, perplexity=30, random_state=42,
                n_iter=1000, init='pca')'''
    tsne = TSNE(n_components=2, perplexity=30, random_state=42,
                max_iter=1000, init='pca')            
                
    coords = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(10, 8))

    cmap = plt.get_cmap('tab20', len(unique_labels))
    for i, label in enumerate(unique_labels):
        mask = labels == label
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=[cmap(i)], s=30, alpha=0.7, label=f'User {label}',
                   edgecolors='white', linewidths=0.3)

    ax.set_title(f't-SNE Visualization of Prompt Embeddings ({len(unique_labels)} Users)',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('t-SNE Component 1', fontsize=12)
    ax.set_ylabel('t-SNE Component 2', fontsize=12)

    if len(unique_labels) <= 20:
        ax.legend(fontsize=7, loc='best', ncol=2, markerscale=1.5)

    ax.grid(alpha=0.2)

    path = os.path.join(out_dir, "tsne_embeddings.png")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"✓  t-SNE plot → {path}")


# ─────────────────────────────────────────────────
#  Save helpers
# ─────────────────────────────────────────────────

def save_summary(all_fold_results, out_dir):
    """Save mean±std across folds — paste into paper."""
    path = os.path.join(out_dir, "summary.csv")
    metrics = ['top1', 'top3', 'top5', 'auc', 'eer', 'd_prime']
    rows = []

    for method, m in all_fold_results.items():
        row = {'Method': method}
        for metric in metrics:
            vals = np.array(m.get(metric, [0]))
            row[f'{metric}_mean'] = round(float(np.nanmean(vals)), 4)
            row[f'{metric}_std'] = round(float(np.nanstd(vals)), 4)
            row[f'{metric}_str'] = f"{np.nanmean(vals):.3f}±{np.nanstd(vals):.3f}"
        rows.append(row)

    # Pretty print
    print("\n" + "=" * 100)
    print("  FINAL RESULTS (mean ± std) — Copy into paper")
    print("=" * 100)
    header = f"{'Method':<35} {'Top-1':<14} {'Top-3':<14} {'Top-5':<14} {'AUC':<14} {'EER':<14} {'d-prime':<14}"
    print(header)
    print("-" * 100)
    for r in rows:
        print(f"{r['Method']:<35} {r['top1_str']:<14} {r['top3_str']:<14} "
              f"{r['top5_str']:<14} {r['auc_str']:<14} {r['eer_str']:<14} {r['d_prime_str']:<14}")
    print("=" * 100)

    fieldnames = ['Method'] + [f"{m}_{s}" for m in metrics for s in ['mean', 'std', 'str']]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"✓  Summary CSV → {path}")
    return rows


def plot_roc_curves(roc_data, out_dir):
    """Plot ROC curves for all methods."""
    if not roc_data:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random (AUC=0.5)')

    for i, (method, (fpr, tpr, auc_val)) in enumerate(roc_data.items()):
        color = COLORS[i % len(COLORS)]
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{method} (AUC={auc_val:.3f})")

    ax.set_xlabel('False Accept Rate (FAR)', fontsize=13)
    ax.set_ylabel('True Accept Rate (TAR)', fontsize=13)
    ax.set_title('ROC Curves — Prompt Biometrics', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])

    path = os.path.join(out_dir, "roc_curves.png")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"✓  ROC curves → {path}")


def plot_robustness(results_dict, out_dir):
    """Bar chart for adversarial robustness."""
    clean_key = next((k for k in results_dict if 'ensemble' in k.lower()
                      or 'combined' in k.lower()), None)
    attack_keys = [k for k in results_dict if 'attacked' in k.lower()]

    if not clean_key or not attack_keys:
        return

    methods = ['Clean'] + [k.replace('Attacked (', '').rstrip(')') for k in attack_keys]
    vals = [np.mean(results_dict[clean_key]['top1'])]
    vals += [np.mean(results_dict[k]['top1']) for k in attack_keys]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(methods))
    bars = ax.bar(x, vals, color=[COLORS[0]] + COLORS[1:len(methods)],
                  alpha=0.85, edgecolor='black')
    ax.set_title('Robustness Under Adversarial Attacks', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Top-1 Accuracy')
    ax.grid(axis='y', alpha=0.3)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    path = os.path.join(out_dir, "robustness.png")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"✓  Robustness plot → {path}")


# ─────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────

def main(args):
    out_dir = make_output_dir()
    logger = setup_logging(out_dir)

    logger.info(f"Results → {out_dir}")
    logger.info(f"Dataset: {args.dataset_path} | Folds: {args.n_folds}")

    config = Config(dataset_path=args.dataset_path)
    set_reproducibility(config.RANDOM_SEED)
    df = pd.read_csv(config.DATASET_PATH)

    all_users = sorted(df['user_id'].unique().tolist())
    total_users = len(all_users)
    logger.info(f"Total users in dataset: {total_users}")

    np.random.seed(config.RANDOM_SEED)
    np.random.shuffle(all_users)

    # ── Scalability experiment ──────────────────────────
    if not args.skip_scalability:
        user_counts = [100, 300, 500, 700, total_users]
        # Remove duplicates and filter
        user_counts = sorted(set(min(n, total_users) for n in user_counts))
        run_scalability(df, config, user_counts, out_dir, logger)

    if args.scalability_only:
        logger.info("Scalability-only mode — done.")
        return

    # ── K-Fold experiments ──────────────────────────────
    all_fold_results = defaultdict(lambda: defaultdict(list))
    all_rows = []
    roc_data = {}
    last_fold_data = None  # for t-SNE

    for fold in range(args.n_folds):
        logger.info(f"\n{'#'*55}")
        logger.info(f"#  FOLD {fold+1} / {args.n_folds}")
        logger.info(f"{'#'*55}")

        if args.n_folds == 1:
            # Single fold: use default 80/20 split (no K-fold override)
            data_splits = create_consistent_splits(df, config)
        else:
            fold_size = len(all_users) // args.n_folds
            start = fold * fold_size
            end = start + fold_size if fold < args.n_folds - 1 else len(all_users)
            unseen_usr = all_users[start:end]
            seen_usr = [u for u in all_users if u not in set(unseen_usr)]

            data_splits = create_consistent_splits(df, config,
                                                    seen_users_override=seen_usr,
                                                    unseen_users_override=unseen_usr)

        test_prompts = data_splits['test_seen']['prompt']
        test_labels = np.array([data_splits['user_id_map'][uid]
                                for uid in data_splits['test_seen']['user_id']])

        fold_evaluator = BiometricEvaluator()

        # ── 1. ENSEMBLE (your proposed method) ──────────
        logger.info("─── Running Ensemble Fusion ───")
        ens_result = run_ensemble_fold(config, data_splits, alpha=0.7)

        # Store ensemble identification results manually
        ens_name = "Ensemble (α=0.7)"
        fold_evaluator.evaluate_method(
            ens_result['train_emb'], ens_result['train_labels'],
            ens_result['test_emb'], ens_result['test_labels'],
            ens_result['unseen_emb'], ens_name, ens_result['train_time'])

        # Override identification metrics with actual ensemble predictions
        if ens_name in fold_evaluator.results:
            fold_evaluator.results[ens_name]['identification'] = {
                'top1': ens_result['top1'],
                'top3': ens_result['top3'],
                'top5': ens_result['top5'],
            }

        last_fold_data = ens_result  # save for t-SNE

        # ── 2. Original SBERT+Stylo (for comparison) ────
        if not args.skip_ablation:
            for mode in ['combined', 'sbert_only', 'stylo_only']:
                logger.info(f"─── Running Original ({mode}) ───")
                model, te, tl, ue, test_emb_orig, test_l, tt = \
                    run_original_fold(config, data_splits, mode)
                fold_evaluator.evaluate_method(te, tl, test_emb_orig, test_l,
                                               ue, f"Ours ({mode})", tt)

        # ── 3. Baselines ─────────────────────────────────
        if not args.skip_baselines:
            train_p = data_splits['train']['prompt'].tolist()
            train_l = np.array([data_splits['user_id_map'][uid]
                                for uid in data_splits['train']['user_id']])
            unseen_p = data_splits['unseen']['prompt'].tolist()

            for bl in [TfidfBaseline(max_features=30_000),
                       CharNgramBaseline(ngram_range=(2, 5), max_features=50_000)]:
                blt = bl.train(train_p, train_l)
                bl_te = bl.get_embeddings(train_p)
                bl_ue = bl.get_embeddings(unseen_p)
                bl_tst = bl.get_embeddings(test_prompts.tolist())
                fold_evaluator.evaluate_method(bl_te, train_l, bl_tst, test_labels,
                                               bl_ue, f"Baseline ({bl.name})", blt)

        # ── 4. Attacks ────────────────────────────────────
        if not args.skip_attacks:
            from attacks import SynonymAttacker, HomoglyphAttacker
            # Use the ensemble's SBERT component for attack evaluation
            ens = ens_result['ensemble']
            c_te = ens_result['train_emb']
            c_tl = ens_result['train_labels']
            c_ue = ens_result['unseen_emb']

            attackers = {'Synonym': SynonymAttacker(),
                         'Homoglyph': HomoglyphAttacker()}
            if not args.skip_paraphrase:
                from attacks import ParaphraseAttacker
                attackers['Paraphrase'] = ParaphraseAttacker()

            for atk_name, attacker in attackers.items():
                kwargs = {'attack_rate': 0.2} if atk_name != 'Paraphrase' else {}
                attacked = pd.Series(attacker.attack(test_prompts.tolist(), **kwargs))
                atk_f, _, _ = ens.sbert_model.extract_features(attacked)
                # Use raw SBERT embeddings (768-d) to match train_emb/unseen_emb
                atk_emb = atk_f[:, :ens.sbert_model.embedding_dim].copy()
                fold_evaluator.evaluate_method(c_te, c_tl, atk_emb, test_labels,
                                               c_ue, f"Attacked ({atk_name})",
                                               ens_result['train_time'])

        fold_evaluator.generate_report()

        # ── Collect metrics ──────────────────────────────
        for method, res in fold_evaluator.results.items():
            id_r = res['identification']
            ver_r = res['verification']
            row = {
                'fold': fold + 1, 'method': method,
                'top1': id_r['top1'], 'top3': id_r['top3'], 'top5': id_r['top5'],
                'auc': ver_r['roc_auc'], 'eer': ver_r['eer'],
                'd_prime': ver_r['d_prime'],
            }
            all_rows.append(row)
            for k in ['top1', 'top3', 'top5']:
                all_fold_results[method][k].append(id_r[k])
            all_fold_results[method]['auc'].append(ver_r['roc_auc'])
            all_fold_results[method]['eer'].append(ver_r['eer'])
            all_fold_results[method]['d_prime'].append(ver_r['d_prime'])

            raw = res.get('raw_scores', {})
            if 'fpr' in raw and len(raw['fpr']) > 0:
                auc_v = float(np.nanmean(all_fold_results[method]['auc']))
                roc_data[method] = (raw['fpr'], raw['tpr'], auc_v)

    # ── Save everything ────────────────────────────────
    # Raw CSV
    if all_rows:
        csv_path = os.path.join(out_dir, "results.csv")
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"✓  Raw results → {csv_path}")

    # Summary
    summary_rows = save_summary(all_fold_results, out_dir)

    # JSON
    json_path = os.path.join(out_dir, "results.json")
    exportable = {m: {k: [float(v) for v in vs] for k, vs in d.items()}
                  for m, d in all_fold_results.items()}
    with open(json_path, 'w') as f:
        json.dump(exportable, f, indent=2)
    print(f"✓  JSON → {json_path}")

    # Plots
    plot_roc_curves(roc_data, out_dir)
    plot_robustness(all_fold_results, out_dir)

    # t-SNE
    if last_fold_data is not None:
        all_emb = np.vstack([last_fold_data['train_emb'], last_fold_data['test_emb']])
        all_lab = np.concatenate([last_fold_data['train_labels'],
                                  last_fold_data['test_labels']])
        plot_tsne(all_emb, all_lab, out_dir, n_users_to_show=20)

    print(f"\n{'='*55}")
    print(f"  ALL RESULTS SAVED → {out_dir}/")
    print(f"{'='*55}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run complete experiment suite for paper.")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--n-folds", type=int, default=1)
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-attacks", action="store_true")
    parser.add_argument("--skip-paraphrase", action="store_true")
    parser.add_argument("--skip-scalability", action="store_true")
    parser.add_argument("--scalability-only", action="store_true")
    args = parser.parse_args()
    main(args)
