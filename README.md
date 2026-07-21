# PromptPrint: Behavioral Biometrics Through Natural Language Prompting in LLMs

PromptPrint studies whether the short, task-directed prompts people type into an LLM
carry a stable, author-identifiable signal. It treats a user's habitual vocabulary,
syntax, and discourse patterns as a soft behavioral biometric, and evaluates how well
that signal supports closed-set identification and open-set verification.

The headline finding is that identity in prompts lives at the lexical surface. A
sparse TF-IDF representation outperforms semantic sentence encoders, and the signal
survives synonym and homoglyph perturbation but collapses under full semantic
paraphrase.

## Signals

| Signal | Representation | What it captures |
|---|---|---|
| Lexical | TF-IDF, unigrams + bigrams, 30k vocabulary, `sublinear_tf`, `min_df=2` | Specific word and phrase choices |
| Semantic | `intfloat/e5-base` sentence embeddings (768-d), frozen | Overall intent, independent of surface phrasing |
| Stylometric | 10 handcrafted features (word length, type-token ratio, punctuation, stopword ratio, noun/verb/adj ratios, sentence length, uppercase ratio, digit ratio) | Structural writing habits |

The primary system is a score-level ensemble that fuses the SBERT neural network and
the TF-IDF logistic-regression classifier:

```
P_ensemble = alpha * P_SBERT + (1 - alpha) * P_TFIDF,   alpha = 0.7
```

## Repository layout

```
.
├── prepare_wildchat.py       # Build the dataset from WildChat-1M (first user turn per conversation)
├── config_and_utils.py       # Config, reproducible splits, BiometricEvaluator, EarlyStopping
├── traditional_method.py     # Frozen SBERT + stylometry, MLP head, feature extraction
├── ensemble_fusion.py        # Score-level fusion: SBERT-NN + TF-IDF-LogReg
├── baselines.py              # CharNgram+SVM and TF-IDF+LR baselines
├── attacks.py                # Synonym, Homoglyph, Paraphrase adversarial attacks
├── run_all_experiments.py    # Canonical driver: K-fold CV, ablation, baselines, attacks, scalability, t-SNE
├── test_ensemble.py          # Alpha sweep for the fusion weight (paper Fig. 3 middle)
├── requirements.txt
├── dataset/                  # Extracted WildChat prompt sets (see dataset/README.md)
│   ├── wildchat_500x20.csv
│   ├── wildchat_1000x20.csv
│   └── wildchat_1500x20.csv  # 1,034 valid users; used for the main results
└── legacy/                   # Older single-purpose drivers, superseded by run_all_experiments.py
    ├── test.py
    └── collect_results.py
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads a few NLTK resources (`punkt`, `punkt_tab`, `stopwords`,
`wordnet`, `averaged_perceptron_tagger`). The scripts attempt this automatically. If a
lookup fails on your machine, run:

```python
import nltk
for r in ["punkt", "punkt_tab", "stopwords", "wordnet",
          "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    nltk.download(r)
```

## Reproducing the paper

```bash
# 1. (optional) Rebuild the dataset from WildChat-1M
python prepare_wildchat.py --min-prompts 20 --max-users 1500 \
    --output dataset/wildchat_1500x20.csv

# 2. Full evaluation: 5-fold CV, ablation, baselines, adversarial attacks, scalability, t-SNE
python run_all_experiments.py --dataset_path dataset/wildchat_1500x20.csv --n-folds 5

# 2b. Skip the 2.3 GB Pegasus paraphrase model if you only need the fast attacks
python run_all_experiments.py --dataset_path dataset/wildchat_1500x20.csv --n-folds 5 --skip-paraphrase

# 3. Fusion-weight sweep (reproduces the alpha plot)
python test_ensemble.py --dataset_path dataset/wildchat_1500x20.csv
```

Every run writes a timestamped folder under `results/` containing `results.csv`,
`summary.csv` (mean +/- std, formatted for the paper tables), `results.json`, ROC and
robustness figures, and a full log.

## Results (5-fold CV, 1,034 users, WildChat-1M)

Numbers below are the values reported in the paper. Higher is better except EER.
Random-chance Top-1 for 1,034 users is 0.097%.

| Method | Top-1 | Top-3 | Top-5 | AUC | EER | d' |
|---|---|---|---|---|---|---|
| Ensemble (alpha=0.7) | 0.642 | 0.755 | 0.793 | 0.603 | 0.421 | 0.471 |
| TF-IDF + LR | 0.630 | 0.733 | 0.766 | 0.623 | 0.381 | 0.671 |
| CharNgram + SVM | 0.542 | 0.632 | 0.660 | 0.568 | 0.452 | 0.259 |
| SBERT-NN | 0.524 | 0.612 | 0.650 | 0.536 | 0.464 | 0.159 |
| Combined-NN | 0.518 | 0.621 | 0.664 | 0.537 | 0.460 | 0.097 |
| Stylo-NN | 0.249 | 0.337 | 0.383 | 0.276 | 0.684 | 0.950 |

The ensemble gives the best identification accuracy, while standalone TF-IDF gives the
best verification (lowest EER, highest d'). The two objectives favor different
representations, which is discussed in the paper.

Method names map to the code as follows: `Ours (combined)` is Combined-NN,
`Ours (sbert_only)` is SBERT-NN, `Ours (stylo_only)` is Stylo-NN,
`Baseline (TF-IDF+LogReg)` is TF-IDF + LR, `Baseline (CharNgram(2-5))` is
CharNgram + SVM.

### Adversarial robustness (ensemble, alpha=0.7)

| Attack | Rate | Top-1 | Delta Top-1 | EER |
|---|---|---|---|---|
| None (baseline) | - | 0.642 | - | 0.421 |
| Synonym | 20% | 0.641 | -0.001 | 0.421 |
| Homoglyph | 20% | 0.588 | -0.054 | 0.409 |
| Paraphrase | 100% | 0.429 | -0.213 | 0.703 |

Synonym substitution barely moves the signal because core nouns, verbs, and structure
stay intact. Homoglyph injection causes measurable degradation by breaking tokenization.
Full paraphrase erases the lexical surface and collapses identification, which is the
central evidence that the fingerprint is lexical rather than semantic.

## Dataset

The prompts come from [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M)
(Zhao et al., NAACL 2024). Users are proxied by SHA-256 hashed IP. Only the first user
turn of each conversation is kept, filtered to English, 10 to 2,000 characters, no
URL-only or code-block-only prompts, and users with at least 20 qualifying prompts.
See `dataset/README.md` for provenance and the WildChat license note before
redistributing the extracted CSVs.

## Citation

```bibtex
@inproceedings{patel2025promptprint,
  title     = {PromptPrint: Behavioral Biometrics Through Natural Language Prompting in LLMs},
  author    = {Patel, Shaiv and Narayan, Kartik and Patel, Vishal M.},
  year      = {2025},
  note      = {Update venue and year before release}
}
```

## License

Code is released under the MIT License (see `LICENSE`). The WildChat data has its own
license terms, which are separate from this repository. Confirm those terms before
publishing any derived data.
