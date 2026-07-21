"""
Traditional Biometric Method (SBERT + Stylometry)
Paper-ready implementation for IJCB 2025
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
import time
import logging
from typing import Dict, Tuple, List, Optional
import warnings

# Suppress only specific noisy warnings, not all
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='.*clean_up_tokenization_spaces.*')

logger = logging.getLogger(__name__)

from config_and_utils import Config, set_reproducibility, create_consistent_splits, BiometricEvaluator, EarlyStopping


class TraditionalBiometrics:
    def __init__(self, config: Config, ablation_mode: str = 'combined'):
        self.config = config
        self.ablation_mode = ablation_mode
        self.device = config.get_device()
        self.classifier = None
        self.sbert_model = None
        self.fine_tuned = False  # Track if encoder has been contrastively fine-tuned
        
        self._setup_nltk()

        self.model_name = config.TRADITIONAL['encoder_name']
        self.use_sentence_transformers = config.TRADITIONAL['use_sentence_transformers']

        logger.info(f"Loading encoder: {self.model_name}")
        self.encoder = self.load_encoder(self.model_name, self.use_sentence_transformers)

        # --- DYNAMIC DIMENSION CALCULATION ---
        dummy_prompt = ["Hello world."]

        # 1. Get SBERT embedding dimension
        dummy_emb = self.encode_prompts(dummy_prompt)
        self.embedding_dim = dummy_emb.shape[1]

        # 2. Get Stylometric feature dimension
        dummy_stylo = self.extract_stylometry_features(dummy_prompt[0])
        self.STYLO_DIM = len(dummy_stylo)
        # --------------------------------------

        self.scaler = None  # ColumnTransformer, built in train()

        logger.info(f"Initialized with encoder dim = {self.embedding_dim} and stylometry dim = {self.STYLO_DIM}")

    
    def _setup_nltk(self):
        """Ensure nltk resources are available and initialize stopword set."""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')

        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')

        self.stop_words = set(stopwords.words('english'))

    def load_encoder(self, model_name, use_st):
        if use_st:
            return SentenceTransformer(model_name, device=self.device)
        else:
            from transformers import AutoTokenizer, AutoModel  
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name).to(self.device)
            model.eval()
            return (tokenizer, model)

    def encode_prompts(self, prompts: List[str]) -> np.ndarray:
        if self.use_sentence_transformers:
            return self.encoder.encode(
                prompts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                batch_size=32,
                show_progress_bar=True
            )
        else:
            tokenizer, model = self.encoder
            encoded = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = model(**encoded)
                if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                    embeddings = outputs.pooler_output
                else:
                    embeddings = outputs.last_hidden_state.mean(dim=1)
            return F.normalize(embeddings, p=2, dim=1).cpu().numpy()

    def fine_tune_encoder(self, train_prompts, train_labels, epochs=None, lr=None, batch_size=None):
        """
        Fine-tune SBERT with BatchHardTripletLoss for user-discriminative embeddings.
        
        This teaches the encoder that prompts from the same user should produce
        similar embeddings, while prompts from different users should be far apart.
        Critical for both identification (better features) and verification (cosine similarity).
        
        Args:
            train_prompts: List/Series of prompt strings
            train_labels: Integer user labels
            epochs: Fine-tuning epochs (default from config)
            lr: Learning rate (default from config)
            batch_size: Batch size (default from config)
        """
        # Paper default: the encoder is FROZEN. When contrastive fine-tuning is
        # disabled in config, this is a no-op regardless of who calls it, so the
        # experiment drivers reproduce the frozen-encoder protocol by default.
        if not self.config.TRADITIONAL.get('use_contrastive_finetuning', False):
            logger.info("Contrastive fine-tuning disabled (frozen encoder — paper default); skipping")
            return

        if not self.use_sentence_transformers:
            logger.warning("Contrastive fine-tuning only supported with SentenceTransformers")
            return
        
        if self.fine_tuned:
            logger.info("Encoder already fine-tuned, skipping")
            return
        
        from sentence_transformers import InputExample, losses
        from torch.utils.data import DataLoader
        
        # Use config defaults if not specified
        ct = self.config.TRADITIONAL.get('contrastive', {})
        epochs = epochs or ct.get('epochs', 3)
        lr = lr or ct.get('lr', 2e-5)
        batch_size = batch_size or ct.get('batch_size', 64)
        
        logger.info(f"Fine-tuning SBERT with BatchHardTripletLoss (epochs={epochs}, lr={lr})")
        
        # Create training examples: each is (prompt_text, user_label)
        prompt_list = [str(p) for p in train_prompts]
        examples = [InputExample(texts=[p], label=int(l)) 
                    for p, l in zip(prompt_list, train_labels)]
        
        # DataLoader — shuffle ensures diverse batches with multiple users
        train_dataloader = DataLoader(examples, batch_size=batch_size, shuffle=True)
        
        # BatchHardTripletLoss: for each anchor, finds the hardest positive
        # (same user, most distant) and hardest negative (different user, closest)
        train_loss = losses.BatchHardTripletLoss(model=self.encoder)
        
        # Fine-tune (conservative — few epochs to preserve pre-trained knowledge)
        ft_start = time.time()
        self.encoder.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            warmup_steps=min(100, len(train_dataloader)),
            optimizer_params={'lr': lr},
            show_progress_bar=True
        )
        ft_time = time.time() - ft_start
        
        # Update embedding dim (should be same, but safe to recheck)
        dummy_emb = self.encode_prompts(["test"])
        self.embedding_dim = dummy_emb.shape[1]
        
        self.fine_tuned = True
        logger.info(f"SBERT fine-tuning completed in {ft_time:.1f}s")







    
    
    def extract_stylometry_features(self, prompt: str) -> np.ndarray:
        """
        Extract stylometric features from text (d_f = 10).
        
        Features extracted:
        1. Lexical: avg word length, vocabulary richness
        2. Syntactic: POS tag distributions (noun, verb, adj ratios)
        3. Structural: sentence length variance, punctuation ratio
        4. Character-level: uppercase ratio, digit ratio
        """
        try:
            prompt = str(prompt)
            words = word_tokenize(prompt.lower())
            words_no_punct = [w for w in words if w.isalnum()]
            sentences = sent_tokenize(prompt)
            
            # Prevent division by zero
            num_words = max(len(words), 1)
            num_words_no_punct = max(len(words_no_punct), 1)
            num_sentences = max(len(sentences), 1)
            num_chars = max(len(prompt), 1)
            
            # Lexical features
            avg_word_length = np.mean([len(w) for w in words_no_punct]) if words_no_punct else 0
            vocabulary_richness = len(set(words_no_punct)) / num_words_no_punct
            
            # Punctuation features
            punctuation_marks = {'.', ',', '!', '?', ';', ':', '-', '"', "'", '(', ')'}
            punct_counts = {p: prompt.count(p) for p in punctuation_marks}
            punct_ratio = sum(punct_counts.values()) / num_chars
            
            # Stopword ratio
            stopword_ratio = len([w for w in words_no_punct if w in self.stop_words]) / num_words_no_punct
            
            # POS tag features
            try:
                pos_tags = nltk.pos_tag(words)
                pos_counts = {
                    'noun': sum(1 for _, tag in pos_tags if tag.startswith('NN')),
                    'verb': sum(1 for _, tag in pos_tags if tag.startswith('VB')),
                    'adj': sum(1 for _, tag in pos_tags if tag.startswith('JJ')),
                }
                noun_ratio = pos_counts['noun'] / num_words
                verb_ratio = pos_counts['verb'] / num_words
                adj_ratio = pos_counts['adj'] / num_words
            except Exception:
                noun_ratio = verb_ratio = adj_ratio = 0
            
            # Sentence-level features
            avg_sentence_length = np.mean([len(s.split()) for s in sentences])
            sentence_length_variance = np.var([len(s.split()) for s in sentences]) if len(sentences) > 1 else 0
            
            # Character-level features
            uppercase_ratio = sum(1 for c in prompt if c.isupper()) / num_chars
            digit_ratio = sum(1 for c in prompt if c.isdigit()) / num_chars
            
            # Compile feature vector (d_f = 10)
            features = np.array([
                avg_word_length,           # 0: Lexical
                vocabulary_richness,       # 1: Lexical
                punct_ratio,               # 2: Structural
                stopword_ratio,            # 3: Lexical
                noun_ratio,                # 4: Syntactic (POS)
                verb_ratio,                # 5: Syntactic (POS)
                adj_ratio,                 # 6: Syntactic (POS)
                avg_sentence_length,       # 7: Structural
                uppercase_ratio,           # 8: Character-level
                digit_ratio,               # 9: Character-level
            ], dtype=np.float32)
            
            # Handle NaN values
            features = np.nan_to_num(features, 0.0)
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting stylometry features: {e}")
            return np.zeros(self.STYLO_DIM, dtype=np.float32)
    

    
    def extract_features(self, prompts: pd.Series, 
                        batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract both SBERT embeddings and stylometry features.
        
        Returns:
            combined_features: SBERT + RAW stylometry features
            sbert_embeddings: SBERT embeddings only
            stylometry_features: Stylometry features only (raw)
        """
        logger.info("Extracting SBERT embeddings...")
        prompt_list = [str(p) for p in prompts.tolist()]
        
        # Get sentence embeddings
        sbert_embeddings = self.encode_prompts(prompt_list)
        
        # Get stylometry features
        logger.info("Extracting stylometry features...")
        stylometry_features = []
        for prompt in tqdm(prompt_list, desc="Stylometry extraction"):
            features = self.extract_stylometry_features(prompt)
            stylometry_features.append(features)
        stylometry_features = np.array(stylometry_features, dtype=np.float32)
        
        # Apply ablation mode (zero out one modality for ablation studies)
        if self.ablation_mode == 'sbert_only':
            logger.info("Ablation Mode: SBERT-Only (zeroing stylometry features)")
            stylometry_features = np.zeros_like(stylometry_features)
        elif self.ablation_mode == 'stylo_only':
            logger.info("Ablation Mode: Stylometry-Only (zeroing SBERT features)")
            sbert_embeddings = np.zeros_like(sbert_embeddings)
        
        # Combine features: z_x = [s_x ; f_x]
        combined_features = np.hstack([sbert_embeddings, stylometry_features])

        logger.info(f"Feature extraction complete:")
        logger.info(f"  SBERT dimensions: {sbert_embeddings.shape[1]}")
        logger.info(f"  Stylometry dimensions: {stylometry_features.shape[1]}")
        logger.info(f"  Combined dimensions: {combined_features.shape[1]}")
        
        return combined_features, sbert_embeddings, stylometry_features
    

    
    
    def train(self, train_features: np.ndarray, train_labels: np.ndarray,
              val_features: Optional[np.ndarray] = None, 
              val_labels: Optional[np.ndarray] = None) -> float:
        """
        Train the traditional biometric model with validation.
        
        Returns:
            Training time in seconds
        """
        start_time = time.time()
        
        # Normalize features:
        # self.scaler is now the ColumnTransformer.
        # fit_transform learns StandardScaler stats ONLY from stylometry columns
        # of train_features and applies the full transformation.
        if self.scaler is None:
           total_dim = train_features.shape[1]
           embedding_dim = total_dim - self.STYLO_DIM

           sbert_indices = list(range(0, embedding_dim))
           stylometry_indices = list(range(train_features.shape[1] - self.STYLO_DIM, train_features.shape[1]))

           self.scaler = ColumnTransformer(
              transformers=[
                ('sbert', 'passthrough', sbert_indices),
                ('stylometry', StandardScaler(), stylometry_indices)
            ],
            remainder='drop'
        )



        train_features_scaled = self.scaler.fit_transform(train_features)
        val_features_scaled = self.scaler.transform(val_features) if val_features is not None else None
        
        # Create data loaders
        train_dataset = PromptDataset(train_features_scaled, train_labels)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.TRADITIONAL['batch_size'],
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        
        val_loader = None
        if val_features is not None and val_labels is not None:
            val_dataset = PromptDataset(val_features_scaled, val_labels)
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.TRADITIONAL['batch_size'],
                shuffle=False,
                num_workers=2,
                pin_memory=True
            )
        
        # Initialize model
        num_classes = len(np.unique(train_labels))
        self.classifier = ImprovedUserClassifier(
            input_dim=train_features.shape[1],
            hidden_dim=self.config.TRADITIONAL['hidden_dim'],
            num_classes=num_classes,
            dropout=self.config.TRADITIONAL['dropout']
        ).to(self.device)
        
        # Training setup with advanced optimization
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # Label smoothing for regularization
        optimizer = torch.optim.AdamW(
            self.classifier.parameters(),
            lr=self.config.TRADITIONAL['lr'],
            weight_decay=0.01  # L2 regularization
        )
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=self.config.TRADITIONAL['epochs']
        )
        
        # Early stopping (patience from config; paper uses 10)
        early_stopping = EarlyStopping(
            patience=self.config.TRADITIONAL.get('early_stopping_patience', 10),
            min_delta=0.001
        )
        
        # Training history for analysis
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        
        logger.info(f"Training traditional model for {num_classes} users...")
        
        for epoch in range(1, self.config.TRADITIONAL['epochs'] + 1):
            # Training phase
            self.classifier.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            for batch_features, batch_labels in train_loader:
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.classifier(batch_features)
                loss = criterion(outputs, batch_labels)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.classifier.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_labels.size(0)
                train_correct += (predicted == batch_labels).sum().item()
            
            avg_train_loss = train_loss / len(train_loader)
            train_accuracy = train_correct / train_total
            
            history['train_loss'].append(avg_train_loss)
            history['train_acc'].append(train_accuracy)
            
            # Validation phase
            val_loss = 0
            val_accuracy = 0
            
            if val_loader:
                self.classifier.eval()
                val_correct = 0
                val_total = 0
                
                with torch.no_grad():
                    for batch_features, batch_labels in val_loader:
                        batch_features = batch_features.to(self.device)
                        batch_labels = batch_labels.to(self.device)
                        
                        outputs = self.classifier(batch_features)
                        loss = criterion(outputs, batch_labels)
                        val_loss += loss.item()
                        
                        _, predicted = torch.max(outputs.data, 1)
                        val_total += batch_labels.size(0)
                        val_correct += (predicted == batch_labels).sum().item()
                
                avg_val_loss = val_loss / len(val_loader)
                val_accuracy = val_correct / val_total
                
                history['val_loss'].append(avg_val_loss)
                history['val_acc'].append(val_accuracy)
                
                # Early stopping check
                if early_stopping(val_accuracy, self.classifier):
                    logger.info(f'Early stopping triggered at epoch {epoch}')
                    logger.info(f'Best validation accuracy: {early_stopping.best_score:.4f}')
                    break
            
            # Update learning rate
            scheduler.step()
            
            # Logging
            if epoch % 5 == 0 or epoch == 1:
                if val_loader:
                    logger.info(f'Epoch {epoch:3d}/{self.config.TRADITIONAL["epochs"]} | '
                              f'Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.4f} | '
                              f'Val Loss: {avg_val_loss:.4f} | Val Acc: {val_accuracy:.4f}')
                else:
                    logger.info(f'Epoch {epoch:3d}/{self.config.TRADITIONAL["epochs"]} | '
                              f'Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.4f}')
        
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds")
        
        # Store training history for analysis
        self.training_history = history
        
        return training_time
    
    def generate_embeddings(self, features: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """Generate embeddings for biometric matching."""
        self.classifier.eval()
        
        # Normalize features:
        # self.scaler.transform() correctly applies the transformation
        # learned from the training data (passthrough SBERT, scale stylometry)
        features_scaled = self.scaler.transform(features)
        
        embeddings = []
        dataset = PromptDataset(features_scaled, np.zeros(len(features_scaled)))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        
        with torch.no_grad():
            for batch_features, _ in loader:
                batch_features = batch_features.to(self.device)
                hidden = self.classifier.get_embeddings(batch_features)
                embeddings.append(hidden.cpu().numpy())
        
        return np.vstack(embeddings)
    
    def save_model(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.classifier.state_dict(),
            'scaler': self.scaler,
            'config': self.config,
            'training_history': getattr(self, 'training_history', {})
        }
        torch.save(checkpoint, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.classifier.load_state_dict(checkpoint['model_state_dict'])
        self.scaler = checkpoint['scaler']
        self.training_history = checkpoint.get('training_history', {})
        logger.info(f"Model loaded from {path}")


class PromptDataset(Dataset):
    """PyTorch dataset for prompt features."""
    
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class ImprovedUserClassifier(nn.Module):
    """
    Improved neural network classifier with advanced techniques.
    
    Features:
    - Batch normalization for stability
    - Residual connections for better gradient flow
    - Multiple dropout layers for regularization
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float):
        super().__init__()
        
        # Feature extraction backbone
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        
        # Deep network with residual connections
        self.layer1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.layer3 = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.BatchNorm1d(hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5)  # Less dropout in final layers
        )
        
        # Classification head
        self.classifier = nn.Linear(hidden_dim // 4, num_classes)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Input projection
        x = self.input_projection(x)
        x = self.bn1(x)
        x = F.relu(x)
        
        # Deep layers with residual connection
        identity = x
        x = self.layer1(x)
        x = x + identity  # Residual connection
        
        x = self.layer2(x)
        x = self.layer3(x)
        
        # Classification
        logits = self.classifier(x)
        
        return logits
    
    def get_embeddings(self, x):
        """Extract embeddings for biometric matching."""
        x = self.input_projection(x)
        x = self.bn1(x)
        x = F.relu(x)
        
        identity = x
        x = self.layer1(x)
        x = x + identity
        
        x = self.layer2(x)
        x = self.layer3(x)
        
        return x


def main():
    """
    Standalone execution: trains combined model + runs a single Homoglyph attack.
    For the full experiment suite (ablation + all attacks), use test.py instead.
    """
    # Import attackers here (not at module level) to avoid loading
    # the 2.3GB Pegasus model when just training
    from attacks import HomoglyphAttacker
    
    config = Config()
    set_reproducibility(config.RANDOM_SEED)

    logger.info(f"Using device: {config.get_device()}")
    logger.info(f"Loading dataset from: {config.DATASET_PATH}")

    # Load and split data
    df = pd.read_csv(config.DATASET_PATH)
    data_splits = create_consistent_splits(df, config)

    # Prepare test labels
    original_prompts_series = data_splits['test_seen']['prompt']
    original_labels = np.array([data_splits['user_id_map'][uid]
                                for uid in data_splits['test_seen']['user_id']])

    # Generate adversarial (Homoglyph) prompts
    logger.info("Generating homoglyph-attacked prompts...")
    homoglyph_attacker = HomoglyphAttacker()
    attacked_prompts_list = homoglyph_attacker.attack(
        original_prompts_series.tolist(), attack_rate=0.15
    )
    attacked_prompts_series = pd.Series(attacked_prompts_list)

    # Initialize and train the combined model
    traditional = TraditionalBiometrics(config)

    train_features, _, _ = traditional.extract_features(data_splits['train']['prompt'])
    train_labels = np.array([data_splits['user_id_map'][uid]
                             for uid in data_splits['train']['user_id']])

    val_features, _, _ = traditional.extract_features(data_splits['validation']['prompt'])
    val_labels = np.array([data_splits['user_id_map'][uid]
                           for uid in data_splits['validation']['user_id']])

    unseen_features, _, _ = traditional.extract_features(data_splits['unseen']['prompt'])

    training_time = traditional.train(train_features, train_labels, val_features, val_labels)

    # Generate embeddings
    train_embeddings = traditional.generate_embeddings(train_features)
    unseen_embeddings = traditional.generate_embeddings(unseen_features)

    # --- Evaluate on original (unattacked) test data ---
    logger.info("Evaluating on original, unattacked test data...")
    test_features, _, _ = traditional.extract_features(original_prompts_series)
    test_embeddings = traditional.generate_embeddings(test_features)

    evaluator_base = BiometricEvaluator()
    evaluator_base.evaluate_method(
        train_embeddings, train_labels,
        test_embeddings, original_labels,
        unseen_embeddings,
        "Traditional (Unattacked)",
        training_time
    )
    logger.info("--- Base Results (Unattacked) ---")
    evaluator_base.generate_report()

    # --- Evaluate on attacked test data ---
    logger.info("Evaluating on homoglyph-attacked test data...")
    attacked_features, _, _ = traditional.extract_features(attacked_prompts_series)
    attacked_embeddings = traditional.generate_embeddings(attacked_features)

    evaluator_attacked = BiometricEvaluator()
    evaluator_attacked.evaluate_method(
        train_embeddings, train_labels,
        attacked_embeddings, original_labels,
        unseen_embeddings,
        "Traditional (Attacked)",
        training_time
    )
    logger.info("--- Attack Results (Homoglyph) ---")
    evaluator_attacked.generate_report()

    traditional.save_model("traditional_model.pth")

    return evaluator_base, evaluator_attacked, traditional


if __name__ == "__main__":
    evaluator_base, evaluator_attacked, model = main()

