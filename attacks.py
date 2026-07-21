"""
attacks.py
A collection of adversarial attack classes for text-based biometric systems.

Includes:
1. SynonymAttacker: Replaces words with synonyms (attacks SBERT + Stylometry).
2. HomoglyphAttacker: Replaces characters with look-alikes (attacks SBERT).
3. ParaphraseAttacker: Rewrites sentences (attacks Stylometry + SBERT).
"""

import logging
import random
from typing import List

import nltk
from nltk.corpus import wordnet
from nltk.tokenize.treebank import TreebankWordDetokenizer
from tqdm import tqdm

# NOTE: torch and transformers are imported lazily inside ParaphraseAttacker.
# The Synonym and Homoglyph attackers are pure-Python and depend only on nltk,
# so they can be imported and used without the heavy paraphrase stack.

logger = logging.getLogger(__name__)


def _get_device():
    """Helper function to get the best available torch device."""
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

# --- Attack 1: Synonym Replacement ---

class SynonymAttacker:
    """
    Attacks a text by replacing words with their synonyms.
    
    This attack targets both SBERT (by changing tokens) and 
    stylometry (by changing word length, richness, etc.).
    """
    def __init__(self):
        logger.info("Initializing SynonymAttacker...")
        self._setup_nltk()
        self.detokenizer = TreebankWordDetokenizer()

    def _setup_nltk(self):
        """Ensures NLTK resources are available."""
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet')
        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            nltk.download('averaged_perceptron_tagger')
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')

    def _get_wordnet_pos(self, treebank_tag: str) -> str:
        """Converts NLTK POS tags to WordNet POS tags."""
        if treebank_tag.startswith('J'):
            return wordnet.ADJ
        elif treebank_tag.startswith('V'):
            return wordnet.VERB
        elif treebank_tag.startswith('N'):
            return wordnet.NOUN
        elif treebank_tag.startswith('R'):
            return wordnet.ADV
        else:
            return ''

    def attack(self, prompts: List[str], attack_rate: float = 0.2) -> List[str]:
        """
        Applies synonym replacement to a list of prompts.
        
        Args:
            prompts: A list of original text prompts.
            attack_rate: The percentage of *replaceable* words (Adj, Adv) to attack.
            
        Returns:
            A list of attacked prompts.
        """
        attacked_prompts = []
        logger.info(f"Applying synonym attack (rate={attack_rate}) to {len(prompts)} prompts...")
        
        for text in tqdm(prompts, desc="Synonym Attack"):
            words = nltk.word_tokenize(text)
            pos_tags = nltk.pos_tag(words)
            
            replaceable_indices = []
            for i, (word, tag) in enumerate(pos_tags):
                # We only replace Adjectives and Adverbs to preserve meaning
                if tag.startswith('JJ') or tag.startswith('RB'):
                    replaceable_indices.append(i)
            
            num_to_attack = int(len(replaceable_indices) * attack_rate)
            indices_to_attack = random.sample(replaceable_indices, num_to_attack)
            
            new_words = list(words)
            
            for i in indices_to_attack:
                word, tag = pos_tags[i]
                wordnet_pos = self._get_wordnet_pos(tag)
                
                if not wordnet_pos:
                    continue

                synonyms = set()
                for syn in wordnet.synsets(word, pos=wordnet_pos):
                    for lemma in syn.lemmas():
                        synonyms.add(lemma.name().replace('_', ' '))
                
                # Remove the original word from the set of synonyms
                if word in synonyms:
                    synonyms.remove(word)
                
                if synonyms:
                    new_word = random.choice(list(synonyms))
                    new_words[i] = new_word
            
            attacked_prompts.append(self.detokenizer.detokenize(new_words))
            
        return attacked_prompts


# --- Attack 2: Homoglyph Attack ---

class HomoglyphAttacker:
    """
    Attacks a text by replacing characters with visually identical ones (homoglyphs).
    
    This attack primarily targets SBERT and other token-based models,
    as the new characters will be tokenized differently (e.g., as <UNK>).
    """
    def __init__(self):
        logger.info("Initializing HomoglyphAttacker...")
        # A simple map of Latin to Greek/Cyrillic characters
        self.homoglyph_map = {
            'o': 'ο', # Latin 'o' -> Greek 'omicron'
            'l': 'Ι', # Latin 'l' -> Greek 'Iota'
            'a': 'α', # Latin 'a' -> Greek 'alpha'
            'e': 'е', # Latin 'e' -> Cyrillic 'Ie'
            'c': 'с', # Latin 'c' -> Cyrillic 'Es'
            'p': 'р', # Latin 'p' -> Cyrillic 'Er'
        }
        self.map_keys = set(self.homoglyph_map.keys())

    def attack(self, prompts: List[str], attack_rate: float = 0.15) -> List[str]:
        """
        Applies homoglyph replacement to a list of prompts.
        
        Args:
            prompts: A list of original text prompts.
            attack_rate: The percentage of *replaceable* characters to attack.
            
        Returns:
            A list of attacked prompts.
        """
        attacked_prompts = []
        logger.info(f"Applying homoglyph attack (rate={attack_rate}) to {len(prompts)} prompts...")
        
        for text in tqdm(prompts, desc="Homoglyph Attack"):
            text_chars = list(text)
            
            replaceable_indices = [i for i, char in enumerate(text_chars) if char in self.map_keys]
            
            num_to_attack = int(len(replaceable_indices) * attack_rate)
            indices_to_attack = set(random.sample(replaceable_indices, num_to_attack))
            
            for i in indices_to_attack:
                char = text_chars[i]
                text_chars[i] = self.homoglyph_map[char]
                
            attacked_prompts.append("".join(text_chars))
            
        return attacked_prompts


# --- Attack 3: Paraphrasing Attack ---

class ParaphraseAttacker:
    """
    Attacks a text by using an AI model to paraphrase it.
    
    This attack primarily targets stylometry (by replacing the author's
    style with the AI's style) while preserving semantics (fooling SBERT).
    """
    def __init__(self, model_name: str = 'tuner007/pegasus_paraphrase'):
        logger.info(f"Initializing ParaphraseAttacker (loading {model_name})...")
        logger.warning("This may take a moment as the model is downloaded.")

        from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                                  PegasusForConditionalGeneration, PegasusTokenizer)

        self.device = _get_device()
        self.model_name = model_name
        
        if 'pegasus' in model_name.lower():
            self.tokenizer = PegasusTokenizer.from_pretrained(model_name)
            self.model = PegasusForConditionalGeneration.from_pretrained(model_name).to(self.device)
        else:
            # Fallback for other T5-based models
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        
        self.model.eval()
        logger.info(f"Paraphrase model loaded and moved to {self.device}.")

    def attack(self, prompts: List[str], batch_size: int = 16, num_return_sequences: int = 1) -> List[str]:
        """
        Applies paraphrasing to a list of prompts.
        
        Args:
            prompts: A list of original text prompts.
            batch_size: How many prompts to process at once.
            num_return_sequences: How many paraphrases to generate per prompt.
            
        Returns:
            A list of attacked prompts. If num_return_sequences > 1,
            the list will be (len(prompts) * num_return_sequences) long.
        """
        import torch

        attacked_prompts = []
        logger.info(f"Applying paraphrase attack to {len(prompts)} prompts...")

        with torch.no_grad():
            for i in tqdm(range(0, len(prompts), batch_size), desc="Paraphrase Attack"):
                batch = prompts[i : i + batch_size]

                inputs = self.tokenizer(
                    batch,
                    truncation=True,
                    padding=True,
                    max_length=128, # Pegasus max length
                    return_tensors="pt"
                ).to(self.device)

                generated = self.model.generate(
                    **inputs,
                    num_beams=5,
                    num_return_sequences=num_return_sequences,
                    temperature=1.5,
                    do_sample=True,
                    max_length=128
                )

                decoded = self.tokenizer.batch_decode(
                    generated,
                    skip_special_tokens=True
                )

                attacked_prompts.extend(decoded)

        return attacked_prompts


# --- Demonstration ---

if __name__ == "__main__":
    """
    A simple demonstration of how to use the attacker classes.
    """
    
    # 1. Define sample data
    sample_prompts = [
        "The quick brown fox jumps over the lazy dog. It was a spectacular sight.",
        "I need a secure and reliable password manager. What do you recommend?",
        "This is a very simple test sentence. It has basic words and structure.",
        "The advanced artificial intelligence conference was full of brilliant minds and groundbreaking research."
    ]
    
    # 2. Test Synonym Attacker
    print("\n--- Testing Synonym Attacker ---")
    synonym_attacker = SynonymAttacker()
    attacked_synonym = synonym_attacker.attack(sample_prompts, attack_rate=0.5)
    for o, a in zip(sample_prompts, attacked_synonym):
        print(f"Original:  {o}")
        print(f"Attacked:  {a}\n")

    # 3. Test Homoglyph Attacker
    print("\n--- Testing Homoglyph Attacker ---")
    homoglyph_attacker = HomoglyphAttacker()
    attacked_homoglyph = homoglyph_attacker.attack(sample_prompts, attack_rate=0.3)
    for o, a in zip(sample_prompts, attacked_homoglyph):
        print(f"Original:  {o}")
        print(f"Attacked:  {a}\n")

    # 4. Test Paraphrase Attacker
    print("\n--- Testing Paraphrase Attacker ---")
    # This will download the model (Warning: ~2.3 GB)
    try:
        paraphrase_attacker = ParaphraseAttacker()
        attacked_paraphrase = paraphrase_attacker.attack(sample_prompts, batch_size=2)
        for o, a in zip(sample_prompts, attacked_paraphrase):
            print(f"Original:  {o}")
            print(f"Attacked:  {a}\n")
    except Exception as e:
        logger.error(f"Could not load or run paraphrase model. Error: {e}")
        logger.error("Skipping paraphrase demo. (Did you install 'transformers' and 'sentencepiece'?)")