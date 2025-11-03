import numpy as np
import pickle
from collections import defaultdict, Counter
from typing import List, Dict, Set, Tuple
import string

class HMMModel:
    """
    Hidden Markov Model for Hangman letter prediction.
    
    Design Decisions:
    - Hidden States: Position in word (1st letter, 2nd letter, etc.)
    - Emissions: The actual letters (A-Z)
    - Separate models for different word lengths for better accuracy
    """
    
    def __init__(self, max_word_length=15, separate_models=True, 
                 smoothing=0.01, n_states=None):
        """
        Args:
            max_word_length: Maximum word length to consider
            separate_models: If True, train separate HMM for each word length
            smoothing: Laplace smoothing parameter
            n_states: Number of hidden states (if None, uses position-based states)
        """
        self.max_word_length = max_word_length
        self.separate_models = separate_models
        self.smoothing = smoothing
        self.n_states = n_states
        
        # Alphabet
        self.alphabet = list(string.ascii_uppercase)
        self.letter_to_idx = {l: i for i, l in enumerate(self.alphabet)}
        
        # Models: length -> (transition_probs, emission_probs, initial_probs)
        self.models = {}
        
        # Word frequency for better predictions
        self.word_freq = defaultdict(int)
        
        # Letter frequency in corpus
        self.letter_freq = Counter()
        
    def train(self, corpus: List[str]):
        """
        Train HMM on corpus of words.
        
        Args:
            corpus: List of words (uppercase)
        """
        # Filter and preprocess
        corpus = [w for w in corpus if 2 <= len(w) <= self.max_word_length]
        
        # Build word frequency
        for word in corpus:
            self.word_freq[word] += 1
            self.letter_freq.update(word)
        
        if self.separate_models:
            # Train separate model for each length
            words_by_length = defaultdict(list)
            for word in corpus:
                words_by_length[len(word)].append(word)
            
            for length, words in words_by_length.items():
                self.models[length] = self._train_single_model(words, length)
        else:
            # Train single model for all lengths
            self.models['all'] = self._train_single_model(corpus, None)
    
    def _train_single_model(self, words: List[str], length: int = None):
        """
        Train a single HMM model.
        
        Returns:
            (transition_probs, emission_probs, initial_probs)
        """
        # Determine number of states
        if length:
            n_states = length  # Each position is a state
        else:
            n_states = self.n_states or 10
        
        n_letters = len(self.alphabet)
        
        # Initialize probability matrices
        # Transition: P(state_t | state_{t-1})
        transition_counts = np.zeros((n_states, n_states))
        
        # Emission: P(letter | state)
        emission_counts = np.zeros((n_states, n_letters))
        
        # Initial: P(state_0)
        initial_counts = np.zeros(n_states)
        
        # Count transitions and emissions
        for word in words:
            word_len = len(word)
            
            for pos, letter in enumerate(word):
                letter_idx = self.letter_to_idx.get(letter, -1)
                if letter_idx == -1:
                    continue
                
                # Map position to state
                if length:
                    state = pos
                else:
                    # Map position proportionally to states
                    state = int(pos / word_len * n_states)
                    state = min(state, n_states - 1)
                
                # Emission
                emission_counts[state, letter_idx] += 1
                
                # Initial state
                if pos == 0:
                    initial_counts[state] += 1
                
                # Transition
                if pos > 0:
                    prev_letter = word[pos - 1]
                    prev_pos = pos - 1
                    
                    if length:
                        prev_state = prev_pos
                    else:
                        prev_state = int(prev_pos / word_len * n_states)
                        prev_state = min(prev_state, n_states - 1)
                    
                    transition_counts[prev_state, state] += 1
        
        # Apply Laplace smoothing and normalize
        transition_probs = (transition_counts + self.smoothing) / \
                          (transition_counts.sum(axis=1, keepdims=True) + 
                           self.smoothing * n_states)
        
        emission_probs = (emission_counts + self.smoothing) / \
                        (emission_counts.sum(axis=1, keepdims=True) + 
                         self.smoothing * n_letters)
        
        initial_probs = (initial_counts + self.smoothing) / \
                       (initial_counts.sum() + self.smoothing * n_states)
        
        return {
            'transition': transition_probs,
            'emission': emission_probs,
            'initial': initial_probs,
            'n_states': n_states
        }
    
    def get_letter_probabilities(self, masked_word: str, 
                                 guessed_letters: Set[str]) -> Dict[str, float]:
        """
        Get probability distribution over remaining letters.
        
        Args:
            masked_word: Word with known letters and '_' for unknown
            guessed_letters: Set of already guessed letters
        
        Returns:
            Dictionary mapping letter -> probability
        """
        word_length = len(masked_word)
        
        # Get appropriate model
        if self.separate_models:
            if word_length not in self.models:
                # Fall back to closest length
                available_lengths = list(self.models.keys())
                word_length = min(available_lengths, 
                                key=lambda x: abs(x - word_length))
            model = self.models[word_length]
        else:
            model = self.models['all']
        
        # Initialize letter probabilities
        letter_probs = np.zeros(len(self.alphabet))
        
        # For each unknown position, compute letter probabilities
        for pos, char in enumerate(masked_word):
            if char == '_':
                # Map position to state
                if self.separate_models:
                    state = min(pos, model['n_states'] - 1)
                else:
                    state = int(pos / word_length * model['n_states'])
                    state = min(state, model['n_states'] - 1)
                
                # Get emission probabilities for this state
                letter_probs += model['emission'][state]
        
        # Convert to dictionary and filter
        result = {}
        for letter in self.alphabet:
            if letter not in guessed_letters:
                letter_idx = self.letter_to_idx[letter]
                result[letter] = float(letter_probs[letter_idx])
        
        # Normalize
        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}
        else:
            # Uniform distribution as fallback
            result = {k: 1.0 / len(result) for k in result}
        
        # Boost by overall letter frequency
        freq_boost = {}
        total_freq = sum(self.letter_freq.values())
        for letter in result:
            freq_boost[letter] = self.letter_freq[letter] / total_freq
        
        # Combine HMM and frequency (weighted average)
        for letter in result:
            result[letter] = 0.7 * result[letter] + 0.3 * freq_boost[letter]
        
        # Re-normalize
        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}
        
        return result
    
    def get_top_k_letters(self, masked_word: str, 
                          guessed_letters: Set[str], k: int = 5) -> List[Tuple[str, float]]:
        """
        Get top k most probable letters.
        
        Returns:
            List of (letter, probability) tuples
        """
        probs = self.get_letter_probabilities(masked_word, guessed_letters)
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        return sorted_probs[:k]
    
    def get_num_models(self) -> int:
        """Get number of trained models."""
        return len(self.models)
    
    def save(self, filepath: str):
        """Save model to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
    
    @staticmethod
    def load(filepath: str):
        """Load model from file."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)


class PatternMatchingHMM:
    """
    Enhanced HMM that uses pattern matching for better predictions.
    Combines statistical HMM with dictionary pattern matching.
    """
    
    def __init__(self, hmm_model: HMMModel, corpus: List[str]):
        """
        Args:
            hmm_model: Base HMM model
            corpus: Word corpus for pattern matching
        """
        self.hmm = hmm_model
        self.corpus = set(corpus)
        self.corpus_by_length = defaultdict(set)
        
        for word in corpus:
            self.corpus_by_length[len(word)].add(word)
    
    def get_matching_words(self, masked_word: str, 
                           guessed_letters: Set[str]) -> Set[str]:
        """
        Find all words from corpus that match the current pattern.
        
        Args:
            masked_word: Word with '_' for unknown positions
            guessed_letters: Letters already guessed
        
        Returns:
            Set of matching words
        """
        word_length = len(masked_word)
        candidates = self.corpus_by_length[word_length]
        
        matching = set()
        for word in candidates:
            # Check if word matches pattern
            matches = True
            
            # Check known positions
            for i, char in enumerate(masked_word):
                if char != '_' and word[i] != char:
                    matches = False
                    break
            
            if not matches:
                continue
            
            # Check that word doesn't contain wrong guesses
            wrong_letters = guessed_letters - set(masked_word)
            if any(letter in word for letter in wrong_letters):
                matches = False
            
            if matches:
                matching.add(word)
        
        return matching
    
    def get_letter_probabilities(self, masked_word: str, 
                                guessed_letters: Set[str]) -> Dict[str, float]:
        """
        Combined probability using HMM and pattern matching.
        """
        # Get HMM probabilities
        hmm_probs = self.hmm.get_letter_probabilities(masked_word, guessed_letters)
        
        # Get pattern matching probabilities
        matching_words = self.get_matching_words(masked_word, guessed_letters)
        
        if not matching_words:
            # No matches, rely on HMM
            return hmm_probs
        
        # Count letter frequencies in matching words
        letter_counts = Counter()
        for word in matching_words:
            for i, char in enumerate(masked_word):
                if char == '_':
                    letter_counts[word[i]] += 1
        
        # Convert to probabilities
        pattern_probs = {}
        remaining_letters = set(self.hmm.alphabet) - guessed_letters
        
        total_count = sum(letter_counts.values())
        for letter in remaining_letters:
            pattern_probs[letter] = letter_counts[letter] / total_count if total_count > 0 else 0
        
        # Combine probabilities (weighted average)
        combined_probs = {}
        weight_hmm = 0.3
        weight_pattern = 0.7
        
        for letter in remaining_letters:
            combined_probs[letter] = (
                weight_hmm * hmm_probs.get(letter, 0) +
                weight_pattern * pattern_probs.get(letter, 0)
            )
        
        # Normalize
        total = sum(combined_probs.values())
        if total > 0:
            combined_probs = {k: v / total for k, v in combined_probs.items()}
        
        return combined_probs