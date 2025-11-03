import string
from typing import List, Set, Dict
from collections import Counter
import numpy as np

class DataPreprocessor:
    """
    Utility class for preprocessing word corpus.
    """
    
    @staticmethod
    def load_corpus(filepath: str, uppercase: bool = True) -> List[str]:
        """
        Load words from file.
        
        Args:
            filepath: Path to corpus file
            uppercase: Convert to uppercase
        
        Returns:
            List of words
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            words = [line.strip() for line in f if line.strip()]
        
        if uppercase:
            words = [w.upper() for w in words]
        
        return words
    
    @staticmethod
    def filter_words(words: List[str], min_length: int = 2, 
                     max_length: int = 15, valid_chars: Set[str] = None) -> List[str]:
        """
        Filter words by criteria.
        
        Args:
            words: List of words
            min_length: Minimum word length
            max_length: Maximum word length
            valid_chars: Set of valid characters (default: A-Z)
        
        Returns:
            Filtered list
        """
        if valid_chars is None:
            valid_chars = set(string.ascii_uppercase)
        
        filtered = []
        for word in words:
            # Check length
            if not (min_length <= len(word) <= max_length):
                continue
            
            # Check characters
            if not all(c in valid_chars for c in word):
                continue
            
            filtered.append(word)
        
        return filtered
    
    @staticmethod
    def get_word_statistics(words: List[str]) -> Dict:
        """
        Get statistics about word corpus.
        
        Args:
            words: List of words
        
        Returns:
            Dictionary of statistics
        """
        if not words:
            return {}
        
        lengths = [len(w) for w in words]
        letter_freq = Counter()
        
        for word in words:
            letter_freq.update(word)
        
        # Get most common starting letters
        starting_letters = Counter(w[0] for w in words)
        
        # Get most common ending letters
        ending_letters = Counter(w[-1] for w in words)
        
        return {
            'total_words': len(words),
            'unique_words': len(set(words)),
            'min_length': min(lengths),
            'max_length': max(lengths),
            'avg_length': np.mean(lengths),
            'median_length': np.median(lengths),
            'length_distribution': Counter(lengths),
            'letter_frequency': letter_freq.most_common(26),
            'starting_letters': starting_letters.most_common(10),
            'ending_letters': ending_letters.most_common(10)
        }
    
    @staticmethod
    def split_train_test(words: List[str], test_size: float = 0.2, 
                        random_seed: int = 42) -> tuple:
        """
        Split words into train and test sets.
        
        Args:
            words: List of words
            test_size: Fraction for test set
            random_seed: Random seed for reproducibility
        
        Returns:
            (train_words, test_words)
        """
        np.random.seed(random_seed)
        words = list(set(words))  # Remove duplicates
        np.random.shuffle(words)
        
        split_idx = int(len(words) * (1 - test_size))
        train_words = words[:split_idx]
        test_words = words[split_idx:]
        
        return train_words, test_words
    
    @staticmethod
    def create_word_patterns(words: List[str]) -> Dict[str, List[str]]:
        """
        Group words by patterns (useful for pattern matching).
        
        Example: "APPLE" -> "A**LE" groups all 5-letter words starting with A, ending with LE
        
        Args:
            words: List of words
        
        Returns:
            Dictionary mapping patterns to word lists
        """
        patterns = {}
        
        for word in words:
            # Create pattern with first and last letter
            if len(word) >= 2:
                pattern = word[0] + '*' * (len(word) - 2) + word[-1]
            else:
                pattern = word
            
            if pattern not in patterns:
                patterns[pattern] = []
            patterns[pattern].append(word)
        
        return patterns
    
    @staticmethod
    def analyze_letter_positions(words: List[str]) -> Dict[int, Counter]:
        """
        Analyze letter frequency at each position.
        
        Args:
            words: List of words
        
        Returns:
            Dictionary mapping position -> letter frequency counter
        """
        max_len = max(len(w) for w in words)
        position_freq = {i: Counter() for i in range(max_len)}
        
        for word in words:
            for pos, letter in enumerate(word):
                position_freq[pos][letter] += 1
        
        return position_freq
    
    @staticmethod
    def get_ngram_frequencies(words: List[str], n: int = 2) -> Counter:
        """
        Get n-gram (letter sequence) frequencies.
        
        Args:
            words: List of words
            n: N-gram size
        
        Returns:
            Counter of n-grams
        """
        ngrams = Counter()
        
        for word in words:
            for i in range(len(word) - n + 1):
                ngram = word[i:i+n]
                ngrams[ngram] += 1
        
        return ngrams
    
    @staticmethod
    def save_processed_data(words: List[str], filepath: str):
        """Save processed words to file."""
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('\n'.join(words))
    
    @staticmethod
    def create_word_embeddings(words: List[str], embedding_dim: int = 10) -> Dict[str, np.ndarray]:
        """
        Create simple character-based embeddings for words.
        
        Args:
            words: List of words
            embedding_dim: Dimension of embeddings
        
        Returns:
            Dictionary mapping words to embeddings
        """
        # Create character embeddings
        alphabet = string.ascii_uppercase
        char_to_idx = {c: i for i, c in enumerate(alphabet)}
        
        embeddings = {}
        
        for word in words:
            # Average character positions as simple embedding
            char_indices = [char_to_idx[c] for c in word if c in char_to_idx]
            if char_indices:
                # Simple embedding based on character statistics
                embedding = np.zeros(embedding_dim)
                embedding[0] = len(word)  # Length feature
                embedding[1] = np.mean(char_indices)  # Avg character index
                embedding[2] = np.std(char_indices) if len(char_indices) > 1 else 0  # Std
                embedding[3] = char_to_idx.get(word[0], 0)  # First letter
                embedding[4] = char_to_idx.get(word[-1], 0)  # Last letter
                
                embeddings[word] = embedding
        
        return embeddings


class WordDifficulty:
    """
    Analyze and categorize word difficulty for training curriculum.
    """
    
    @staticmethod
    def calculate_difficulty(word: str, letter_freq: Counter) -> float:
        """
        Calculate difficulty score for a word.
        
        Factors:
        - Length
        - Uncommon letters
        - Repeated letters
        
        Args:
            word: Word to analyze
            letter_freq: Overall letter frequency in corpus
        
        Returns:
            Difficulty score (higher = harder)
        """
        score = 0.0
        
        # Length factor
        score += abs(len(word) - 6) * 0.2  # 6 is average English word length
        
        # Uncommon letter factor
        total_freq = sum(letter_freq.values())
        for letter in set(word):
            freq = letter_freq[letter] / total_freq
            score += (1 - freq) * 2  # Uncommon letters increase difficulty
        
        # Repeated letter factor (makes it easier)
        unique_ratio = len(set(word)) / len(word)
        score -= (1 - unique_ratio) * 2
        
        # Vowel ratio
        vowels = set('AEIOU')
        vowel_count = sum(1 for c in word if c in vowels)
        vowel_ratio = vowel_count / len(word)
        score += abs(vowel_ratio - 0.4) * 1.5  # Optimal is around 40% vowels
        
        return max(0, score)
    
    @staticmethod
    def categorize_words(words: List[str], letter_freq: Counter, 
                        n_categories: int = 3) -> Dict[str, List[str]]:
        """
        Categorize words by difficulty.
        
        Args:
            words: List of words
            letter_freq: Letter frequency counter
            n_categories: Number of difficulty categories
        
        Returns:
            Dictionary mapping category -> word list
        """
        # Calculate difficulties
        difficulties = [(word, WordDifficulty.calculate_difficulty(word, letter_freq)) 
                       for word in words]
        
        # Sort by difficulty
        difficulties.sort(key=lambda x: x[1])
        
        # Split into categories
        categories = {}
        chunk_size = len(difficulties) // n_categories
        
        category_names = ['easy', 'medium', 'hard']
        for i in range(n_categories):
            start_idx = i * chunk_size
            end_idx = (i + 1) * chunk_size if i < n_categories - 1 else len(difficulties)
            
            category_name = category_names[i] if i < len(category_names) else f'level_{i+1}'
            categories[category_name] = [word for word, _ in difficulties[start_idx:end_idx]]
        
        return categories