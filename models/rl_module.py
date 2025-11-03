import numpy as np
import pickle
import random
from collections import defaultdict, deque
from typing import Dict, Set, List, Tuple, Any
import string

class HangmanEnvironment:
    """
    Hangman game environment for RL agent.
    """
    
    def __init__(self, word: str, max_lives: int = 6):
        """
        Args:
            word: Target word (uppercase)
            max_lives: Maximum wrong guesses allowed
        """
        self.word = word.upper()
        self.max_lives = max_lives
        self.reset()
    
    def reset(self):
        """Reset game to initial state."""
        self.guessed_letters = set()
        self.wrong_guesses = 0
        self.repeated_guesses = 0
        self.done = False
        return self.get_state()
    
    def get_state(self) -> Dict[str, Any]:
        """
        Get current state representation.
        
        Returns:
            Dictionary containing:
            - masked_word: Word with '_' for unknown letters
            - guessed: Set of guessed letters
            - lives_left: Remaining lives
            - word_length: Length of word
            - done: Whether game is over
        """
        masked = ''.join([c if c in self.guessed_letters else '_' for c in self.word])
        return {
            'masked_word': masked,
            'guessed': self.guessed_letters.copy(),
            'lives_left': self.max_lives - self.wrong_guesses,
            'word_length': len(self.word),
            'done': self.done
        }
    
    def step(self, letter: str) -> Tuple[Dict, float, bool, Dict]:
        """
        Take action (guess a letter).
        
        Args:
            letter: Letter to guess (uppercase)
        
        Returns:
            (state, reward, done, info)
        """
        letter = letter.upper()
        
        # Check for repeated guess
        if letter in self.guessed_letters:
            self.repeated_guesses += 1
            reward = -2  # Penalty for repeated guess
            info = {'repeated': True, 'correct': False}
            return self.get_state(), reward, self.done, info
        
        # Add to guessed
        self.guessed_letters.add(letter)
        
        # Check if correct
        if letter in self.word:
            # Correct guess
            occurrences = self.word.count(letter)
            reward = 1 * occurrences  # Reward proportional to occurrences
            info = {'repeated': False, 'correct': True}
            
            # Check if won
            if all(c in self.guessed_letters for c in self.word):
                self.done = True
                reward += 10  # Bonus for winning
                info['won'] = True
        else:
            # Wrong guess
            self.wrong_guesses += 1
            reward = -5  # Penalty for wrong guess
            info = {'repeated': False, 'correct': False}
            
            # Check if lost
            if self.wrong_guesses >= self.max_lives:
                self.done = True
                reward -= 10  # Additional penalty for losing
                info['lost'] = True
        
        return self.get_state(), reward, self.done, info
    
    def get_available_actions(self) -> List[str]:
        """Get list of letters that haven't been guessed."""
        all_letters = set(string.ascii_uppercase)
        return list(all_letters - self.guessed_letters)
    
    def is_won(self) -> bool:
        """Check if game is won."""
        return all(c in self.guessed_letters for c in self.word) and self.done
    
    def get_stats(self) -> Dict[str, int]:
        """Get game statistics."""
        return {
            'wrong_guesses': self.wrong_guesses,
            'repeated_guesses': self.repeated_guesses,
            'total_guesses': len(self.guessed_letters)
        }


class QLearningAgent:
    """
    Q-Learning agent for Hangman using HMM probabilities as features.
    """
    
    def __init__(self, hmm_model, learning_rate: float = 0.1, 
                 gamma: float = 0.95, epsilon: float = 1.0,
                 epsilon_decay: float = 0.995, epsilon_min: float = 0.01):
        """
        Args:
            hmm_model: Trained HMM model for letter probabilities
            learning_rate: Learning rate (alpha)
            gamma: Discount factor
            epsilon: Initial exploration rate
            epsilon_decay: Epsilon decay rate
            epsilon_min: Minimum epsilon
        """
        self.hmm_model = hmm_model
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Q-table: (state_signature, action) -> Q-value
        self.q_table = defaultdict(float)
        
        # Alphabet
        self.alphabet = list(string.ascii_uppercase)
    
    def get_state_signature(self, state: Dict) -> str:
        """
        Create a compact state signature for Q-table.
        
        Args:
            state: State dictionary from environment
        
        Returns:
            String signature
        """
        masked = state['masked_word']
        guessed = ''.join(sorted(state['guessed']))
        lives = state['lives_left']
        
        # Compact signature
        signature = f"{masked}|{guessed}|{lives}"
        return signature
    
    def get_action(self, state: Dict, available_actions: List[str],
                   training: bool = True) -> str:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state
            available_actions: List of available letters
            training: If True, use epsilon-greedy; else greedy
        
        Returns:
            Selected letter
        """
        # Exploration
        if training and random.random() < self.epsilon:
            return random.choice(available_actions)
        
        # Exploitation: use Q-values + HMM probabilities
        state_sig = self.get_state_signature(state)
        
        # Get HMM probabilities
        hmm_probs = self.hmm_model.get_letter_probabilities(
            state['masked_word'], 
            state['guessed']
        )
        
        # Combine Q-values and HMM probabilities
        action_values = {}
        for action in available_actions:
            q_value = self.q_table[(state_sig, action)]
            hmm_prob = hmm_probs.get(action, 0)
            
            # Weighted combination
            action_values[action] = 0.5 * q_value + 0.5 * hmm_prob * 10
        
        # Select best action
        best_action = max(action_values, key=action_values.get)
        return best_action
    
    def update(self, state: Dict, action: str, reward: float, 
               next_state: Dict, done: bool):
        """
        Update Q-value using Q-learning update rule.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        state_sig = self.get_state_signature(state)
        next_state_sig = self.get_state_signature(next_state)
        
        # Current Q-value
        current_q = self.q_table[(state_sig, action)]
        
        # Max Q-value for next state
        if not done:
            available_next = list(set(self.alphabet) - next_state['guessed'])
            if available_next:
                max_next_q = max(
                    self.q_table[(next_state_sig, a)] 
                    for a in available_next
                )
            else:
                max_next_q = 0
        else:
            max_next_q = 0
        
        # Q-learning update
        new_q = current_q + self.lr * (reward + self.gamma * max_next_q - current_q)
        self.q_table[(state_sig, action)] = new_q
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class RLAgent:
    """
    Main RL agent interface combining Q-learning with HMM.
    """
    
    def __init__(self, hmm_model, algorithm: str = 'q_learning',
                 learning_rate: float = 0.1, gamma: float = 0.95,
                 epsilon: float = 1.0):
        """
        Args:
            hmm_model: Trained HMM model
            algorithm: 'q_learning', 'dqn', or 'double_dqn'
            learning_rate: Learning rate
            gamma: Discount factor
            epsilon: Initial exploration rate
        """
        self.hmm_model = hmm_model
        self.algorithm = algorithm
        
        if algorithm == 'q_learning':
            self.agent = QLearningAgent(
                hmm_model=hmm_model,
                learning_rate=learning_rate,
                gamma=gamma,
                epsilon=epsilon
            )
        else:
            # Placeholder for DQN implementation
            raise NotImplementedError(f"Algorithm {algorithm} not implemented yet")
    
    def train(self, train_words: List[str], episodes: int = 10000,
              max_lives: int = 6, progress_callback=None) -> List[Dict]:
        """
        Train the RL agent.
        
        Args:
            train_words: List of words for training
            episodes: Number of training episodes
            max_lives: Maximum wrong guesses per game
            progress_callback: Callback for progress updates
        
        Returns:
            Training history
        """
        history = []
        
        # Track metrics over windows
        window_size = 100
        recent_wins = deque(maxlen=window_size)
        recent_wrongs = deque(maxlen=window_size)
        recent_scores = deque(maxlen=window_size)
        
        for episode in range(episodes):
            # Select random word
            word = random.choice(train_words)
            
            # Create environment
            env = HangmanEnvironment(word, max_lives)
            state = env.get_state()
            
            episode_reward = 0
            
            # Play game
            while not state['done']:
                # Get available actions
                available_actions = env.get_available_actions()
                
                if not available_actions:
                    break
                
                # Select action
                action = self.agent.get_action(state, available_actions, training=True)
                
                # Take action
                next_state, reward, done, info = env.step(action)
                
                # Update agent
                self.agent.update(state, action, reward, next_state, done)
                
                episode_reward += reward
                state = next_state
            
            # Track metrics
            stats = env.get_stats()
            won = env.is_won()
            
            recent_wins.append(1 if won else 0)
            recent_wrongs.append(stats['wrong_guesses'])
            recent_scores.append(episode_reward)
            
            # Decay epsilon
            self.agent.decay_epsilon()
            
            # Log every 100 episodes
            if (episode + 1) % 100 == 0:
                win_rate = np.mean(recent_wins)
                avg_wrong = np.mean(recent_wrongs)
                avg_score = np.mean(recent_scores)
                
                history.append({
                    'episode': episode + 1,
                    'win_rate': win_rate,
                    'avg_wrong': avg_wrong,
                    'avg_score': avg_score,
                    'epsilon': self.agent.epsilon
                })
                
                if progress_callback:
                    progress_callback(episode + 1, episodes)
        
        return history
    
    def get_action(self, masked_word: str, guessed_letters: Set[str]) -> str:
        """
        Get best action for current state (inference).
        
        Args:
            masked_word: Word with '_' for unknowns
            guessed_letters: Set of guessed letters
        
        Returns:
            Best letter to guess
        """
        state = {
            'masked_word': masked_word,
            'guessed': guessed_letters,
            'lives_left': 6,  # Default
            'word_length': len(masked_word),
            'done': False
        }
        
        available = list(set(string.ascii_uppercase) - guessed_letters)
        return self.agent.get_action(state, available, training=False)
    
    def evaluate(self, test_words: List[str], max_lives: int = 6) -> Dict:
        """
        Evaluate agent on test set.
        
        Args:
            test_words: List of test words
            max_lives: Maximum wrong guesses per game
        
        Returns:
            Evaluation metrics
        """
        total_games = len(test_words)
        games_won = 0
        total_wrong = 0
        total_repeated = 0
        
        for word in test_words:
            env = HangmanEnvironment(word, max_lives)
            state = env.get_state()
            
            while not state['done']:
                available = env.get_available_actions()
                if not available:
                    break
                
                action = self.agent.get_action(state, available, training=False)
                state, _, _, _ = env.step(action)
            
            stats = env.get_stats()
            if env.is_won():
                games_won += 1
            
            total_wrong += stats['wrong_guesses']
            total_repeated += stats['repeated_guesses']
        
        success_rate = games_won / total_games
        final_score = (success_rate * 2000) - (total_wrong * 5) - (total_repeated * 2)
        
        return {
            'success_rate': success_rate,
            'games_won': games_won,
            'games_lost': total_games - games_won,
            'total_wrong': total_wrong,
            'total_repeated': total_repeated,
            'avg_wrong': total_wrong / total_games,
            'avg_repeated': total_repeated / total_games,
            'final_score': final_score
        }
    
    def save(self, filepath: str):
        """Save agent to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
    
    @staticmethod
    def load(filepath: str):
        """Load agent from file."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)