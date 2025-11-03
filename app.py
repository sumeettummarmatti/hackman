import streamlit as st
import sys
from pathlib import Path
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Add project root to path
sys.path.append(str(Path("/Users/sumeet/Desktop/ML_HACKATHON/hangman").parent))

from models.hmm_module import HMMModel
from models.rl_module import RLAgent, HangmanEnvironment

# Page config
st.set_page_config(
    page_title="Hangman ML Agent",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'hmm_model' not in st.session_state:
    st.session_state.hmm_model = None
if 'rl_agent' not in st.session_state:
    st.session_state.rl_agent = None
if 'game_history' not in st.session_state:
    st.session_state.game_history = []
if 'current_game' not in st.session_state:
    st.session_state.current_game = None

# Sidebar
with st.sidebar:
    st.title("🎮 Hangman ML Agent")
    st.markdown("---")
    
    page = st.radio(
        "Navigation",
        ["🏠 Home", "🧠 HMM Training", "🤖 RL Training", "🎯 Play Game", "📊 Evaluation"]
    )
    
    st.markdown("---")
    st.subheader("Model Status")
    
    hmm_status = "✅ Loaded" if st.session_state.hmm_model else "❌ Not Loaded"
    rl_status = "✅ Loaded" if st.session_state.rl_agent else "❌ Not Loaded"
    
    st.write(f"HMM Model: {hmm_status}")
    st.write(f"RL Agent: {rl_status}")

# Main content
if page == "🏠 Home":
    st.markdown('<h1 class="main-header">Hangman ML Agent Dashboard</h1>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📖 Project Overview")
        st.write("""
        This intelligent Hangman agent uses:
        - **Hidden Markov Model (HMM)**: Predicts letter probabilities
        - **Reinforcement Learning (RL)**: Makes optimal guessing decisions
        
        The hybrid system achieves high success rates with minimal wrong guesses.
        """)
        
        st.subheader("🎯 Scoring Formula")
        st.latex(r'''
        Score = (Success\ Rate \times 2000) - (Wrong\ Guesses \times 5) - (Repeated\ Guesses \times 2)
        ''')
    
    with col2:
        st.subheader("🚀 Quick Start")
        st.write("1. Train HMM on corpus data")
        st.write("2. Train RL agent using HMM")
        st.write("3. Evaluate on test set")
        st.write("4. Play interactive games")
        
        st.subheader("📁 Data Files")
        if Path("corpus.txt").exists():
            st.success(f"✅ corpus.txt found")
        else:
            st.error("❌ corpus.txt not found")
        
        if Path("test.txt").exists():
            st.success(f"✅ test.txt found")
        else:
            st.error("❌ test.txt not found")

elif page == "🧠 HMM Training":
    st.markdown('<h1 class="main-header">Hidden Markov Model Training</h1>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["Training", "Model Info", "Probability Viewer"])
    
    with tab1:
        st.subheader("Train HMM on Corpus")
        
        col1, col2 = st.columns(2)
        with col1:
            max_word_length = st.number_input("Max Word Length", min_value=3, max_value=20, value=15)
            separate_models = st.checkbox("Train Separate Models per Length", value=True)
        
        with col2:
            smoothing = st.number_input("Smoothing Parameter", min_value=0.0, max_value=1.0, value=0.01, format="%.4f")
            n_states = st.number_input("Number of Hidden States", min_value=2, max_value=10, value=5)
        
        if st.button("🚀 Start HMM Training", type="primary"):
            with st.spinner("Training HMM... This may take a few minutes..."):
                try:
                    # Initialize and train HMM
                    hmm = HMMModel(
                        max_word_length=max_word_length,
                        separate_models=separate_models,
                        smoothing=smoothing,
                        n_states=n_states
                    )
                    
                    # Load corpus
                    with open("corpus.txt", "r") as f:
                        corpus = [line.strip().upper() for line in f if line.strip()]
                    
                    # Train
                    hmm.train(corpus)
                    st.session_state.hmm_model = hmm
                    
                    st.success("✅ HMM Training Complete!")
                    st.balloons()
                    
                    # Display statistics
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Total Words", len(corpus))
                    col2.metric("Unique Lengths", len(set(len(w) for w in corpus)))
                    col3.metric("Models Trained", hmm.get_num_models())
                    
                except Exception as e:
                    st.error(f"❌ Error during training: {str(e)}")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 Save HMM Model"):
                if st.session_state.hmm_model:
                    st.session_state.hmm_model.save("models/trained_models/hmm_model.pkl")
                    st.success("Model saved successfully!")
                else:
                    st.warning("No model to save. Train first!")
        
        with col2:
            if st.button("📂 Load HMM Model"):
                try:
                    hmm = HMMModel.load("models/trained_models/hmm_model.pkl")
                    st.session_state.hmm_model = hmm
                    st.success("Model loaded successfully!")
                except Exception as e:
                    st.error(f"Error loading model: {str(e)}")
    
    with tab2:
        st.subheader("Model Information")
        if st.session_state.hmm_model:
            hmm = st.session_state.hmm_model
            st.write(f"**Max Word Length:** {hmm.max_word_length}")
            st.write(f"**Separate Models:** {hmm.separate_models}")
            st.write(f"**Number of States:** {hmm.n_states}")
            st.write(f"**Total Models:** {hmm.get_num_models()}")
        else:
            st.info("No model loaded yet. Train or load a model first.")
    
    with tab3:
        st.subheader("Test HMM Predictions")
        if st.session_state.hmm_model:
            test_word = st.text_input("Enter a partial word (use _ for unknowns)", value="A_PL_")
            guessed = st.text_input("Already guessed letters", value="").upper()
            
            if st.button("Get Predictions"):
                guessed_set = set(guessed)
                probs = st.session_state.hmm_model.get_letter_probabilities(test_word, guessed_set)
                
                # Sort and display
                sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:10]
                
                df = pd.DataFrame(sorted_probs, columns=["Letter", "Probability"])
                
                fig = px.bar(df, x="Letter", y="Probability", 
                            title="Top 10 Letter Probabilities",
                            color="Probability",
                            color_continuous_scale="blues")
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Train or load an HMM model first.")

elif page == "🤖 RL Training":
    st.markdown('<h1 class="main-header">Reinforcement Learning Training</h1>', unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["Training", "Hyperparameters", "Training Curves"])
    
    with tab1:
        st.subheader("Train RL Agent")
        
        if not st.session_state.hmm_model:
            st.warning("⚠️ Please train/load HMM model first!")
        else:
            col1, col2 = st.columns(2)
            
            with col1:
                algorithm = st.selectbox("RL Algorithm", ["Q-Learning", "DQN", "Double DQN"])
                episodes = st.number_input("Training Episodes", min_value=100, max_value=50000, value=10000)
                max_lives = st.number_input("Max Wrong Guesses", min_value=3, max_value=10, value=6)
            
            with col2:
                learning_rate = st.number_input("Learning Rate", min_value=0.0001, max_value=1.0, value=0.001, format="%.4f")
                epsilon = st.number_input("Initial Epsilon", min_value=0.0, max_value=1.0, value=1.0)
                gamma = st.number_input("Gamma (Discount)", min_value=0.0, max_value=1.0, value=0.95)
            
            if st.button("🚀 Start RL Training", type="primary"):
                with st.spinner("Training RL Agent... This will take some time..."):
                    try:
                        # Initialize RL agent
                        # Convert "Q-Learning" -> "q_learning", "Double DQN" -> "double_dqn", etc.
                        algo_name = algorithm.lower().replace(" ", "_").replace("-", "_")
                        agent = RLAgent(
                            hmm_model=st.session_state.hmm_model,
                            algorithm=algo_name,
                            learning_rate=learning_rate,
                            gamma=gamma,
                            epsilon=epsilon
                        )
                        
                        # Create environment
                        with open("corpus.txt", "r") as f:
                            train_words = [line.strip().upper() for line in f if line.strip()]
                        
                        # Train with progress bar
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        training_history = agent.train(
                            train_words=train_words,
                            episodes=episodes,
                            max_lives=max_lives,
                            progress_callback=lambda ep, total: (
                                progress_bar.progress(ep/total),
                                status_text.text(f"Episode {ep}/{total}")
                            )
                        )
                        
                        st.session_state.rl_agent = agent
                        st.session_state.training_history = training_history
                        
                        st.success("✅ RL Training Complete!")
                        st.balloons()
                        
                        # Display final metrics
                        col1, col2, col3, col4 = st.columns(4)
                        final_stats = training_history[-1]
                        col1.metric("Final Win Rate", f"{final_stats['win_rate']:.2%}")
                        col2.metric("Avg Wrong Guesses", f"{final_stats['avg_wrong']:.2f}")
                        col3.metric("Avg Score", f"{final_stats['avg_score']:.0f}")
                        col4.metric("Epsilon", f"{final_stats['epsilon']:.3f}")
                        
                    except Exception as e:
                        st.error(f"❌ Error during training: {str(e)}")
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("💾 Save RL Agent"):
                    if st.session_state.rl_agent:
                        st.session_state.rl_agent.save("models/trained_models/rl_agent.pkl")
                        st.success("Agent saved successfully!")
                    else:
                        st.warning("No agent to save. Train first!")
            
            with col2:
                if st.button("📂 Load RL Agent"):
                    try:
                        agent = RLAgent.load("models/trained_models/rl_agent.pkl")
                        st.session_state.rl_agent = agent
                        st.success("Agent loaded successfully!")
                    except Exception as e:
                        st.error(f"Error loading agent: {str(e)}")
    
    with tab2:
        st.subheader("Hyperparameter Information")
        st.write("""
        **Learning Rate (α):** Controls how much to update Q-values
        - Lower values: More stable but slower learning
        - Higher values: Faster but potentially unstable
        
        **Gamma (γ):** Discount factor for future rewards
        - Values close to 1: Agent values long-term rewards
        - Values close to 0: Agent focuses on immediate rewards
        
        **Epsilon (ε):** Exploration vs Exploitation
        - Start high (1.0) for exploration
        - Decay to low value (0.01) for exploitation
        """)
    
    with tab3:
        st.subheader("Training Progress")
        if 'training_history' in st.session_state:
            history = st.session_state.training_history
            df = pd.DataFrame(history)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df['episode'], y=df['win_rate'], 
                                    mode='lines', name='Win Rate'))
            fig.update_layout(title="Win Rate Over Episodes",
                            xaxis_title="Episode", yaxis_title="Win Rate")
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2 = st.columns(2)
            with col1:
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=df['episode'], y=df['avg_wrong'], 
                                        mode='lines', name='Avg Wrong', line=dict(color='red')))
                fig2.update_layout(title="Average Wrong Guesses", xaxis_title="Episode")
                st.plotly_chart(fig2, use_container_width=True)
            
            with col2:
                fig3 = go.Figure()
                fig3.add_trace(go.Scatter(x=df['episode'], y=df['epsilon'], 
                                        mode='lines', name='Epsilon', line=dict(color='green')))
                fig3.update_layout(title="Epsilon Decay", xaxis_title="Episode")
                st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("No training history available. Train the agent first.")

elif page == "🎯 Play Game":
    st.markdown('<h1 class="main-header">Interactive Hangman Game</h1>', unsafe_allow_html=True)
    
    if not st.session_state.rl_agent or not st.session_state.hmm_model:
        st.warning("⚠️ Please train/load both HMM and RL models first!")
    else:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Game Board")
            
            if st.session_state.current_game is None:
                if st.button("🎮 Start New Game", type="primary"):
                    # Load a random word from corpus
                    with open("corpus.txt", "r") as f:
                        words = [line.strip().upper() for line in f if line.strip()]
                    import random
                    word = random.choice(words)
                    
                    st.session_state.current_game = {
                        'word': word,
                        'guessed': set(),
                        'wrong_guesses': 0,
                        'max_lives': 6,
                        'state': 'playing'
                    }
                    st.rerun()
            else:
                game = st.session_state.current_game
                
                # Display word state
                display_word = ''.join([c if c in game['guessed'] else '_' for c in game['word']])
                st.markdown(f"## {' '.join(display_word)}")
                
                # Lives
                st.write(f"❤️ Lives: {game['max_lives'] - game['wrong_guesses']}/{game['max_lives']}")
                
                # Guessed letters
                st.write(f"**Guessed:** {', '.join(sorted(game['guessed']))}")
                
                if game['state'] == 'playing':
                    col_a, col_b = st.columns(2)
                    
                    with col_a:
                        if st.button("🤖 AI Guess", type="primary"):
                            # Get AI suggestion
                            masked_word = ''.join([c if c in game['guessed'] else '_' for c in game['word']])
                            guess = st.session_state.rl_agent.get_action(masked_word, game['guessed'])
                            
                            game['guessed'].add(guess)
                            if guess not in game['word']:
                                game['wrong_guesses'] += 1
                            
                            # Check win/loss
                            if all(c in game['guessed'] for c in game['word']):
                                game['state'] = 'won'
                            elif game['wrong_guesses'] >= game['max_lives']:
                                game['state'] = 'lost'
                            
                            st.rerun()
                    
                    with col_b:
                        manual_guess = st.text_input("Manual Guess (single letter)", max_chars=1).upper()
                        if st.button("Submit") and manual_guess:
                            if manual_guess in game['guessed']:
                                st.warning("Already guessed!")
                            else:
                                game['guessed'].add(manual_guess)
                                if manual_guess not in game['word']:
                                    game['wrong_guesses'] += 1
                                
                                if all(c in game['guessed'] for c in game['word']):
                                    game['state'] = 'won'
                                elif game['wrong_guesses'] >= game['max_lives']:
                                    game['state'] = 'lost'
                                
                                st.rerun()
                
                elif game['state'] == 'won':
                    st.success(f"🎉 You Won! The word was: {game['word']}")
                    if st.button("Play Again"):
                        st.session_state.current_game = None
                        st.rerun()
                
                elif game['state'] == 'lost':
                    st.error(f"💀 Game Over! The word was: {game['word']}")
                    if st.button("Play Again"):
                        st.session_state.current_game = None
                        st.rerun()
        
        with col2:
            st.subheader("AI Suggestions")
            if st.session_state.current_game and st.session_state.current_game['state'] == 'playing':
                game = st.session_state.current_game
                masked_word = ''.join([c if c in game['guessed'] else '_' for c in game['word']])
                
                # Get HMM probabilities
                probs = st.session_state.hmm_model.get_letter_probabilities(masked_word, game['guessed'])
                sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:5]
                
                st.write("**Top 5 Suggestions:**")
                for letter, prob in sorted_probs:
                    st.write(f"{letter}: {prob:.3f}")

elif page == "📊 Evaluation":
    st.markdown('<h1 class="main-header">Model Evaluation</h1>', unsafe_allow_html=True)
    
    if not st.session_state.rl_agent or not st.session_state.hmm_model:
        st.warning("⚠️ Please train/load both HMM and RL models first!")
    else:
        st.subheader("Evaluate on Test Set")
        
        if st.button("🚀 Run Evaluation on test.txt", type="primary"):
            with st.spinner("Evaluating on 2000 test words..."):
                try:
                    # Load test words
                    with open("test.txt", "r") as f:
                        test_words = [line.strip().upper() for line in f if line.strip()][:2000]
                    
                    # Run evaluation
                    results = st.session_state.rl_agent.evaluate(test_words, max_lives=6)
                    
                    # Display results
                    st.success("✅ Evaluation Complete!")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Success Rate", f"{results['success_rate']:.2%}")
                    col2.metric("Total Wrong Guesses", results['total_wrong'])
                    col3.metric("Total Repeated", results['total_repeated'])
                    col4.metric("Final Score", f"{results['final_score']:.0f}")
                    
                    st.markdown("---")
                    st.subheader("Detailed Statistics")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Avg Wrong per Game", f"{results['avg_wrong']:.2f}")
                        st.metric("Avg Repeated per Game", f"{results['avg_repeated']:.2f}")
                    
                    with col2:
                        st.metric("Games Won", results['games_won'])
                        st.metric("Games Lost", results['games_lost'])
                    
                    # Save results
                    with open("results/evaluation.json", "w") as f:
                        json.dump(results, f, indent=2)
                    
                    st.info("Results saved to results/evaluation.json")
                    
                except Exception as e:
                    st.error(f"❌ Error during evaluation: {str(e)}")
        
        st.markdown("---")
        st.subheader("Load Previous Evaluation")
        
        if Path("results/evaluation.json").exists():
            with open("results/evaluation.json", "r") as f:
                prev_results = json.load(f)
            
            st.json(prev_results)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    Hangman ML Agent | UE23CS352A Machine Learning Hackathon
</div>
""", unsafe_allow_html=True)