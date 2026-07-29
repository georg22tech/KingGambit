import torch
import random
import os
import threading
import numpy as np
import pandas as pd
from collections import deque
import model

_MODEL_INIT_LOCK = threading.Lock()

class Agent:
    FEATURE_PROFILES = {
        'price_only': [],
        'bollinger_only': ['bb_low', 'bb_mid', 'bb_high'],
        'trend_only': ['rsi', 'macd'],
        'volatility_only': ['atr', 'garman_klass_vol'],
        'volume_only': ['dollar_volume'],
        'full': ['atr', 'rsi', 'macd', 'bb_low', 'bb_mid', 'bb_high', 'garman_klass_vol', 'dollar_volume'],
    }

    REQUIRED_COLUMNS = {'open', 'high', 'low', 'close', 'volume'}

    def __init__(self, epochs, lr, GAMMA, update_plots=None, update_epoch=None, allow_stacking=False, genes=None, start_cash=1000.0, feature_profile='full', hidden_layers=None, seed=42):
        self.epochs = epochs
        self.update_progress = update_epoch
        self.allow_stacking = allow_stacking
        self.start_cash = start_cash  
        self.is_destroyed = False     
        self.steps_survived = 0       
        self.BATCH_SIZE = 256
        self.MAX_MEMORY = 50_000
        self.LR = lr
        self.positionsize = 0.1
        self.max_stack_size = 5
        self.transaction_cost = 0.0005
        self.slippage = 0.0001
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.update_plots = update_plots
        w_unrealized = self.rng.uniform(0.1, 5.0)
        w_realized = self.rng.uniform(10.0, 200.0)
        w_invalid = self.rng.uniform(0.0001, 0.01)
        w_idle = self.rng.uniform(0.0, 0.005)
        self.genes = genes if genes else {
            'w_unrealized': w_unrealized,    # Multiplier for holding a good position
            'w_realized': w_realized,    # Multiplier for closing a profit
            'w_invalid': w_invalid,     # Penalty for bad actions (selling when flat)
            'w_idle': w_idle        # Penalty for sitting flat doing nothing
        }

        # GPU setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # Exploration schedule
        self.eps_start = 1.0
        self.eps_decay_epochs = max(1, epochs * 0.6) # Decay over 60% of total epochs
        self.epsilon = self.eps_start

        self.gamma = GAMMA
        self.window = 24
        self.hidden_layers = self.resolve_hidden_layers(hidden_layers)

        # Core features
        self.price_features = ['open', 'close', 'high', 'low']
        self.feature_profile = self.resolve_feature_profile(feature_profile)
        self.indicator_features = self.FEATURE_PROFILES[self.feature_profile]
        self.features = self.price_features + self.indicator_features
        self.new_state_features = ['is_long', 'is_short', 'unrealized_pnl']

        self.memory = deque(maxlen=self.MAX_MEMORY)
        
        # Determine state size based on window and features
        self.state_size = (len(self.features) * self.window) + len(self.new_state_features)

        # Model setup
        with _MODEL_INIT_LOCK:
            torch.manual_seed(self.seed)
            self.model = model.Linear_QNet(self.state_size, self.hidden_layers, 4).to(self.device)
        self.trainer = model.QTrainer(self.model, lr=self.LR, gamma=self.gamma, device=self.device)

        # Trading state
        self.current_position = None # 'long', 'short', or None
        self.entry_price = 0.0
        self.position_layers = 0
        self.cash = 10000.0 # Virtual starting cash for baseline reward scaling

    @classmethod
    def validate_data(cls, data, minimum_rows=30):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Dataset must be a pandas DataFrame.")
        missing = sorted(cls.REQUIRED_COLUMNS.difference(data.columns))
        if missing:
            raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
        if len(data) < minimum_rows:
            raise ValueError(f"Dataset requires at least {minimum_rows} rows; received {len(data)}.")
        numeric = data[list(cls.REQUIRED_COLUMNS)].apply(pd.to_numeric, errors='coerce')
        if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
            raise ValueError("OHLCV columns must contain finite numeric values.")
        if (numeric[['open', 'high', 'low', 'close']] <= 0).any().any():
            raise ValueError("OHLC prices must be greater than zero.")
        time_column = next((name for name in ('date', 'time', 'datetime') if name in data.columns), None)
        if time_column:
            try:
                timestamps = pd.to_datetime(
                    data[time_column],
                    errors='coerce',
                    format='mixed',
                    dayfirst=True,
                )
            except TypeError:
                timestamps = data[time_column].map(
                    lambda value: pd.to_datetime(value, errors='coerce', dayfirst=True)
                )
            if timestamps.isna().any():
                raise ValueError(f"Column '{time_column}' contains invalid timestamps.")
            if not timestamps.is_monotonic_increasing:
                raise ValueError("Dataset must be ordered chronologically from oldest to newest.")

    @classmethod
    def resolve_feature_profile(cls, feature_profile):
        if feature_profile in cls.FEATURE_PROFILES:
            return feature_profile
        return 'full'

    @classmethod
    def get_feature_profiles(cls):
        return list(cls.FEATURE_PROFILES.keys())

    @staticmethod
    def resolve_hidden_layers(hidden_layers):
        if not hidden_layers:
            return [256, 128, 64]
        resolved_layers = []
        for layer_size in hidden_layers:
            try:
                parsed = int(layer_size)
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                resolved_layers.append(parsed)
        return resolved_layers or [256, 128, 64]

    def add_features(self, df):
        """Calculates indicators and handles NaN values."""
        self.validate_data(df)
        data = df.copy()
        data[list(self.REQUIRED_COLUMNS)] = data[list(self.REQUIRED_COLUMNS)].apply(
            pd.to_numeric, errors='raise'
        )
        
        # Technical Indicators
        data['rsi'] = self.compute_rsi(data['close'])
        data['macd'] = self.compute_macd(data['close'])
        data['bb_low'], data['bb_mid'], data['bb_high'] = self.compute_bollinger_bands(data['close'])
        data['garman_klass_vol'] = self.compute_garman_klass_vol(data)
        dollar_volume = data['close'] * data['volume']
        rolling_volume = dollar_volume.rolling(window=20, min_periods=20).mean()
        data['dollar_volume'] = (dollar_volume / (rolling_volume + 1e-8)) - 1.0
        data['atr'] = self.compute_atr(data)

        # Keep every indicator causal and comparable across differently priced assets.
        data['rsi'] = data['rsi'] / 100.0
        data['macd'] = data['macd'] / (data['close'] + 1e-8)
        for column in ('bb_low', 'bb_mid', 'bb_high'):
            data[column] = data[column] / (data['close'] + 1e-8)
        
        # Fill NaNs generated by rolling windows
        data = data.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
        if data.empty:
            raise ValueError("Dataset has no usable rows after indicator warm-up.")
        return data
    
    # --- Indicator Methods (Unchanged from your code) ---
    def compute_atr(self, df):
        length = 14
        high, low, close = df['high'], df['low'], df['close']
        prev_close = close.shift(1)
        tr = pd.concat([high - low, abs(high - prev_close), abs(low - prev_close)], axis=1).max(axis=1)
        atr = tr.rolling(window=length).mean()
        return atr / (close + 1e-8)
    
    def compute_rsi(self, series, length=14):
        delta = series.diff()
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = pd.Series(gain).rolling(window=length).mean()
        avg_loss = pd.Series(loss).rolling(window=length).mean()
        rs = avg_gain / (avg_loss + 1e-8)
        return 100 - (100 / (1 + rs))

    def compute_garman_klass_vol(self, df):
        log_hl = np.log(df['high'] / (df['low'] + 1e-8))
        log_co = np.log(df['close'] / (df['open'] + 1e-8))
        return 0.5 * log_hl**2 - (2 * np.log(2) - 1) * log_co**2

    def compute_macd(self, series, short=12, long=26, signal=9):
        ema_short = series.ewm(span=short, adjust=False).mean()
        ema_long = series.ewm(span=long, adjust=False).mean()
        return ema_short - ema_long
    
    def compute_bollinger_bands(self, series, length=20):
        sma = series.rolling(window=length).mean()
        std = series.rolling(window=length).std()
        return sma - 2*std, sma, sma + 2*std

    # ---------------------------------------------------

    def prepare_fast_data(self, data):
        """Converts Pandas DataFrame to NumPy arrays to eliminate training loop bottlenecks."""
        self.fast_prices = data[self.price_features].values
        if self.indicator_features:
            self.fast_indicators = data[self.indicator_features].values
        else:
            self.fast_indicators = np.empty((len(data), 0), dtype=np.float32)
        self.close_idx = self.price_features.index('close')
        self.data_length = len(data)

    def get_state(self, idx):
        """Builds a normalized state vector using fast NumPy arrays."""
        start_idx = max(0, idx - self.window + 1)
        
        # Extract windows
        price_window = self.fast_prices[start_idx:idx+1].copy()
        indicator_window = self.fast_indicators[start_idx:idx+1].copy()

        # Pad with first value if we are at the very beginning of the dataset
        if len(price_window) < self.window:
            pad_length = self.window - len(price_window)
            price_window = np.vstack([np.tile(price_window[0], (pad_length, 1)), price_window])
            indicator_window = np.vstack([np.tile(indicator_window[0], (pad_length, 1)), indicator_window])

        # NORMALIZE PRICES: Divide by the first close price in the window so NN sees relative change
        base_price = price_window[0, self.close_idx]
        if base_price > 0:
            price_window = price_window / base_price
            
        # Flatten windows
        features = np.concatenate([price_window.flatten(), indicator_window.flatten()])

        # Aggregate State Features
        current_close = self.fast_prices[idx, self.close_idx]
        is_long = 1.0 if self.current_position == 'long' else 0.0
        is_short = 1.0 if self.current_position == 'short' else 0.0
        
        unrealized_pnl = 0.0
        if is_long:
            unrealized_pnl = (current_close - self.entry_price) / self.entry_price
        elif is_short:
            unrealized_pnl = (self.entry_price - current_close) / self.entry_price

        state = np.append(features, [is_long, is_short, unrealized_pnl])
        return np.array(state, dtype=np.float32)

    def get_action(self, state, is_training=True):
        if is_training:
            self.epsilon = max(0.01, np.exp(-self.epoch / self.eps_decay_epochs))
            if self.rng.random() < self.epsilon:
                return self.rng.randint(0, 3) # Explore

        # Exploit
        state_tensor = torch.tensor(state, dtype=torch.float, device=self.device).unsqueeze(0)
        with torch.no_grad():
            prediction = self.model(state_tensor)
        return torch.argmax(prediction, dim=1).item()

    def step_environment(self, action, idx):
        current_price = self.fast_prices[idx, self.close_idx]
        reward = 0.0
        realized_profit = 0.0
        done = (idx == self.data_length - 1)

        if done:
            action = 3

        # 1. UNREALIZED PnL REWARD
        if self.current_position == 'long':
            reward = ((current_price - self.last_price) / self.last_price) * self.genes['w_unrealized']
        elif self.current_position == 'short':
            reward = ((self.last_price - current_price) / self.last_price) * self.genes['w_unrealized']

        closed_layers = 0
        if action == 0: # BUY
            if self.current_position == 'long':
                if self.allow_stacking and self.position_layers < self.max_stack_size:
                    self.entry_price = (
                        (self.entry_price * self.position_layers) + current_price
                    ) / (self.position_layers + 1)
                    self.position_layers += 1
                else:
                    reward -= self.genes['w_invalid']
            else:
                if self.current_position == 'short':
                    closed_layers = self.position_layers
                    realized_profit = (self.entry_price - current_price) / self.entry_price
                    realized_profit -= 2 * (self.transaction_cost + self.slippage)
                    reward += realized_profit * closed_layers * self.genes['w_realized']
                self.current_position = 'long'
                self.entry_price = current_price
                self.position_layers = 1

        elif action == 1: # SELL
            if self.current_position == 'short':
                if self.allow_stacking and self.position_layers < self.max_stack_size:
                    self.entry_price = (
                        (self.entry_price * self.position_layers) + current_price
                    ) / (self.position_layers + 1)
                    self.position_layers += 1
                else:
                    reward -= self.genes['w_invalid']
            else:
                if self.current_position == 'long':
                    closed_layers = self.position_layers
                    realized_profit = (current_price - self.entry_price) / self.entry_price
                    realized_profit -= 2 * (self.transaction_cost + self.slippage)
                    reward += realized_profit * closed_layers * self.genes['w_realized']
                self.current_position = 'short'
                self.entry_price = current_price
                self.position_layers = 1

        elif action == 2: # HOLD
            if self.current_position is None:
                reward -= self.genes['w_idle'] # Penalty for doing nothing

        elif action == 3: # EXIT
            if self.current_position == 'long':
                closed_layers = self.position_layers
                realized_profit = (current_price - self.entry_price) / self.entry_price
                realized_profit -= 2 * (self.transaction_cost + self.slippage)
                reward += realized_profit * closed_layers * self.genes['w_realized']
                self.current_position = None
            elif self.current_position == 'short':
                closed_layers = self.position_layers
                realized_profit = (self.entry_price - current_price) / self.entry_price
                realized_profit -= 2 * (self.transaction_cost + self.slippage)
                reward += realized_profit * closed_layers * self.genes['w_realized']
                self.current_position = None
            else:
                reward -= self.genes['w_invalid']

            if self.current_position is None:
                self.position_layers = 0

        self.last_price = current_price
        return reward, realized_profit * max(1, closed_layers), done

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def train_long_memory(self):
        if len(self.memory) < self.BATCH_SIZE:
            return
        batch = self.rng.sample(self.memory, self.BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*batch)
        self.trainer.train_step_vectorized(states, actions, rewards, next_states, dones)

    def train(self, data):
        if data.empty:
            raise ValueError("Training dataset is empty.")
        self.prepare_fast_data(data)
        
        profit_hist = []
        reward_hist = []  

        for self.epoch in range(self.epochs):
            # --- DEATH CHECK ---
            if self.is_destroyed:
                profit_hist.append(0.0) 
                reward_hist.append(reward_hist[-1] if reward_hist else 0)
                if self.update_plots:
                    self.update_plots(profit_hist, reward_hist)
                continue # Skips to next epoch immediately

            # Reset account for the new epoch
            self.cash = self.start_cash
            self.current_position = None
            self.position_layers = 0
            self.last_price = self.fast_prices[0, self.close_idx]
            
            total_profit_dollars = 0.0
            total_reward = 0.0
            state = self.get_state(0)

            for idx in range(self.data_length):
                self.steps_survived += 1 # <--- NEW: Track survival
                action = self.get_action(state, is_training=True)
                
                reward, realized_profit_pct, done = self.step_environment(action, idx)
                
                # --- NEW: 1% Position Sizing ---
                position_size = self.cash * self.positionsize 
                
                if realized_profit_pct != 0:
                    trade_profit = position_size * realized_profit_pct
                    self.cash += trade_profit
                    total_profit_dollars += trade_profit
                
                # Calculate Live Equity
                current_price = self.fast_prices[idx, self.close_idx]
                unrealized_pnl_pct = 0.0
                
                if self.current_position == 'long':
                    unrealized_pnl_pct = (current_price - self.entry_price) / self.entry_price
                elif self.current_position == 'short':
                    unrealized_pnl_pct = (self.entry_price - current_price) / self.entry_price
                
                live_equity = self.cash + (position_size * self.position_layers * unrealized_pnl_pct)

                # --- RUIN CONDITION ---
                if live_equity <= 0:
                    reward -= 1000.0  
                    self.is_destroyed = True
                    done = True # Kills the inner loop
                    
                total_reward += reward

                next_idx = min(idx + 1, self.data_length - 1)
                next_state = self.get_state(next_idx)
                self.memory.append((state, action, reward, next_state, done))
                
                if idx % 32 == 0:
                    self.train_short_memory(state, action, reward, next_state, done)

                state = next_state
                if done: break # Exits to next epoch (which will be skipped because is_destroyed=True)

            self.train_long_memory()

            profit_hist.append(self.cash)
            reward_hist.append(total_reward)

            if self.update_plots:
                self.update_plots(profit_hist, reward_hist)

    def test(self, data):
        print("\nStarting Test Cycle (Exploitation Only)")
        data = self.add_features(data)
        self.prepare_fast_data(data)
        
        self.cash = self.start_cash # Reset cash for test
        self.current_position = None
        self.position_layers = 0
        self.last_price = self.fast_prices[0, self.close_idx]
        total_profit_dollars = 0.0
        
        state = self.get_state(0)
        action_counts = {0: 0, 1: 0, 2: 0, 3: 0}

        for idx in range(self.data_length):
            action = self.get_action(state, is_training=False)
            action_counts[action] += 1
            
            _, realized_profit_pct, done = self.step_environment(action, idx)
            
            # --- NEW: 1% Position Sizing in Test ---
            if realized_profit_pct != 0:
                position_size = self.cash * self.positionsize
                trade_profit = position_size * realized_profit_pct
                self.cash += trade_profit
                total_profit_dollars += trade_profit
            
            if done:
                break

            next_idx = min(idx + 1, self.data_length - 1)
            state = self.get_state(next_idx)

        print(f"Test Complete. Final Cash: ${self.cash:.2f} | Net Profit: ${total_profit_dollars:.2f}")
        print(f"Action Distribution: Buy:{action_counts[0]}, Sell:{action_counts[1]}, Hold:{action_counts[2]}, Exit:{action_counts[3]}")
        return total_profit_dollars

    def _run_training_single(self, data):
        data = self.add_features(data)
        self.train(data)

    def run_training(self, data):
        if not isinstance(data, dict):
            self._run_training_single(data)
            return
        if not data:
            raise ValueError("At least one training dataset is required.")

        original_callback = self.update_plots
        combined_profits = []
        combined_rewards = []
        destroyed_any = False
        items = list(data.items())
        self.rng.shuffle(items)

        for _, dataset in items:
            local_history = {}

            def capture(profits, rewards):
                local_history["profits"] = list(profits)
                local_history["rewards"] = list(rewards)

            self.update_plots = capture
            self.is_destroyed = False
            self._run_training_single(dataset)
            destroyed_any = destroyed_any or self.is_destroyed
            profits = local_history.get("profits", [])
            rewards = local_history.get("rewards", [])
            if not combined_profits:
                combined_profits = [[value] for value in profits]
                combined_rewards = [[value] for value in rewards]
            else:
                for idx, value in enumerate(profits):
                    if idx < len(combined_profits):
                        combined_profits[idx].append(value)
                for idx, value in enumerate(rewards):
                    if idx < len(combined_rewards):
                        combined_rewards[idx].append(value)
            if original_callback:
                original_callback(
                    [float(np.mean(values)) for values in combined_profits],
                    [float(np.mean(values)) for values in combined_rewards],
                )

        self.update_plots = original_callback
        self.is_destroyed = destroyed_any

    def test_multiple(self, data):
        if not isinstance(data, dict):
            return self.test(data)
        if not data:
            raise ValueError("At least one test dataset is required.")
        profits = {name: float(self.test(dataset)) for name, dataset in data.items()}
        mean_profit = float(np.mean(list(profits.values())))
        print(f"Mean profit across {len(profits)} symbols: ${mean_profit:.2f}")
        return mean_profit

    def save(self, path):
        checkpoint = {
            'model_state': self.model.state_dict(),
            'genes': self.genes,
            'feature_profile': self.feature_profile,
            'start_cash': self.start_cash,
            'position_size': self.positionsize,
            'allow_stacking': self.allow_stacking,
            'state_size': self.state_size,
            'hidden_layers': self.hidden_layers,
            'lr': self.LR,
            'gamma': self.gamma,
            'optimizer_state': self.trainer.optimizer.state_dict(),
            'target_model_state': self.trainer.target_model.state_dict(),
            'training_steps': self.trainer.training_steps,
            'seed': self.seed,
            'transaction_cost': self.transaction_cost,
            'slippage': self.slippage,
            'feature_version': 2,
        }
        torch.save(checkpoint, path)

    def set_model_state(self, state_dict):
        self.model.load_state_dict(state_dict)
        self.trainer.target_model.load_state_dict(state_dict)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)

        if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
            if checkpoint.get('feature_version', 1) < 2:
                print("Warning: this checkpoint predates causal feature scaling; retraining is recommended.")
            feature_profile = self.resolve_feature_profile(checkpoint.get('feature_profile', self.feature_profile))
            hidden_layers = self.resolve_hidden_layers(checkpoint.get('hidden_layers', self.hidden_layers))
            loaded_lr = checkpoint.get('lr', self.LR)
            loaded_gamma = checkpoint.get('gamma', self.gamma)
            needs_rebuild = (
                feature_profile != self.feature_profile
                or hidden_layers != self.hidden_layers
                or loaded_lr != self.LR
                or loaded_gamma != self.gamma
            )
            self.LR = loaded_lr
            self.gamma = loaded_gamma
            if needs_rebuild:
                self.feature_profile = feature_profile
                self.hidden_layers = hidden_layers
                self.indicator_features = self.FEATURE_PROFILES[self.feature_profile]
                self.features = self.price_features + self.indicator_features
                self.state_size = (len(self.features) * self.window) + len(self.new_state_features)
                self.model = model.Linear_QNet(self.state_size, self.hidden_layers, 4).to(self.device)
                self.trainer = model.QTrainer(self.model, lr=self.LR, gamma=self.gamma, device=self.device)

            self.genes = checkpoint.get('genes', self.genes)
            self.start_cash = checkpoint.get('start_cash', self.start_cash)
            self.positionsize = checkpoint.get('position_size', self.positionsize)
            self.allow_stacking = checkpoint.get('allow_stacking', self.allow_stacking)
            self.transaction_cost = checkpoint.get('transaction_cost', self.transaction_cost)
            self.slippage = checkpoint.get('slippage', self.slippage)
            self.seed = int(checkpoint.get('seed', self.seed))
            self.rng = random.Random(self.seed)
            state_dict = checkpoint['model_state']
        else:
            state_dict = checkpoint

        self.model.load_state_dict(state_dict)
        self.trainer.target_model.load_state_dict(checkpoint.get('target_model_state', state_dict) if isinstance(checkpoint, dict) else state_dict)
        if isinstance(checkpoint, dict) and checkpoint.get('optimizer_state'):
            self.trainer.optimizer.load_state_dict(checkpoint['optimizer_state'])
        if isinstance(checkpoint, dict):
            self.trainer.training_steps = checkpoint.get('training_steps', 0)
