class Trader:
    def get_profit(self, entry_price, exit_price, position):
        # Always use percentages (relative change) to normalize across any asset
        if position == 'long':
            profit_pct = (exit_price - entry_price) / entry_price
        elif position == 'short':  
            profit_pct = (entry_price - exit_price) / entry_price
        else:
            profit_pct = 0.0
            
        return profit_pct

    def get_profit_reward(self, profit_pct):
        # Continuous reward scaling: The better the trade, the higher the reward.
        # Multiplying by 100 turns a 5% move (0.05) into a +5.0 reward.
        reward = profit_pct * 100.0
        
        # Optional: Add a small harsh penalty for losing money to make the agent risk-averse
        if profit_pct < 0:
            reward *= 1.5  # Penalize losses 50% harder than gains
            
        return reward