- No leverage, No cash injections, 400 000

    - RM 1 (Returns-> no actions ): 

        return_reward = 0            
        area_rect = min(self.balance, self.last_balance)
        large = max(self.balance, self.last_balance)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance
        gradient = (current_portfolio_value - self.last_portfolio_value)

        if gradient > 0:
            return_reward += gradient

        #  A simple reward: profit/loss relative to the current dynamic baseline
        if self.dynamic_baseline > 0:
            return_reward += (current_portfolio_value - self.dynamic_baseline)  

        # drawdown 
        max_drawdown = (current_portfolio_value - self.initial_balance) / (self.initial_balance )
        return_reward += self.initial_balance * (max_drawdown)

        # Reward for profitting pass 25% of the baseline 
        half_dy_line = (self.dynamic_baseline / 4)       
        if current_portfolio_value > self.initial_balance and current_portfolio_value % half_dy_line == 0:
            return_reward += 3 * current_portfolio_value - half_dy_line

        return_reward /= self.initial_balance

        return return_reward

    - RM 2 (Returns-> 1 trade, -1.26% ):

        return_reward = 0
        return_reward += self.total_port_area_below - self.initial_balance * self.current_step
            
        gradient = (self.balance - self.last_balance)

        if gradient > 0:
            return_reward += gradient

        # # A simple reward: profit/loss relative to the current dynamic baseline
        if self.dynamic_baseline > 0:
            return_reward += (current_portfolio_value - self.dynamic_baseline)  

        # # drawdown 
        max_drawdown = (current_portfolio_value - self.initial_balance) / (self.initial_balance )
        return_reward += self.initial_balance * (max_drawdown)

        # # Reward for profitting pass 25% of the baseline 
        half_dy_line = (self.dynamic_baseline / 4)       
        if current_portfolio_value > self.initial_balance and current_portfolio_value % half_dy_line == 0:
            return_reward += 3 * current_portfolio_value - half_dy_line

        return_reward /= self.initial_balance

        return return_reward

    - RM 3 (Returns-> 1 trade, 14.01% ):

        return_reward = 0
        return_reward += self.total_port_area_below - self.initial_balance * self.current_step
            
        gradient = (self.balance - self.last_balance)

        if gradient > 0:
            return_reward += gradient

        # # drawdown 
        max_drawdown = (current_portfolio_value - self.initial_balance) / (self.initial_balance )
        return_reward += self.initial_balance * (max_drawdown)

        # # Reward for profitting pass 25% of the baseline 
        half_dy_line = (self.dynamic_baseline / 4)       
        if current_portfolio_value > self.initial_balance and current_portfolio_value % half_dy_line == 0:
            return_reward += 3 * current_portfolio_value - half_dy_line

        return_reward /= self.initial_balance

        return return_reward
        
    - RM 4 (Returns-> 67 buys, 3.37%, two dips ): 

        return_reward = 0            
        area_rect = min(current_portfolio_value, self.last_portfolio_value)
        large = max(current_portfolio_value, self.last_portfolio_value)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance

        gradient = (self.balance - self.last_balance)

        if gradient > 0:
            return_reward += gradient

        #  A simple reward: profit/loss relative to the current dynamic baseline
        if self.dynamic_baseline > 0:
            return_reward += (current_portfolio_value - self.dynamic_baseline)  

        # drawdown 
        max_drawdown = (current_portfolio_value - self.initial_balance) / (self.initial_balance )
        return_reward += self.initial_balance * (max_drawdown)

        # Reward for profitting pass 25% of the baseline 
        half_dy_line = (self.dynamic_baseline / 4)       
        if current_portfolio_value > self.initial_balance and current_portfolio_value % half_dy_line == 0:
            return_reward += 3 * current_portfolio_value - half_dy_line

        return_reward /= self.initial_balance

        return return_reward

    - RM 5 (Returns-> 66494 trades, -41.44%, damn near straight down ): 

        return_reward = 0            
        area_rect = min(current_portfolio_value, self.last_portfolio_value)
        large = max(current_portfolio_value, self.last_portfolio_value)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance

        # drawdown 
        max_drawdown = (current_portfolio_value - self.initial_balance) / (self.initial_balance )
        return_reward += self.initial_balance * (max_drawdown)

        return_reward /= self.initial_balance

        return return_reward

    - RM 6 (Returns-> 22895 trades, -14.68%, big dip ): 

        return_reward = 0            
        area_rect = min(current_portfolio_value, self.last_portfolio_value)
        large = max(current_portfolio_value, self.last_portfolio_value)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance

        # Reward for profitting pass 25% of the baseline 
        half_dy_line = (self.dynamic_baseline / 4)       
        if current_portfolio_value > self.initial_balance and current_portfolio_value % half_dy_line == 0:
            return_reward += 3 * current_portfolio_value - half_dy_line

        return_reward /= self.initial_balance

        return return_reward

    - RM 7 (Returns-> 136 trades, 2.52%, RM 4 dips ): 

        return_reward = 0            
        area_rect = min(current_portfolio_value, self.last_portfolio_value)
        large = max(current_portfolio_value, self.last_portfolio_value)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance

        return_reward /= self.initial_balance

        return return_reward

    - RM 8 (Returns-> no actions ): 

        return_reward = 0            
        area_rect = min(self.balance, self.last_balance)
        large = max(self.balance, self.last_balance)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance

        return_reward /= self.initial_balance

        return return_reward

    - RM 9 (Returns-> 1161 trades, -50.03%, steps down ): 

        return_reward = 0            
        area_rect = min(self.balance, self.last_balance)
        large = max(current_portfolio_value, self.last_portfolio_value)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance

        return_reward /= self.initial_balance

        return return_reward

    - RM 10 (Returns-> no actions ): 

        return_reward = 0            
        area_rect = min(current_portfolio_value, self.last_portfolio_value)
        large = max(self.balance, self.last_balance)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance

        return_reward /= self.initial_balance

        return return_reward

    - RM 11 (Returns-> no actions ): 

        return_reward = 0            
        area_rect = min(current_portfolio_value, self.last_portfolio_value)
        large = max(self.balance, self.last_balance)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance

        # drawdown 
        max_drawdown = (current_portfolio_value - self.initial_balance) / (self.initial_balance )
        return_reward += self.initial_balance * (max_drawdown)

        return_reward /= self.initial_balance

        return return_reward

    - RM 12 (Returns-> no actions ): 

        return_reward = 0            
        area_rect = min(self.balance, self.last_balance)
        large = max(current_portfolio_value, self.last_portfolio_value)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance

        # drawdown 
        max_drawdown = (current_portfolio_value - self.initial_balance) / (self.initial_balance )
        return_reward += self.initial_balance * (max_drawdown)

        return_reward /= self.initial_balance

        return return_reward

    - RM 13 (Returns-> 83 buys, 0.1% - 0.01%, dips ): 
        return_reward = 0            
        area_rect = min(current_portfolio_value, self.last_portfolio_value)
        large = max(current_portfolio_value, self.last_portfolio_value)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance

        #  A simple reward: profit/loss relative to the current dynamic baseline
        if self.dynamic_baseline > 0:
            return_reward += (current_portfolio_value - self.dynamic_baseline)  

        # drawdown 
        max_drawdown = (current_portfolio_value - self.initial_balance) / (self.initial_balance )
        return_reward += self.initial_balance * (max_drawdown)

        # Reward for profitting pass 25% of the baseline 
        half_dy_line = (self.dynamic_baseline / 4)       
        if current_portfolio_value > self.initial_balance and current_portfolio_value % half_dy_line == 0:
            return_reward += 2 * current_portfolio_value - half_dy_line

        return_reward /= self.initial_balance

        return return_reward
    
    - RM 14 (Returns-> 79 buys, 5.15%, two dips ): 
        return_reward = 0            
        area_rect = min(current_portfolio_value, self.last_portfolio_value)
        large = max(current_portfolio_value, self.last_portfolio_value)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance

        #  A simple reward: profit/loss relative to the current dynamic baseline
        if self.dynamic_baseline > 0:
            return_reward += (current_portfolio_value - self.dynamic_baseline)  

        # drawdown 
        max_drawdown = (current_portfolio_value - self.initial_balance) / (self.initial_balance )
        return_reward += self.initial_balance * (max_drawdown)


        return_reward /= self.initial_balance

        return return_reward

    - RM 15 (Returns-> 2090 trades, -0.72%, under the initial ): 
        return_reward = 0
        return_reward += (current_portfolio_value - self.last_portfolio_value) + self.last_port_gradient 
            
        # # drawdown 
        max_drawdown = (current_portfolio_value - self.initial_balance) / (self.initial_balance )
        return_reward += self.initial_balance * (max_drawdown)

        return_reward /= self.initial_balance

        return return_reward

    - RM 16 (Returns-> 197 trades, 3.92%, two dips ): 
        return_reward = 0
        return_reward += (current_portfolio_value - self.last_portfolio_value) + self.last_port_gradient 
            
        #  A simple reward: profit/loss relative to the current dynamic baseline
        if self.dynamic_baseline > 0:
            return_reward += (current_portfolio_value - self.dynamic_baseline)  

        return_reward /= self.initial_balance

        return return_reward

    - RM 17  (Returns->  90 buys, 5.68%, two dips ): 
        return_reward = 0
        return_reward += (current_portfolio_value - self.last_portfolio_value) + self.last_port_gradient 
            
        #  A simple reward: profit/loss relative to the current dynamic baseline
        if self.dynamic_baseline > 0:
            return_reward += (current_portfolio_value - self.dynamic_baseline)  

        # # drawdown 
        max_drawdown = (current_portfolio_value - self.initial_balance) / (self.initial_balance )
        return_reward += self.initial_balance * (max_drawdown)

        return_reward /= self.initial_balance

        return return_reward

    - RM 18  (Returns-> no actions ): 
        return_reward = 0
        return_reward += (current_portfolio_value - self.last_portfolio_value) + self.last_port_gradient 
            
        #  A simple reward: profit/loss relative to the current dynamic baseline
        if self.dynamic_baseline > 0:
            return_reward += (current_portfolio_value - self.dynamic_baseline)  

        area_rect = min(self.balance, self.last_balance)
        large = max(self.balance, self.last_balance)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance
        
        return_reward /= self.initial_balance

        return return_reward

    - RM 19  (Returns-> no actions ): 
        return_reward = 0
        return_reward += (current_portfolio_value - self.last_portfolio_value) + self.last_port_gradient 
            
        #  A simple reward: profit/loss relative to the current dynamic baseline
        if self.dynamic_baseline > 0:
            return_reward += (current_portfolio_value - self.dynamic_baseline)  

        area_rect = min(self.balance, self.last_balance)
        large = max(self.balance, self.last_balance)
        height_tri = large - area_rect
        return_reward += (0.5 * height_tri + area_rect ) - self.initial_balance
        
        # # drawdown 
        max_drawdown = (current_portfolio_value - self.initial_balance) / (self.initial_balance )
        return_reward += self.initial_balance * (max_drawdown)

        return_reward /= self.initial_balance

        return return_reward

    
        

