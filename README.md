# Near fully automated asset trader

# Virtual Environment
- Run `python -m venv .venv`
- Then run `.venv\Scripts\activate` to activate

# Libraries
- Run `pip install -r  requirements.txt`

# TO-DO 
- Performance tax (Keep a portion of the profit Before the agent losses it)👀
    - Baseline amount that moves respective to the profits 👀
- Buying power convertion (ZAR-USD inconsistancy) 
- Reward model (Upgrade needed ⬆️)👀          
    - The agent is supposed to decide how much cash to leave as profit
    - What if the portfolio and cash meet above the initial
- Visualize the network (observations, actions, performance stats, etc) 👀
- Move operations to cloud compute (GPUs and around the clock ops)
    - Dashboard (Kill switch, stats view, reward definitions, etc)
    - Flush functions that auto liquidate assets
    - Notes like this one
    - Notifications (Mobile app 😒 / Whatsapp)
    - Agent storage and deloyment management ( leaderboards, etc)
- Live trading 
    - Re-training👀 
    - Changing symbol context view ❌ (agents will be deployed with a large context window anyway + not possible with the current tech-stack)
    - Account / Broker Managers (Real vs. demo accounts) ✔️
        - One for Binance ✔️
        - Forex 👀
        - Stocks ✔️
        - Commodites ⏳
- Hyperparameter Optimization ✔️
    - Other agent types + NEAT ❄️ (Other agent type don't work with LSTM policy, being the best policy (conceptional))
        - Run some HRM experiments
    - Programmatically generation models✔️
        - Save past Optimization runs to not waste ✔️


