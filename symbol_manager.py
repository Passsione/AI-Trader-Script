# symbol_manager.py
"""
Universal Symbol Manager to maintain consistent symbol IDs across all runs.
This ensures that each symbol always gets the same ID regardless of when or how
the program is run, enabling proper symbol identification in shuffled data.
"""
import json
import os
import threading
from typing import List, Dict, Tuple
import config

class UniversalSymbolManager:
    """
    Manages a universal dictionary of symbols and their permanent IDs.
    Thread-safe and persistent across program runs.
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(UniversalSymbolManager, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized'):
            return
            
        self.symbol_dict_path = os.path.join(config.DATA_CACHE_DIR, 'universal_symbol_dict.json')
        self.symbol_to_id = {}
        self.id_to_symbol = {}
        self.next_id = 1
        self._file_lock = threading.Lock()  # For file operations
        
        self._load_symbol_dict()
        self._initialized = True
    
    def _load_symbol_dict(self):
        """Load the symbol dictionary from disk, or create a new one."""
        if os.path.exists(self.symbol_dict_path):
            try:
                with open(self.symbol_dict_path, 'r') as f:
                    data = json.load(f)
                    self.symbol_to_id = data.get('symbol_to_id', {})
                    self.id_to_symbol = {int(k): v for k, v in data.get('id_to_symbol', {}).items()}
                    self.next_id = data.get('next_id', 1)
                print(f"Loaded symbol dictionary with {len(self.symbol_to_id)} symbols")
            except Exception as e:
                print(f"Error loading symbol dictionary: {e}. Starting fresh.")
                self._initialize_empty_dict()
        else:
            print("No existing symbol dictionary found. Creating new one.")
            self._initialize_empty_dict()
    
    def _initialize_empty_dict(self):
        """Initialize an empty symbol dictionary."""
        self.symbol_to_id = {}
        self.id_to_symbol = {}
        self.next_id = 1
    
    def _save_symbol_dict(self):
        """Save the current symbol dictionary to disk."""
        with self._file_lock:
            try:
                # Ensure directory exists
                os.makedirs(os.path.dirname(self.symbol_dict_path), exist_ok=True)
                
                data = {
                    'symbol_to_id': self.symbol_to_id,
                    'id_to_symbol': {str(k): v for k, v in self.id_to_symbol.items()},
                    'next_id': self.next_id
                }
                
                # Write to temp file first, then rename for atomic operation
                temp_path = self.symbol_dict_path + '.tmp'
                with open(temp_path, 'w') as f:
                    json.dump(data, f, indent=2)
                
                # Atomic rename
                if os.path.exists(self.symbol_dict_path):
                    os.remove(self.symbol_dict_path)
                os.rename(temp_path, self.symbol_dict_path)
                
                print(f"Saved symbol dictionary with {len(self.symbol_to_id)} symbols")
            except Exception as e:
                print(f"Error saving symbol dictionary: {e}")
    
    def get_symbol_id(self, symbol: str) -> int:
        """
        Get the universal ID for a symbol. Creates new ID if symbol is new.
        
        Args:
            symbol: The symbol string (e.g., 'BTCUSDT')
            
        Returns:
            int: The universal ID for this symbol
        """
        if symbol in self.symbol_to_id:
            return self.symbol_to_id[symbol]
        
        # New symbol - assign next available ID
        symbol_id = self.next_id
        self.symbol_to_id[symbol] = symbol_id
        self.id_to_symbol[symbol_id] = symbol
        self.next_id += 1
        
        print(f"Assigned new ID {symbol_id} to symbol '{symbol}'")
        self._save_symbol_dict()
        
        return symbol_id
    
    def get_symbol_ids(self, symbols: List[str]) -> List[int]:
        """
        Get universal IDs for a list of symbols.
        
        Args:
            symbols: List of symbol strings
            
        Returns:
            List[int]: List of universal IDs in the same order
        """
        return [self.get_symbol_id(symbol) for symbol in symbols]
    
    def get_symbol_from_id(self, symbol_id: int) -> str:
        """
        Get symbol string from its universal ID.
        
        Args:
            symbol_id: The universal ID
            
        Returns:
            str: The symbol string, or None if ID not found
        """
        return self.id_to_symbol.get(symbol_id)
    
    def get_symbols_from_ids(self, symbol_ids: List[int]) -> List[str]:
        """
        Get symbol strings from their universal IDs.
        
        Args:
            symbol_ids: List of universal IDs
            
        Returns:
            List[str]: List of symbol strings in the same order
        """
        return [self.get_symbol_from_id(sid) for sid in symbol_ids]
    
    def get_all_symbols(self) -> Dict[str, int]:
        """Get a copy of all symbols and their IDs."""
        return self.symbol_to_id.copy()
    
    def get_stats(self) -> Dict:
        """Get statistics about the symbol dictionary."""
        return {
            'total_symbols': len(self.symbol_to_id),
            'next_id': self.next_id,
            'symbols': list(self.symbol_to_id.keys())
        }
    
    def normalize_symbol_id(self, symbol_id: int, max_symbols: int = config.DataConfig.MAX_SYMBOLS) -> float:
        """
        Normalize symbol ID to a float between 0 and 1 for neural network input.
        
        Args:
            symbol_id: The symbol ID to normalize
            max_symbols: Maximum expected number of symbols (for normalization)
            
        Returns:
            float: Normalized ID between 0 and 1
        """
        return symbol_id / max_symbols


# Global instance
symbol_manager = UniversalSymbolManager()


def get_symbol_manager() -> UniversalSymbolManager:
    """Get the global symbol manager instance."""
    return symbol_manager

if __name__ == "__main__":
    print(list(symbol_manager.get_all_symbols())[:3])