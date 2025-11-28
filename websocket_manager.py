# websocket_manager.py
"""
Handles WebSocket connections for real-time market data.
Connects to a specified WebSocket endpoint (e.g., Binance) and streams data.
It runs in a separate thread and uses a callback to pass data to the main application.
"""
import websocket
import json
import threading
import time
from typing import List, Callable

import config

class WebSocketManager:
    """Manages WebSocket connection and data streaming for market data."""

    def __init__(self, symbols: List[str], timeframe: str, on_message_callback: Callable, use_testnet: bool = False):
        """
        Initializes the WebSocketManager.

        Args:
            symbols (List[str]): List of symbols to subscribe to.
            timeframe (str): The timeframe for the k-line/candlestick data.
            on_message_callback (Callable): The function to call when a new message is received.
            use_testnet (bool): Whether to connect to the Binance Testnet stream.
        """
        self.symbols = [s.lower() for s in symbols]
        self.timeframe = timeframe
        self.on_message_callback = on_message_callback
        self.use_testnet = use_testnet
        self._ws_url = self._build_stream_url()
        self._ws_app = None
        self._thread = None
        self.is_running = False

    def _build_stream_url(self) -> str:
        """Constructs the combined stream URL for Binance or its Testnet."""
        streams = '/'.join([f"{symbol}@kline_{self.timeframe}" for symbol in self.symbols])
        
        # Use the correct Binance WebSocket URLs
        if self.use_testnet:
            # Testnet URL format - Updated to correct endpoint
            if len(self.symbols) == 1:
                url = f"wss://stream.testnet.binance.vision/ws/{self.symbols[0]}@kline_{self.timeframe}"
            else:
                url = f"{config.WebSocketConfig.BINANCE_TESTNET_STREAM_URL}{streams}"
        else:
            # Production URL format
            if len(self.symbols) == 1:
                # Single stream
                url = f"wss://stream.binance.com:9443/ws/{self.symbols[0]}@kline_{self.timeframe}"
            else:
                # Combined streams
                url = f"{config.WebSocketConfig.BINANCE_COMBINED_STREAM_URL}{streams}"
        
        print(f"Constructed WebSocket URL: {url}")
        return url

    def _on_message(self, ws, message):
        """Internal callback for when a raw message is received."""
        try:
            data = json.loads(message)
            
            # Handle different message formats
            if 'stream' in data and 'data' in data:
                # Combined stream format: {"stream": "btcusdt@kline_1m", "data": {...}}
                candle_data = data['data']
                if candle_data['k']['x']:  # 'x': is this kline final?
                    self.on_message_callback(candle_data)
            elif 'k' in data:
                # Single stream format: {"k": {...}}
                if data['k']['x']:  # 'x': is this kline final?
                    self.on_message_callback(data)
            else:
                print(f"Unrecognized message format: {data}")
                
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON message: {e}")
        except Exception as e:
            print(f"Error processing message: {e}")
            print(f"Message content: {message}")

    def _on_error(self, ws, error):
        print(f"WebSocket Error: {error}")

    def _on_close(self, ws, close_status_code, close_msg):
        print("--- WebSocket Connection Closed ---")
        self.is_running = False

    def _on_open(self, ws):
        print("--- WebSocket Connection Opened ---")
        self.is_running = True

    def start(self):
        """Starts the WebSocket connection in a separate thread."""
        if self.is_running:
            return
        print("Starting WebSocket manager...")
        try:
            self._ws_app = websocket.WebSocketApp(
                self._ws_url,
                on_open=self._on_open,
                on_message=self._on_message,
                on_error=self._on_error,
                on_close=self._on_close
            )
            self._thread = threading.Thread(target=self._ws_app.run_forever)
            self._thread.daemon = True
            self._thread.start()
            time.sleep(2)
        except Exception as e:
            print(f"Error starting WebSocket: {e}")
            raise

    def stop(self):
        """Stops the WebSocket connection."""
        if self.is_running:
            self.is_running = False
            if self._ws_app:
                self._ws_app.close()
            if self._thread:
                self._thread.join()
            print("WebSocket manager stopped.")

