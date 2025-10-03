"""
Data Ingestion Module for Options Trading System

This module handles fetching and caching market data from various sources.
"""

from .market_data_client import MarketDataClient

__all__ = ['MarketDataClient']
__version__ = '1.0.0'