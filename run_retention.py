"""
Entry point for generating retention strategies
"""

import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.retention_strategies import main

if __name__ == "__main__":
    main()

