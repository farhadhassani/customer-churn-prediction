"""
Entry point for training churn prediction models
"""

import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.train import main

if __name__ == "__main__":
    main()

