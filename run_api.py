"""
Entry point for starting the churn prediction API
"""

import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from api.app import app

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)

