"""
conftest.py — pytest configuration and shared fixtures.
"""
from __future__ import annotations

import sys
import os

# Ensure the project root is importable when running tests from any working directory
sys.path.insert(0, os.path.dirname(__file__))
