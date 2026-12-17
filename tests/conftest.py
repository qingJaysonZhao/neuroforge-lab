# tests/conftest.py
# Make repo-root modules (tufe, tufe_validation) importable when pytest is
# invoked from the repository root.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
