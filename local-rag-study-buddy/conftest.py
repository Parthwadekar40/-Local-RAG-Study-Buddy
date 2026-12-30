"""Pytest bootstrap: make the project root importable so ``src`` resolves.

Lets the test suite use ``from src.ingest import chunk_text`` even when pytest
is launched from the project root without an editable install.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
