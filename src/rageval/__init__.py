"""rageval: evaluate a RAG pipeline against a golden set and catch regressions between runs.

The evaluator talks to a pipeline through a small adapter (``rageval.adapters``), so it is
not tied to ``medrag``; ``medrag`` is simply the adapter that ships with this repository.
"""

__version__ = "0.1.0"
