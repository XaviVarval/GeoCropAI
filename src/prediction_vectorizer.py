"""Historical compatibility shim for archived PredictionVectorizer V1.

PredictionVectorizer V1 was archived to
``legacy/vectorization/prediction_vectorizer_v1.py`` during Sprint 5 closure.
This module aliases the archived implementation so historical characterization
tests and manual audits can keep patching the old import path.

The active operational runtime does not import or instantiate this module.
"""

from __future__ import annotations

import sys

from legacy.vectorization import prediction_vectorizer_v1 as _legacy_v1

sys.modules[__name__] = _legacy_v1
