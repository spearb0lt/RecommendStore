"""RecommendStore recommender library.

Subpackages
-----------
data         ingest, catalog build, splits
models       serving-side scorers (NumPy / ONNX only)
train        PyTorch training code (imported lazily; never on the serving path)
eval         offline metrics and the evaluator
serving      policy registry and the retrieve -> rank -> re-rank -> explore pipeline
"""

__version__ = "0.1.0"
