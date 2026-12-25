"""PyTorch training code.

Nothing here is imported by the serving path. Every trainer ends by exporting plain arrays or an
ONNX file that a class in `reco.models` loads, and by checking that the exported model returns the
same scores as the PyTorch one.
"""
