"""The ranking stage: candidate merging, features, and the learned ranker.

    retrievers  ->  merge  ->  ranker  ->  re-rankers  ->  exploration  ->  slate

`candidates` holds the rules shared by the serving engine and the offline path, `features` builds the
feature rows, and `ltr` is the LightGBM ranker. Training lives in `reco.rank.train`. Nothing here
imports PyTorch.
"""
