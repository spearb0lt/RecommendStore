# Model cards

<!-- Written on 2027-01-02 by `reco eval export-markdown model_cards`. Do not edit by hand: regenerate it. -->

24 models, each with its data, settings, scores and known limits.

*dataset 41a308703b3f*

## All models

Every model is evaluated the same way: tuned on the validation period, refitted on train plus validation, and scored once on the test period through the same score() the store serves. The cards below are generated from the saved runs.

| Model | Family | Test NDCG@10 | Coverage@10 |
|---|---|---:|---:|
| ltr | ranker | 0.0159 [0.0152, 0.0166] | 23.5% |
| ltr_lite | ranker | 0.0134 [0.0128, 0.0141] | 21.1% |
| sasrec | sequential | 0.0127 [0.0121, 0.0133] | 17.6% |
| hstu | sequential | 0.0124 [0.0118, 0.0131] | 16.7% |
| sasrec_sampled | sequential | 0.0124 [0.0118, 0.0130] | 19.6% |
| sasrec_gbce | sequential | 0.0121 [0.0115, 0.0127] | 13.1% |
| gru4rec | sequential | 0.0112 [0.0106, 0.0118] | 10.0% |
| twotower | two-tower | 0.0104 [0.0098, 0.0109] | 13.1% |
| rp3beta | item-item | 0.0081 [0.0076, 0.0086] | 68.7% |
| multvae | latent | 0.0080 [0.0075, 0.0085] | 21.1% |
| bpr | latent | 0.0078 [0.0073, 0.0083] | 14.1% |
| copurchase | item-item | 0.0076 [0.0072, 0.0081] | 33.9% |
| ease | item-item | 0.0075 [0.0070, 0.0079] | 24.2% |
| trending | baseline | 0.0073 [0.0069, 0.0078] | 0.0% |
| lightgcn | graph | 0.0072 [0.0068, 0.0077] | 2.1% |
| semantic_ids | generative | 0.0072 [0.0068, 0.0077] | 3.8% |
| itemknn | item-item | 0.0065 [0.0061, 0.0070] | 69.5% |
| als | latent | 0.0062 [0.0058, 0.0066] | 6.7% |
| category_popular | baseline | 0.0055 [0.0051, 0.0060] | 0.2% |
| text_emb | content | 0.0043 [0.0040, 0.0047] | 68.2% |
| popular | baseline | 0.0040 [0.0036, 0.0044] | 0.0% |
| image_emb | content | 0.0036 [0.0032, 0.0039] | 63.8% |
| category_affinity | content | 0.0006 [0.0005, 0.0008] | 2.3% |
| random | baseline | 0.0001 [0.0001, 0.0001] | 100.0% |

## ltr

|  |  |
|---|---|
| Family | ranker |
| What it is | Boosted trees with a ranking objective over the merged candidates of the retrievers. |
| Reference | Burges, 2010 (LambdaMART); Ke et al., NeurIPS 2017 (LightGBM) |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 6 trial(s), selected by ndcg@10 on held-out validation users |
| Settings | sources=[14 entries], rounds=362 |
| Serving cost | The retrievers' lists, then one LightGBM prediction over a few hundred rows. |
| Artifact size | 1.3 MB |
| Scored on | 50,000 test users, 18,000 validation users |
| Run notes | LambdaMART over 14 retrievers; 6 tuning trial(s); candidates hold 21.9% of the label-period interactions |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0166 [0.0156, 0.0178] | 0.0159 [0.0152, 0.0166] |
| Recall@10 | 0.0266 [0.0251, 0.0284] | 0.0262 [0.0252, 0.0274] |
| HitRate@10 | 0.0516 [0.0489, 0.0546] | 0.0520 [0.0504, 0.0539] |
| Recall@50 | 0.0730 [0.0705, 0.0757] | 0.0730 [0.0712, 0.0750] |
| Coverage@10 | 0.185 | 0.235 |
| Novelty@10 | 9.372 [9.351, 9.390] | 9.190 [9.179, 9.203] |
| Diversity@10 | 0.665 [0.662, 0.668] | 0.690 [0.688, 0.692] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0193 [0.0180, 0.0206] | 15,616 |
| 5 to 19 items | 0.0145 [0.0137, 0.0154] | 30,752 |
| 20 or more | 0.0124 [0.0104, 0.0146] | 3,632 |

> **Note.** Use it for: The ranking stage of the main pipeline: it re-scores the merged candidates of all retrievers.

> **Caution.** Watch out for: It can only reorder what the retrievers found. Its validation row is scored on held-out users of the label period and is not comparable with the other models' validation rows.

## ltr_lite

|  |  |
|---|---|
| Family | ranker |
| What it is | Boosted trees with a ranking objective over the merged candidates of the retrievers. |
| Reference | Burges, 2010 (LambdaMART); Ke et al., NeurIPS 2017 (LightGBM) |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 6 trial(s), selected by ndcg@10 on held-out validation users |
| Settings | sources=[7 entries], rounds=112 |
| Serving cost | The retrievers' lists, then one LightGBM prediction over a few hundred rows. |
| Artifact size | 1.5 MB |
| Scored on | 50,000 test users, 18,000 validation users |
| Run notes | LambdaMART over 7 retrievers; 6 tuning trial(s); candidates hold 12.4% of the label-period interactions |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0159 [0.0147, 0.0170] | 0.0134 [0.0128, 0.0141] |
| Recall@10 | 0.0249 [0.0232, 0.0266] | 0.0216 [0.0207, 0.0227] |
| HitRate@10 | 0.0478 [0.0449, 0.0510] | 0.0443 [0.0425, 0.0460] |
| Recall@50 | 0.0628 [0.0602, 0.0656] | 0.0601 [0.0583, 0.0621] |
| Coverage@10 | 0.186 | 0.211 |
| Novelty@10 | 9.185 [9.171, 9.200] | 8.904 [8.895, 8.913] |
| Diversity@10 | 0.678 [0.675, 0.681] | 0.755 [0.753, 0.756] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0165 [0.0153, 0.0178] | 15,616 |
| 5 to 19 items | 0.0123 [0.0115, 0.0131] | 30,752 |
| 20 or more | 0.0098 [0.0082, 0.0119] | 3,632 |

> **Note.** Measured: test NDCG@10 0.0134 against 0.0159 for `ltr` (behind, the intervals do not overlap).

> **Note.** Use it for: The ranking stage of the compact pipeline, for a host that cannot hold the neural retrievers: it re-scores the candidates of seven classical retrievers and reads no text vectors.

> **Caution.** Watch out for: Its candidate lists come from the classical retrievers only; what that costs against the full ranker is the comparison in this card. Its validation row is scored on held-out users of the label period and is not comparable with the other models' validation rows.

## sasrec

|  |  |
|---|---|
| Family | sequential |
| What it is | Causal Transformer over the history, cross-entropy over the whole catalog. |
| Reference | Kang & McAuley, ICDM 2018; Klenitskiy & Vasilev, RecSys 2023 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 1 trial(s), selected by ndcg@10 on validation |
| Settings | d=96, n_layers=2, n_heads=2, ff_mult=2, dropout=0.2, max_len=50, loss=full_ce, n_neg=256, gbce_t=0.75, lr=0.001, weight_decay=0, batch_size=512, max_targets=4096, epochs=6 |
| Serving cost | One ONNX Runtime forward pass on CPU, then a matrix product. |
| Artifact size | 37.5 MB |
| Scored on | 50,000 test users, 50,000 validation users |
| Run notes | 1 tuning trial(s); 6 epochs chosen on validation; trained on cuda |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0131 [0.0124, 0.0137] | 0.0127 [0.0121, 0.0133] |
| Recall@10 | 0.0210 [0.0200, 0.0222] | 0.0207 [0.0197, 0.0218] |
| HitRate@10 | 0.0398 [0.0382, 0.0416] | 0.0416 [0.0400, 0.0433] |
| Recall@50 | 0.0586 [0.0570, 0.0604] | 0.0596 [0.0579, 0.0613] |
| Coverage@10 | 0.181 | 0.176 |
| Novelty@10 | 9.598 [9.586, 9.611] | 9.582 [9.569, 9.595] |
| Diversity@10 | 0.613 [0.611, 0.616] | 0.639 [0.637, 0.641] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0163 [0.0152, 0.0175] | 15,616 |
| 5 to 19 items | 0.0113 [0.0106, 0.0121] | 30,752 |
| 20 or more | 0.0087 [0.0071, 0.0102] | 3,632 |

> **Note.** Use it for: The main sequential retriever: next-item prediction with a causal Transformer.

> **Caution.** Watch out for: Cross-entropy over the whole catalog is the memory limit on a 4 GB GPU; cold items cannot be scored.

## hstu

|  |  |
|---|---|
| Family | sequential |
| What it is | HSTU layers (pointwise attention gated by the input, no softmax, no feed-forward) in place of SASRec's, with the same inputs and loss. |
| Reference | Zhai et al., ICML 2024 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 1 trial(s), selected by ndcg@10 on validation |
| Settings | d=96, n_layers=2, n_heads=2, dropout=0.2, max_len=50, loss=full_ce, n_neg=256, gbce_t=0.75, lr=0.001, weight_decay=0, batch_size=512, max_targets=4096, epochs=4 |
| Serving cost | One ONNX Runtime forward pass on CPU, then a matrix product. |
| Artifact size | 37.3 MB |
| Scored on | 50,000 test users, 50,000 validation users |
| Run notes | 1 tuning trial(s); 4 epochs chosen on validation; trained on cuda |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0133 [0.0127, 0.0140] | 0.0124 [0.0118, 0.0131] |
| Recall@10 | 0.0208 [0.0199, 0.0218] | 0.0196 [0.0186, 0.0207] |
| HitRate@10 | 0.0405 [0.0389, 0.0424] | 0.0405 [0.0389, 0.0425] |
| Recall@50 | 0.0577 [0.0562, 0.0594] | 0.0579 [0.0564, 0.0598] |
| Coverage@10 | 0.171 | 0.167 |
| Novelty@10 | 9.382 [9.370, 9.394] | 9.480 [9.468, 9.493] |
| Diversity@10 | 0.622 [0.619, 0.624] | 0.632 [0.629, 0.634] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0158 [0.0148, 0.0169] | 15,616 |
| 5 to 19 items | 0.0111 [0.0104, 0.0119] | 30,752 |
| 20 or more | 0.0093 [0.0077, 0.0110] | 3,632 |

> **Note.** Measured: test NDCG@10 0.0124 against 0.0127 for `sasrec` (the intervals overlap).

> **Note.** Use it for: The comparison with SASRec at equal size: the same inputs, loss and budget, HSTU layers.

> **Caution.** Watch out for: The layer only: no time-aware attention bias (histories here carry no timestamps), no action tokens and none of the paper's scale; it says nothing about HSTU at industrial size.

## sasrec_sampled

|  |  |
|---|---|
| Family | sequential |
| What it is | SASRec with a sampled softmax (uniform negatives shared by the batch). |
| Reference | Kang & McAuley, ICDM 2018 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 1 trial(s), selected by ndcg@10 on validation |
| Settings | d=96, n_layers=2, n_heads=2, ff_mult=2, dropout=0.2, max_len=50, loss=sampled_softmax, n_neg=2048, gbce_t=0.75, lr=0.001, weight_decay=0, batch_size=512, max_targets=16384, epochs=10 |
| Serving cost | One ONNX Runtime forward pass on CPU, then a matrix product. |
| Artifact size | 37.5 MB |
| Scored on | 50,000 test users, 50,000 validation users |
| Run notes | 1 tuning trial(s); 10 epochs chosen on validation; trained on cuda |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0122 [0.0116, 0.0128] | 0.0124 [0.0118, 0.0130] |
| Recall@10 | 0.0196 [0.0186, 0.0206] | 0.0198 [0.0190, 0.0208] |
| HitRate@10 | 0.0374 [0.0359, 0.0390] | 0.0400 [0.0384, 0.0419] |
| Recall@50 | 0.0555 [0.0541, 0.0572] | 0.0579 [0.0563, 0.0596] |
| Coverage@10 | 0.214 | 0.196 |
| Novelty@10 | 9.433 [9.421, 9.445] | 9.409 [9.397, 9.421] |
| Diversity@10 | 0.634 [0.632, 0.636] | 0.650 [0.648, 0.652] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0157 [0.0145, 0.0168] | 15,616 |
| 5 to 19 items | 0.0112 [0.0104, 0.0120] | 30,752 |
| 20 or more | 0.0079 [0.0065, 0.0095] | 3,632 |

> **Note.** Measured: test NDCG@10 0.0124 against 0.0127 for `sasrec` (the intervals overlap).

> **Note.** Use it for: SASRec with a sampled softmax, to show what sampling costs against the full softmax.

> **Caution.** Watch out for: Uniform negatives make the loss easy; what that costs against the full softmax is the comparison in this card. Its validation curve is noisy: with the same settings and seed, runs on two machines stopped at different epochs and ended on different scores, so one run of this model says less than one run of the others.

## sasrec_gbce

|  |  |
|---|---|
| Family | sequential |
| What it is | SASRec with generalised binary cross-entropy (gSASRec). |
| Reference | Petrov & Macdonald, RecSys 2023 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 1 trial(s), selected by ndcg@10 on validation |
| Settings | d=96, n_layers=2, n_heads=2, ff_mult=2, dropout=0.2, max_len=50, loss=gbce, n_neg=256, gbce_t=0.75, lr=0.001, weight_decay=0, batch_size=512, max_targets=8192, epochs=9 |
| Serving cost | One ONNX Runtime forward pass on CPU, then a matrix product. |
| Artifact size | 37.5 MB |
| Scored on | 50,000 test users, 50,000 validation users |
| Run notes | 1 tuning trial(s); 9 epochs chosen on validation; trained on cuda |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0123 [0.0116, 0.0130] | 0.0121 [0.0115, 0.0127] |
| Recall@10 | 0.0195 [0.0185, 0.0206] | 0.0195 [0.0185, 0.0206] |
| HitRate@10 | 0.0376 [0.0360, 0.0392] | 0.0394 [0.0375, 0.0412] |
| Recall@50 | 0.0555 [0.0539, 0.0573] | 0.0570 [0.0554, 0.0587] |
| Coverage@10 | 0.135 | 0.131 |
| Novelty@10 | 9.558 [9.547, 9.570] | 9.480 [9.469, 9.493] |
| Diversity@10 | 0.634 [0.632, 0.636] | 0.654 [0.652, 0.656] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0151 [0.0141, 0.0163] | 15,616 |
| 5 to 19 items | 0.0110 [0.0103, 0.0119] | 30,752 |
| 20 or more | 0.0083 [0.0066, 0.0099] | 3,632 |

> **Note.** Measured: test NDCG@10 0.0121 against 0.0127 for `sasrec` (the intervals overlap).

> **Note.** Use it for: SASRec with the gBCE loss of gSASRec, the calibrated alternative to sampled softmax.

> **Caution.** Watch out for: Converges slowly with many negatives; how it stands against full cross-entropy at this budget is the comparison in this card.

## gru4rec

|  |  |
|---|---|
| Family | sequential |
| What it is | GRU over the history, full cross-entropy. |
| Reference | Hidasi et al., ICLR 2016 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 1 trial(s), selected by ndcg@10 on validation |
| Settings | d=96, hidden=192, n_layers=1, dropout=0.2, max_len=50, loss=full_ce, n_neg=256, gbce_t=0.75, lr=0.001, weight_decay=0, batch_size=512, max_targets=4096, epochs=4 |
| Serving cost | One ONNX Runtime forward pass on CPU, then a matrix product. |
| Artifact size | 37.6 MB |
| Scored on | 50,000 test users, 50,000 validation users |
| Run notes | 1 tuning trial(s); 4 epochs chosen on validation; trained on cuda |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0114 [0.0108, 0.0121] | 0.0112 [0.0106, 0.0118] |
| Recall@10 | 0.0184 [0.0175, 0.0194] | 0.0177 [0.0168, 0.0186] |
| HitRate@10 | 0.0369 [0.0354, 0.0386] | 0.0366 [0.0349, 0.0382] |
| Recall@50 | 0.0516 [0.0501, 0.0533] | 0.0526 [0.0512, 0.0545] |
| Coverage@10 | 0.0937 | 0.0995 |
| Novelty@10 | 8.820 [8.809, 8.832] | 8.850 [8.839, 8.861] |
| Diversity@10 | 0.619 [0.616, 0.621] | 0.628 [0.626, 0.630] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0138 [0.0129, 0.0150] | 15,616 |
| 5 to 19 items | 0.0102 [0.0095, 0.0109] | 30,752 |
| 20 or more | 0.0082 [0.0067, 0.0100] | 3,632 |

**Checked against the official implementation (test)**

| Model | NDCG@10 | Recall@10 | Users |
|---|---:|---:|---:|
| This project's GRU4Rec (served) | 0.0112 [0.0106, 0.0118] | 0.0177 [0.0168, 0.0186] | 50,000 |
| Official GRU4Rec, settings retailrocket_bprmax_shared_best | 0.0102 [0.0097, 0.0109] | 0.0161 [0.0152, 0.0172] | 50,000 |

*Same interactions, same users, same evaluator. Result: the two are not separated (ratio 1.09; the intervals overlap). Official settings tried: retailrocket_bprmax_shared_best (validation NDCG@10 0.0107), rees46_xe_shared_best (validation NDCG@10 0.0097). The official parameter files were tuned on other datasets and the official tuning script was not run; this project's GRU4Rec had its own tuning budget (see its model card). Official code: https://github.com/hidasib/GRU4Rec_PyTorch_Official (not part of this repository).*

> **Note.** Measured: test NDCG@10 0.0112 against 0.0127 for `sasrec` (behind, the intervals do not overlap).

> **Note.** Use it for: A recurrent next-item model; a retriever for 'next you might need'.

> **Caution.** Watch out for: Trained here with full cross-entropy on whole histories, not with the sampled losses and session-parallel batches of the official code. Where the comparison with the official implementation has been run (`reco train check-gru4rec`) its table is in this card; without it, do not quote the row as GRU4Rec.

## twotower

|  |  |
|---|---|
| Family | two-tower |
| What it is | User and item towers, in-batch softmax with logQ correction, content features for cold items. |
| Reference | Yi et al., RecSys 2019 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 4 trial(s), selected by ndcg@10 on validation |
| Settings | d=96, id_dim=64, hidden=256, max_len=50, temperature=0.09483, id_dropout=0.2918, logq=True, use_text=True, lr=0.001324, weight_decay=1e-06, batch_size=4096, epochs=14 |
| Serving cost | One ONNX Runtime forward pass on CPU, then a matrix product. |
| Artifact size | 31.5 MB |
| Scored on | 50,000 test users, 50,000 validation users |
| Run notes | 4 tuning trial(s); 14 epochs chosen on validation; trained on cuda |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0095 [0.0090, 0.0101] | 0.0104 [0.0098, 0.0109] |
| Recall@10 | 0.0153 [0.0144, 0.0163] | 0.0170 [0.0161, 0.0179] |
| HitRate@10 | 0.0307 [0.0293, 0.0324] | 0.0340 [0.0324, 0.0357] |
| Recall@50 | 0.0457 [0.0442, 0.0474] | 0.0487 [0.0472, 0.0506] |
| Coverage@10 | 0.169 | 0.131 |
| Novelty@10 | 9.257 [9.244, 9.271] | 8.900 [8.889, 8.911] |
| Diversity@10 | 0.559 [0.556, 0.561] | 0.584 [0.581, 0.586] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0131 [0.0121, 0.0142] | 15,616 |
| 5 to 19 items | 0.0093 [0.0086, 0.0101] | 30,752 |
| 20 or more | 0.0074 [0.0059, 0.0088] | 3,632 |

> **Note.** New items (cold-start study, 20,000 users, 3,298 items with no sale before the test period): recall@10 0.0776 when only the new items are ranked, the highest of 25 models (a random order gives 0.0030). Of its own top 50 over the whole catalog, 1.4% are new items; they are 6.9% of the catalog.

> **Note.** Use it for: Retrieval with content features in the item tower, so new items get a usable vector.

> **Caution.** Watch out for: In-batch negatives need the logQ correction to avoid punishing popular items; the temperature matters a lot.

## rp3beta

|  |  |
|---|---|
| Family | item-item |
| What it is | Random walk with a popularity penalty. |
| Reference | Christoffel et al., RecSys 2015 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 10 trial(s), selected by ndcg@10 on validation |
| Settings | alpha=0.9567, beta=0.1405, topk=50, recency_decay=0.8166 |
| Serving cost | One sparse row lookup per history item, summed. |
| Artifact size | 12.1 MB |
| Scored on | 50,000 test users, 50,000 validation users |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0085 [0.0080, 0.0090] | 0.0081 [0.0076, 0.0086] |
| Recall@10 | 0.0130 [0.0123, 0.0139] | 0.0130 [0.0122, 0.0138] |
| HitRate@10 | 0.0254 [0.0241, 0.0268] | 0.0270 [0.0257, 0.0285] |
| Recall@50 | 0.0324 [0.0312, 0.0338] | 0.0331 [0.0316, 0.0344] |
| Coverage@10 | 0.678 | 0.687 |
| Novelty@10 | 10.178 [10.163, 10.196] | 9.942 [9.925, 9.958] |
| Diversity@10 | 0.687 [0.685, 0.689] | 0.677 [0.675, 0.679] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0104 [0.0094, 0.0115] | 15,616 |
| 5 to 19 items | 0.0073 [0.0067, 0.0080] | 30,752 |
| 20 or more | 0.0056 [0.0043, 0.0071] | 3,632 |

> **Note.** Measured: test NDCG@10 0.0081 against 0.0065 for `itemknn` (ahead, the intervals do not overlap); 0.0075 for `ease` (the intervals overlap); 0.0076 for `copurchase` (the intervals overlap); 0.0062 for `als` (ahead, the intervals do not overlap).

> **Note.** Use it for: An item-to-item retriever from random walks on the purchase graph; the backbone of the hybrid pipeline.

> **Caution.** Watch out for: Blind to cold items; the popularity penalty trades head accuracy for coverage.

## multvae

|  |  |
|---|---|
| Family | latent |
| What it is | Variational autoencoder over the user's item vector, multinomial likelihood. |
| Reference | Liang et al., WWW 2018 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 1 trial(s), selected by ndcg@10 on validation |
| Settings | hidden=600, latent=200, dropout=0.5, beta_cap=0.2, anneal_steps=20000, lr=0.001, weight_decay=0, batch_size=512, min_items=2, epochs=16 |
| Serving cost | One small matrix product against the item embeddings. |
| Artifact size | 232.0 MB |
| Scored on | 50,000 test users, 50,000 validation users |
| Run notes | 1 tuning trial(s); 16 epochs chosen on validation; trained on cuda |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0080 [0.0075, 0.0086] | 0.0080 [0.0075, 0.0085] |
| Recall@10 | 0.0131 [0.0123, 0.0141] | 0.0128 [0.0120, 0.0134] |
| HitRate@10 | 0.0263 [0.0248, 0.0277] | 0.0273 [0.0260, 0.0285] |
| Recall@50 | 0.0378 [0.0367, 0.0393] | 0.0379 [0.0365, 0.0392] |
| Coverage@10 | 0.198 | 0.211 |
| Novelty@10 | 8.364 [8.356, 8.375] | 8.389 [8.381, 8.398] |
| Diversity@10 | 0.671 [0.669, 0.673] | 0.670 [0.668, 0.672] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0112 [0.0103, 0.0121] | 15,616 |
| 5 to 19 items | 0.0068 [0.0062, 0.0074] | 30,752 |
| 20 or more | 0.0049 [0.0037, 0.0065] | 3,632 |

> **Note.** Measured: test NDCG@10 0.0080 against 0.0075 for `ease` (the intervals overlap).

> **Note.** Use it for: A non-linear autoencoder retriever served as one ONNX forward pass.

> **Caution.** Watch out for: Input and output layers grow with the catalog; cold items cannot be scored.

## bpr

|  |  |
|---|---|
| Family | latent |
| What it is | Pairwise ranking loss; the user is the mean of the history's item embeddings. |
| Reference | Rendle et al., UAI 2009 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 4 trial(s), selected by ndcg@10 on validation |
| Settings | d=96, n_neg=8, reg=2.67e-05, lr=0.002682, max_len=50, batch_size=4096, max_targets=32768, epochs=11 |
| Serving cost | One small matrix product against the item embeddings. |
| Artifact size | 18.6 MB |
| Scored on | 50,000 test users, 50,000 validation users |
| Run notes | 4 tuning trial(s); 11 epochs chosen on validation; trained on cuda |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0082 [0.0077, 0.0088] | 0.0078 [0.0073, 0.0083] |
| Recall@10 | 0.0129 [0.0122, 0.0138] | 0.0126 [0.0117, 0.0134] |
| HitRate@10 | 0.0267 [0.0252, 0.0282] | 0.0264 [0.0251, 0.0280] |
| Recall@50 | 0.0378 [0.0366, 0.0392] | 0.0374 [0.0361, 0.0391] |
| Coverage@10 | 0.138 | 0.141 |
| Novelty@10 | 8.761 [8.751, 8.773] | 8.729 [8.720, 8.740] |
| Diversity@10 | 0.571 [0.569, 0.573] | 0.565 [0.563, 0.568] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0095 [0.0085, 0.0105] | 15,616 |
| 5 to 19 items | 0.0073 [0.0066, 0.0079] | 30,752 |
| 20 or more | 0.0054 [0.0042, 0.0068] | 3,632 |

> **Note.** Measured: test NDCG@10 0.0078 against 0.0065 for `itemknn` (ahead, the intervals do not overlap); 0.0081 for `rp3beta` (the intervals overlap); 0.0076 for `copurchase` (the intervals overlap).

> **Note.** Use it for: A pairwise-ranking embedding retriever.

> **Caution.** Watch out for: A mean-pooled history loses the order of the purchases.

## copurchase

|  |  |
|---|---|
| Family | item-item |
| What it is | Same-basket lift / PMI. Complements. |
| Reference | Linden et al., 2003 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 10 trial(s), selected by ndcg@10 on validation |
| Settings | unit=user, min_support=5, alpha=0.7295, topk=50, recency_decay=0.8174 |
| Serving cost | One sparse row lookup per history item, summed. |
| Artifact size | 2.9 MB |
| Scored on | 50,000 test users, 50,000 validation users |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0079 [0.0075, 0.0084] | 0.0076 [0.0072, 0.0081] |
| Recall@10 | 0.0127 [0.0119, 0.0135] | 0.0121 [0.0113, 0.0130] |
| HitRate@10 | 0.0252 [0.0241, 0.0265] | 0.0260 [0.0246, 0.0274] |
| Recall@50 | 0.0315 [0.0302, 0.0327] | 0.0320 [0.0307, 0.0333] |
| Coverage@10 | 0.325 | 0.339 |
| Novelty@10 | 9.635 [9.625, 9.644] | 9.639 [9.629, 9.651] |
| Diversity@10 | 0.543 [0.541, 0.545] | 0.538 [0.536, 0.541] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0092 [0.0083, 0.0103] | 15,616 |
| 5 to 19 items | 0.0070 [0.0063, 0.0076] | 30,752 |
| 20 or more | 0.0068 [0.0053, 0.0084] | 3,632 |

> **Note.** Use it for: Complements: bundles, 'goes well with' and cart completion.

> **Caution.** Watch out for: Measures same-basket lift, not substitutability; sparse for items bought alone.

## ease

|  |  |
|---|---|
| Family | item-item |
| What it is | Closed-form linear item-item model on the head of the catalog. |
| Reference | Steck, WWW 2019 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 10 trial(s), selected by ndcg@10 on validation |
| Settings | l2=486.5, n_head=16000, topk=150, recency_decay=0.6164 |
| Serving cost | One sparse row lookup per history item, summed. |
| Artifact size | 12.9 MB |
| Scored on | 50,000 test users, 50,000 validation users |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0073 [0.0069, 0.0078] | 0.0075 [0.0070, 0.0079] |
| Recall@10 | 0.0117 [0.0109, 0.0125] | 0.0119 [0.0111, 0.0127] |
| HitRate@10 | 0.0237 [0.0224, 0.0250] | 0.0244 [0.0230, 0.0258] |
| Recall@50 | 0.0297 [0.0284, 0.0309] | 0.0307 [0.0293, 0.0320] |
| Coverage@10 | 0.246 | 0.242 |
| Novelty@10 | 9.117 [9.108, 9.125] | 9.046 [9.039, 9.054] |
| Diversity@10 | 0.627 [0.625, 0.629] | 0.627 [0.625, 0.629] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0089 [0.0080, 0.0099] | 15,616 |
| 5 to 19 items | 0.0070 [0.0064, 0.0076] | 30,752 |
| 20 or more | 0.0052 [0.0040, 0.0066] | 3,632 |

> **Note.** Use it for: A strong linear retriever with a closed-form fit.

> **Caution.** Watch out for: Fitted on the 16,000 most-interacted items only (memory), so its coverage is low and the tail is never recommended by it.

## trending

|  |  |
|---|---|
| Family | baseline |
| What it is | Time-decayed popularity. |
| Reference | Ji et al., SIGIR 2020 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 10 trial(s), selected by ndcg@10 on validation |
| Settings | half_life_days=99.6 |
| Serving cost | A stored score per item; no per-request computation. |
| Artifact size | 0.2 MB |
| Scored on | 50,000 test users, 50,000 validation users |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0086 [0.0080, 0.0091] | 0.0073 [0.0069, 0.0078] |
| Recall@10 | 0.0147 [0.0139, 0.0156] | 0.0132 [0.0124, 0.0140] |
| HitRate@10 | 0.0284 [0.0268, 0.0301] | 0.0263 [0.0249, 0.0276] |
| Recall@50 | 0.0372 [0.0361, 0.0387] | 0.0349 [0.0337, 0.0364] |
| Coverage@10 | 0.0003 | 0.0003 |
| Novelty@10 | 7.837 [7.837, 7.837] | 7.665 [7.664, 7.666] |
| Diversity@10 | 0.759 [0.759, 0.759] | 0.760 [0.759, 0.760] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0084 [0.0075, 0.0091] | 15,616 |
| 5 to 19 items | 0.0070 [0.0064, 0.0076] | 30,752 |
| 20 or more | 0.0057 [0.0044, 0.0073] | 3,632 |

> **Note.** Measured: test NDCG@10 0.0073 against 0.0040 for `popular` (ahead, the intervals do not overlap).

> **Note.** Use it for: The default fallback and the home page's trending rail.

> **Caution.** Watch out for: Follows demand shifts by construction, which is why it is strong on a temporal split; it is not personalised.

## lightgcn

|  |  |
|---|---|
| Family | graph |
| What it is | Embedding propagation on the user-item graph, without user-id embeddings. |
| Reference | He et al., SIGIR 2020 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 1 trial(s), selected by ndcg@10 on validation |
| Settings | d=96, n_hops=1, n_neg=8, reg=1e-05, lr=0.002, max_len=50, batch_size=4096, max_targets=32768, epochs=21 |
| Serving cost | One small matrix product against the item embeddings. |
| Artifact size | 18.6 MB |
| Scored on | 50,000 test users, 50,000 validation users |
| Run notes | 1 tuning trial(s); 21 epochs chosen on validation; trained on cuda |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0072 [0.0068, 0.0078] | 0.0072 [0.0068, 0.0077] |
| Recall@10 | 0.0118 [0.0110, 0.0126] | 0.0116 [0.0109, 0.0123] |
| HitRate@10 | 0.0242 [0.0228, 0.0257] | 0.0243 [0.0230, 0.0255] |
| Recall@50 | 0.0358 [0.0346, 0.0371] | 0.0338 [0.0326, 0.0353] |
| Coverage@10 | 0.0188 | 0.0211 |
| Novelty@10 | 7.705 [7.696, 7.716] | 7.708 [7.700, 7.718] |
| Diversity@10 | 0.687 [0.686, 0.689] | 0.652 [0.650, 0.654] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0094 [0.0086, 0.0104] | 15,616 |
| 5 to 19 items | 0.0065 [0.0058, 0.0070] | 30,752 |
| 20 or more | 0.0043 [0.0031, 0.0057] | 3,632 |

> **Note.** Measured: test NDCG@10 0.0072 against 0.0078 for `bpr` (the intervals overlap); 0.0062 for `als` (ahead, the intervals do not overlap).

> **Note.** Use it for: Graph-smoothed item embeddings that work for any history (no user-id embeddings).

> **Caution.** Watch out for: Propagation is expensive to train; whether it pays over plain embeddings is the comparison in this card.

## semantic_ids

|  |  |
|---|---|
| Family | generative |
| What it is | Generative retrieval: an encoder-decoder writes the next item's semantic ID (residual k-means codes of its text embedding), beam search over real items. |
| Reference | Rajput et al., NeurIPS 2023 (TIGER); residual k-means as in arXiv 2507.22224 (GRID) |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 1 trial(s), selected by ndcg@10 on validation |
| Settings | levels=3, codebook=256, kmeans_iters=25, d=128, n_heads=4, enc_layers=4, dec_layers=4, ff_mult=4, dropout=0.1, max_len=20, beam=100, val_beam=30, lr=0.001, weight_decay=0.01, batch_size=512, epoch_examples=2000000, epochs=7 |
| Serving cost | One ONNX Runtime encoder pass and four decoder passes of a beam search on CPU. |
| Artifact size | 9.0 MB |
| Scored on | 50,000 test users, 50,000 validation users |
| Run notes | 1 tuning trial(s); 7 epochs chosen on validation; trained on cuda |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0077 [0.0072, 0.0082] | 0.0072 [0.0068, 0.0077] |
| Recall@10 | 0.0126 [0.0119, 0.0134] | 0.0125 [0.0118, 0.0133] |
| HitRate@10 | 0.0254 [0.0241, 0.0268] | 0.0260 [0.0247, 0.0273] |
| Recall@50 | 0.0376 [0.0364, 0.0391] | 0.0358 [0.0346, 0.0373] |
| Coverage@10 | 0.0375 | 0.0379 |
| Novelty@10 | 8.407 [8.397, 8.419] | 8.466 [8.456, 8.476] |
| Diversity@10 | 0.639 [0.636, 0.641] | 0.600 [0.597, 0.602] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0085 [0.0077, 0.0093] | 15,616 |
| 5 to 19 items | 0.0068 [0.0062, 0.0073] | 30,752 |
| 20 or more | 0.0055 [0.0043, 0.0068] | 3,632 |

> **Note.** Measured: test NDCG@10 0.0072 against 0.0127 for `sasrec` (behind, the intervals do not overlap).

> **Note.** New items (cold-start study, 20,000 users, 3,298 items with no sale before the test period): recall@10 0.0706 when only the new items are ranked, place 2 of 25 models (`twotower` leads with 0.0776; a random order gives 0.0030). Of its own top 50 over the whole catalog, 0.0089% are new items; they are 6.9% of the catalog.

> **Note.** Use it for: Generative retrieval: a retriever that writes the next item's content codes, so an item nobody has bought can still be generated.

> **Caution.** Watch out for: Returns only the 100 items its beam search reached, so most of the catalog has no score; a search costs tens of milliseconds on a CPU against one for the other sequence models; one trial stopped on its time budget, so the row is a lower bound for a longer run. Ordering the new items when asked and offering one unasked are two things; both are in the new-items line of this card.

## itemknn

|  |  |
|---|---|
| Family | item-item |
| What it is | Cosine similarity between item interaction vectors. |
| Reference | Sarwar et al., WWW 2001 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 10 trial(s), selected by ndcg@10 on validation |
| Settings | shrink=45.8, weighting=none, topk=100, recency_decay=0.9989 |
| Serving cost | One sparse row lookup per history item, summed. |
| Artifact size | 19.1 MB |
| Scored on | 50,000 test users, 50,000 validation users |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0073 [0.0068, 0.0078] | 0.0065 [0.0061, 0.0070] |
| Recall@10 | 0.0115 [0.0108, 0.0123] | 0.0104 [0.0098, 0.0112] |
| HitRate@10 | 0.0223 [0.0211, 0.0235] | 0.0220 [0.0208, 0.0233] |
| Recall@50 | 0.0269 [0.0257, 0.0281] | 0.0276 [0.0265, 0.0289] |
| Coverage@10 | 0.697 | 0.695 |
| Novelty@10 | 11.330 [11.313, 11.346] | 11.118 [11.103, 11.134] |
| Diversity@10 | 0.595 [0.593, 0.598] | 0.588 [0.586, 0.590] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0082 [0.0074, 0.0091] | 15,616 |
| 5 to 19 items | 0.0058 [0.0053, 0.0063] | 30,752 |
| 20 or more | 0.0047 [0.0034, 0.0058] | 3,632 |

> **Note.** Use it for: A transparent item-to-item baseline and a retriever in the hybrid pipeline.

> **Caution.** Watch out for: Needs co-occurrence, so it is blind to cold items and weak for very short histories.

## als

|  |  |
|---|---|
| Family | latent |
| What it is | Implicit matrix factorisation with exact fold-in of new histories. |
| Reference | Hu et al., ICDM 2008; Rendle et al., 2021 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 10 trial(s), selected by ndcg@10 on validation |
| Settings | factors=96, regularization=0.003646, alpha=34.73, iterations=25 |
| Serving cost | One small matrix product against the item embeddings. |
| Artifact size | 18.4 MB |
| Scored on | 50,000 test users, 50,000 validation users |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0064 [0.0060, 0.0069] | 0.0062 [0.0058, 0.0066] |
| Recall@10 | 0.0101 [0.0094, 0.0109] | 0.0102 [0.0095, 0.0108] |
| HitRate@10 | 0.0211 [0.0198, 0.0222] | 0.0225 [0.0213, 0.0238] |
| Recall@50 | 0.0309 [0.0298, 0.0322] | 0.0304 [0.0293, 0.0315] |
| Coverage@10 | 0.0683 | 0.0674 |
| Novelty@10 | 8.943 [8.938, 8.948] | 8.843 [8.839, 8.848] |
| Diversity@10 | 0.588 [0.585, 0.590] | 0.598 [0.596, 0.600] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0077 [0.0069, 0.0086] | 15,616 |
| 5 to 19 items | 0.0056 [0.0050, 0.0062] | 30,752 |
| 20 or more | 0.0047 [0.0037, 0.0057] | 3,632 |

> **Note.** Use it for: A latent-factor retriever that adds candidates the item-to-item models miss.

> **Caution.** Watch out for: Popularity-heavy with these settings: it recommends a small part of the catalog (coverage in the table).

## category_popular

|  |  |
|---|---|
| Family | baseline |
| What it is | Popularity inside the categories the user already buys from. |
| Reference | n/a |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 10 trial(s), selected by ndcg@10 on validation |
| Settings | level=dept, global_mix=0.1349 |
| Serving cost | A stored score per item; no per-request computation. |
| Artifact size | 0.6 MB |
| Scored on | 50,000 test users, 50,000 validation users |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0050 [0.0046, 0.0055] | 0.0055 [0.0051, 0.0060] |
| Recall@10 | 0.0080 [0.0074, 0.0087] | 0.0085 [0.0078, 0.0092] |
| HitRate@10 | 0.0166 [0.0154, 0.0178] | 0.0179 [0.0167, 0.0190] |
| Recall@50 | 0.0283 [0.0272, 0.0295] | 0.0280 [0.0269, 0.0293] |
| Coverage@10 | 0.0022 | 0.0022 |
| Novelty@10 | 7.392 [7.386, 7.399] | 7.291 [7.285, 7.297] |
| Diversity@10 | 0.789 [0.788, 0.790] | 0.785 [0.784, 0.786] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0071 [0.0063, 0.0080] | 15,616 |
| 5 to 19 items | 0.0049 [0.0044, 0.0054] | 30,752 |
| 20 or more | 0.0038 [0.0028, 0.0052] | 3,632 |

> **Note.** Use it for: Cheap personalisation for short histories.

> **Caution.** Watch out for: Only as fine as the category tree; it cannot rank inside a category beyond popularity.

## text_emb

|  |  |
|---|---|
| Family | content |
| What it is | Nearest neighbours of sentence embeddings of the product text. |
| Reference | Reimers & Gurevych, EMNLP 2019 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 4 trial(s), selected by ndcg@10 on validation |
| Settings | recency_decay=0.8, l2_normalize=True |
| Serving cost | One small matrix product against the item embeddings. |
| Artifact size | 73.7 MB |
| Scored on | 50,000 test users, 50,000 validation users |
| Run notes | content only: no interaction data is used to build the item vectors |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0045 [0.0042, 0.0050] | 0.0043 [0.0040, 0.0047] |
| Recall@10 | 0.0075 [0.0069, 0.0082] | 0.0070 [0.0065, 0.0077] |
| HitRate@10 | 0.0140 [0.0132, 0.0151] | 0.0142 [0.0132, 0.0153] |
| Recall@50 | 0.0201 [0.0190, 0.0212] | 0.0201 [0.0192, 0.0213] |
| Coverage@10 | 0.706 | 0.682 |
| Novelty@10 | 13.343 [13.328, 13.359] | 13.036 [13.022, 13.048] |
| Diversity@10 | 0.338 [0.336, 0.341] | 0.351 [0.348, 0.353] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0059 [0.0052, 0.0067] | 15,616 |
| 5 to 19 items | 0.0038 [0.0034, 0.0043] | 30,752 |
| 20 or more | 0.0020 [0.0013, 0.0027] | 3,632 |

> **Note.** New items (cold-start study, 20,000 users, 3,298 items with no sale before the test period): recall@10 0.0528 when only the new items are ranked, place 4 of 25 models (`twotower` leads with 0.0776; a random order gives 0.0030). Of its own top 50 over the whole catalog, 8.1% are new items; they are 6.9% of the catalog.

> **Note.** Use it for: Content-only similarity: works for items with no interactions at all.

> **Caution.** Watch out for: Uses no behaviour, so it finds look-alikes, not what people actually buy next.

## popular

|  |  |
|---|---|
| Family | baseline |
| What it is | Most interactions in the training period. |
| Reference | Ji et al., SIGIR 2020 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 1 trial(s), selected by ndcg@10 on validation |
| Settings | none |
| Serving cost | A stored score per item; no per-request computation. |
| Artifact size | 0.2 MB |
| Scored on | 50,000 test users, 50,000 validation users |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0032 [0.0029, 0.0035] | 0.0040 [0.0036, 0.0044] |
| Recall@10 | 0.0060 [0.0055, 0.0066] | 0.0059 [0.0053, 0.0065] |
| HitRate@10 | 0.0128 [0.0119, 0.0138] | 0.0124 [0.0113, 0.0134] |
| Recall@50 | 0.0195 [0.0186, 0.0205] | 0.0226 [0.0215, 0.0236] |
| Coverage@10 | 0.0003 | 0.0003 |
| Novelty@10 | 6.579 [6.579, 6.580] | 6.533 [6.533, 6.534] |
| Diversity@10 | 0.867 [0.867, 0.867] | 0.867 [0.867, 0.867] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0049 [0.0042, 0.0057] | 15,616 |
| 5 to 19 items | 0.0037 [0.0031, 0.0041] | 30,752 |
| 20 or more | 0.0032 [0.0022, 0.0047] | 3,632 |

> **Note.** Use it for: A fallback when nothing is known about the shopper.

> **Caution.** Watch out for: The same list for everyone; it concentrates exposure on a few items and never shows the tail.

## image_emb

|  |  |
|---|---|
| Family | content |
| What it is | Nearest neighbours of CLIP embeddings of the main product image. |
| Reference | Radford et al., ICML 2021 |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 4 trial(s), selected by ndcg@10 on validation |
| Settings | recency_decay=0.6, l2_normalize=True |
| Serving cost | One small matrix product against the item embeddings. |
| Artifact size | 98.3 MB |
| Scored on | 50,000 test users, 50,000 validation users |
| Run notes | content only: no interaction data is used to build the item vectors |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0032 [0.0029, 0.0035] | 0.0036 [0.0032, 0.0039] |
| Recall@10 | 0.0052 [0.0047, 0.0057] | 0.0056 [0.0051, 0.0061] |
| HitRate@10 | 0.0099 [0.0091, 0.0106] | 0.0115 [0.0107, 0.0123] |
| Recall@50 | 0.0147 [0.0138, 0.0156] | 0.0151 [0.0142, 0.0160] |
| Coverage@10 | 0.661 | 0.638 |
| Novelty@10 | 13.541 [13.528, 13.556] | 13.187 [13.174, 13.201] |
| Diversity@10 | 0.441 [0.438, 0.444] | 0.446 [0.443, 0.449] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0045 [0.0039, 0.0052] | 15,616 |
| 5 to 19 items | 0.0032 [0.0028, 0.0037] | 30,752 |
| 20 or more | 0.0026 [0.0018, 0.0034] | 3,632 |

> **Note.** New items (cold-start study, 20,000 users, 3,298 items with no sale before the test period): recall@10 0.0360 when only the new items are ranked, place 5 of 25 models (`twotower` leads with 0.0776; a random order gives 0.0030). Of its own top 50 over the whole catalog, 9.9% are new items; they are 6.9% of the catalog.

> **Note.** Use it for: Visual similarity for 'similar items', and a cold-start signal.

> **Caution.** Watch out for: Looks, not function: visually similar items can be unrelated products.

## category_affinity

|  |  |
|---|---|
| Family | content |
| What it is | Category match with the history, ignoring popularity. Ranks cold-start items. |
| Reference | n/a |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 10 trial(s), selected by ndcg@10 on validation |
| Settings | dept_weight=0.7297, recency_decay=0.6703 |
| Serving cost | One small matrix product against the item embeddings. |
| Artifact size | 0.4 MB |
| Scored on | 50,000 test users, 50,000 validation users |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0006 [0.0005, 0.0008] | 0.0006 [0.0005, 0.0008] |
| Recall@10 | 0.0013 [0.0011, 0.0016] | 0.0013 [0.0010, 0.0015] |
| HitRate@10 | 0.0026 [0.0022, 0.0031] | 0.0024 [0.0021, 0.0028] |
| Recall@50 | 0.0066 [0.0061, 0.0072] | 0.0072 [0.0066, 0.0079] |
| Coverage@10 | 0.0233 | 0.0234 |
| Novelty@10 | 14.140 [14.130, 14.149] | 13.756 [13.747, 13.765] |
| Diversity@10 | 0.0011 [0.0008, 0.0013] | 0.0009 [0.0008, 0.0011] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0009 [0.0007, 0.0012] | 15,616 |
| 5 to 19 items | 0.0005 [0.0004, 0.0006] | 30,752 |
| 20 or more | 0.0007 [0.0003, 0.0013] | 3,632 |

> **Note.** New items (cold-start study, 20,000 users, 3,298 items with no sale before the test period): recall@10 0.0183 when only the new items are ranked, place 6 of 25 models (`twotower` leads with 0.0776; a random order gives 0.0030). Of its own top 50 over the whole catalog, 8.4% are new items; they are 6.9% of the catalog.

> **Note.** Use it for: The new-and-noteworthy rail: it can rank items nobody has bought yet.

> **Caution.** Watch out for: Ignores popularity on purpose, so its accuracy on the standard metrics is low. Its scores tie by the thousand inside a category; the evaluator orders ties by a fixed key that is unrelated to popularity, so this row measures the category match alone, and the low coverage is that fixed key choosing the same items for everyone (the store samples among them instead).

## random

|  |  |
|---|---|
| Family | baseline |
| What it is | Uniform random ranking. The floor, and the off-policy reference. |
| Reference | n/a |
| Trained on | amazon_reviews, train + validation periods (the test row) |
| Tuning | 1 trial(s), selected by ndcg@10 on validation |
| Settings | seed=0 |
| Serving cost | A stored score per item; no per-request computation. |
| Artifact size | 0.0 MB |
| Scored on | 50,000 test users, 50,000 validation users |

| Metric | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0001 [0.0000, 0.0001] | 0.0001 [0.0001, 0.0001] |
| Recall@10 | 0.0001 [0.0000, 0.0002] | 0.0002 [0.0001, 0.0003] |
| HitRate@10 | 0.0003 [0.0001, 0.0004] | 0.0005 [0.0003, 0.0007] |
| Recall@50 | 0.0009 [0.0007, 0.0012] | 0.0011 [0.0008, 0.0013] |
| Coverage@10 | 1.000 | 1.000 |
| Novelty@10 | 14.621 [14.614, 14.629] | 14.295 [14.288, 14.302] |
| Diversity@10 | 0.961 [0.961, 0.962] | 0.961 [0.961, 0.962] |

*Full-catalog ranking, seen items excluded. Brackets are 95% bootstrap intervals over users.*

**By history length (test)**

| History | NDCG@10 | Users |
|---|---:|---:|
| 1 to 4 items | 0.0002 [0.0001, 0.0003] | 15,616 |
| 5 to 19 items | 0.0001 [0.0000, 0.0001] | 30,752 |
| 20 or more | 0.0002 [0.0000, 0.0004] | 3,632 |

> **Note.** Use it for: The floor for every metric, and a logging policy with full support for off-policy evaluation.

> **Caution.** Watch out for: Not a recommender. Its accuracy is the chance level of the catalog.
