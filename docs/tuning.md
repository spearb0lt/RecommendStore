# Tuning

<!-- Written on 2027-01-02 by `reco eval export-markdown tuning`. Do not edit by hand: regenerate it. -->

7 of 20 models had 10 trials on the validation period. The best trial is more than 5% above the default settings for 6 of them (rp3beta, copurchase, itemknn, als, category_popular, category_affinity).

*dataset 41a308703b3f*

## The search on the validation period

Each model is fitted on the training period with a set of settings and scored on the validation period; that is one trial. Trial 0 is always the default settings, the others are drawn at random from the model's search space with a fixed seed. The settings with the best validation NDCG@10 are kept. The test period plays no part in the choice.

The gain column is the best trial over the default settings. A small gain means the defaults were already on the plateau, not that the search failed.

**Validation NDCG@10: default settings and best trial**

|  | Default settings | Best trial |
|---|---:|---:|
| twotower | 0.0096 | 0.0097 |
| rp3beta | 0.0061 | 0.0084 |
| trending | 0.0081 | 0.0084 |
| bpr | 0.0078 | 0.0080 |
| copurchase | 0.0055 | 0.0078 |
| itemknn | 0.0051 | 0.0075 |
| ease | 0.0073 | 0.0073 |
| als | 0.0058 | 0.0061 |
| category_popular | 0.0043 | 0.0048 |
| category_affinity | 0.0005 | 0.0006 |

*Values: NDCG@10.*

| Model | Family | Trials | Default settings | Lowest trial | Best trial | Gain over default | Chosen trial | Search, minutes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| hstu | sequential | 1 of 1 | 0.0134 | 0.0134 | 0.0134 |  | 0 | 33.5 |
| sasrec | sequential | 1 of 1 | 0.0130 | 0.0130 | 0.0130 |  | 0 | 43.2 |
| sasrec_gbce | sequential | 1 of 1 | 0.0122 | 0.0122 | 0.0122 |  | 0 | 35.9 |
| sasrec_sampled | sequential | 1 of 1 | 0.0120 | 0.0120 | 0.0120 |  | 0 | 10.8 |
| gru4rec | sequential | 1 of 1 | 0.0114 | 0.0114 | 0.0114 |  | 0 | 32.5 |
| twotower | two-tower | 4 of 4 | 0.0096 | 0.0096 | 0.0097 | 1.0% | 3 | 16.5 |
| rp3beta | item-item | 10 of 10 | 0.0061 | 0.0019 | 0.0084 | 37.4% | 5 | 2.1 |
| trending | baseline | 10 of 10 | 0.0081 | 0.0078 | 0.0084 | 3.8% | 8 | 2.9 |
| multvae | latent | 1 of 1 | 0.0080 | 0.0080 | 0.0080 |  | 0 | 50.4 |
| bpr | latent | 4 of 4 | 0.0078 | 0.0077 | 0.0080 | 1.4% | 3 | 20.4 |
| copurchase | item-item | 10 of 10 | 0.0055 | 0.0045 | 0.0078 | 41.2% | 3 | 2.0 |
| itemknn | item-item | 10 of 10 | 0.0051 | 0.0040 | 0.0075 | 47.6% | 9 | 2.6 |
| ease | item-item | 10 of 10 | 0.0073 | 0.0069 | 0.0073 | 0.9% | 1 | 10.0 |
| semantic_ids | generative | 1 of 1 | 0.0073 | 0.0073 | 0.0073 |  | 0 | 64.8 |
| lightgcn | graph | 1 of 1 | 0.0069 | 0.0069 | 0.0069 |  | 0 | 56.6 |
| als | latent | 8 of 8 | 0.0058 | 0.0042 | 0.0061 | 5.6% | 5 | 11.0 |
| category_popular | baseline | 10 of 10 | 0.0043 | 0.0036 | 0.0048 | 11.7% | 1 | 1.6 |
| popular | baseline | 1 of 10 | 0.0030 | 0.0030 | 0.0030 |  | 0 | 0.3 |
| category_affinity | content | 10 of 10 | 0.0005 | 0.0005 | 0.0006 | 26.8% | 8 | 2.6 |
| random | baseline | 1 of 10 | 0.0001 | 0.0001 | 0.0001 |  | 0 | 0.1 |

*NDCG@10 on a fixed sample of validation users, full-catalog ranking. Chosen trial 0 means the default settings won. The search time is the sum of the trials; the final fits are not in it.*

> **Note.** A smaller budget: hstu (1 of 1), sasrec (1 of 1), sasrec_gbce (1 of 1), sasrec_sampled (1 of 1), gru4rec (1 of 1), twotower (4 of 4), multvae (1 of 1), bpr (4 of 4), semantic_ids (1 of 1), lightgcn (1 of 1), als (8 of 8). Nothing to search (no settings): popular, random. No trial record (a fixed grid or no search; the model card says which): image_emb (4 settings), text_emb (4 settings).

## The learned rankers

A ranker is searched on users held out from its own training lists, so its trial scores are NDCG@10 within the candidate lists and are not on the scale of the table above.

| Model | Trials | Default settings | Best trial | Gain over default | Chosen trial |
|---|---:|---:|---:|---:|---:|
| ltr | 6 | 0.250 | 0.250 | 0.1% | 5 |
| ltr_lite | 6 | 0.278 | 0.283 | 2.0% | 4 |
