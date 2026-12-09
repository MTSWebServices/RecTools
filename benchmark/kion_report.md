# KION benchmark

> **Smoke run on 20000 sampled users (`--max-users 20000 --seed 42`), not a full benchmark result.**
> Full benchmark: `python benchmark/kion_benchmark.py --tune --with-text-embeddings --models popular ease als sasrec_ids lightgcn_0 lightgcn_1 lightgcn_2 lightgcn_3 sasrec_ids_genres sasrec_ids_sid_prefix sasrec_ids_sid_unigram sasrec_sid_prefix`

- **Date:** 2026-12-09 20:20
- **rectools:** 0.19.0, **torch:** 2.10.0+cu128
- **Device:** NVIDIA GeForce RTX 4080 SUPER
- **Seed:** 42

Dataset: MTS KION (`data_original.zip`, commit `f69775be`), implicit feedback (`weight = 1`).
Split: `TimeRangeSplitter("7D", n_splits=1)`, test is `[test_start, test_end)`,
cold users, cold items and already seen pairs are removed from test.
Every user from filtered test is a target user, users without recommendations get zero metrics.
`NDCG` uses `divide_by_achievable=False` (library default). Recommendations: `k=10`, `filter_viewed=True`.

## Split

|  | Value |
|---|---|
| test_start | 2021-08-16 00:00:00 |
| test_end | 2021-08-23 00:00:00 |
| train_interactions | 104483 |
| train_users | 18819 |
| train_items | 6282 |
| test_interactions | 5872 |
| test_users_before_filtering | 3425 |
| cold_test_users | 1181 |
| test_users | 2203 |

## Results (test week)

| model | MAP@10 | Recall@10 | NDCG@10 | MeanInvUserFreq@10 | Serendipity@10 | CatalogCoverage@10 | fit_time_s | reco_time_s | target_users | users_with_reco |
|---|---|---|---|---|---|---|---|---|---|---|
| popular | 0.08752 | 0.1768 | 0.04554 | 3.724 | 5.398e-06 | 0.004616 | 0.001891 | 0.01326 | 2203 | 2203 |
| ease | 0.07057 | 0.1608 | 0.03922 | 5.383 | 0.0001066 | 0.1492 | 1.04 | 0.07522 | 2203 | 2203 |
| als | 0.01933 | 0.05159 | 0.0138 | 7.048 | 0.00014 | 0.06033 | 0.09893 | 0.01849 | 2203 | 2203 |
| sasrec_ids | 0.09657 | 0.1892 | 0.04935 | 3.898 | 1.593e-05 | 0.009233 | 9.369 | 0.1311 | 2203 | 2199 |
| lightgcn_0 | 0.06143 | 0.1393 | 0.03395 | 4.906 | 3.13e-05 | 0.1062 | 1.434 | 0.01909 | 2203 | 2203 |
| lightgcn_1 | 0.08843 | 0.1803 | 0.04568 | 3.966 | 1.26e-05 | 0.04903 | 1.522 | 0.01817 | 2203 | 2203 |
| lightgcn_2 | 0.08671 | 0.1729 | 0.04485 | 3.879 | 7.284e-06 | 0.03343 | 1.558 | 0.01846 | 2203 | 2203 |
| lightgcn_3 | 0.08522 | 0.1693 | 0.04409 | 3.844 | 6.669e-06 | 0.02451 | 1.521 | 0.01886 | 2203 | 2203 |
| sasrec_ids_genres | 0.1035 | 0.1997 | 0.05321 | 4.489 | 8.163e-05 | 0.05842 | 9.382 | 0.1216 | 2203 | 2199 |
| sasrec_ids_sid_prefix | 0.1001 | 0.216 | 0.05266 | 5.174 | 0.000158 | 0.06988 | 9.452 | 0.1229 | 2203 | 2199 |
| sasrec_ids_sid_unigram | 0.1017 | 0.2072 | 0.05338 | 4.551 | 9.643e-05 | 0.04187 | 9.369 | 0.2158 | 2203 | 2199 |
| sasrec_sid_prefix | 0.07491 | 0.1818 | 0.04205 | 6.385 | 0.0001234 | 0.05922 | 9.661 | 0.116 | 2203 | 2199 |

## Hyperparameters

| Model | Params |
|---|---|
| popular | `{}` |
| ease | `{'regularization': 500}` |
| als | `{'factors': 64, 'iterations': 10, 'random_state': 42}` |
| sasrec_ids | `{'loss': 'softmax', 'item_net_block_types': 'IdEmbeddingsItemNet', 'deterministic': True, 'epochs': 3}` |
| lightgcn_0 | `{'n_factors': 64, 'lr': 0.001, 'regularization': 0.0001, 'epochs': 40, 'batch_size': 8192, 'n_layers': 0}` |
| lightgcn_1 | `{'n_factors': 64, 'lr': 0.001, 'regularization': 0.0001, 'epochs': 40, 'batch_size': 8192, 'n_layers': 1}` |
| lightgcn_2 | `{'n_factors': 64, 'lr': 0.001, 'regularization': 0.0001, 'epochs': 40, 'batch_size': 8192, 'n_layers': 2}` |
| lightgcn_3 | `{'n_factors': 64, 'lr': 0.001, 'regularization': 0.0001, 'epochs': 40, 'batch_size': 8192, 'n_layers': 3}` |
| sasrec_ids_genres | `{'loss': 'softmax', 'item_net_block_types': 'IdEmbeddingsItemNet, CatFeaturesItemNet', 'deterministic': True, 'epochs': 3, 'features': 'genre'}` |
| sasrec_ids_sid_prefix | `{'loss': 'softmax', 'item_net_block_types': 'IdEmbeddingsItemNet, CatFeaturesItemNet', 'deterministic': True, 'epochs': 3, 'features': 'sid_prefix'}` |
| sasrec_ids_sid_unigram | `{'loss': 'softmax', 'item_net_block_types': 'IdEmbeddingsItemNet, CatFeaturesItemNet', 'deterministic': True, 'epochs': 3, 'features': 'sid_unigram'}` |
| sasrec_sid_prefix | `{'loss': 'softmax', 'item_net_block_types': 'CatFeaturesItemNet', 'deterministic': True, 'epochs': 3, 'features': 'sid_prefix'}` |

## LightGCN tuning (validation week)

Grid over `epochs` and `batch_size` for `n_layers=3`, the best by MAP@10 is used for all `n_layers`.
Validation: the same split applied to train, {'test_start': Timestamp('2021-08-09 00:00:00'), 'test_end': Timestamp('2021-08-16 00:00:00'), 'train_interactions': 96193, 'train_users': 17763, 'train_items': 6116, 'test_interactions': 5691, 'test_users_before_filtering': 3309, 'cold_test_users': 1056, 'test_users': 2164}.

| epochs | batch_size | MAP@10 | Recall@10 | NDCG@10 | fit_time_s |
|---|---|---|---|---|---|
| 10 | 8192 | 0.08505 | 0.1812 | 0.04235 | 0.5856 |
| 10 | 32768 | 0.08349 | 0.1837 | 0.04184 | 0.2614 |
| 20 | 8192 | 0.08528 | 0.1807 | 0.04219 | 0.8533 |
| 20 | 32768 | 0.08434 | 0.1812 | 0.042 | 0.4327 |
| 40 | 8192 | 0.08534 | 0.1808 | 0.04236 | 1.441 |
| 40 | 32768 | 0.08478 | 0.181 | 0.04217 | 0.8518 |

Popular on the same validation week: MAP@10 = 0.08428.

Selected: `{'epochs': 40, 'batch_size': 8192}`

## Semantic IDs

Item text `title. genres. keywords. description` (empty fields skipped) is encoded by `Qwen/Qwen3-Embedding-0.6B` (revision `97b0c614`, `normalize_embeddings=True`).
`ResidualKMeansQuantizer({'n_levels': 3, 'codebook_size': 256, 'random_state': 42})` is fitted on 6282 train items: `n_levels=3`, `codebook_size=256`.
Features: `prefix` - code prefixes of levels `1..l`, `unigram` - code of level `l`.

Share of items whose full code collides with another item: 0.2549
