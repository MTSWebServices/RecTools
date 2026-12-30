# KION benchmark

> **Smoke run on 20000 sampled users (`--max-users 20000 --seed 42`), not a full benchmark result.**
> Full benchmark: `python -m benchmark.semantic_ids_benchmark`

- **Date:** 2026-12-09 20:20
- **rectools:** 0.19.0, **torch:** 2.10.0+cu128
- **Device:** NVIDIA GeForce RTX 4080 SUPER
- **Seed:** 42
- **Code:** commit `cff8f80` of #338, before the benchmark was moved from `kion_benchmark.py` to `semantic_ids_benchmark.py`.
  Models, their parameters, features and the split are the same.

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
| sasrec_ids | 0.09657 | 0.1892 | 0.04935 | 3.898 | 1.593e-05 | 0.009233 | 9.369 | 0.1311 | 2203 | 2199 |
| sasrec_ids_genres | 0.1035 | 0.1997 | 0.05321 | 4.489 | 8.163e-05 | 0.05842 | 9.382 | 0.1216 | 2203 | 2199 |
| sasrec_ids_sid_prefix | 0.1001 | 0.216 | 0.05266 | 5.174 | 0.000158 | 0.06988 | 9.452 | 0.1229 | 2203 | 2199 |
| sasrec_ids_sid_unigram | 0.1017 | 0.2072 | 0.05338 | 4.551 | 9.643e-05 | 0.04187 | 9.369 | 0.2158 | 2203 | 2199 |
| sasrec_sid_prefix | 0.07491 | 0.1818 | 0.04205 | 6.385 | 0.0001234 | 0.05922 | 9.661 | 0.116 | 2203 | 2199 |

## Hyperparameters

| Model | Params |
|---|---|
| popular | `{}` |
| sasrec_ids | `{'loss': 'softmax', 'item_net_block_types': 'IdEmbeddingsItemNet', 'deterministic': True, 'epochs': 3}` |
| sasrec_ids_genres | `{'loss': 'softmax', 'item_net_block_types': 'IdEmbeddingsItemNet, CatFeaturesItemNet', 'deterministic': True, 'epochs': 3, 'features': 'genre'}` |
| sasrec_ids_sid_prefix | `{'loss': 'softmax', 'item_net_block_types': 'IdEmbeddingsItemNet, CatFeaturesItemNet', 'deterministic': True, 'epochs': 3, 'features': 'sid_prefix'}` |
| sasrec_ids_sid_unigram | `{'loss': 'softmax', 'item_net_block_types': 'IdEmbeddingsItemNet, CatFeaturesItemNet', 'deterministic': True, 'epochs': 3, 'features': 'sid_unigram'}` |
| sasrec_sid_prefix | `{'loss': 'softmax', 'item_net_block_types': 'CatFeaturesItemNet', 'deterministic': True, 'epochs': 3, 'features': 'sid_prefix'}` |

## Semantic IDs

Item text `title. genres. keywords. description` (empty fields skipped) is encoded by `Qwen/Qwen3-Embedding-0.6B` (revision `97b0c614`, `normalize_embeddings=True`).
`ResidualKMeansQuantizer({'n_levels': 3, 'codebook_size': 256, 'random_state': 42})` is fitted on 6282 train items.
Features: `prefix` - code prefixes of levels `1..l`, `unigram` - code of level `l`.

Share of items whose full code collides with another item: 0.2549
