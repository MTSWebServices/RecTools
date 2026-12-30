# KION benchmark

- **Date:** 2026-12-15 15:49
- **rectools:** 0.19.0, **torch:** 2.10.0+cu128
- **Device:** NVIDIA GeForce RTX 4080 SUPER
- **Seed:** 42
- **Code:** commit `7041b65`. Later the sampling of negatives was changed to a direct one with the same distribution
  and the ablation was switched to `fit_partial`. Random numbers are used in a different order there,
  so a new run gives slightly different LightGCN metrics.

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
| train_interactions | 5051815 |
| train_users | 906071 |
| train_items | 15577 |
| test_interactions | 298878 |
| test_users_before_filtering | 167348 |
| cold_test_users | 56108 |
| test_users | 110076 |

## Results (test week)

| model | MAP@10 | Recall@10 | NDCG@10 | MeanInvUserFreq@10 | Serendipity@10 | CatalogCoverage@10 | fit_time_s | reco_time_s | target_users | users_with_reco |
|---|---|---|---|---|---|---|---|---|---|---|
| popular | 0.08011 | 0.1661 | 0.04161 | 3.716 | 2.19e-06 | 0.002375 | 0.2213 | 0.6085 | 110076 | 110076 |
| ease | 0.03732 | 0.1056 | 0.02397 | 7.602 | 0.000261 | 0.3605 | 15.08 | 48.67 | 110076 | 110076 |
| als | 0.02006 | 0.04956 | 0.01461 | 7.138 | 8.617e-05 | 0.02754 | 3.758 | 0.6247 | 110076 | 110076 |
| sasrec_ids | 0.09381 | 0.1953 | 0.0492 | 4.441 | 4.908e-05 | 0.02998 | 824.9 | 6.839 | 110076 | 110076 |
| lightgcn_0 | 0.06456 | 0.1522 | 0.03645 | 4.876 | 4.799e-05 | 0.2181 | 35 | 0.6011 | 110076 | 110076 |
| lightgcn_1 | 0.08518 | 0.1781 | 0.04553 | 4.599 | 4.609e-05 | 0.0988 | 85.7 | 0.5961 | 110076 | 110076 |
| lightgcn_2 | 0.0898 | 0.1838 | 0.04702 | 4.275 | 2.126e-05 | 0.04064 | 17.71 | 0.586 | 110076 | 110076 |
| lightgcn_3 | 0.08831 | 0.1781 | 0.04571 | 4.111 | 1.604e-05 | 0.02369 | 21.24 | 0.5886 | 110076 | 110076 |

## LightGCN with default parameters (smoke run)

`lightgcn_default` was added after the full run and has not been trained on full KION: it needs 49340 training steps
there (2467 per epoch) against 465 for `lightgcn_2`. The table is a smoke run on 20000 sampled users, CPU:
`python benchmark/kion_benchmark.py --device cpu --max-users 20000 --models popular lightgcn_default lightgcn_2`.
It must not be compared with the full KION results above. `lightgcn_2` is trained for 20 epochs here,
because the best epoch is selected only with `--tune`.

| model | MAP@10 | Recall@10 | NDCG@10 | CatalogCoverage@10 | fit_time_s |
|---|---|---|---|---|---|
| popular | 0.08752 | 0.1768 | 0.04554 | 0.004616 | 0.002648 |
| lightgcn_default | 0.08831 | 0.1754 | 0.04537 | 0.02786 | 35.32 |
| lightgcn_2 | 0.09223 | 0.185 | 0.04736 | 0.04139 | 2.253 |

Default params: `{'n_factors': 64, 'lr': 0.001, 'regularization': 0.0001, 'epochs': 20, 'batch_size': 2048, 'n_layers': 3}`.

## Hyperparameters

| Model | Params |
|---|---|
| popular | `{}` |
| ease | `{'regularization': 500}` |
| als | `{'factors': 64, 'iterations': 10, 'random_state': 42}` |
| sasrec_ids | `{'loss': 'softmax', 'item_net_block_types': 'IdEmbeddingsItemNet', 'deterministic': True, 'epochs': 3}` |
| lightgcn_0 | `{'n_factors': 64, 'lr': 0.01, 'regularization': 0.03, 'epochs': 11, 'batch_size': 32768, 'n_layers': 0}` |
| lightgcn_1 | `{'n_factors': 64, 'lr': 0.01, 'regularization': 0.03, 'epochs': 19, 'batch_size': 32768, 'n_layers': 1}` |
| lightgcn_2 | `{'n_factors': 64, 'lr': 0.01, 'regularization': 0.03, 'epochs': 3, 'batch_size': 32768, 'n_layers': 2}` |
| lightgcn_3 | `{'n_factors': 64, 'lr': 0.01, 'regularization': 0.03, 'epochs': 3, 'batch_size': 32768, 'n_layers': 3}` |

## LightGCN ablation (validation week)

Base config `{'n_factors': 64, 'lr': 0.01, 'regularization': 0.03, 'batch_size': 32768, 'n_layers': 2}`, every other row changes one parameter. Each variant is trained for 20 epochs and evaluated after every epoch, metrics are shown for the best epoch by MAP@10.
Validation: the same split applied to train, {'test_start': Timestamp('2021-08-09 00:00:00'), 'test_end': Timestamp('2021-08-16 00:00:00'), 'train_interactions': 4649162, 'train_users': 850489, 'train_items': 15415, 'test_interactions': 279422, 'test_users_before_filtering': 160794, 'cold_test_users': 55582, 'test_users': 103511}.

| changed | n_layers | n_factors | lr | regularization | batch_size | best_epoch | MAP@10 | Recall@10 | NDCG@10 | CatalogCoverage@10 | MAP@10_last |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 2 | 64 | 0.01 | 0.03 | 32768 | 3 | 0.09296 | 0.1874 | 0.04762 | 0.03886 | 0.09239 |
| n_layers=0 | 0 | 64 | 0.01 | 0.03 | 32768 | 11 | 0.07568 | 0.175 | 0.04118 | 0.2163 | 0.06482 |
| n_layers=1 | 1 | 64 | 0.01 | 0.03 | 32768 | 19 | 0.08907 | 0.1829 | 0.04618 | 0.09951 | 0.08906 |
| n_layers=3 | 3 | 64 | 0.01 | 0.03 | 32768 | 3 | 0.09186 | 0.1822 | 0.04659 | 0.02245 | 0.09103 |
| n_layers=4 | 4 | 64 | 0.01 | 0.03 | 32768 | 18 | 0.091 | 0.1821 | 0.04627 | 0.03036 | 0.09079 |
| n_factors=32 | 2 | 32 | 0.01 | 0.03 | 32768 | 6 | 0.09221 | 0.1867 | 0.04727 | 0.04158 | 0.09167 |
| n_factors=128 | 2 | 128 | 0.01 | 0.03 | 32768 | 4 | 0.0934 | 0.1898 | 0.04798 | 0.05488 | 0.09243 |
| regularization=0.0001 | 2 | 64 | 0.01 | 0.0001 | 32768 | 1 | 0.08661 | 0.1764 | 0.04431 | 0.036 | 0.06773 |
| regularization=0.01 | 2 | 64 | 0.01 | 0.01 | 32768 | 20 | 0.09007 | 0.1858 | 0.04736 | 0.09945 | 0.09007 |
| regularization=0.1 | 2 | 64 | 0.01 | 0.1 | 32768 | 18 | 0.08957 | 0.1788 | 0.04531 | 0.03386 | 0.08907 |
| lr=0.001 | 2 | 64 | 0.001 | 0.03 | 32768 | 20 | 0.08924 | 0.1758 | 0.04457 | 0.02264 | 0.08924 |
| lr=0.003 | 2 | 64 | 0.003 | 0.03 | 32768 | 14 | 0.09212 | 0.1851 | 0.04722 | 0.03594 | 0.09187 |
| batch_size=16384 | 2 | 64 | 0.01 | 0.03 | 16384 | 10 | 0.09278 | 0.1888 | 0.04777 | 0.06344 | 0.09258 |
| batch_size=65536 | 2 | 64 | 0.01 | 0.03 | 65536 | 7 | 0.0928 | 0.1876 | 0.04756 | 0.04249 | 0.09223 |
| seed=43 | 2 | 64 | 0.01 | 0.03 | 32768 | 3 | 0.09239 | 0.1877 | 0.0474 | 0.03711 | 0.09221 |

Popular on the same validation week: MAP@10 = 0.08261.

Epochs used on the test week: `{2: 3, 0: 11, 1: 19, 3: 3, 4: 18}`
