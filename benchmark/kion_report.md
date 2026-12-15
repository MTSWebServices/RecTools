# KION benchmark

- **Date:** 2026-12-15 12:31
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
| popular | 0.08011 | 0.1661 | 0.04161 | 3.716 | 2.19e-06 | 0.002375 | 0.2304 | 0.6071 | 110076 | 110076 |
| ease | 0.03732 | 0.1056 | 0.02397 | 7.602 | 0.000261 | 0.3605 | 20.86 | 50.11 | 110076 | 110076 |
| als | 0.02006 | 0.04956 | 0.01461 | 7.138 | 8.617e-05 | 0.02754 | 3.782 | 0.6373 | 110076 | 110076 |
| sasrec_ids | 0.09381 | 0.1953 | 0.0492 | 4.441 | 4.908e-05 | 0.02998 | 834.1 | 6.42 | 110076 | 110076 |
| lightgcn_0 | 0.02196 | 0.1107 | 0.01852 | 5.154 | 1.765e-05 | 0.0321 | 45.64 | 0.5843 | 110076 | 110076 |
| lightgcn_1 | 0.07751 | 0.1612 | 0.04165 | 4.921 | 1.858e-05 | 0.04083 | 10.08 | 0.5794 | 110076 | 110076 |
| lightgcn_2 | 0.08757 | 0.179 | 0.0457 | 4.085 | 1.521e-05 | 0.03101 | 97.58 | 0.5863 | 110076 | 110076 |
| lightgcn_3 | 0.08617 | 0.1742 | 0.04444 | 3.946 | 1.082e-05 | 0.01753 | 99.44 | 0.5822 | 110076 | 110076 |

## Hyperparameters

| Model | Params |
|---|---|
| popular | `{}` |
| ease | `{'regularization': 500}` |
| als | `{'factors': 64, 'iterations': 10, 'random_state': 42}` |
| sasrec_ids | `{'loss': 'softmax', 'item_net_block_types': 'IdEmbeddingsItemNet', 'deterministic': True, 'epochs': 3}` |
| lightgcn_0 | `{'n_factors': 64, 'lr': 0.01, 'regularization': 0.1, 'epochs': 14, 'batch_size': 32768, 'n_layers': 0}` |
| lightgcn_1 | `{'n_factors': 64, 'lr': 0.01, 'regularization': 0.1, 'epochs': 2, 'batch_size': 32768, 'n_layers': 1}` |
| lightgcn_2 | `{'n_factors': 64, 'lr': 0.01, 'regularization': 0.1, 'epochs': 17, 'batch_size': 32768, 'n_layers': 2}` |
| lightgcn_3 | `{'n_factors': 64, 'lr': 0.01, 'regularization': 0.1, 'epochs': 15, 'batch_size': 32768, 'n_layers': 3}` |

## LightGCN ablation (validation week)

Base config `{'n_factors': 64, 'lr': 0.01, 'regularization': 0.1, 'batch_size': 32768, 'n_layers': 2}`, every other row changes one parameter. Each variant is trained for 20 epochs and evaluated after every epoch, metrics are shown for the best epoch by MAP@10.
Validation: the same split applied to train, {'test_start': Timestamp('2021-08-09 00:00:00'), 'test_end': Timestamp('2021-08-16 00:00:00'), 'train_interactions': 4649162, 'train_users': 850489, 'train_items': 15415, 'test_interactions': 279422, 'test_users_before_filtering': 160794, 'cold_test_users': 55582, 'test_users': 103511}.

| changed | n_layers | n_factors | lr | regularization | batch_size | best_epoch | MAP@10 | Recall@10 | NDCG@10 | CatalogCoverage@10 | MAP@10_last |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 2 | 64 | 0.01 | 0.1 | 32768 | 17 | 0.09144 | 0.1843 | 0.04653 | 0.02971 | 0.09013 |
| n_layers=0 | 0 | 64 | 0.01 | 0.1 | 32768 | 14 | 0.05949 | 0.1149 | 0.02973 | 0.03224 | 0.02978 |
| n_layers=1 | 1 | 64 | 0.01 | 0.1 | 32768 | 2 | 0.08271 | 0.1703 | 0.04287 | 0.03834 | 0.08223 |
| n_layers=3 | 3 | 64 | 0.01 | 0.1 | 32768 | 15 | 0.08899 | 0.1754 | 0.04482 | 0.01959 | 0.08744 |
| n_layers=4 | 4 | 64 | 0.01 | 0.1 | 32768 | 14 | 0.0865 | 0.1726 | 0.04369 | 0.01427 | 0.08551 |
| n_factors=32 | 2 | 32 | 0.01 | 0.1 | 32768 | 18 | 0.09134 | 0.1841 | 0.04638 | 0.02751 | 0.09076 |
| n_factors=128 | 2 | 128 | 0.01 | 0.1 | 32768 | 13 | 0.09172 | 0.1832 | 0.04647 | 0.03257 | 0.09064 |
| regularization=0.0001 | 2 | 64 | 0.01 | 0.0001 | 32768 | 1 | 0.09013 | 0.1816 | 0.04585 | 0.01765 | 0.06771 |
| regularization=0.03 | 2 | 64 | 0.01 | 0.03 | 32768 | 11 | 0.09071 | 0.1873 | 0.04733 | 0.06169 | 0.08973 |
| regularization=0.3 | 2 | 64 | 0.01 | 0.3 | 32768 | 2 | 0.08527 | 0.1715 | 0.043 | 0.009406 | 0.08371 |
| lr=0.001 | 2 | 64 | 0.001 | 0.1 | 32768 | 14 | 0.08467 | 0.1684 | 0.04261 | 0.01142 | 0.08382 |
| lr=0.003 | 2 | 64 | 0.003 | 0.1 | 32768 | 20 | 0.08935 | 0.18 | 0.0455 | 0.01888 | 0.08935 |
| batch_size=16384 | 2 | 64 | 0.01 | 0.1 | 16384 | 8 | 0.09082 | 0.1819 | 0.04622 | 0.02932 | 0.08952 |
| batch_size=65536 | 2 | 64 | 0.01 | 0.1 | 65536 | 20 | 0.09109 | 0.1834 | 0.04639 | 0.02802 | 0.09109 |
| seed=43 | 2 | 64 | 0.01 | 0.1 | 32768 | 12 | 0.09129 | 0.1827 | 0.04639 | 0.02841 | 0.09038 |

Popular on the same validation week: MAP@10 = 0.08261.

Epochs used on the test week: `{2: 17, 0: 14, 1: 2, 3: 15, 4: 14}`
