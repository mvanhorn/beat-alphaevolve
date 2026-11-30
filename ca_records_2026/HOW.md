# How these arrays were built

Author: Matt Van Horn
Affiliation: independent
AI tools used: yes (coding assistant helped implement the CUDA kernels, run the sweep, and format this submission).

Construction: GPU frozen-core missing-tuple guided simulated annealing column extension at fixed N (`programs/cuda_ca_ext2.cu` for t = 2 and `programs/cuda_ca_ext3.cu` for t = 3, compiled with `nvcc -O3 -arch=sm_75` on NVIDIA T4 GPUs). Each run loads a verified base array CA(N0; t, k0, v) from `table/arrays/`, keeps the N0 x k0 base block frozen, appends (N - N0) new rows and (k - k0) new columns, and anneals only the new entries across independent per-block Markov chains using a missing-tuple list and incremental CSR delta evaluation.

Built from:
- Table array `CA_91_2_63_7.txt` (Christopher Smolen, CAs 0.24.4 `recBoseCA_PCA`, verified S7 row) -> `CA_94_2_64_7.txt` (96 -> 94, -2 rows).
- Table array `CA_103_2_79_7.txt` (Christopher Smolen, CAs 0.24.4 `pcaCA`, verified S7 row) -> `CA_103_2_80_7.txt` (105 -> 103, -2 rows; 0 added rows).
- Table array `CA_109_2_88_7.txt` (Christopher Smolen, frozen-core extension of `pcaCA`, verified S7 row) -> `CA_110_2_91_7.txt` (111 -> 110, -1 row).
- Table array `CA_120_2_80_8.txt` (Christopher Smolen, CAs 0.24.4 `recBoseCA_PCA`, verified S7 row) -> `CA_123_2_81_8.txt` (124 -> 123, -1 row; table 126).
- Table array `CA_148_2_121_8.txt` (Christopher Smolen, frozen-core extension of `pcaCA`, verified S7 row) -> `CA_149_2_123_8.txt` (151 -> 149, -2 rows).
- Table array `CA_153_2_99_9.txt` (Christopher Smolen, CAs 0.24.4 `recBoseCA_PCA`, verified S7 row) -> `CA_159_2_100_9.txt` (160 -> 159, -1 row).
- Table array `CA_177_2_129_9.txt` (Christopher Smolen, CAs 0.24.4 `productPCA`, verified S7 row) -> `CA_178_2_130_9.txt` (182 -> 178, -4 rows).
- Table array `CA_564_3_18_6.txt` (Alexander LaVerdi, `ca_focus` on `CA_591_3_18_6.txt`, verified S7 row) -> `CA_614_3_19_6.txt` (620 -> 614, -6 rows).
- Table array `CA_848_3_16_8.txt` (Abdullah Baig 2026, Zenodo 10.5281/zenodo.24447195, verified S7 row) -> `CA_941_3_17_8.txt` (960 -> 941, -19 rows) and `CA_959_3_18_8.txt` (960 -> 959, -1 row).
No Torres-Jimenez array or withdrawn array was used as an ingredient or start.

Program:
`programs/cuda_ca_ext2.cu` and `programs/cuda_ca_ext3.cu` in this submission folder:
```sh
nvcc -O3 -arch=sm_75 programs/cuda_ca_ext2.cu -o ca_ext2
nvcc -O3 -arch=sm_75 programs/cuda_ca_ext3.cu -o ca_ext3

./ca_ext2 table/arrays/CA_91_2_63_7.txt    94  64  7  63  250000 128 0.7  0.03  CA_94_2_64_7.txt    0.06 42
./ca_ext2 table/arrays/CA_103_2_79_7.txt  103  80  7  79  250000 128 0.7  0.03  CA_103_2_80_7.txt   0.06 42
./ca_ext2 table/arrays/CA_109_2_88_7.txt  110  91  7  88  250000 128 0.7  0.03  CA_110_2_91_7.txt   0.06 42
./ca_ext2 table/arrays/CA_120_2_80_8.txt  123  81  8  80  250000 128 0.7  0.03  CA_123_2_81_8.txt   0.06 42
./ca_ext2 table/arrays/CA_148_2_121_8.txt 149 123  8 121  250000 128 0.7  0.03  CA_149_2_123_8.txt  0.06 42
./ca_ext2 table/arrays/CA_153_2_99_9.txt  159 100  9  99  250000 128 0.7  0.03  CA_159_2_100_9.txt  0.06 42
./ca_ext2 table/arrays/CA_177_2_129_9.txt 178 130  9 129  250000 128 0.7  0.03  CA_178_2_130_9.txt  0.06 42
./ca_ext3 table/arrays/CA_564_3_18_6.txt  614  19  6  18  250000  64 0.45 0.025 CA_614_3_19_6.txt   0.04 42
./ca_ext3 table/arrays/CA_848_3_16_8.txt  941  17  8  16  250000  48 0.45 0.025 CA_941_3_17_8.txt   0.04 42
./ca_ext3 table/arrays/CA_848_3_16_8.txt  959  18  8  16  250000  48 0.45 0.025 CA_959_3_18_8.txt   0.04 42
```

All 10 arrays were checked exhaustively over every C(k, t) column t-set with `ca_verify` via `tools/check_submission.py`.
