# Covering Array Records (2026)

Explicit covering array found from scratch with a custom CUDA guided missing-tuple simulated annealing and tabu search solver (`cuda_ca_sa_v2.cu`) on an NVIDIA L4 GPU.

## Verified Record

| Array | Previous best (`coveringarraytools.org`) | Proven floor | SHA-256 (canonical) |
| --- | --- | --- | --- |
| `CA(220; 7, 10, 2)` | 222 (Colbourn, Keri, Rivas Soriano, Schlage-Puchta 2010, Lemma 2.1, from S(5,6,12), no explicit array) | 214 | `937fa664b7a8439a5279238be1df230caa984ad768db56eca2d8b268efa3bbb7` |

## Build and Reproduce

```sh
nvcc -O3 -arch=sm_89 cuda_ca_sa_v2.cu -o cuda_ca_sa_v2
./cuda_ca_sa_v2 220 7 10 2 500000 232 1.0 0.04 CA_220_7_10_2.txt 0.10 2 4320 -
```

Run summary on NVIDIA L4 (`sm_89`):

```
CA(220; 7, 10, 2) ntup=15360 fw=84 shmem=1 | blocks=232 steps=500000 | time=19.55s | best_M=0 (block=44, found=45)
```

## Independent Verification

Verified exhaustively with `ca_verify.c` from `https://github.com/chrispbsmolen/ca-tools`:

```sh
cc -O3 -pthread -o ca_verify ca_verify.c
./ca_verify CA_220_7_10_2.txt 7 2
# VERIFIED: CA(N=220; t=7, k=10, v=2) - all 120 column sets fully cover all 128 tuples
```
