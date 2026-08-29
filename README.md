# BIDMachRF — From-Scratch CUDA Reconstruction

This repository contains a from-scratch CUDA reconstruction of BIDMachRF,
based on the algorithmic design and GPU pipeline described by Cheng and Canny in:

> Derrick Cheng and John F. Canny.  
> *Optimizing Random Forests on GPU.*  
> UCB/EECS-2014-205, December 2014.

The implementation reconstructs the authors' Pack → Sort → Compress →
Aggregate → Impurity Reduction → Tree Step pipeline, their 64-bit packed
value encoding, BFS level-by-level tree construction with mini-batching,
Thrust radix sort for split search, and CPU-side inference — with documented
adaptations required for the six-dataset benchmark used in the survey.

This reconstruction is intended for reproducibility and comparative empirical
evaluation. It is not the original source code released by the original authors.

---

## References

- Cheng, D. and Canny, J. F. (2014). *Optimizing Random Forests on GPU.*
  Technical Report UCB/EECS-2014-205, EECS Department, University of
  California, Berkeley.

---

## Build

```
nvcc -O2 -std=c++14 -arch=sm_86 bidmachrf.cu -o bidmachrf
```

Tested on WSL2 (Ubuntu), CUDA 12.4, NVIDIA RTX 3070 (sm_86).

Thrust is part of the CUDA toolkit and requires no separate installation.

---

## Run

```
./bidmachrf data.csv --trees 100 --mtry sqrt --depth 6 --seed 42 --trainfrac 0.8
./bidmachrf --help
```

**CLI flags:**

| Flag                     | Default | Description                                              |
|--------------------------|---------|----------------------------------------------------------|
| `--trees N`              | 100     | Number of trees                                          |
| `--mtry sqrt\|log2\|all\|N` | sqrt | Candidate features per node split (maps to paper's `ns`) |
| `--ns N`                 | —       | Direct integer override for `ns`; takes priority over `--mtry` |
| `--depth N`              | 6       | Maximum tree depth                                       |
| `--seed N`               | 42      | RNG seed for train/test split                            |
| `--trainfrac F`          | 0.8     | Fraction of data used for training                       |
| `--header`               | —       | Force header row detection                               |
| `--no-header`            | —       | Suppress header row detection                            |

---

## What is reconstructed

The following design elements from the original paper are reproduced faithfully:

- **64-bit packed value encoding** (Section 4.4): each data-point × tree ×
  feature-sample triple is packed into a single `uint64` encoding tree index,
  node index, feature-sample index, feature index, quantised feature value,
  and class label, as described in the paper's bit-field layout.
- **Pack kernel** (Section 4.4): one CUDA thread per data-point × tree ×
  feature-sample — the paper's explicit sample-level parallelism choice.
- **Thrust radix sort** (Section 4.5): the entire packed array is sorted
  with `thrust::sort` so that entries with the same (tree, node, feature-sample,
  feature-value) are contiguous, enabling the compression step.
- **Compression** (Section 4.6): `thrust::reduce_by_key` collapses identical
  packed keys into (key, count) pairs, reducing the working set transferred
  back to the host.
- **CPU aggregation** (Section 4.7): compressed blocks from each mini-batch
  are merged on the CPU via a sorted merge, matching the paper's design in
  which the CPU aggregates results across mini-batches.
- **Impurity reduction** (Section 4.8): Gini-index gain is computed on the
  CPU over the aggregated compressed representation, scanning bin boundaries
  to find the best (feature, threshold) per node.
- **BFS level-by-level construction with mini-batching**: the training loop
  advances one depth level at a time; for datasets that exceed GPU memory,
  the data-point dimension is automatically mini-batched into blocks that fit
  in available device memory.
- **CPU-only classification** (Section 4.10): inference uses BFS node
  addressing (`2*node+1` / `2*node+2` for left/right children) on the host,
  exactly as described in the paper. There is no GPU prediction kernel.

---

## Documented deviations

| Aspect | Original paper | This reconstruction |
|--------|---------------|---------------------|
| `BITS_CAT` | 4 bits (max 16 classes) | 5 bits (max 32 classes), to handle Letter Recognition (26 classes) |
| Bit-field layout | Field ordering specified; exact bit widths partially implicit | Layout inferred from the paper's description; documented in source comments |
| Train/test split | Not specified | Shared splitmix64 stratified split (benchmarking methodology) |
| Feature-sample selection | Hash-based (paper implies deterministic assignment) | FNV-1a hash of (tree, node, feature-sample index) |

---

## CPU baseline and speedup

This executable invokes `baseline_rf` as a child process to compute the
CPU training time and the GPU speedup ratio. `baseline_rf` must be on
`PATH` or in the same directory as `bidmachrf`.

**Important:** BIDMachRF performs inference on the CPU, not the GPU.
The speedup ratio reported by this tool covers **training only**
(H2D + GPU build: pack + sort + compress + impurity reduction).
This is consistent with the survey's Section 6.6, which reports training
and inference times separately for this reason.

```
CPU train time  ─────┐
                     ├──> Speedup = CPU Train / Total GPU Train
GPU train time  ─────┘         (H2D + GPU Build only; inference excluded)
```

---

## Output

Running `./bidmachrf` on a dataset prints GPU timing and accuracy in the
structured 7.1–7.6 format shared across all survey reconstructions:

- **7.1** Correctness and reconstruction validation (train/test accuracy,
  degenerate-tree check)
- **7.2** Training performance (H2D, GPU Build, CPU baseline, speedup)
- **7.3** Prediction performance (CPU inference time, throughput in KSps)
- **7.4** Tree structure analysis (nodes, leaves, depth, samples/leaf)
- **7.5** How tree structure affects GPU behaviour (parallelism notes,
  memory layout, criterion)
- **7.6** Memory consumption and resource requirements

---

## About

A CUDA reconstruction of BIDMachRF following the algorithmic designs and
pipeline described in the original UCB technical report.
