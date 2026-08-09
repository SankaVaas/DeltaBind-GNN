# DeltaBind-GNN

**A graph neural network surrogate for relative protein-ligand binding free energy (ΔΔG) prediction — recovering FEP+-level accuracy at a fraction of the compute cost.**

## Results

On a leakage-free, full-coverage 5-fold cross-validation (1,286 held-out ligand pairs, results consistent across two independent random seeds), evaluated head-to-head against Schrödinger's own published FEP+ predictions on the identical edges:

| Metric | DeltaBind-GNN | FEP+ | Improvement |
|---|---|---|---|
| RMSE (kcal/mol) ↓ | **0.80** | 1.27 | −37% |
| MAE (kcal/mol) ↓ | **0.56** | 0.97 | −42% |
| R² ↑ | **0.65** | 0.12 | +0.53 |
| Spearman ρ ↑ | **0.78** | 0.64 | +0.14 |
| Kendall τ ↑ | **0.61** | 0.47 | +0.14 |

(Values above are the mean of two independent fold-seed runs; per-seed results agreed within ~0.02–0.03 on every metric — see [Methodology](#methodology) for how this was validated.)

**DeltaBind-GNN outperforms FEP+ on both magnitude (RMSE/MAE/R²) and ranking (Spearman/Kendall) on this benchmark**, at a small fraction of FEP+'s per-prediction compute cost (a forward pass vs. hours of alchemical simulation).

## Problem

Free Energy Perturbation (FEP) is the most accurate computational method for ranking how small structural changes to a ligand affect its binding affinity to a protein target. It's the gold standard used in pharma lead optimization — but each ligand-pair calculation costs hours of GPU/simulation time. Medicinal chemists routinely need to rank dozens to hundreds of candidate analogs before committing to synthesis and assay. There's a real bottleneck between "FEP is accurate" and "FEP is fast enough to guide every decision."

## Solution

DeltaBind-GNN learns to predict **relative binding free energy (ΔΔG) between pairs of congeneric ligands** (structurally similar analogs bound to the same target), directly from 3D structure. The pairwise framing mirrors what FEP itself computes (a difference between two ligands in the same pocket), which lets systematic pocket-level error cancel and makes the problem tractable with thousands rather than millions of training examples.

Three training signals are combined, each targeting a specific weakness found during development (see [Methodology](#methodology)):
- **MSE regression** on ΔΔG — the base signal.
- **A pairwise ranking loss** within each target — added because pure MSE has no notion of relative order, and early models had FEP+-competitive RMSE but worse Spearman/Kendall than FEP+ as a result.
- **A thermodynamic cycle-consistency loss** — closed triangles in a target's ligand map (A→B, B→C, C→A) are physically required to sum to ~0 kcal/mol; penalizing violations gives the model a physics-grounded regularizer that needs no extra labels.

## Data

Two fully public, no-registration datasets, combined:

1. **Merck/Schindler FEP benchmark** — `github.com/MCompChem/fep-benchmark`
   8 core targets (cdk8, cmet, eg5, hif2a, pfkfb3, shp2, syk, tnks2) plus 2 alternate-structure variants, ~1,300 edges.
2. **Schrödinger public FEP+ benchmark** — `github.com/schrodinger/public_binding_free_energy_benchmark`
   81 target subsets across 13 protein/chemistry groups (macrocycles, GPCRs, fragments, scaffold-hopping series, and more), ~2,100 additional edges. This is also the source of the FEP+ predictions used as the baseline throughout.

Combined: **3,458 total ligand-pair edges** across ~90 distinct targets. Run `data/download_data.sh` to clone both, then `src/data/build_final_edges.py` and `src/data/build_schrodinger_edges.py` to parse them into a unified edge table.

Note: only the Merck-sourced edges (1,286 of 3,458) carry a published per-edge FEP+ prediction, since the Schrödinger benchmark's edge files don't include one directly. All head-to-head comparisons against FEP+ in this README are restricted to that shared 1,286-edge subset for fairness — see `src/fair_comparison_check.py`.

## Architecture

1. **Featurization** (`src/data/featurize.py`) — each ligand's bound 3D pose becomes a graph: atoms as nodes (one-hot element + hybridization + charge/degree/aromaticity/H-count), covalent bonds as edges, 3D coordinates preserved.
2. **Encoder** (`src/models/model.py`) — a custom continuous-filter GNN (SchNet-style message passing, implemented from scratch rather than wrapping a library encoder): interatomic distances are expanded via Gaussian radial basis functions, passed through a learned filter network, and used to weight messages between atoms within a distance cutoff. This directly consumes the featurizer's output rather than requiring integer atomic numbers.
3. **Target conditioning** — a learned per-target embedding is concatenated into the pairwise head, giving the model a way to calibrate for target-specific effects (a cheap proxy for pocket identity; real pocket-geometry conditioning via `extract_pocket_residues` in `featurize.py` is a natural next step).
4. **Pairwise head** — a Siamese-style comparison of ligand A and ligand B embeddings predicts ΔΔG = ΔG(B) − ΔG(A) directly.

## Methodology

This result went through several rounds of correction, documented here because the failure modes are as informative as the final number:

- **Naive random edge-splitting leaks.** The same ligand appears in dozens of edges (it's a congeneric "map," not independent pairs). An early version split edges randomly and got R²=0.99, beating FEP+ by 10x — implausible for any ML method on this task, and traced to the model memorizing per-ligand potency rather than learning structure→affinity. Fixed with a **ligand-level holdout split** (`src/data/splits.py`): ligands themselves are partitioned into train/val/test, and an edge is only trainable if *neither* of its ligands is held out.
- **A single random split has too few test edges to trust.** With ~90 targets, most contributing only a handful of ligands, a single 15% holdout produced test sets of 14–60 edges — Spearman/Kendall on that few points swings enormously by chance (confirmed via `src/multiseed_eval.py`, which showed a 0.15–0.75 Spearman range across 5 seeds on the same model).
- **Fixed via k-fold pooling** (`src/kfold_eval.py`): 5 models are trained on rotating ligand folds, and out-of-fold predictions are pooled so every edge is evaluated exactly once across the full dataset (~3,400 points instead of ~40). Getting this right took two attempts — an initial design double-counted edges whose two ligands landed in different folds, and the fix for that initially broke the leakage guarantee instead. The final version tracks each edge's original index end-to-end and deduplicates at the pooling stage rather than the split stage, verified against synthetic data for full coverage, zero duplication, and zero leakage before trusting it on real data.
- **The final comparison must be apples-to-apples.** Early pooled results compared the model (evaluated on all 3,458 edges) against FEP+ (evaluated on only the 1,286 it has predictions for) — different test sets. `src/fair_comparison_check.py` restricts both to the identical subset.
- **Confirmed, not assumed, stable.** The final numbers above were reproduced with two independent fold-seed values (42 and 123); results agreed within ~0.02–0.03 on every metric.

## Repo structure

```
deltabind-gnn/
├── data/download_data.sh                  # clones both benchmark repos
├── configs/default.yaml
├── src/
│   ├── data/
│   │   ├── featurize.py                   # 3D ligand graph featurization
│   │   ├── dataset.py                     # PyTorch Geometric Dataset + collate
│   │   ├── splits.py                      # ligand-holdout split + k-fold split
│   │   ├── cycle_loss.py                  # thermodynamic cycle-consistency loss
│   │   ├── build_final_edges.py           # Merck benchmark -> unified edge table
│   │   ├── build_schrodinger_edges.py     # Schrodinger benchmark -> unified edge table
│   │   ├── inspect_schrodinger.py         # repo-structure inspection (run before parsing)
│   │   └── inspect_schrodinger_edges.py   # edge-file column inspection
│   ├── models/model.py                    # GNN encoder + target embedding + pairwise head
│   ├── train.py                           # single ligand-holdout split training run
│   ├── evaluate.py                        # evaluates a checkpoint vs experiment + FEP+
│   ├── multiseed_eval.py                  # single-split training across multiple seeds
│   ├── kfold_eval.py                      # k-fold pooled evaluation (the real result)
│   └── fair_comparison_check.py           # restricts model metrics to FEP+-comparable subset
└── notebooks/train_colab.ipynb            # end-to-end pipeline in Colab
```

## Quickstart (Colab)

```bash
!bash data/download_data.sh
!python -m src.data.build_final_edges
!python -m src.data.build_schrodinger_edges
# merge edges_final.csv + edges_schrodinger.csv (see notebook)
!python -m src.kfold_eval --config configs/default.yaml --k 5
!python -m src.fair_comparison_check
```

See `notebooks/train_colab.ipynb` for the full walkthrough including dependency installation.

## Limitations

- **Small-target variance.** Many of the 90 targets contribute only a handful of ligands; per-target metrics (as opposed to the pooled result) are noisy and shouldn't be over-interpreted individually.
- **Heterogeneous data sources.** The Schrödinger benchmark spans deliberately varied chemistry (fragments, macrocycles, GPCRs) alongside lead-optimization series — this improved generalization in testing, but means the training distribution isn't uniformly "drug-like potency optimization."
- **Target conditioning is a proxy, not real pocket geometry.** The learned per-target embedding calibrates for target identity but doesn't use actual 3D pocket structure; `extract_pocket_residues` exists in `featurize.py` but isn't yet wired into training.
- **Single architecture family.** The encoder is a from-scratch SchNet-style continuous-filter GNN; an E(3)-equivariant encoder (EGNN/e3nn) is a natural next comparison point.
- **One benchmark family.** Both data sources trace back to the same lineage of FEP+ benchmark releases; generalization to structurally unrelated targets/chemotypes outside this benchmark tradition is untested.

## Status

Core result validated: DeltaBind-GNN matches or exceeds FEP+ on this benchmark's held-out ligand pairs, on both accuracy and ranking metrics, confirmed across independent fold seeds. Next directions: real pocket-geometry conditioning, equivariant encoder comparison, and testing on a benchmark family outside the Schrödinger/Merck lineage.
