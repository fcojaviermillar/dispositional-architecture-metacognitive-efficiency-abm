# Dispositional Architecture of Metacognitive Efficiency — ABM

Agent-based model (ABM) implementing the cusp catastrophe / SDT-2 framework for epistemic hysteresis, as described in:

> Millar, F. J., Naranjo, D., & Contreras, G. (2026). *Dispositional architecture of metacognitive efficiency: epistemic hysteresis as a structural property derived from the cusp catastrophe*. Manuscript submitted for publication.

---

## Description

The model operationalizes a four-gate metacognitive architecture (NFCC–NFC–IH–Mindware) mapped onto the control parameters of the cusp catastrophe:

- **α** (bistability): decreases with metacognitive efficiency (meta-d′/d′) and available mindware
- **β** (confirmatory bias): driven jointly by NFCC and NFC, modulated by identity load

Epistemic hysteresis emerges as a structural property: ΔT = (4/3√3)·α^(3/2).

### Computational phases

| Phase | Description | Paper section |
|---|---|---|
| 1 | Individual hysteresis — single-agent β sweep | §5.1 |
| 2 | Monte Carlo population — N=200 agents × 50 replications | §5.2 |
| 3 | Sobol sensitivity analysis — 7 parameters × 512 samples | §5.3 |
| 4 | Cusp equilibrium surface — α × β grid | §4.1, Figure 1 |
| 5 | Topology robustness — 3 network types × 30 replications | §5.4 |

---

## Requirements

```
pip install numpy scipy matplotlib networkx SALib diptest pandas
```

Python ≥ 3.9 recommended.

---

## Usage

```bash
python3 ABM.py
```

Output is written to `./ABM_results/` (CSV tables, JSON summary, PNG figures).

---

## Repository contents

```
ABM.py                          # Main script — all five phases
data/
  sobol_indices.csv             # Sobol first-order and total-effect indices (N=200, T=300)
  mc_replication_stats.csv      # Monte Carlo replication statistics
  hysteresis_individual.csv     # Individual-level hysteresis trajectories
  topology_robustness.csv       # Network topology robustness results
  summary_20260615_1812.json    # Run summary (N=200 agents, T=300 steps, N_SOBOL=512)
```

---

## Citation

```
Millar, F. J., Naranjo, D., & Contreras, G. (2026). Dispositional architecture of
metacognitive efficiency: epistemic hysteresis as a structural property derived
from the cusp catastrophe. Manuscript submitted for publication.
```

---

## License

MIT License. See [LICENSE](LICENSE).
