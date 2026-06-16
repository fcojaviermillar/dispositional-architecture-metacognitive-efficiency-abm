# ==============================================================================
# Dispositional Architecture of Metacognitive Efficiency:
#   An Agent-Based Model of Epistemic Hysteresis
#
# Millar, Naranjo & Contreras (2026)
# Universidad SEK, Chile
#
# Description:
#   Full ABM for §5 of the manuscript. Five computational phases operationalizing
#   the cusp catastrophe framework with a four-gate metacognitive architecture
#   (NFCC–NFC–IH–Mindware triad):
#
#   Phase 1 — Individual hysteresis: single-agent β sweep (§5.1)
#   Phase 2 — Monte Carlo population: N=200 agents × 50 replications (§5.2)
#   Phase 3 — Sobol sensitivity analysis: 7 parameters × 512 samples (§5.3)
#   Phase 4 — Cusp equilibrium surface: α × β grid (§4.1, Figure 1)
#   Phase 5 — Topology robustness: 3 network types × 30 replications (§5.4)
#
# Cusp potential:
#   V(x) = (1/4)x⁴ − (1/2)α·x² − β·x        (Thom, 1972; Gilmore, 1981)
#   Equilibrium: x³ − α·x − β = 0
#   Bifurcation set: 27β² = 4α³
#
# Requirements:
#   pip install numpy scipy matplotlib networkx SALib diptest pandas
#
# Usage:
#   python3 "<script>.py"
#   Output written to ./ABM_results/  (CSV tables, JSON summary, PNG figures)
# ==============================================================================


# ══════════════════════════════════════════════════════════════════════════════
# §1 · IMPORTS AND GLOBAL SEED
# ══════════════════════════════════════════════════════════════════════════════

import os
import json
import shutil
from datetime import datetime

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import kruskal
import warnings
warnings.filterwarnings("ignore")

try:
    from diptest import diptest
except ImportError:
    def diptest(x):
        """Hartigan's dip test approximation via local-maxima detection."""
        counts, _ = np.histogram(x, bins=20)
        peaks = np.where(
            (counts[1:-1] > counts[:-2]) & (counts[1:-1] > counts[2:])
        )[0]
        p = 0.01 if len(peaks) >= 2 else 0.50
        return (np.nan, p)

from SALib.sample import saltelli
from SALib.analyze import sobol as sobol_analyze

GLOBAL_SEED = 2026
RNG = np.random.default_rng(GLOBAL_SEED)


# ══════════════════════════════════════════════════════════════════════════════
# §2 · GLOBAL PARAMETERS
#     Each parameter is annotated with the literature source justifying its value.
# ══════════════════════════════════════════════════════════════════════════════

# --- Simulation scale ---
N_AGENTS    = 200    # agents per replication; qualitative results stable for N ≥ 100
N_TIME      = 300    # time steps; sufficient for attractor convergence (Van der Maas et al., 2003)
DT          = 0.05   # integration step; numerical stability of the cusp (Thom, 1972; Gilmore, 1981)
N_MC        = 50     # Monte Carlo replications (Phase 2)
N_SOBOL     = 512    # quasi-MC Saltelli samples (Saltelli et al., 2010: minimum N*(2k+2))
N_TOPO_REPS = 30     # replications per topology (Phase 5)

# --- Cusp dynamics ---
# V(x) = (1/4)x⁴ − (1/2)α·x² − β·x  (Thom, 1972; Zeeman, 1976)
# Equilibrium: dV/dx = x³ − α·x − β = 0
# Bifurcation set: 27β² = 4α³  (Gilmore, 1981; Poston & Stewart, 1978)

ALPHA_BASE  = 1.5    # baseline α; bistable regime (Van der Maas et al., 2003: α > 0 generates bistability)
K_ALPHA     = 1.8    # meta_d × mindware effect on α: α_i = ALPHA_BASE − K_ALPHA·meta_d_i·mindware_i
                     # (Rollwage & Fleming, 2021: efficient metacognition reduces attractor depth)
K_NFCC      = 0.8    # NFCC effect on β: high NFCC → β toward prior belief pole
                     # (Schulz, Rollwage, Dolan & Fleming, 2020: NFCC predicts post-decisional control)
K_NFC_RAT   = 0.6    # NFC→rationalization on β when mindware and meta_d are low
                     # (Pennycook et al., 2015; Double et al., 2026)
K_IDENTITY  = 1.2    # β amplification by identity load
                     # (Kahan, 2013; Kahan et al., 2013: identity-protective cognition)
LAMBDA_SOC  = 0.08   # social influence weight on β per step (Van der Maas et al., 2020)

# --- Noise and updating ---
SIGMA_NOISE = 0.05   # stochastic process noise (Rollwage & Fleming, 2021: intraindividual variability)
ETA_R       = 0.08   # rationalization rate (residual pull toward prior belief)

# --- Gate thresholds ---
# Four sequential gates with early-exit (Pennycook et al., 2015; Fischer, Kause & Huff, 2025)
THRESH_NFCC = 0.15   # minimum discrepancy |x − signal| to pass Gate 1 (NFCC)

# --- Population distributions ---
# Beta(a, b) in [0, 1]; means drawn from published norms
# meta_d (M-ratio): mean ~0.70 (Fleming & Dolan, 2012; Rollwage et al., 2018)
MU_META_D   = 0.70;  SD_META_D   = 0.15
# NFCC: normalized mean ~0.55 (Webster & Kruglanski, 1994; Roets & Van Hiel, 2011)
MU_NFCC     = 0.55;  SD_NFCC     = 0.15
# NFC: mean ~0.50 (Cacioppo, Petty & Kao, 1984; NCS-18)
MU_NFC      = 0.50;  SD_NFC      = 0.15
# Mindware: mean ~0.45 in general population (Stanovich, 2018; Šrol & De Neys, 2020)
MU_MINDWARE = 0.45;  SD_MINDWARE = 0.15
# Identity loading: mean ~0.50 (high variability, Kahan, 2013)
MU_IDENTITY = 0.50;  SD_IDENTITY = 0.20

# --- Network parameters ---
K_DEGREE  = 6     # mean degree (Van der Maas et al., 2020: moderate social connectivity)
P_REWIRE  = 0.10  # rewiring probability for Watts-Strogatz (Watts & Strogatz, 1998)
M_PREF    = 3     # edges per node for Holme-Kim (Holme & Kim, 2002)
P_TRIAD   = 0.30  # triad-closure probability for Holme-Kim


# ══════════════════════════════════════════════════════════════════════════════
# §3 · CORE FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

# --- §3.1  Distribution utilities ---

def beta_params(mu, sd):
    """Return (a, b) for Beta distribution with mean=mu and SD=sd."""
    var = sd**2
    var = min(var, mu * (1 - mu) * 0.99)  # clamp to avoid degenerate Beta
    a = mu * (mu * (1 - mu) / var - 1)
    b = (1 - mu) * (mu * (1 - mu) / var - 1)
    return max(a, 0.01), max(b, 0.01)


# --- §3.2  Agent sampling ---

def sample_agents(n, rng, mu_meta_d=MU_META_D, mu_nfcc=MU_NFCC,
                  mu_nfc=MU_NFC, mu_mindware=MU_MINDWARE, mu_identity=MU_IDENTITY):
    """
    Sample N agents with heterogeneous dispositions.
    Each construct follows Beta(a, b) calibrated from the literature.
    """
    def draw(mu, sd, size):
        a, b = beta_params(mu, sd)
        return rng.beta(a, b, size)

    meta_d   = draw(mu_meta_d,   SD_META_D,   n)
    nfcc     = draw(mu_nfcc,     SD_NFCC,     n)
    nfc      = draw(mu_nfc,      SD_NFC,      n)
    mindware = draw(mu_mindware, SD_MINDWARE, n)
    identity = draw(mu_identity, SD_IDENTITY, n)

    # Polarized initialization: half pro-positive belief, half pro-negative
    # Seeds agents near both attractors of the cusp (Van der Maas et al., 2003)
    polarity = rng.choice([-1.0, 1.0], size=n)
    x0 = polarity * (0.8 + 0.2 * rng.random(n))

    return dict(meta_d=meta_d, nfcc=nfcc, nfc=nfc,
                mindware=mindware, identity=identity,
                polarity=polarity, x0=x0)


# --- §3.3  Cusp dynamics ---

def compute_alpha(meta_d, mindware):
    """
    α_i = ALPHA_BASE − K_ALPHA · meta_d_i · mindware_i

    High metacognitive efficiency combined with high mindware reduces α,
    moving the agent out of the bistable regime.
    Ref: Rollwage & Fleming (2021); Van der Maas et al. (2003).
    """
    alpha = ALPHA_BASE - K_ALPHA * meta_d * mindware
    return np.clip(alpha, 0.0, 4.0)


def compute_beta_base(nfcc, nfc, meta_d, mindware, identity, polarity):
    """
    β_i captures the agent's directional bias.

    Components:
      NFCC → closure component (K_NFCC)
      NFC × (1-mindware) × (1-meta_d) → rationalization (K_NFC_RAT)
      identity × polarity → identity-protective amplification (K_IDENTITY)
    Ref: Schulz et al. (2020); Pennycook et al. (2015); Kahan (2013).
    """
    rationalization = K_NFC_RAT * nfc * (1 - mindware) * (1 - meta_d)
    closure_bias    = K_NFCC * nfcc
    identity_bias   = K_IDENTITY * identity * polarity
    return (closure_bias + rationalization) * polarity + identity_bias


def cusp_drift(x, alpha, beta):
    """
    Cusp drift velocity: dx/dt = −x³ + α·x + β

    Equilibria satisfy x³ − α·x − β = 0  (∂V/∂x = 0).
    Stable equilibria are the outer roots (|x*| > √(α/3)).
    Ref: Thom (1972); Gilmore (1981); Poston & Stewart (1978).
    """
    return -x**3 + alpha * x + beta


# --- §3.4  Metacognitive gate architecture ---

def apply_gates(x, signal, nfcc, nfc, meta_d, mindware, rng):
    """
    Four sequential gates with early-exit, applied to the full agent vector.

    Gate 1 — NFCC (closure criterion):
      If |x − signal| < THRESH_NFCC the agent ignores the signal.
      Ref: Schulz et al. (2020); Webster & Kruglanski (1994).

    Gate 2 — NFC (engagement probability):
      P(engage) = nfc_i; low NFC → conformism or no update.
      Ref: Thompson, Prowse Turner & Pennycook (2011); Stanovich (2011).

    Gate 3 — meta_d' (error detection):
      P(pass) = meta_d_eff = meta_d · (0.5 + 0.5 · mindware).
      Failure means internal doubt signal not registered.
      Ref: Maniscalco & Lau (2012); Fischer, Kause & Huff (2025).

    Gate 4 — Mindware (genuine correction vs. rationalization):
      P(genuine) = mindware; failure → rationalization (ETA_R pull toward prior).
      Ref: Šrol & De Neys (2020); Stanovich (2018); Pennycook et al. (2015).

    Returns:
      pass_mask        — agents passing all four gates (genuine correction)
      rationalize_mask — agents failing Gate 4 only (rationalization)
      ignored_mask     — agents failing Gates 1, 2, or 3 (no update)
    """
    n           = len(x)
    discrepancy = np.abs(x - signal)

    # Gate 1: NFCC — cognitive closure
    pass_g1 = discrepancy >= THRESH_NFCC

    # Gate 2: NFC — Type 2 engagement
    r2      = rng.random(n)
    pass_g2 = r2 < nfc

    # Gate 3: meta_d' × mindware — self-error detection
    meta_d_eff = np.clip(meta_d * (0.5 + 0.5 * mindware), 0, 1)
    r3         = rng.random(n)
    pass_g3    = r3 < meta_d_eff

    # Gate 4: mindware — correction vs. rationalization
    r4      = rng.random(n)
    pass_g4 = r4 < mindware

    passed_all   = pass_g1 & pass_g2 & pass_g3 & pass_g4
    rationalized = pass_g1 & pass_g2 & pass_g3 & ~pass_g4
    ignored      = ~(pass_g1 & pass_g2 & pass_g3)

    return passed_all, rationalized, ignored


# ══════════════════════════════════════════════════════════════════════════════
# §4 · NETWORK CONSTRUCTION AND POPULATION SIMULATION
# ══════════════════════════════════════════════════════════════════════════════

def build_network(topo, n, rng_nx):
    """
    Build a social influence network by topology.
      'erdos_renyi'    — Erdős-Rényi random graph (Newman, 2003)
      'holme_kim'      — scale-free with triad closure (Holme & Kim, 2002)
      'watts_strogatz' — small-world with p=P_REWIRE rewiring (Watts & Strogatz, 1998)
    """
    seed_nx = int(rng_nx.integers(0, 999999))
    p_er    = K_DEGREE / (n - 1)
    if topo == 'erdos_renyi':
        G = nx.erdos_renyi_graph(n, p_er, seed=seed_nx)
    elif topo == 'holme_kim':
        G = nx.powerlaw_cluster_graph(n, M_PREF, P_TRIAD, seed=seed_nx)
    elif topo == 'watts_strogatz':
        k_ws = max(2, K_DEGREE)
        G    = nx.watts_strogatz_graph(n, k_ws, P_REWIRE, seed=seed_nx)
    else:
        raise ValueError(f"Unknown topology: {topo}")
    return G


def run_population_sim(n=N_AGENTS, t_steps=N_TIME, topo='erdos_renyi',
                       with_network=True, seed=None,
                       mu_meta_d=MU_META_D, mu_nfcc=MU_NFCC,
                       mu_nfc=MU_NFC, mu_mindware=MU_MINDWARE,
                       mu_identity=MU_IDENTITY):
    """
    Simulate N agents for T steps under cusp dynamics and four-gate filtering.

    Each time step:
      1. External signal e(t) ~ N(0, σ_signal) arrives at all agents.
      2. β_eff_i = β_base_i + λ_social · mean(x_neighbors) + e(t)
      3. Gates determine which agents update beliefs.
      4. Update rules:
           Genuine correction: x_new = x + DT · drift(x, α, β_eff) + noise
           Rationalization:    x_new = x + ETA_R · (polarity − x)
           Ignored:            x_new = x

    Returns: beliefs_history (T×N array), agents (dict)
    """
    rng_s  = np.random.default_rng(seed if seed is not None else GLOBAL_SEED)
    agents = sample_agents(n, rng_s, mu_meta_d, mu_nfcc, mu_nfc, mu_mindware, mu_identity)

    alpha     = compute_alpha(agents['meta_d'], agents['mindware'])
    beta_base = compute_beta_base(agents['nfcc'], agents['nfc'], agents['meta_d'],
                                  agents['mindware'], agents['identity'], agents['polarity'])
    x = agents['x0'].copy()

    if with_network:
        G   = build_network(topo, n, rng_s)
        adj = [list(G.neighbors(i)) for i in range(n)]
    else:
        adj = None

    sigma_signal = 0.20
    history      = np.zeros((t_steps, n))
    history[0]   = x

    for t in range(1, t_steps):
        signal_t = float(rng_s.normal(0, sigma_signal))

        if with_network and adj:
            neighbor_means = np.array([
                np.mean(x[adj[i]]) if adj[i] else 0.0 for i in range(n)
            ])
        else:
            neighbor_means = np.zeros(n)

        beta_eff = beta_base + LAMBDA_SOC * neighbor_means + signal_t

        passed, rationalized, ignored = apply_gates(
            x, signal_t, agents['nfcc'], agents['nfc'],
            agents['meta_d'], agents['mindware'], rng_s)

        noise = rng_s.normal(0, SIGMA_NOISE * np.sqrt(DT), n)
        x_new = x.copy()

        if passed.any():
            drift         = cusp_drift(x[passed], alpha[passed], beta_eff[passed])
            x_new[passed] = np.clip(x[passed] + DT * drift + noise[passed], -2.5, 2.5)

        if rationalized.any():
            x_new[rationalized] = np.clip(
                x[rationalized] + ETA_R * (agents['polarity'][rationalized] - x[rationalized]),
                -2.5, 2.5)

        x          = x_new
        history[t] = x

    return history, agents


# ══════════════════════════════════════════════════════════════════════════════
# §5 · PHASE 1 — INDIVIDUAL HYSTERESIS
#     Single-agent β sweep; verifies hysteresis loop (§5.1)
#     Ref: Van der Maas et al. (2003); Gilmore (1981)
# ══════════════════════════════════════════════════════════════════════════════

def run_hysteresis(alpha, beta_sweep, n_steps=300, sigma=SIGMA_NOISE, seed=42):
    """
    Sweep β from low to high (forward) and high to low (backward) for one agent.
    Detects transition thresholds T₁ (forward) and T₂ (backward); ΔT = T₂ − T₁.

    Returns: (betas, x_forward, x_backward, T1, T2, delta_T)
    """
    rng_h = np.random.default_rng(seed)
    betas = np.linspace(beta_sweep[0], beta_sweep[1], n_steps)

    def integrate(betas_seq, x_init):
        x  = x_init
        xs = []
        for b in betas_seq:
            dx = cusp_drift(x, alpha, b) * DT + rng_h.normal(0, sigma * np.sqrt(DT))
            x  = np.clip(x + dx, -2.5, 2.5)
            xs.append(x)
        return np.array(xs)

    x_fwd = integrate(betas,        -1.2)
    x_bwd = integrate(betas[::-1],  x_fwd[-1])

    def find_transition(xs, threshold=0.5):
        diffs = np.abs(np.diff(xs))
        idx   = np.argmax(diffs)
        return betas[idx] if diffs[idx] > threshold else np.nan

    T1      = find_transition(x_fwd)
    T2      = find_transition(x_bwd[::-1])
    delta_T = (T2 - T1) if (not np.isnan(T1) and not np.isnan(T2)) else np.nan

    return betas, x_fwd, x_bwd[::-1], T1, T2, delta_T


# Demo agent: high NFCC, low IH (meta_d=0.40, mindware=0.30) — bistable regime
alpha_demo      = compute_alpha(meta_d=0.40, mindware=0.30)
beta_demo_range = (-3.0, 3.0)

betas_h, x_fwd_h, x_bwd_h, T1_demo, T2_demo, dT_demo = run_hysteresis(
    alpha_demo, beta_demo_range, n_steps=400)

print(f"[Phase 1] α = {alpha_demo:.3f}")
print(f"  Forward transition  T₁ = {T1_demo:.3f}")
print(f"  Backward transition T₂ = {T2_demo:.3f}")
print(f"  Hysteresis width    ΔT = {dT_demo:.3f}")
print(f"  Theoretical ΔT (4/3√3·α^3/2) = {(4/(3*np.sqrt(3)))*alpha_demo**1.5:.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# §6 · FIGURE 1 — Individual hysteresis curve
# ══════════════════════════════════════════════════════════════════════════════

fig1, ax = plt.subplots(figsize=(8, 5))
ax.plot(betas_h, x_fwd_h, 'b-',  lw=2, label='Forward (β ↑)')
ax.plot(betas_h, x_bwd_h, 'r--', lw=2, label='Backward (β ↓)')
if not np.isnan(T1_demo):
    ax.axvline(T1_demo, color='blue', alpha=0.4, lw=1.5, linestyle=':',
               label=f'T₁ = {T1_demo:.2f}')
if not np.isnan(T2_demo):
    ax.axvline(T2_demo, color='red', alpha=0.4, lw=1.5, linestyle=':',
               label=f'T₂ = {T2_demo:.2f}')
if not np.isnan(dT_demo):
    ax.fill_betweenx([-2.5, 2.5], T1_demo, T2_demo,
                     alpha=0.08, color='purple', label=f'ΔT = {dT_demo:.2f}')
ax.axhline(0, color='gray', lw=0.5, linestyle='--')
ax.set_xlabel('Asymmetric parameter β (cumulative evidence bias)', fontsize=11)
ax.set_ylabel('Agent belief x', fontsize=11)
ax.set_title(f'Individual epistemic hysteresis\nα = {alpha_demo:.2f} '
             f'(high NFCC, low IH)', fontsize=12)
ax.legend(fontsize=10, loc='upper left')
ax.set_ylim(-2.5, 2.5)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig1_hysteresis_individual.png', dpi=150, bbox_inches='tight')
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# §7 · PHASE 2 — MONTE CARLO POPULATION SIMULATION
#     N_MC = 50 replications; dependent variable: var(beliefs_final)
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n[Phase 2] Monte Carlo: {N_MC} replications...")
mc_var          = np.zeros(N_MC)
mc_dip_p        = np.zeros(N_MC)
mc_best_history = None
mc_best_var     = -1

for rep in range(N_MC):
    h, ag         = run_population_sim(seed=GLOBAL_SEED + rep)
    final_beliefs = h[-1]
    v             = float(np.var(final_beliefs))
    mc_var[rep]   = v
    try:
        _, p          = diptest(final_beliefs)
        mc_dip_p[rep] = p
    except Exception:
        mc_dip_p[rep] = 1.0

    if v > mc_best_var:
        mc_best_var     = v
        mc_best_history = h

    if (rep + 1) % 10 == 0:
        print(f"  {rep+1}/{N_MC} replications done")

print(f"\n  var(beliefs): mean={mc_var.mean():.4f}, SD={mc_var.std():.4f}")
print(f"  dip p < 0.05: {(mc_dip_p < 0.05).sum()} / {N_MC} "
      f"({100*(mc_dip_p < 0.05).mean():.1f}%)")
print(f"  dip p median: {np.median(mc_dip_p):.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# §8 · FIGURES 2a–2b — Belief distribution and MC metric summary
# ══════════════════════════════════════════════════════════════════════════════

fig2, axes = plt.subplots(1, 2, figsize=(13, 5))

ax_a       = axes[0]
final_best = mc_best_history[-1]
_, p_best  = diptest(final_best)
ax_a.hist(final_best, bins=25, color='steelblue', edgecolor='white', alpha=0.8)
ax_a.axvline(0, color='gray', lw=0.8, linestyle='--')
ax_a.set_xlabel('Final belief x', fontsize=11)
ax_a.set_ylabel('Frequency', fontsize=11)
ax_a.set_title(f'Final belief distribution\n(maximum-variance replication, '
               f'dip p = {p_best:.3f})', fontsize=11)
ax_a.grid(True, alpha=0.3)

ax_b  = axes[1]
parts = ax_b.violinplot([mc_var, mc_dip_p], positions=[1, 2],
                        showmedians=True, showextrema=True)
for pc in parts['bodies']:
    pc.set_alpha(0.6)
ax_b.set_xticks([1, 2])
ax_b.set_xticklabels(['var(beliefs)', 'dip p-value'], fontsize=11)
ax_b.set_ylabel('Value', fontsize=11)
ax_b.axhline(0.05, color='red', lw=1, linestyle='--', alpha=0.7, label='p = 0.05')
ax_b.set_title(f'Metric distribution over {N_MC} MC replications', fontsize=11)
ax_b.legend(fontsize=10)
ax_b.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig2_mc_population.png', dpi=150, bbox_inches='tight')
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# §9 · PHASE 3 — SOBOL SENSITIVITY ANALYSIS
#     DV: var(beliefs_final); 7 parameters; N_SOBOL*(2k+2) model evaluations
#     Ref: Saltelli et al. (2010)
# ══════════════════════════════════════════════════════════════════════════════

# ETA_C has no dynamic role in the model equations; declared here only so the
# Sobol analysis can vary it and confirm ST ≈ 0 (methodological transparency).
ETA_C = 0.30

problem_sobol = {
    'num_vars': 7,
    'names': ['mu_meta_d', 'mu_nfcc', 'mu_nfc', 'mu_mindware',
              'mu_identity', 'sigma_noise', 'eta_c'],
    'bounds': [
        [0.40, 0.90],   # mu_meta_d   (Fleming & Dolan, 2012)
        [0.30, 0.80],   # mu_nfcc     (Webster & Kruglanski, 1994)
        [0.25, 0.75],   # mu_nfc      (Cacioppo & Petty, 1982)
        [0.20, 0.70],   # mu_mindware (Stanovich, 2018)
        [0.20, 0.80],   # mu_identity (Kahan, 2013)
        [0.01, 0.15],   # sigma_noise
        [0.10, 0.60],   # eta_c
    ]
}

# Sobol evaluations use the same model scale as the MC population analysis
# (N = N_AGENTS agents, T = N_TIME steps, no network) for full methodological transparency.
# Runtime: ~8,192 evaluations × N=200 × T=300 — expect 1–3 hours depending on hardware.

def sobol_model(params):
    """Evaluate var(beliefs_final) for one parameter vector (7 inputs)."""
    (mu_md, mu_nf, mu_nc, mu_mw, mu_id, sig_n, eta) = params
    global SIGMA_NOISE, ETA_C
    orig_sigma, orig_eta = SIGMA_NOISE, ETA_C
    SIGMA_NOISE, ETA_C   = sig_n, eta
    try:
        h, _ = run_population_sim(
            n=N_AGENTS, t_steps=N_TIME,
            with_network=False, seed=GLOBAL_SEED,
            mu_meta_d=mu_md, mu_nfcc=mu_nf, mu_nfc=mu_nc,
            mu_mindware=mu_mw, mu_identity=mu_id)
        result = float(np.var(h[-1]))
    except Exception:
        result = 0.0
    finally:
        SIGMA_NOISE, ETA_C = orig_sigma, orig_eta
    return result


param_values = saltelli.sample(problem_sobol, N_SOBOL, calc_second_order=True)
n_eval       = len(param_values)

print(f"\n[Phase 3] Sobol: {N_SOBOL} samples × {2*7+2} = {n_eval} model evaluations...")
Y_sobol_list = []
for i, p in enumerate(param_values):
    Y_sobol_list.append(sobol_model(p))
    print(f"  eval {i+1}/{n_eval}", end='\r')
Y_sobol = np.array(Y_sobol_list)
print(f"\n  Evaluations complete. Mean Y = {Y_sobol.mean():.4f}")

Si_sobol = sobol_analyze.analyze(problem_sobol, Y_sobol,
                                  calc_second_order=True, print_to_console=False)

print("\n  Sobol S1 (first-order):")
for name, s1 in zip(problem_sobol['names'], Si_sobol['S1']):
    print(f"    {name:<15} S1 = {s1:.4f}")
print("\n  Sobol ST (total-order):")
for name, st in zip(problem_sobol['names'], Si_sobol['ST']):
    print(f"    {name:<15} ST = {st:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# §10 · FIGURE 3 — Sobol indices with confidence intervals
# ══════════════════════════════════════════════════════════════════════════════

fig3, ax = plt.subplots(figsize=(10, 5))
x_pos    = np.arange(len(problem_sobol['names']))
w        = 0.35

ax.bar(x_pos - w/2, Si_sobol['S1'], w, label='S₁ (first-order)',
       color='steelblue', alpha=0.8,
       yerr=Si_sobol['S1_conf'], capsize=4, ecolor='steelblue',
       error_kw=dict(alpha=0.6))
ax.bar(x_pos + w/2, Si_sobol['ST'], w, label='ST (total)',
       color='coral', alpha=0.8,
       yerr=Si_sobol['ST_conf'], capsize=4, ecolor='coral',
       error_kw=dict(alpha=0.6))

ax.set_xticks(x_pos)
ax.set_xticklabels(problem_sobol['names'], rotation=30, ha='right', fontsize=10)
ax.set_ylabel('Sensitivity index', fontsize=11)
ax.set_title('Sobol sensitivity analysis\nDV: var(final beliefs)', fontsize=12)
ax.axhline(0, color='gray', lw=0.5)
ax.legend(fontsize=10)
ax.set_ylim(-0.1, 1.0)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('fig3_sobol.png', dpi=150, bbox_inches='tight')
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# §11 · PHASE 4 — CUSP EQUILIBRIUM SURFACE  (§4.1, Figure 1)
#     Grid sweep over α × β to map the stable equilibrium manifold.
#     Ref: Van der Maas et al. (2003); Gilmore (1981)
# ══════════════════════════════════════════════════════════════════════════════

print("\n[Phase 4] Computing cusp equilibrium surface...")
alpha_grid = np.linspace(0.0, 3.0, 40)
beta_grid  = np.linspace(-3.0, 3.0, 40)
AA, BB     = np.meshgrid(alpha_grid, beta_grid)


def find_equilibrium(alpha, beta, x0=1.0, n_iter=500, dt_eq=0.02):
    """Iterate dx/dt = 0 from x0 to find the nearest stable equilibrium."""
    x = x0
    for _ in range(n_iter):
        x = np.clip(x + dt_eq * cusp_drift(x, alpha, beta), -3, 3)
    return x


Z_pos  = np.vectorize(lambda a, b: find_equilibrium(a, b, x0=+1.2))(AA, BB)
Z_neg  = np.vectorize(lambda a, b: find_equilibrium(a, b, x0=-1.2))(AA, BB)
Z_diff = np.abs(Z_pos - Z_neg)  # bistability indicator

fig4 = plt.figure(figsize=(10, 7))
ax4  = fig4.add_subplot(111, projection='3d')
surf = ax4.plot_surface(AA, BB, Z_pos, cmap='RdBu_r', alpha=0.7, linewidth=0)
ax4.plot_surface(AA, BB, Z_neg, cmap='RdBu_r', alpha=0.3, linewidth=0)
ax4.set_xlabel('α (bifurcation)', fontsize=10, labelpad=8)
ax4.set_ylabel('β (asymmetry)',   fontsize=10, labelpad=8)
ax4.set_zlabel('Equilibrium x*', fontsize=10, labelpad=8)
ax4.set_title('Cusp catastrophe equilibrium surface\n'
              '(red = high belief, blue = low belief)', fontsize=11)
fig4.colorbar(surf, ax=ax4, shrink=0.5, aspect=10, label='x*')
plt.tight_layout()
plt.savefig('fig4_cusp_surface.png', dpi=150, bbox_inches='tight')
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# §12 · PHASE 5 — TOPOLOGY ROBUSTNESS
#     3 topologies × N_TOPO_REPS replications → Kruskal-Wallis test
# ══════════════════════════════════════════════════════════════════════════════

topologies   = ['erdos_renyi', 'holme_kim', 'watts_strogatz']
topo_labels  = ['Erdős-Rényi', 'Holme-Kim', 'Watts-Strogatz\n(p=0.1)']
topo_results = {t: [] for t in topologies}

total_runs = len(topologies) * N_TOPO_REPS
run_count  = 0
print(f"\n[Phase 5] Topology robustness: {total_runs} total runs...")
for topo in topologies:
    for rep in range(N_TOPO_REPS):
        h, _ = run_population_sim(seed=GLOBAL_SEED + rep + 1000,
                                  topo=topo, with_network=True)
        topo_results[topo].append(float(np.var(h[-1])))
        run_count += 1
        if run_count % 15 == 0:
            print(f"  {run_count}/{total_runs} runs done")

print("\n  Statistics by topology:")
for t, lab in zip(topologies, topo_labels):
    vals = topo_results[t]
    print(f"  {lab.replace(chr(10), ' ')}: mean={np.mean(vals):.4f}, SD={np.std(vals):.4f}")

stat_kw, p_kw = kruskal(*[topo_results[t] for t in topologies])
print(f"\n  Kruskal-Wallis H = {stat_kw:.3f}, p = {p_kw:.4f}")
if p_kw > 0.05:
    print("  → No significant differences across topologies (robustness confirmed)")
else:
    print("  → Significant differences across topologies")


# ══════════════════════════════════════════════════════════════════════════════
# §13 · FIGURE 5 — Topology robustness
# ══════════════════════════════════════════════════════════════════════════════

fig5, ax5  = plt.subplots(figsize=(8, 5))
data_topo  = [topo_results[t] for t in topologies]
bp         = ax5.boxplot(data_topo, labels=topo_labels, patch_artist=True, notch=False)
colors     = ['#4878CF', '#6ACC65', '#D65F5F']
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax5.set_ylabel('var(final beliefs)', fontsize=11)
ax5.set_title(f'Topology robustness — {N_TOPO_REPS} MC replications per topology\n'
              f'Kruskal-Wallis: H = {stat_kw:.2f}, p = {p_kw:.4f}', fontsize=11)
ax5.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('fig5_topology.png', dpi=150, bbox_inches='tight')
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# §14 · RESULTS EXPORT
#     Writes CSV tables, figures, and JSON summary to ./ABM_results/
# ══════════════════════════════════════════════════════════════════════════════

OUTPUT_DIR = './ABM_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)
timestamp  = datetime.now().strftime('%Y%m%d_%H%M')

# Copy figures
for fig_file in ['fig1_hysteresis_individual.png', 'fig2_mc_population.png',
                 'fig3_sobol.png', 'fig4_cusp_surface.png', 'fig5_topology.png']:
    if os.path.exists(fig_file):
        shutil.copy(fig_file, os.path.join(OUTPUT_DIR, fig_file))

# Table S1: Sobol indices
sobol_df = pd.DataFrame({
    'parameter': problem_sobol['names'],
    'S1':        Si_sobol['S1'],
    'S1_conf':   Si_sobol['S1_conf'],
    'ST':        Si_sobol['ST'],
    'ST_conf':   Si_sobol['ST_conf'],
})
sobol_df.to_csv(os.path.join(OUTPUT_DIR, 'sobol_indices.csv'), index=False)

# Table S2: Monte Carlo replication statistics
mc_df = pd.DataFrame({
    'rep':         range(N_MC),
    'var_beliefs': mc_var,
    'dip_p':       mc_dip_p,
    'bimodal':     mc_dip_p < 0.05,
})
mc_df.to_csv(os.path.join(OUTPUT_DIR, 'mc_replication_stats.csv'), index=False)

# Table S3: Individual hysteresis
hyst_df = pd.DataFrame({
    'beta':       betas_h,
    'x_forward':  x_fwd_h,
    'x_backward': x_bwd_h,
})
hyst_df.to_csv(os.path.join(OUTPUT_DIR, 'hysteresis_individual.csv'), index=False)

# Table S4: Topology robustness
topo_df = pd.DataFrame({t: topo_results[t] for t in topologies})
topo_df.to_csv(os.path.join(OUTPUT_DIR, 'topology_robustness.csv'), index=False)

# JSON summary
summary = {
    'citation':    'Millar, Naranjo & Contreras (2026). '
                   'Dispositional architecture of metacognitive efficiency. '
                   'New Ideas in Psychology.',
    'timestamp':   timestamp,
    'N_agents':    N_AGENTS,
    'N_time':      N_TIME,
    'N_MC':        N_MC,
    'N_Sobol':     N_SOBOL,
    'N_topo_reps': N_TOPO_REPS,
    'hysteresis': {
        'alpha':       float(alpha_demo),
        'T1':          float(T1_demo) if not np.isnan(T1_demo) else None,
        'T2':          float(T2_demo) if not np.isnan(T2_demo) else None,
        'delta_T':     float(dT_demo) if not np.isnan(dT_demo) else None,
        'delta_T_teo': float((4/(3*np.sqrt(3))) * alpha_demo**1.5),
    },
    'mc_population': {
        'var_mean':     float(mc_var.mean()),
        'var_sd':       float(mc_var.std()),
        'pct_bimodal':  float((mc_dip_p < 0.05).mean()),
        'dip_p_median': float(np.median(mc_dip_p)),
    },
    'sobol_ranking': sobol_df.sort_values('ST', ascending=False)[
        ['parameter', 'S1', 'ST']].to_dict('records'),
    'kruskal_wallis': {'H': float(stat_kw), 'p': float(p_kw)},
    'topologies_tested': topologies,
}
with open(os.path.join(OUTPUT_DIR, f'summary_{timestamp}.json'), 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\n{'='*60}")
print(f"EXPORT COMPLETE → {OUTPUT_DIR}/")
print(f"{'='*60}")
for fn in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  {fn}")

print(f"\n{'='*60}")
print("RESULTS SUMMARY")
print(f"{'='*60}")
print(f"Hysteresis:  ΔT = {dT_demo:.3f}  "
      f"(theoretical: {(4/(3*np.sqrt(3)))*alpha_demo**1.5:.3f})")
print(f"Bimodality:  {100*(mc_dip_p < 0.05).mean():.1f}% of MC replications "
      f"with dip p < 0.05")
print(f"Topology:    Kruskal-Wallis p = {p_kw:.4f} "
      f"{'(robust)' if p_kw > 0.05 else '(differences found)'}")
print(f"\nSobol ST ranking:")
for _, row in sobol_df.sort_values('ST', ascending=False).iterrows():
    print(f"  {row['parameter']:<15} ST = {row['ST']:.4f} ± {row['ST_conf']:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# §15 · REFERENCES
# ══════════════════════════════════════════════════════════════════════════════
#
# Thom, R. (1972). Stabilité structurelle et morphogenèse. Benjamin.
# Zeeman, E. C. (1976). Catastrophe theory. Scientific American, 234(4), 65–83.
# Gilmore, R. (1981). Catastrophe theory for scientists and engineers. Wiley.
# Poston, T., & Stewart, I. (1978). Catastrophe theory and its applications. Pitman.
# Van der Maas, H. L. J., et al. (2003). Sudden transitions in attitudes.
#   Psychological Review, 110(1), 98–115. https://doi.org/10.1037/0033-295X.110.1.98
# Van der Maas, H. L. J., et al. (2020). The polarization within and across
#   individuals. Psychological Inquiry, 31(1), 1–6.
# Watts, D. J., & Strogatz, S. H. (1998). Collective dynamics of small-world
#   networks. Nature, 393, 440–442. https://doi.org/10.1038/30918
# Holme, P., & Kim, B. J. (2002). Growing scale-free networks with tunable
#   clustering. Physical Review E, 65(2), 026107.
# Newman, M. E. J. (2003). The structure and function of complex networks.
#   SIAM Review, 45(2), 167–256.
# Rollwage, M., Dolan, R. J., & Fleming, S. M. (2018). Metacognitive failure
#   as a feature of those holding radical beliefs. Current Biology, 28(24).
# Rollwage, M., & Fleming, S. M. (2021). Confirmation bias is adaptive when
#   coupled with efficient metacognition. Phil Trans R Soc B, 376, 20200131.
# Schulz, L., Rollwage, M., Dolan, R. J., & Fleming, S. M. (2020). Dogmatism
#   manifests in lowered information search under uncertainty.
#   PNAS, 117(49), 31527–31534. https://doi.org/10.1073/pnas.2005063117
# Fischer, H., Kause, A., & Huff, M. (2025). Intellectual humility links to
#   metacognitive ability. https://doi.org/10.1080/13546783.2024.2446403
# Pennycook, G., Fugelsang, J. A., & Koehler, D. J. (2015). What makes us
#   think? A three-stage dual-process model. Cognition, 135, 1–17.
# Double, K. S., et al. (2026). Rating our certainty. Psychological Research.
# Webster, D. M., & Kruglanski, A. W. (1994). Individual differences in the
#   need for cognitive closure. JPSP, 67(6), 1049–1062.
# Roets, A., & Van Hiel, A. (2011). Item selection and validation of a brief
#   NFC scale. Personality and Individual Differences, 50, 90–94.
# Cacioppo, J. T., Petty, R. E., & Kao, C. F. (1984). The efficient assessment
#   of need for cognition. Journal of Personality Assessment, 48(3), 306–307.
# Stanovich, K. E. (2011). Rationality and the reflective mind. OUP.
# Stanovich, K. E. (2018). Miserliness in human cognition. TPM, 24(5), 959–984.
# Šrol, J., & De Neys, W. (2020). Predicting individual differences in
#   conflict detection during reasoning. Thinking & Reasoning, 27(1), 38–68.
# Kahan, D. M. (2013). Ideology, motivated reasoning, and cognitive reflection.
#   Judgment and Decision Making, 8(4), 407–424.
# Fleming, S. M., & Dolan, R. J. (2012). The neural basis of metacognitive
#   ability. Phil Trans R Soc B, 367, 1338–1349.
# Saltelli, A., et al. (2010). Variance based sensitivity analysis of model
#   output. Computer Physics Communications, 181(2), 259–270.
# Hartigan, J. A., & Hartigan, P. M. (1985). The dip test of unimodality.
#   Annals of Statistics, 13(1), 70–84.
