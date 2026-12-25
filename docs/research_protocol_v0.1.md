# Research Protocol v0.1: The Post-Distillation Plasticity Paradox

**Target Venue**: *Nature Machine Intelligence* (Article)  
**Version**: v0.1 (2026-12-25)  
**Scope**: Multimodal & language reasoning models under Multi-Teacher On-Policy Distillation (MOPD) followed by Reinforcement Learning with Verifiable Rewards (RLVR).

## 1. Core Scientific Thesis

Multi-Teacher On-Policy Distillation (MOPD) substantially improves single-sample reasoning accuracy (`Pass@1`), yet subsequent RLVR routinely stalls (e.g., `+0.5–0.7 pp` across 193K prompts in M³OPD-Reasoner; flatline `66.13 → 66.07` in mixed GSPO) or collapses abruptly after transient gains (e.g., T4 DAPO rising `74.98% → 78.28%` at step 100 before collapsing to `54.38%` at step 200 and `22.86%` at step 250 with format survival dropping `98.83% → 62.50% → 25.50%`).

We hypothesize **The Post-Distillation Plasticity Paradox**: MOPD does *not* fail downstream RL merely by lowering aggregate policy entropy or inducing token-level teacher conflict (both already shown insufficient or falsified in 2026 literature). Instead, MOPD traps the student in a **high-accuracy, low-plasticity, narrow-basin equilibrium** governed by three coupled mechanisms:

1. **Forking-Token Support Contraction**: Mode-seeking distillation compresses probability mass at high-leverage branching ("forking") decision points, shrinking `Pass@k` support coverage and emptying the active intra-group variance zone (`0 < c < n`) without visibly collapsing global mean entropy.
2. **Tail-Covariance-Driven Suffix-to-Prefix Avalanche**: Under RL, an ultra-sparse tail of extreme policy–advantage covariance tokens ($\alpha \le 10^{-3}$) coupled with long-horizon truncation triggers entropy spikes that propagate **back-to-front (suffix-to-prefix)**, destroying output formatting and collapsing policy performance.
3. **Asymmetric Cross-Domain Subspace Locking**: Reasoning domains (Math/Science) and perception/instruction/table domains exhibit near-orthogonal task vectors and >25× token-length skew; RL updates along one domain exit the narrow distilled basin of orthogonal domains unless constrained in subspace.

## 2. Literature Grounding (Proven vs. Falsified)

| Finding / Claim | Verified Evidence (Full-Text Audit) | Reference |
| :--- | :--- | :--- |
| Aggregate entropy is insufficient to explain post-OPD RL plasticity | OPD→RLVR (`38.53–43.11%`) beats SFT→RLVR (`33.36–36.80%`) even when initial global entropy overlaps; over-distilling past step 50 degrades downstream RLVR (`43.11% → 38.5–40.8%`). | Acikgoz et al. (Sep 2026), arXiv:2609.31900 |
| Token-level multi-teacher conflict is NOT the primary failure cause | Mean token log-prob range across teachers is only `0.126` nat (`0.62%` > 1 nat); conflict masking hurts (`-0.52` to `-0.75`). True distillation skew is >25× length/token-share imbalance. | Gao et al. (Aug 2026), Open-MOPD, arXiv:2608.19098 |
| Long-CoT OPD exhibits suffix-to-prefix depth collapse | Entropy spikes propagate suffix-to-prefix at 10K–15K tokens; teacher continuation gain over student prefix decays monotonically (`+0.3659` at 1K → `+0.0237` at 16K). | Li et al. (Apr 2026), arXiv:2604.13016 |
| Fusion paradigms reweight without expanding `Pass@k` support | Merge, Mix-RL, and MOPD all satisfy `pass@32 = base`; Math–Sci vectors align (`21.7–50.7×10⁻³`) while IF/Agent are near-orthogonal (`≤2.3×10⁻³`). | Wu et al. (Aug 2026), arXiv:2608.27409 |
| Hard-prompt filtering alone fails after multimodal MOPD | M³OPD-Reasoner (Qwen3.5-9B, 193K prompts, GSPO) adds `+0.7` overall (`75.2→75.9`); filtering to hard prompts (`h≤4`) regresses (`74.2→74.1`). | Trung et al. (Nov 2026), arXiv:2611.23034v2 |
| Forking tokens & tail covariance govern RL entropy dynamics | Top 20% high-entropy tokens (`H_t > 0.672`) drive RL; $\Delta \mathcal{H} \approx -\eta\,\mathrm{Cov}(\log\pi, A)$, where top `0.02%` tokens carry >1,800× mean covariance; zero-entropy-flow reweighting lifts both `Pass@1` and `Pass@64`. | Wang et al. (2025), arXiv:2506.01939v2; Cui et al. (2025), arXiv:2505.22617v1; Xu et al. (2026), OPEFO, arXiv:2605.11491v1 |
| RS-SFT is a mandatory baseline against MOPD | Tuned rejection-sampling SFT nearly matches MOPD in-domain at `1/15–1/23×` compute, though suffering larger OOD drops with large teachers. | Xie et al. (Oct 2026), arXiv:2610.04272v1 |

## 3. Mathematical Formalization

### 3.1 Support–Plasticity Decomposition
For problem $x \sim \mathcal{D}$, sampling budget $k$ (default $k=64$, paired with $k=1$), and binary verifier $V(x,y)\in\{0,1\}$, let $n$ rollouts produce $c(x)$ correct completions. Using the unbiased estimator $\widehat{\text{Pass}@k}(x) = 1 - \binom{n-c}{k}/\binom{n}{k}$, define:
- **Support Coverage Set**: $\mathcal{S}_k(\pi) = \{x \in \mathcal{D} : \widehat{\text{Pass}@k}_\pi(x) \ge 1 - \epsilon\}$ (default $\epsilon = 0.05$).
- **Support Erosion**: $\mathcal{E}_k(\pi_{\text{base}}\to\pi_{\text{mopd}}) = P(x\in\mathcal{S}_k(\pi_{\text{base}})\land x\notin\mathcal{S}_k(\pi_{\text{mopd}}))$.
- **Active Gradient Zone** (for RL group size $G=8$): $\mathcal{Z}_{\text{var}}(\pi) = \{x : 0 < c_G(x) < G\}$.
- **Post-Distillation Plasticity Index** under fixed RL budget $B$:
$$\Pi_B(\pi_0) = \mathbb{E}_{x\sim\mathcal{D}}\big[\widehat{\text{Pass}@1}_{\pi_T}(x) - \widehat{\text{Pass}@1}_{\pi_0}(x)\big], \quad \Delta\mathcal{S}_k(\pi_0) = \mathbb{E}_{x\sim\mathcal{D}}\big[\widehat{\text{Pass}@k}_{\pi_T}(x) - \widehat{\text{Pass}@k}_{\pi_0}(x)\big]$$

### 3.2 Forking-Token Entropy Spectrum & Tail Covariance Concentration
At generation step $t$ of trajectory $y=(y_1,\dots,y_L)$, exact vocabulary entropy is $H_t = -\sum_{v\in\mathcal{V}} \pi_\theta(v|x,y_{<t})\log \pi_\theta(v|x,y_{<t})$. Define:
- **Forking Token Set**: $\mathcal{F}_\tau(y) = \{t : H_t \ge Q_{1-\tau}(H)\}$ ($\tau=0.20$).
- **Token-Level Entropy-Dissipation Covariance**:
$$c_t = \big(\log\pi_\theta(y_t|x,y_{<t}) - \overline{\log\pi}\big)\cdot\big(\hat{A}_t - \bar{A}\big)$$
- **Forking Entropy Retention**: $R_{\text{fork}}(s) = \mathbb{E}_{t\in\mathcal{F}_{0.2}}[H_t^{(s)}] / \mathbb{E}_{t\in\mathcal{F}_{0.2}}[H_t^{(0)}]$.
- **Tail Covariance Concentration**:
$$\kappa_\alpha(s) = \frac{\mathbb{E}[c_t \mid c_t \ge Q_{1-\alpha}(c)]}{\mathbb{E}[|c_t|]}, \quad \alpha \in \{10^{-3}, 5\times 10^{-4}\}$$

### 3.3 Suffix-to-Prefix Drift Operator
Partition every completion into $M=10$ normalized positional bins $u = t/L \in [0,1]$ ($b_1,\dots,b_{10}$) and stratify by length bucket $L \in \{[0,2\text{k}), [2\text{k},4\text{k}), [4\text{k},8\text{k}]\}$ plus truncation flag `truncated`. Define positional entropy drift $\Delta H(s,m) = \bar{H}_{s,m} - \bar{H}_{0,m}$ and **Suffix-to-Prefix Lead**:
$$\Delta s_{\text{lead}} = s_{\text{prefix}}(\delta_H) - s_{\text{suffix}}(\delta_H)$$
where $s_{\text{suffix}}$ and $s_{\text{prefix}}$ are the first RL steps at which mean drift in $m\in\{8,9,10\}$ and $m\in\{1,2,3\}$ exceed threshold $\delta_H$. $\Delta s_{\text{lead}} > 0$ quantifies back-to-front avalanche propagation.

### 3.4 Cross-Domain Geometry & Principled Phase-3 Update
For domains $d \in \mathcal{M}$ with gradient $g_d = \nabla_\theta \mathcal{L}_d$ and token share $\omega_d = N_d^{\text{tok}} / \sum_{d'} N_{d'}^{\text{tok}}$:
- **Cross-Domain Alignment**: $\Gamma_{d,d'} = \frac{\langle g_d, g_{d'} \rangle}{\|g_d\|\|g_{d'}\|}$.
- **Basin Sharpness Proxy**: $\sigma_{\text{basin}}(\theta; \rho) = \mathbb{E}_{\|\epsilon\|_2=\rho}[\mathcal{L}(\theta+\epsilon) - \mathcal{L}(\theta)]$.

The unified Phase-3 algorithm (**Plasticity-Preserving Post-MOPD RL**) maps 1-to-1 onto the three mechanisms:
1. **Covariance-Bounded Sequence Trust Region**: GSPO sequence-level importance ratio combined with tail-covariance masking $m_t^{\text{cov}} = \mathbb{I}[c_t < Q_{1-\alpha}(c)]$ (or closed-form zero-entropy-flow weights $\lambda_t^*$).
2. **Slow-Fast Subspace Projection**: EMA slow anchor $\theta_{\text{slow}} \leftarrow \beta \theta_{\text{slow}} + (1-\beta)\theta$, inverse token-share balancing $\omega_d^{-1}$, and orthogonal gradient projection $\tilde{g}_d = g_d - \frac{\langle g_d, g_{d'}\rangle}{\|g_{d'}\|^2} g_{d'}$ whenever $\Gamma_{d,d'} < 0$.
3. **On-Demand Support-Boundary Prefix Recovery**: For persistent `0/8` prompts only, condition rollouts on an offline teacher branching prefix $y_{1:\gamma L}^{\text{teacher}}$ ($\gamma \in [0.1, 0.2]$) until unconditional student rollouts enter $\mathcal{Z}_{\text{var}}$, then withdraw guidance.

## 4. Four-Phase Experimental Plan & Figure Blueprint

- **Phase 1 (Diagnostic Probe Ladder — Zero Training Cost)**: Run Probes A–D across `Base`, `RS-SFT`, `T4 MOPD` (step checkpoints), `T4 DAPO` (steps 0/100/200/250), and `M³OPD-Reasoner` (Qwen3.5-9B).
- **Phase 2 (Controlled Causal Interventions)**: (I1) MOPD stopping-step sweep; (I2) RS-SFT vs Reverse-KL MOPD vs JSD/Skew-KL MOPD handoff; (I3) Top-`0.05%` tail-covariance-only intervention on T4 DAPO; (I4) Controlled split of `0/8` prompts (pure RL vs prefix-recovered RL).
- **Phase 3 (Principled Post-MOPD RL Validation)**: Full evaluation on T4 (targeting B6 Math `>58.98%`, Comp `>78.34%`), M³OPD-Reasoner (breaking the `+0.7 pp` ceiling), and a cross-scale/text control with multi-seed CIs (`>=3` seeds on key interventions).
- **Phase 4 (OOD Transfer & Failure Boundary Phase Diagram)**: Contamination-free OOD scientific/medical multimodal reasoning transfer + explicit phase diagram mapping where post-MOPD RL succeeds vs. fails (teacher–student divergence vs. cross-domain orthogonality).

### Target NMI Figures
- **Fig. 1**: The Post-Distillation Plasticity Paradox (T4 + M³OPD-Reasoner empirical trajectories + over-distillation inverted-U curve).
- **Fig. 2**: Diagnostic Probe Ladder (falsifying aggregate entropy & token conflict; establishing $\kappa_\alpha$, $\Delta s_{\text{lead}}$, and $\Gamma_{d,d'}$ as early-warning predictors).
- **Fig. 3**: Controlled Causal Interventions (factorial ablations with multi-seed bootstrap CIs & mixed-effects tests).
- **Fig. 4**: Plasticity-Preserving Post-MOPD RL across backbones/scales (`Pass@1` & `Pass@64` Pareto frontier).
- **Fig. 5**: OOD Scientific Multimodal Transfer & Failure Boundary Phase Diagram.

## 5. Cross-Disciplinary Theoretical & Engineering Foundations (Candidate Extensions for v0.2)

To avoid incremental RLVR heuristics and strengthen the NMI scientific framing, Phase 2–3 interventions draw directly from five established mathematical, physical, and control-engineering frameworks:

1. **Metallurgical Quenching–Tempering / Statistical Physics (Post-MOPD Tempering)**:
   - *Analogy*: MOPD acts as rapid quenching—maximizing `Pass@1` hardness while locking residual stress into sharp local minima (high $\sigma_{\text{basin}}$), causing brittle fracture (Step-200 collapse) under RL forcing.
   - *Operational Hypothesis*: Insert a brief **tempering / rejuvenation stage** between MOPD and RL (e.g., low-rank shrink-and-perturb or high-temperature $T>1.2$ self-replay focused on forking tokens; mathematically aligned with Entropic SGD / SAM) to flatten basin curvature before RL begins.
2. **Information Geometry & Interior-Point Optimization (Simplex Boundary Barriers)**:
   - *Analogy*: Mode-seeking reverse-KL pushes branching probabilities onto the faces/vertices of the probability simplex where Shannon gradients vanish or Fisher metrics blow up.
   - *Operational Hypothesis*: Replace or regularize standard KL geometry at forking tokens with a Tsallis / $q$-exponential or log-barrier repulsive potential so branching decisions stay strictly in the interior of the simplex.
3. **Control Theory (Control Barrier Functions & Anti-Windup)**:
   - *Analogy*: Step 100→200 length explosion and format collapse mirror integrator windup and positive-feedback instability.
   - *Operational Hypothesis*: Define an explicit safe set $\mathcal{C} = \{\theta : R_{\text{fork}}(\theta) \ge r_{\min} \land P_{\text{fmt}}(\theta) \ge p_{\min} \land \kappa_\alpha(\theta) \le \kappa_{\max}\}$ and project nominal RL updates via closed-form minimum-norm CBF-QP whenever predicted step drift exits $\mathcal{C}$.
4. **Optimal Transport (Wasserstein Mass Transport Beyond Absolute Continuity)**:
   - *Analogy*: KL divergence requires $\mathrm{supp}(\pi) \subseteq \mathrm{supp}(\pi_{\text{ref}})$; once MOPD zeros out a valid reasoning branch, KL distance becomes $+\infty$.
   - *Operational Hypothesis*: Formalize on-demand teacher prefix recovery (or semantic top-$K$ step matching) as discrete Wasserstein/Sinkhorn mass transport across disjoint supports.
5. **Dynamical Systems & Ecology (Niche Partitioning)**:
   - *Analogy*: Long-CoT Math and short-response Perception/Table domains compete for shared parameter bandwidth under RL selection pressure, triggering competitive exclusion.
   - *Operational Hypothesis*: Enforce inverse token-share conservation ($\omega_d^{-1}$) alongside domain-orthogonal low-rank subspace updates.

