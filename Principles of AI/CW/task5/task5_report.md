# Task 5: Neural Networks and Reasoning Under Uncertainty

## Part A: Neural Network Implementation (Victim Perception Model)

### A.1 Dataset Simulation, Exploratory Analysis and Anti-Leakage Preprocessing
To give Task 1's autonomous rescue drones learned casualty-detection capability, `1,600` room telemetry scans were simulated (`task5/task5_victim_uncertainty.ipynb`, seed `42`) across four numeric channels: `thermal_c` (°C), `motion_score` (`0` to `1`), `vibration_rms`, and `structural_damage` (`0` to `1`). Class distribution is imbalanced (`75.0%` empty rooms `Victim Unlikely = 1,200` against `25.0%` occupied rooms `Victim Likely = 400`) with zero missing values or duplicate records. Exploratory charts (Fig. 5.1) reveal why rigid linear thresholds break down: occupied rooms average `29.85°C` against `23.01°C` for empty rooms, yet severe structural collapse (`damage > 0.70`) attenuates body heat and physical movement simultaneously. Meanwhile, unconscious or pinned victims show minimal motion (`< 0.25`) paired with faint rhythmic tapping vibration (`0.71` vs `0.33` RMS), whereas `12%` of empty rooms contain hot machinery debris (`~31°C`) that mimics human body heat.

To prevent any distribution leakage before feature scaling, rows were divided using stratified partitioning (`70/15/15`: `1,120` train, `240` validation, `240` test, keeping exact `75%/25%` proportions across all splits). `StandardScaler` was fitted exclusively on `X_train`, then applied using fixed training statistics to unseen validation and held-out test partitions.

### A.2 Architecture, Activations and Loss Justification
`RoomVictimNet` implements a regularised 3-layer PyTorch neural network (`4 -> 32 -> 16 -> 1`):
- **Compact Hidden Width (`32 -> 16`):** Two hidden layers capture non-linear cross-sensor interactions (for example, pairing faint acoustic tapping vibration with heat shielding under collapsed ceilings) while remaining compact enough to avoid overfitting `1,120` training scans.
- **ReLU and Dropout (`p = 0.20`):** ReLU prevents vanishing gradients across depth, whereas `Dropout(p = 0.20)` zeroes out `20%` of hidden activations during training to curb neuron co-adaptation and directly drive Part B's stochastic inference passes.
- **Cost-Sensitive Logit Loss (`BCEWithLogitsLoss(pos_weight = 3.00)`):** Operates directly on raw logits for numerical stability while penalising missed casualties (False Negatives) three times more heavily than false-alarm inspections to counter the `3:1` class skew.

### A.3 Training Convergence, Confusion Matrix and Test Performance
Training with `Adam` (`lr = 0.008`, `weight_decay = 1e-4`, `120` epochs) converged smoothly with zero overfitting gap (`95.98%` train vs `95.00%` val accuracy, loss `0.1560` vs `0.1454`, Fig. 5.2). Evaluated once on unseen test rooms (`N = 240`), standard deterministic forward inference achieved **`97.08%` accuracy**, **`93.44%` precision**, **`95.00%` victim recall**, **`5.00%` miss rate (FNR)**, **`0.9421` F1-score**, and **`0.9926` ROC-AUC**, producing held-out matrix `[[176, 4], [3, 57]]` (`3` missed victims against `4` low-cost false alarms).

| Metric (Held-Out Test, N=240) | Accuracy | Precision | Victim Recall | FNR | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Deterministic Forward Pass | 0.9708 | 0.9344 | 0.9500 | 0.0500 | 0.9421 | 0.9926 |

---

## Part B: Quantifying Uncertainty in the Network's Predictions

### B.1 Why a Single Sigmoid Output Is Not Calibrated Confidence
A deterministic classifier ending in a single `sigmoid` or `softmax` unit produces one point probability $p = \sigma(z) \in (0, 1)$ computed from fixed weights $\theta$. Because piecewise-linear ReLU activations extrapolate unbounded linear hyperplanes outside seen training manifolds, unfamiliar, noisy, or contradictory sensor inputs trigger huge internal logits ($|z| \gg 0$), pushing $\sigma(z)$ tightly near `0.000` or `1.000` with zero epistemic warning. Even intermediate outputs near `0.5` conflate overlapping class noise (aleatoric ambiguity) with genuine ignorance in unvisited feature regions. In life-critical disaster response, a falsely confident negative (`p ≈ 0.01` behind heavy rubble) directs the drone to bypass an occupied room unchecked, making calibrated uncertainty estimation vital.

### B.2 Monte Carlo Dropout Uncertainty Implementation
Following Gal and Ghahramani (2016), **Monte Carlo (MC) Dropout** (`mc_predict`) extracts predictive uncertainty directly from a single trained neural network without training an expensive separate ensemble of models. At test time, batch statistics remain frozen (`model.eval()`) while `Dropout(p = 0.20)` stays active across $T = 100$ stochastic forward passes, generating `100` randomly thinned sub-networks inspecting each identical room telemetry vector. Averaging those `100` outputs yields mean probability $\bar{p}$, sample spread $\sigma$ (epistemic disagreement), predictive entropy $H(\bar{p}) \in [0, 1]$, and normalised confidence $C = 1 - H(\bar{p}) \in [0, 1]$. Any prediction obeying `C < 0.75` or `σ > 0.08` triggers a **`[RE-CHECK!]`** alert.

| Diagnostic Test Case (`thermal, motion, vib, damage`) | Single `p` | MC Mean | MC Std ($\sigma$) | Entropy $H$ | Confidence $C$ | Decision |
|---|---:|---:|---:|---:|---:|---|
| 1. Clear Victim Likely (`36.2, 0.85, 0.72, 0.60`) | 1.000 | 1.000 | 0.000 | 0.001 | 0.999 | Victim Likely |
| 2. Clear Victim Unlikely (`21.5, 0.04, 0.10, 0.15`) | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | Victim Unlikely |
| 3. Ambiguous Conflicting (`29.2, 0.06, 0.38, 0.88`) | 0.369 | 0.370 | 0.105 | 0.951 | 0.049 | Unlikely `[RE-CHECK!]` |
| 4. OOD Contradictory (`5.0, 0.90, 1.45, 0.75`) | 1.000 | 0.936 | 0.181 | 0.345 | 0.655 | Likely `[RE-CHECK!]` |

### B.3 Behaviour Across Test Cases and Confidence Sensibility
Resulting uncertainties match operational rescue expectations across all four diagnostic probes. In clear Cases `1` and `2`, all `100` thinned sub-networks agree almost completely (`σ = 0.000`, `C >= 0.999`), allowing the autonomous drone to proceed immediately without unnecessary hover delays. On conflicting Case `3` (warm `29.2°C` hidden behind `0.88` structural collapse and `0.06` motion), deterministic single-pass inference quietly predicts `Unlikely` (`0.369`), whereas MC Dropout reveals sharp sub-model weight disagreement (`σ = 0.105`), near-maximal Shannon entropy (`H = 0.951`), and negligible confidence (`C = 0.049`), rightly triggering a closer hover scan. Crucially, on impossible Case `4` (`5.0°C` freezing air alongside heavy floor vibration), deterministic sigmoid output claims `1.000` certainty while MC Dropout flags wide variance (`σ = 0.181`, `C = 0.655`) and warns `[RE-CHECK!]`. Across all `240` held-out test rooms (Fig. 5.3), `195` high-confidence rooms (`C >= 0.75`) achieve `99.5%` test accuracy compared against only `86.7%` across `45` flagged boundary rooms, validating calibrated triage discrimination across unseen room scans.

---

## Part C: Reasoning Under Uncertainty and Critical Analysis

### C.1 Sensor Corruption and Hardware Outage Behaviour
Testing `RoomVictimNet` on noisy and failing telemetry (`N = 240`) exposes dangerous hardware failure modes. Injecting strong field jitter (`+1.0 std`) lowers test accuracy from `97.1%` to `83.8%` and more than triples missed casualties (`FNR` rises `5.0%` to `16.7%`), while MC spread rises from `0.026` to `0.034`. Worse still, clamping thermal input to `0.0°C`, or zeroing both thermal and motion probes simultaneously, collapses accuracy to the `75.0%` majority rate with **`0.0%` victim detection (`FNR = 100.0%`)** and illusory `0.999` confidence (`σ = 0.001`), because `0.0°C` lies five standard deviations below the `24.72°C` training average and pushes every dropout mask deep into negative saturation.

| Test Condition (`N = 240`) | Accuracy | Victim Recall | FNR | Mean Confidence | Mean MC Std |
|---|---:|---:|---:|---:|---:|
| Clean Telemetry | 0.971 | 0.950 | 0.050 | 0.841 | 0.026 |
| Heavy Noise (`+1.0 std`) | 0.838 | 0.833 | 0.167 | 0.836 | 0.034 |
| Failed Thermal (`thermal = 0`) | 0.750 | 0.000 | 1.000 | 0.999 | 0.001 |
| Dual Outage (`therm = mot = 0`) | 0.750 | 0.000 | 1.000 | 0.999 | 0.001 |

### C.2 Contemporary Approach: Conformal Prediction
Moving beyond heuristic dropout thresholds, **Conformal Prediction** from (Vovk, Gammerman & Shafer, 2005) and (Angelopoulos & Bates, 2023) calibrates prediction nonconformity score quantiles on a separate held-out calibration split and wraps any trained classifier into valid prediction sets $\mathcal{C}(X) \subseteq \{\text{Unlikely}, \text{Likely}\}$. Under standard exchangeability assumptions across unseen deployments, conformal calibration guarantees finite-sample marginal coverage $P(Y \in \mathcal{C}(X)) \ge 1 - \alpha$ and automatically issues an explicit **uncertain double set `{Unlikely, Likely}`** on ambiguous, borderline, or unfamiliar rooms without expensive model retraining.

---

## Part D: Critical Reflection

### D.1 Utility-Based Agent Confidence Integration
Feeding MC Dropout bounds into Task 1's **utility-based rescue agent** quantifies directly how calibrated uncertainty improves life-saving triage decisions. Applying asymmetric disaster utilities (`FN = -100` missed casualty, `FP = -8` false entry) plus a `-4` battery hover re-check (resolving `90%` of borderline uncertainty whenever `C < 0.75` or `σ > 0.08` and safe dock battery headroom remains) cuts noisy-telemetry misses (`+1.0 std`) by **`40%`** (`10` down to `6` misses across `51/240` scans), raising expected mission utility from **`-3.05` to `-1.43`**. On clean telemetry, always applying fixed checks trims misses (`3` to `2` over `45/240` scans) while dipping net utility slightly (`0.99` to `0.80`) due to extra `-4` penalties on empty rooms, showing clearly why operational re-check thresholds should adapt dynamically to remaining battery headroom and ambient sensor noise levels.

### D.2 Fundamental MC Dropout Limitation and Technical Upgrade
The fundamental failure observed in Part C stems from a core mathematical limit: **MC Dropout only jitters weights inside one single local optimisation basin** (Lakshminarayanan, Pritzel & Blundell, 2017). When broken hardware emits `thermal_c = 0.0°C`, every thinned sub-network shifts together inside the same negative logit half-space (`C = 0.999`, `FNR = 100%`).

Three targeted safety upgrades resolve this hardware vulnerability reliably in practice:
1. **Sensor-Health Flags and Outage Augmentation:** Append explicit binary hardware status indicators (`thermal_valid`, `motion_valid`) and train with random channel masking so inference relies smoothly upon `vibration_rms` and `structural_damage` whenever thermal probes fail.
2. **Deep Ensemble (`M = 5` Independent Networks):** Training five independently initialised models spans distinct optimisation basins to expose genuine epistemic variance across unfamiliar input regions.
3. **Out-of-Bounds Gate plus Split Conformal Wrapper:** Pair a `> 3σ` telemetry fault detector with **Split Conformal Prediction** ($\alpha = 0.05$) so broken probes trigger explicit **abstain and inspect** warnings rather than silent missed casualties.
