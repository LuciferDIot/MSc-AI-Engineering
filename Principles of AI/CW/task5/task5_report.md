# Task 5: Neural Networks and Reasoning Under Uncertainty

## Part A: Neural Network Implementation (Victim Perception Model)

### A.1 Dataset Simulation, Exploratory Analysis and Anti-Leakage Preprocessing
To give Task 1's autonomous rescue drones learned casualty-detection capability, `1,600` room sensor readings were simulated (`task5/task5_victim_uncertainty.ipynb`, seed `42`) across four telemetry features: `thermal_c` (°C), `motion_score` (`0` to `1`), `vibration_rms`, and `structural_damage` (`0` to `1`). Labels contain `75.0%` empty rooms (`Victim Unlikely = 1,200`) and `25.0%` occupied rooms (`Victim Likely = 400`), with zero missing entries or duplicate rows. Data charts (Fig. 5.1) reveal why simple straight-line rules break down: occupied rooms average `29.85°C` against `23.01°C` for empty rooms, yet heavy rubble (`damage > 0.70`) blocks both body heat and movement. Meanwhile, unconscious or pinned victims show minimal motion (`< 0.25`) alongside faint tapping vibration (`0.71` vs `0.33` RMS), whereas `12%` of empty rooms contain hot debris (`~31°C`) that mimics body heat.

To avoid data leakage from unseen partitions before feature scaling, rows were divided using stratified sampling (`70/15/15`: `1,120` train, `240` validation, `240` test, preserving the exact `75%/25%` class balance inside every partition). `StandardScaler` was fitted strictly on `X_train` alone, then applied using those fixed training means and variances to unseen validation and test inputs.

### A.2 Architecture, Activations and Loss Justification
`RoomVictimNet` implements a compact regularized 3-layer PyTorch neural network (`4 -> 32 -> 16 -> 1`):
- **Hidden Size (`32 -> 16`):** Two hidden layers learn non-linear sensor combinations (for instance, recognizing when rhythmic tapping vibration signals an unconscious victim even when thick rubble hides body heat) while keeping parameter count small enough to avoid memorizing `1,120` training observations.
- **ReLU and Dropout (`p = 0.20`):** ReLU activations keep training signals flowing cleanly without vanishing across depth, while `Dropout(p = 0.20)` switches off `20%` of hidden neurons randomly during training so weights do not over-rely on single cues and directly support Part B's uncertainty checks.
- **Cost-Sensitive Loss (`BCEWithLogitsLoss(pos_weight = 3.00)`):** Operating directly on raw model logits keeps gradient arithmetic stable, while `pos_weight = 3.00` balances the `3:1` class skew by weighting every missed victim (False Negative) three times higher than a false-alarm room check.

### A.3 Training Convergence, Test Performance and Confusion Matrix
Training with `Adam` (`lr = 0.008`, `weight_decay = 1e-4`, `120` epochs) converged smoothly with zero overfitting gap: training and validation accuracy climbed steadily together (`95.98%` vs `95.00%`) as loss declined (`0.1560` vs `0.1454`, Fig. 5.2). Evaluated once on unseen test rooms (`N = 240`), standard inference achieved **`97.08%` accuracy**, **`93.44%` precision**, **`95.00%` victim recall**, **`5.00%` miss rate (FNR)**, **`0.9421` F1-score**, and **`0.9926` ROC-AUC**, giving test matrix `[[176, 4], [3, 57]]` (only `3` missed casualties against `4` low-cost false alarms).

| Metric (Held-Out Test, N=240) | Accuracy | Precision | Victim Recall | FNR | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Deterministic Forward Pass | 0.9708 | 0.9344 | 0.9500 | 0.0500 | 0.9421 | 0.9926 |

---

## Part B: Quantifying Uncertainty in the Network's Predictions

### B.1 Why a Single Sigmoid Output Is Not Calibrated Confidence
A standard classifier ending in a single `sigmoid` or `softmax` unit emits only one deterministic guess $p = \sigma(z) \in (0, 1)$ computed from one fixed set of weights θ. Because ReLU hidden layers stretch linear decision boundaries outward far beyond seen training examples, strange, conflicting, or unfamiliar sensor inputs often trigger huge internal scores ($|z| \gg 0$), pushing $\sigma(z)$ tightly near `0.000` or `1.000` with no sign of doubt. Even a middling score near `0.5` blends together natural sensor noise (overlapping classes) and true ignorance in unseen regions. In a life-saving rescue flight, a falsely confident false negative (`p ≈ 0.01` under heavy rubble) commands the drone to bypass an occupied room without checking twice, making principled uncertainty estimation essential.

### B.2 Monte Carlo Dropout Uncertainty Implementation
Following Gal and Ghahramani (2016), **Monte Carlo (MC) Dropout** (`mc_predict`) measures model doubt without training separate network copies. During evaluation, layer statistics stay fixed (`model.eval()`) while `Dropout(p = 0.20)` remains switched ON across $T = 100$ forward passes, producing `100` slightly varied thinned sub-models inspecting the same room vector. Combining those `100` guesses produces mean prediction $\bar{p}$, spread $\sigma$ (sub-network disagreement), predictive entropy $H(\bar{p}) \in [0, 1]$, and normalized confidence $C = 1 - H(\bar{p}) \in [0, 1]$. Any room with `C < 0.75` or `σ > 0.08` raises a **`[RE-CHECK!]`** warning.

| Diagnostic Test Case (`thermal, motion, vib, damage`) | Single `p` | MC Mean | MC Std ($\sigma$) | Entropy $H$ | Confidence $C$ | Decision |
|---|---:|---:|---:|---:|---:|---|
| 1. Clear Victim Likely (`36.2, 0.85, 0.72, 0.60`) | 1.000 | 1.000 | 0.000 | 0.001 | 0.999 | Victim Likely |
| 2. Clear Victim Unlikely (`21.5, 0.04, 0.10, 0.15`) | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | Victim Unlikely |
| 3. Ambiguous Conflicting (`29.2, 0.06, 0.38, 0.88`) | 0.369 | 0.370 | 0.105 | 0.951 | 0.049 | Unlikely `[RE-CHECK!]` |
| 4. OOD Contradictory (`5.0, 0.90, 1.45, 0.75`) | 1.000 | 0.936 | 0.181 | 0.345 | 0.655 | Likely `[RE-CHECK!]` |

### B.3 Behaviour Across Test Cases and Confidence Sensibility
The resulting confidence values match human rescue intuition clearly across all four diagnostic test situations. In clear Cases `1` and `2`, all `100` thinned sub-networks agree almost completely (`σ = 0.000`, `C >= 0.999`), letting the drone move ahead quickly without wasted checks. In conflicting Case `3` (warm `29.2°C` masked by `0.88` structural damage and `0.06` motion), one normal forward pass quietly predicts `Victim Unlikely` (`0.369`), whereas MC Dropout uncovers strong weight disagreement (`σ = 0.105`), near-maximum entropy (`H = 0.951`), and near-zero confidence (`C = 0.049`), properly requesting a closer hover scan. Equally important, on physically contradictory Case `4` (`5.0°C` ice air alongside extreme motion and shaking), a single deterministic pass falsely claims `1.000` certainty while MC Dropout spots severe sub-model instability (`σ = 0.181`, `C = 0.655`) and flags `[RE-CHECK!]`. Across all `240` held-out test rooms (Fig. 5.3), `195` high-confidence rooms (`C >= 0.75`) achieve `99.5%` accuracy versus `86.7%` across the `45` low-confidence boundary rooms.

---

## Part C: Reasoning Under Uncertainty and Critical Analysis

### C.1 Sensor Corruption and Hardware Outage Behaviour
Testing `RoomVictimNet` on noisy and broken inputs (`N = 240`) uncovers sharp hardware-fault risks. Adding strong field noise (`+1.0 std` random jitter across sensors) lowers accuracy from `97.1%` to `83.8%` and more than triples missed victims (`FNR` rises from `5.0%` to `16.7%`), while MC spread climbs modestly (`σ` from `0.026` to `0.034`). Worse still, forcing a dead heat sensor to `0.0°C`, or losing both heat and motion inputs, collapses accuracy to the `75.0%` baseline with **`0.0%` victim detection (`FNR = 100.0%`)**. Because `0.0°C` lies five standard deviations below the `24.72°C` training average, that extreme number pushes every dropout pass into negative scores, creating false `0.999` certainty (`σ = 0.001`).

| Test Condition (`N = 240`) | Accuracy | Victim Recall | FNR | Mean Confidence | Mean MC Std |
|---|---:|---:|---:|---:|---:|
| Clean Telemetry | 0.971 | 0.950 | 0.050 | 0.841 | 0.026 |
| Heavy Noise (`+1.0 std`) | 0.838 | 0.833 | 0.167 | 0.836 | 0.034 |
| Failed Thermal (`thermal = 0`) | 0.750 | 0.000 | 1.000 | 0.999 | 0.001 |
| Dual Outage (`therm = mot = 0`) | 0.750 | 0.000 | 1.000 | 0.999 | 0.001 |

### C.2 Contemporary Approach: Conformal Prediction
To move beyond simple hand-picked dropout cutoffs, **Conformal Prediction** (Vovk, Gammerman & Shafer, 2005, Angelopoulos & Bates, 2023) measures prediction error margins on a separate held-out calibration set and wraps any neural classifier into cautious prediction sets $\mathcal{C}(X) \subseteq \{\text{Unlikely}, \text{Likely}\}$. Under normal exchangeability assumptions, it provides a mathematical coverage guarantee ($P(Y \in \mathcal{C}(X)) \ge 1 - \alpha$) and automatically outputs an **uncertain double set `{Unlikely, Likely}`** on confusing or unfamiliar rooms without retraining.

---

## Part D: Critical Reflection

### D.1 Utility-Based Agent Confidence Integration
Feeding MC Dropout doubt into Task 1's **utility-based agent** shows in concrete mission numbers why calibrated uncertainty helps rescue decisions. Using clear mission payoffs (missed victim `FN = -100`, false alarm `FP = -8`) plus a `-4` battery hover re-scan that resolves `90%` of ambiguous rooms whenever `C < 0.75` or `σ > 0.08` and safe return battery remains cuts missed victims under `+1.0 std` sensor noise by **`40%`** (from `10` down to `6` misses across `51/240` re-checks), lifting expected utility from **`-3.05` to `-1.43`**. On clean sensors, always running this fixed check trims misses from `3` to `2` (`45/240` re-checks) yet dips net utility slightly (`0.99` to `0.80`) due to extra `-4` hover penalties on empty borderline rooms, proving re-check thresholds should adjust to remaining drone battery and sensor noise levels.

### D.2 Fundamental MC Dropout Limitation and Technical Upgrade
The core weakness exposed in Part C is that **MC Dropout only jitters weights inside one local optimization basin** (Lakshminarayanan, Pritzel & Blundell, 2017). When a broken sensor outputs an extreme value like `thermal_c = 0.0°C`, every thinned sub-network saturates together onto the same extreme negative score (`C = 0.999`, `FNR = 100%`).

Three practical upgrades fix this failure mode safely:
1. **Sensor-Health Flags and Outage Training:** Add binary hardware health inputs (`thermal_valid`, `motion_valid`) and train with random channel blanking so the model shifts smoothly onto `vibration_rms` and `structural_damage` when one sensor fails.
2. **Deep Ensemble (`M = 5` Separate Networks):** Training five independent neural networks from distinct random starts captures genuine multi-basin disagreement whenever inputs lie outside seen training data.
3. **Out-of-Bounds Detector plus Split Conformal Wrapper:** Pair a feature distance check (`> 3σ` sensor-fault gate) with **Split Conformal Prediction** ($\alpha = 0.05$) so broken hardware triggers an explicit **abstain and inspect** warning rather than silent overconfidence.
