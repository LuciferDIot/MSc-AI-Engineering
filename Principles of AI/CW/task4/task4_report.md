# Task 4: Multi-Paradigm AMT Monitoring and Control System

## Part A: ML Fault Detection
1. **Imbalanced Dataset and Split:** Simulated `1,500` transmission logs (`80.0%` Normal `1,200`, `5.0%` or `75` each across Gear Slippage, Delayed Engagement, Clutch Overheating, and Torque Imbalance, `0` missing/duplicates in `task4/task4_amt_system.ipynb`). Stratified `80/20` splitting (`1,200/300`) before fold-wise scaling avoids data leakage.
2. **Classifier Architecture and 5-Fold CV Search:** Eight stratified grids picked `MLP(48, lr=0.01, wd=1e-4)` (`CV Acc=0.9583, Macro-F1=0.8883`). Adding `0.35` oversampling and `0.35`-smoothed class weights lifted Overheating recall (`0.800` to `0.867`) and Torque recall (`0.867` to `0.933`), yielding `Acc=0.9500`, `Macro-F1=0.8543`, and `AUC=0.9909` (vs unweighted `0.9567 / 0.8703`).
3. **Held-Out Confusion Matrix (`Fig 4.2`):** `[234,2,2,1,1]`, `[0,11,0,0,4]`, `[1,0,13,1,0]`, `[0,0,2,13,0]`, `[1,0,0,0,14]`.

| Class | Precision | Recall | F1-Score | OvR ROC-AUC | Base Recall |
|---|---:|---:|---:|---:|---:|
| Normal | 0.992 | 0.975 | 0.983 | 0.995 | 0.988 |
| Gear Slippage | 0.846 | 0.733 | 0.786 | 0.991 | 0.733 |
| Delayed Engagement | 0.765 | 0.867 | 0.812 | 0.984 | 0.933 |
| Clutch Overheating | 0.867 | 0.867 | 0.867 | 0.990 | 0.800 |
| Torque Imbalance | 0.737 | 0.933 | 0.824 | 0.995 | 0.867 |

4. **Accuracy Trap:** With `80%` Normal cases, always guessing Normal scores `80%` accuracy while missing every single fault.

## Part B: RL Correction
- **MDP:** State `(fault_id, severity, temp_high, torque_high)`, `5` actions (`No Action`, `Adjust Clutch Pressure`, `Change Gear`, `Reduce Torque`, `Delay Engagement`), rewards (`+20` fixed, `-1` step, `-8` unnecessary, `-6` unsafe).
- **Q-Learning (`α=0.2, γ=0.92`):** Stabilized at episode `106/800`. Across `300` test trials, RL achieved **`+21.62` reward**, **`100.0%` success**, and **`2.11` steps (`0.0258 ms`)**, beating static rules (`-3.05`, **`57.7%`**, `4.35` steps).

## Part C: Expert Rules vs. ML and RL
- **Rules:** `clutch_temp_c > 135` -> Overheat, `engagement_time_ms > 265` -> Delay, `slip > 260 ∧ vib > 1.9` -> Slippage, `|torque_dev| > 78 ∧ vib > 2.1` -> Torque Imbalance, else Normal.
- **Comparison:** Rules scored `92.33%` Acc (`F1=0.7379`, `0.0040 ms`) with zero training and clear logic, yet fixed cutoffs miss overlapping faults (`57.7%` repair vs `100%` RL).

## Part D: NLP and LLM Log Classification
- **Cleaned NLP Pipeline:** Cleaned `200` mechanic notes (`150/50`, lowercase, regex, stopwords), comparing **TF-IDF + Softmax** against **Zero-Shot / Few-Shot Prompts** (offline prototype + API option).
- **Comparison:** TF-IDF hit **`1.000` Acc/F1** (`0.1088 ms`, `~\$0.000001`), while Offline Zero-Shot scored `0.940` Acc (`0.939` F1, confusing `3` warm-slippage logs, live API `~450 to 800 ms`, `~\$0.0005`).
- **Trade-Offs:** Prompt-LLMs handle new phrasing without training data, yet bring latency, token cost, variability, and privacy issues vs local TF-IDF.

## Part E: Comparison and 10 ms ECU Recommendation
| Paradigm (10-Seed / Test) | Perf. (F1 / Corr. Rate) | Inference Latency (<10ms?) | Compute and Training Needs | Unseen Adaptability |
|---|---|---:|---|---|
| **ML (Weighted MLP)** | `Macro-F1 0.9070 ± 0.0223` | `0.0026 ms` (Yes) | Low, needs labelled data | `0.7707` F1 ($t=6.60, p=9.95\text{e-}5$) |
| **RL (Q-Learning)** | `97.7% ± 2.7%` corr. | `0.0272 ms` (Yes) | Low, 800 sim episodes | High ($t=25.07, p=1.23\text{e-}9$ vs. Rules) |
| **Rule-Based** | `0.7812` F1 / `52.5%` corr. | `0.0044 ms` (Yes) | Negligible, manual rules | `0.6465` F1 (fixed cutoffs) |
| **NLP / Prompt-LLM** | `1.000` / `0.939` F1 | `0.109 ms` / `~550 ms` | Low / High GPU-API | Moderate / High zero-shot |

All edge models stay under `10 ms`, and 10-seed $t$-tests confirm ML and RL beat fixed rules ($p < 10^{-4}$). **Recommendation:** run **Weighted MLP + Q-table** (with safety rules) in real time on the ECU, plus asynchronous **TF-IDF**/queued LLM log triage.
