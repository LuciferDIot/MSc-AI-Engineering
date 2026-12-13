# Task 4: Multi-Paradigm AMT Monitoring and Control System

## Part A: ML Fault Detection
Simulating `1,500` AMT logs (`80.0%` Normal `1,200`, `5.0%` or `75` each across Gear Slippage, Delayed Engagement, Clutch Overheating, Torque Imbalance, `0` NAs/duplicates in `task4/task4_amt_system.ipynb`) used a stratified `80/20` split (`1,200/300`) with fold-only scaling to stop leakage. Predicting Normal always achieves `80%` accuracy yet catches zero faults (Accuracy Trap). Five-fold CV chose `MLP(48, lr=0.01, wd=1e-4)` (`CV Acc=0.9583, Macro-F1=0.8883`). Unweighted training scored `0.9567 Acc / 0.8703 F1` yet missed Overheating (`0.800` recall) and Torque (`0.867`). Adding `0.35` oversampling and `0.35`-smoothed class weights lifted Overheating (`0.867`) and Torque (`0.933`) recall at `0.9500 Acc, 0.8543 F1, 0.9909 AUC` (matrix `Fig 4.2`: `[234,2,2,1,1]`, `[0,11,0,0,4]`, `[1,0,13,1,0]`, `[0,0,2,13,0]`, `[1,0,0,0,14]`):

| Class | Precision | Recall | F1-Score | OvR ROC-AUC | Base Recall |
|---|---:|---:|---:|---:|---:|
| Normal | 0.992 | 0.975 | 0.983 | 0.995 | 0.988 |
| Gear Slippage | 0.846 | 0.733 | 0.786 | 0.991 | 0.733 |
| Delayed Engagement | 0.765 | 0.867 | 0.812 | 0.984 | 0.933 |
| Clutch Overheating | 0.867 | 0.867 | 0.867 | 0.990 | 0.800 |
| Torque Imbalance | 0.737 | 0.933 | 0.824 | 0.995 | 0.867 |

## Part B: RL Correction
An MDP over `(fault_id, severity, temp_high, torque_high)` and `5` actions (`No Action`, `Adjust Clutch Pressure`, `Change Gear`, `Reduce Torque`, `Delay Engagement`) rewards `+20/-1/-8/-6`. Q-learning ($\alpha=0.2, \gamma=0.92$) stabilised by episode `106/800` and scored **`100.0%` repair success** (`+21.62` reward, `2.11` steps, `0.0108 ms`) vs rules (`57.7%`, `-3.05`, `4.35` steps) by sequencing torque reduction before clutch pressure recovery.

## Part C: Expert Rules vs. ML and RL
Deterministic thresholds (`clutch_temp_c > 135`, `engagement_time_ms > 265`, `slip > 260 ∧ vib > 1.9`, `|torque_dev| > 78 ∧ vib > 2.1`) scored `92.33%` Acc (`0.7379 F1, 0.0019 ms`) with zero training and clear safety guards, yet fixed cutoffs drop to `0.6465 F1` under unseen heavy loads (`ML 0.7707 F1`).

## Part D: NLP and LLM Log Classification
Cleaning `200` mechanic notes (`150/50`) compared **TF-IDF + Softmax** against **Few-Shot Prompts** via a localhost Ollama hook (`try_ollama_classify`) that falls back transparently to an **offline keyword-prototype classifier** (`offline_prompt_prototype_classifier`) when no local LLM is running. Prompting generalises zero-shot yet incurs API latency (`~450 to 800 ms`), token fees, output variance, and data-privacy risk:

| Approach (`N = 50` Logs) | Acc | Macro-P | Macro-R | Macro-F1 | Latency / Cost | Misclassifications (CM Summary) |
|---|---:|---:|---:|---:|---|---|
| **TF-IDF + Softmax** | 1.000 | 1.000 | 1.000 | 1.000 | `0.0381 ms` / `~$0.000001` | `0` errors (`diag [10,10,10,10,10]`) |
| **Offline Keyword-Prototype Fallback** | 0.940 | 0.954 | 0.940 | 0.939 | `0.0246 ms` (API `~550 ms, ~$0.0005`) | `3` Gear Slippage misread as Overheating |

## Part E: Comparison and 10 ms ECU Recommendation
| Paradigm (10-Seed / Test) | Perf. (F1 / Corr. Rate) | Latency (<10ms?) | Training Needs | Unseen Load Shift |
|---|---|---:|---|---|
| **ML (Weighted MLP)** | `Macro-F1 0.9070 ± 0.0223` | `0.0008 ms` (Yes) | Low (labelled CSV) | `0.7707` F1 ($t=6.60, p=9.95 \times 10^{-5}$) |
| **RL (Q-Learning)** | `97.7% ± 2.7%` corr. | `0.0167 ms` (Yes) | Low (800 episodes) | High ($t=25.07, p=1.23 \times 10^{-9}$ vs. Rules) |
| **Rule-Based** | `0.7812` F1 / `52.5%` corr. | `0.0021 ms` (Yes) | Negligible | `0.6465` F1 (rigid cutoffs) |
| **NLP / Prompt-LLM** | `1.000` / `0.939` F1 | `0.038 ms` / `~550 ms` | Low / High GPU-API | Moderate / High zero-shot |

All edge models run under `10 ms`, and 10-seed $t$-tests prove ML and RL beat static rules ($p < 10^{-4}$). **Recommendation:** run **Weighted MLP + Q-table** (plus safety rules) on the ECU, using **TF-IDF**/queued LLM asynchronously off-line.
