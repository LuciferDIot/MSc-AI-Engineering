# Machine Learning & Data Mining, Daily Model & Metric Selection Cheat Sheet

A compact structured reference summarizing systematic selection criteria for **models**, **evaluation metrics**, and **preprocessing checks** across supervised and unsupervised tasks.

---

## 1. The 30-Second Starting Checklist (Ask 4 Questions First)

Before selecting algorithms on a dataset, four structural properties govern pipeline design:

1. **Presence of ground-truth labels (`y`)**
   - **Yes** -> **Supervised Learning** (predicting a category = *Classification*, predicting a continuous number = *Regression*).
   - **No** -> **Unsupervised Learning** (discovering groups = *Clustering*, reducing columns = *PCA*, detecting faults = *Outlier Detection*).
2. **Input data modality (`X`)**
   - **Tabular numbers/categories** (`CSV`, `Excel`) vs **Images** vs **Text/Time-Series**.
3. **Are the target classes balanced or imbalanced?**
   - Count each class (`value_counts()`). If the biggest class is much larger than the smallest (e.g., `73.5%` healthy vs `2.0%` severe in Q1), **Accuracy alone will lie** (*Accuracy Paradox*).
4. **What mistake costs the most in the real world?**
   - Missing a sick patient (**False Negative** cost high) -> prioritise **Recall**.
   - Sending an important email to spam (**False Positive** cost high) -> prioritise **Precision**.
   - Ordered severity levels (`0 -> 4`) where huge errors are much worse -> use **QWK** (or **RMSE** in regression).

---

## 2. Model Selection Cheat Sheet (Baseline + Strong Model Pairing)

A disciplined workflow pairs **one fast, interpretable baseline** with **one higher-capacity model family** matched to the input modality:

| Input Data Type | Task | Step 1: Fast Baseline | Step 2: Strong Go-To Model | Why / Key Rule |
| :--- | :--- | :--- | :--- | :--- |
| **Tabular (CSV/Excel)** | Classification | **Logistic Regression** | **Tree Ensembles** (`HistGBM`, `XGBoost`, `LightGBM`, `Random Forest`) | Logistic gives a linear check, boosted trees handle non-linearity and mixed scales best. |
| **Tabular (CSV/Excel)** | Regression | **Linear / Ridge Regression** | **Tree Ensembles** (`XGBoost`, `HistGBM`) | Compare linear MSE/MAE first to see if complexity actually helps. |
| **Images** | Classification | Tabular engineered features OR **ResNet-18 / ResNet-34** | **Modern CNN / Vision Transformer** (`ConvNeXt`, `ViT`) | Plain ML / flattening pixels loses 2D spatial layout, CNNs preserve edges & lesion shapes. |
| **Text / Sequences** | Classification | `TF-IDF` + Logistic Regression | **Pretrained Transformer** (`BERT`, etc.) | Fast linear baseline checks keyword signal, transformers capture context. |
| **Unlabelled (`y` missing)** | Clustering | **K-Means** (`k-means++`, high `n_init`) | **Hierarchical (Ward)** or **GMM / DBSCAN** | **Scale features first** (K-Means uses Euclidean distance!). Use GMM/DBSCAN if clusters aren't round spheres. |

---

## 3. Evaluation Metric Cheat Sheet (Grouped by Family)

### A. Why Classification Accuracy Lies (The Accuracy Paradox)
Suppose **100 patients** get an eye scan: **74 are healthy (`0`)** and **26 have disease (`1 to 4`)**.
- If a broken, lazy model ignores every photo and **always predicts `0 (Healthy)`**, it scores **74% Accuracy (`73.5%` in Q1)**, yet it caught **0% of diseased patients**!
- Whenever classes are imbalanced, raw accuracy hides failure on rare classes.

### B. Exact Metrics to Pick (Only 4 Core Groups)

| Problem Type | Must-Have Core Metrics | Add This Extra Check When... |
| :--- | :--- | :--- |
| **Classification (Balanced)** | **Accuracy** + **Confusion Matrix** | **ROC-AUC** (checks how well predicted probabilities separate classes across all cutoffs). |
| **Classification (Imbalanced)** | **Per-Class Recall** + **Macro-F1** + **Confusion Matrix** | **QWK** (if labels are ordered `0 -> 4`), **OvR-AUC** (ranking confidence), **PR-AUC** (for very rare `1%` events). |
| **Regression (Numbers)** | **MAE** + **RMSE** | **R²** (variance explained), **MAPE** (if percentage error matters more than raw units). |
| **Clustering (Unlabelled)** | **WCSS Elbow** + **Silhouette Score** (`-1` to `+1`) | **Calinski-Harabasz / Davies, Bouldin** (tightness vs overlap), **Seed ARI** (stability), **KL / JSD** (drift over time). |

### C. Quick Plain-English Metric Meanings (3-Second Recall)
- **Confusion Matrix**: Table of `True Label (rows)` vs `Predicted Label (columns)` showing *exactly* where mistakes happen.
- **Precision** ($\frac{TP}{TP + FP}$): *"When the model raises an alarm, how often is it actually right?"* (Low FP = clean alarms.)
- **Recall / Sensitivity** ($\frac{TP}{TP + FN}$): *"Proportion of actual positive cases correctly identified."* (Critical in medical screening!)
- **F1-Score** ($2 \cdot \frac{\text{Prec} \cdot \text{Rec}}{\text{Prec} + \text{Rec}}$): Harmonic mean of Precision and Recall (drops near `0` if *either* one is terrible).
- **Macro-F1 vs Weighted-F1**: **Macro-F1** gives every class an *equal vote* regardless of size (protects rare classes), **Weighted-F1** weights by class count (dominated by the biggest class).
- **ROC-AUC**: Probability (`0.5` random -> `1.0` perfect) that a randomly chosen positive case scores higher probability than a negative case.
- **Quadratic Weighted Kappa (`QWK`)**: Measures agreement above random chance (`-1` to `+1`) on **ordered grades** (`0 -> 4`), penalising errors by distance squared ($d^2$: predicting `0` instead of `4` costs $4^2 = 16\times$ more than predicting `3`).
- **Silhouette Score** ($S = \frac{B - A}{\max(A, B)}$): Compares how close each point is to its own cluster ($A$) vs the nearest neighbour cluster ($B$). Higher = cleaner, tighter clusters.
- **Adjusted Rand Index (`ARI`)**: Measures how consistent two clusterings are (`1.0` = identical groupings regardless of arbitrary cluster IDs `0,1,2,3`).
- **KL & Jensen-Shannon Divergence (`JSD`)**: Measure how far one probability distribution shifted from another over time (`JSD` is symmetric and neatly bounded `0 -> 1` bit).

### D. Complementary Evaluation Coverage (The 3-View Rule)
Combining three diagnostic views guards against metric blind spots:
1. **One overall summary score** (Accuracy, RMSE, or WCSS/Silhouette)
2. **One worst-case / minority check** (Macro-F1 + Per-Class Recall, or Min Cluster Share / Seed ARI)
3. **One diagnostic breakdown visual** (Confusion Matrix + ROC curve, Residual plot, or PCA + Divergence plot)

---

## 4. Mapping to Coursework Implementations (Q1 & Q2)

- **Question 1 (Supervised, Images, 36.45× Imbalanced, Ordered `0 to 4`, `>=70%` Rule)**:
  - **Models**: Tabular engineered features (`Logistic Regression` + `HistGBM`) -> Spatial `384×384` CNNs (`ResNet-34` + `ConvNeXt-Tiny 4× TTA`).
  - **Metrics**: `Accuracy` (self-imposed `>=70%` screening floor) + `Macro-F1` & `Severe (3+4) Recall` (minority protection) + `OvR-AUC` (ranking) + `QWK` (ordered severity).
- **Question 2 (Unsupervised, Time-Series Sensors, No Labels, Drift Across Periods)**:
  - **Why NO Accuracy / SMOTE?** No `y` labels exist!
  - **Models**: `K-Means (k=4, k-means++, n_init=50)` cross-checked with `Agglomerative Ward` & `GMM (BIC)` + `PCA` (`80%/90%` variance check).
  - **Metrics**: `WCSS Elbow`, `Silhouette`, `Calinski-Harabasz`, `Davies-Bouldin` (quality) + `Seed ARI` (stability) + `Hungarian Alignment`, `L2/Cosine Centroid Shift`, `KL & JSD` (drift).

---

## 5. Free Visual Tutorials & Official Cheat Sheets Reference Links

- **Scikit-Learn Official Model Flowchart (Model Selection Flowchart):**  
  https://scikit-learn.org/stable/tutorial/machine_learning_map/index.html
- **StatQuest with Josh Starmer, Complete Visual Playlists (YouTube):**  
  https://www.youtube.com/@statquest/playlists
  - *Confusion Matrix:* https://www.youtube.com/watch?v=Kdsp6soqA7o
  - *Sensitivity vs Specificity:* https://www.youtube.com/watch?v=vP8SBwlBvAc
  - *Precision/Recall/Specificity Memory Song:* https://www.youtube.com/watch?v=PWvfrTgaPBI
  - *Cohen's Kappa & Weighted Kappa (YouTube search):* Search **"Cohen's Kappa: Measuring Agreement"** and **"Weighted Cohen's Kappa"** by **Numiqo**
- **Google Machine Learning Crash Course (Classification & Metrics):**  
  https://developers.google.com/machine-learning/crash-course
- **Kaggle Learn (Short Free Hands-On Exercises):**  
  https://www.kaggle.com/learn


---

## 6. Specialist & Technical Vocabulary Quick Reference (Personal Study Note)

Domain-specific terminology referenced across Questions 1 and 2:

- **Q1 Medical & Retinal Terms**:
  - **Fundus**: Back interior wall/surface of the eye captured in retinal photography.
  - **Optic disc**: Bright round spot where the optic nerve connects to the retina.
  - **Macula**: Central sharpest-vision zone near the middle of the retina (`r <= 0.28`).
  - **Retinal arcade / vasculature**: The main curved blood-vessel arches branching across the retina.
  - **Microaneurysms**: Tiny faint red swollen dots on small blood vessels inside the eye (earliest visible sign of DR).
  - **Hemorrhages**: Larger red blood spots leaked from damaged eye blood vessels.
  - **Exudates**: Bright yellow/white spots of leaked fat and fluid on the retina.
  - **Neovascularization**: Fragile abnormal new blood vessels growing in late Proliferative DR (Grade 4).
  - **Vitreous haze**: Cloudy fog inside the clear eye gel, reducing edge sharpness.
  - **Eye lateralisation**: Whether a scan is the left (`_left`) or right (`_right`) eye.
  - **Morphological Black-Hat / Top-Hat**: Shape-based OpenCV filters isolating tiny dark spots (red lesions) or tiny bright spots (yellow exudates) against varying illumination.
- **Q2 Environmental & Statistical Terms**:
  - **Diurnal**: Following a repeating 24-hour day/night human-activity and weather cycle.
  - **Photochemical**: Chemical pollutant reactions driven by sunlight (e.g., daytime ozone formation).
  - **Planetary boundary layer / Thermal inversion**: Cold low air lid near the ground that traps winter exhaust instead of letting it disperse upward.
  - **Deseasonalized residuals**: Values left over after subtracting the normal hourly/seasonal baseline curve before interpolating short sensor gaps.
  - **Multicollinearity**: Multiple sensors moving almost identically, risking double-counting in distance/variance calculations.
  - **Orthogonal / Eigenvalues (PCA)**: Independent perpendicular axes ordered by how much dataset variance each axis captures.
  - **Laplace smoothing ($\epsilon$)**: Adding a tiny non-zero floor (e.g., $10^{-8}$) to histogram probabilities so zero-count bins do not trigger $\log(0)$.
  - **Wasserstein distance**: Minimum distributional "transport cost" measuring physical shifts (e.g., ppb pollution shifts) between periods.
