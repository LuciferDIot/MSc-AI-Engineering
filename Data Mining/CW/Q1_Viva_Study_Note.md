# Q1 Viva Study Note, Plain-English Guide to Models, Experiments & Test Preprocessing

This reference summarises the implemented pipeline, ablations, model selection rationale, and validation bounds for **Question 1 (Diabetic Retinopathy Classification)**. Every experiment choice, candidate count, and test number matches `Q1/Q1_Classification.ipynb`.

---

## 1. Deep Learning (CNN) Explained in Plain ML Words

- **Standard ML (`Logistic Regression`, `HistGBM`)** needs a **spreadsheet table of numbers** (`rows × columns`).
- A `384 × 384` colour retinal photo has **`442,368` pixels**. Passing `442,368` raw columns straight into a linear model or tree fails/overfits, so Classical ML first compresses each photo into **82 summary numbers** (colour averages, dark/bright spot counts, edge sharpness). That throws away fine spatial geometry (tiny vessel shapes and exact lesion locations).
- A **CNN (Convolutional Neural Network)** is simply an ML model with **small sliding magnifying glasses** on the front that scan straight across the raw pixels, learn shapes/bleeds automatically, and feed those learned features into a classifier at the end.

---

## 2. Were Test Images Cropped & Resized Too, or Tested on Original Raw Images?

**Short answer:** **YES, all `35,126` images (`Train`, `Val`, AND `Test`) go through the exact same `P3` preprocessing (`Circle-Crop + 384×384 Resize/Pad + LAB CLAHE`) before any model sees them.**  
Nothing is evaluated on untouched `4752×3168` raw images with black borders.

### How the Exact Flow Works in `Q1_Classification.ipynb`
1. **Image Preprocessing (`P3`)**: Applied cleanly to `Train` (`24,590`), `Val` (`5,268`), and `Test` (`5,268`) in Cells `20` & `24` (`preprocessed_p3_384/`).
2. **Classical ML (`Model 1A / 1B`)**: Extracts `82` clinical features from `P3` `384×384` images (`p3_path`). Notice `StandardScaler` inside `Pipeline` is fit **only on `Train`** (`X_tr_cls`) and then applied to `Val`/`Test` (`zero leakage`).
3. **Deep Models (`ResNet-34`, `ConvNeXt-Tiny`)**: Load `TEST_BYTES` from `test_df['p3_path']` (`384×384` `P3` images).
4. **Difference between `Train` and `Test` inside the model loop**:
   - **During `Train`**: Random geometric & brightness/contrast jitter (`gpu_augment_batch`: random flips, 90° rotations, mild brightness/contrast shift) is ON so the model doesn't memorise training angles.
   - **During `Test` (`model.eval()`)**: Random jitter is **OFF** (`Dropout`/`BatchNorm` frozen). For **`4x TTA` (Test-Time Augmentation)**, the model simply checks 4 clean fixed views (original, horizontal flip, vertical flip, 180° rotation) of the same `P3` image and averages the probabilities.

### Methodological Clarification: Preprocessing `Test` Images vs. Data Leakage
**Preprocessing `Test` is mandatory and leakage-free**, for two reasons:
- **Per-image deterministic transformation (Safe & Mandatory):** Cropping black borders, resizing to `384×384`, and applying CLAHE runs **independently on one image at a time**, it never reads information from other patients or peeks at labels. Any deployed hospital AI must run the exact same crop/resize pipeline on a new patient's scan that it was trained on.
- **Dataset-level fitting (Never touches `Test`):** Anything computed across multiple samples, `StandardScaler` mean/std, model weights, hyperparameter picking, and Nelder-Mead classification thresholds (`[t0, t1, t2, t3]`), was fit **strictly on `Train` / `Val`**. The `Test` split (`5,268` images from `2,634` unseen patients) stayed completely untouched until final evaluation.

---

## 3. Experiment 1, Why Test Preprocessing Options `P0, P1, P2, P3`?

EDA exposed 3 camera problems: **~34% empty black borders**, **mixed resolutions**, and **dark/over-lit scans**. Rather than selecting filters heuristically or using colour-distorting transforms, a **4-step ablation** was tested on a shared `ResNet-18` pilot:

| Option | What It Does | Why Include It? | Pilot Val Result | Verdict |
| :--- | :--- | :--- | :---: | :--- |
| **`P0`** | Raw resize only | Baseline without border cropping or contrast enhancement | `56.71%` Acc, `0.5007` QWK | Worst, wastes ~34% of pixels on black frame |
| **`P1`** | Circle-crop black frame + square pad | Tests fixing framing/aspect ratio alone | `58.44%` Acc, `0.5539` QWK | Better geometry, dark scans still obscure spots |
| **`P2`** | `P1` + Ben Graham high-pass blur subtraction | Popular Kaggle DR filter | `58.16%` Acc, `0.5483` QWK | Amplified camera haze/edge noise, rejected |
| **`P3`** | `P1` + **CIE LAB CLAHE** (`L` channel only) | Sharpens local vessel/lesion contrast **without distorting red/yellow colours** | **`59.82%` Acc, `0.5820` QWK, `44.76%` Macro-F1** | **Winner**, best across every pilot metric |

---

## 4. Experiment 2, Why Test Imbalance & Loss Strategies `L0, L1, L2, L3`?

The data has **`73.48%` Grade 0 vs `2.02%` Grade 4 (`36.45×` imbalance)**, and the self-imposed clinical screening floor targets **strong overall accuracy (`>= 70%`)** while clinical safety demands catching severe grades `3+4`. *(Note: tabular SMOTE cannot synthesize realistic `384×384` eye lesions, pixel interpolation creates blurry noise.)* Four loss formulations were evaluated empirically:

| Option | What It Does | Why Include It? | Val Result (`12k` pilot) | Verdict |
| :--- | :--- | :--- | :---: | :--- |
| **`L0`** | Standard Cross-Entropy | Normal unweighted baseline | `77.20%` Acc, `0.5892` QWK, `48.10%` Severe Recall | Misses over half of Severe (`3+4`) eyes |
| **`L1`** | Full inverse weights (`~10 to 15×` rare penalty) | Classic textbook imbalance fix | **`58.83%` Acc**, `0.4707` QWK, `77.22%` Severe Recall | **Proves textbook inverse weighting falls below `70%` accuracy floor** (too many false alarms) |
| **`L2`** | Smoothed Focal Loss (`alpha^0.35`, `gamma=1.5`) | Softens penalty + focuses on hard borderline cases | `74.54%` Acc, `0.5725` QWK, `59.92%` Severe Recall | Safe accuracy, gentler recall |
| **`L3`** | **Hybrid Ordinal + Cross-Entropy** | Predicts continuous `0 to 4` score + 5 classes, penalising `0 vs 4` jumps far more than `3 vs 4` | `65.00%` raw Acc, **`0.6364` QWK**, **`71.31%` Severe Recall** | **Winner**, combined with Validation threshold tuning, keeps high QWK AND `75 to 80%+` Accuracy |

---

## 5. Why Choose ONLY These Models Over All Other ML & DL Options?

Assignment rule (*CMM704-CW.pdf*, pp. 4 & 8): build and individually tune **at least 2 distinct ML models** (`2+` for Grade A). Three distinct model architectures were benchmarked (4 tuned models + 1 Ensemble):

### A. Classical Tabular ML on 82 Clinical Features (Why NOT KNN, SVM, Naive Bayes, Random Forest?)
- **KNN / Kernel SVM**: Too slow / scales poorly past `~10k-25k` rows × `82` columns (quadratic scaling for Kernel SVM, distance degradation in 82D for KNN).
- **Naive Bayes**: Assumes all 82 features are statistically independent, which is false because multi-scale Black-Hat/Top-Hat `(7×7, 15×15, 25×25)` and RGB/LAB bands overlap heavily.
- **Why Logistic Regression (`Model 1A`, 8 configs tuned)?** Cleanest fast linear baseline checking if weighted tabular sums suffice (`C=5.0, class_weight=None` won among `>=70%` Acc -> **`73.54%` Test Acc, `0.1196` QWK, `8.47%` Severe Recall**).
- **Why `HistGradientBoostingClassifier` (`Model 1B`, 10-trial 3-fold GroupCV + 4 weight powers)?** Scikit-Learn's fast histogram boosted trees (faster and generally stronger than Random Forest on `24,590` continuous tabular rows -> `alpha_p=0.50` gave **`71.43%` Test Acc, `0.2576` QWK, `21.19%` Severe Recall**).
- **Why Classical ML wasn't enough:** Both passed `70%` accuracy mainly by leaning on Grade `0` (`73.5%`), while low QWK (`0.12 to 0.26`) proved hand-crafted averages lose tiny lesion geometry.

### B. Deep CNNs on `384×384` Pixels (Why NOT VGG-16 or Vision Transformers (`ViT`)?)
- **VGG-16**: Outdated (`~138M` weights), heavy, slow, and prone to vanishing gradients/overfitting without skip connections.
- **Vision Transformers (`ViT` / `RETFound`)**: Heavy VRAM/compute demands on an `8 GB RTX 4060` laptop GPU at `384×384` and higher overfitting risk on `24.6k` images without large domain pretraining *(examined in the state-of-the-art literature review)*.
- **Why `ResNet-34` (`Model 2`, 4 configs `RN_A`-`RN_D` screened)?** Standard, well-established `3×3` CNN with residual skip connections, fast and fits comfortably on 8 GB VRAM. **`RN_D_HybridOrd`** jumped to **`75.23%` Test Acc, `0.7389` QWK, `72.46%` Severe Recall**.
- **Why `ConvNeXt-Tiny` (`Model 3`, 3 configs `CNX_A`-`CNX_C` screened + 4x TTA)?** Modernised CNN (`27.8M` parameters, comparable footprint to ResNet, NOT bloated) incorporating ViT-inspired design (`7×7` depthwise kernels + `LayerNorm` + `Stochastic Depth`). Its wider **`7×7` window** spots spread-out blood-vessel arches and scattered exudates far better than ResNet's small `3×3` filters:
  - **Held-Out Test (`4x TTA`, `w_sev=0.20, min_acc=0.80` on Validation)**: **`80.66%` Accuracy**, **`0.8054` QWK**, **`0.8948` Macro OvR-AUC**, **`79.24%` Severe (3+4) Recall** *(Validation Severe Recall **`81.86%`** at `80.16%` Acc)*, **`57.25%` Balanced Accuracy** (best single model, Grad-CAM confirms attention hits real haemorrhages and macular exudates).
  - **Ensemble (`ResNet-34 + ConvNeXt TTA`)**: `79.88%` Test Acc, `0.8036` QWK, `76.27%` Severe Recall (`ConvNeXt-Tiny 4x TTA` remains the cleanest single deployment choice).

---

## 6. Concise Pipeline Summary
> All Train, Validation, and Test images underwent identical per-image `P3` cropping and `384×384` LAB CLAHE preprocessing, with all scalers, weights, and decision thresholds fit strictly without Test access. Classical ML (`Logistic Regression` and tuned `HistGBM`) on 82 extracted features exceeded `70%` accuracy yet scored `0.12 to 0.26` QWK due to spatial information loss. After controlled `P0 to P3` and `L0 to L3` ablations on `384×384` imagery, `ResNet-34` achieved `0.7389` QWK (`75.23%` Acc, `72.46%` Severe Recall), while **`ConvNeXt-Tiny (4x TTA)`** attained the strongest overall balance (**`80.66%` Accuracy, `0.8054` QWK, `0.8948` AUC, `79.24%` Test / `81.86%` Val Severe Recall**) via wider `7×7` kernels within an 8 GB GPU budget.


---

## 7. Coursework Check & Why Balanced Accuracy Is `57.25%` Instead of `70%+`

- **Coursework brief check (`CMM704-CW.pdf`)**: Does **NOT** require `70%+` Balanced Accuracy, only at least two individually optimised ML models evaluated rigorously across suitable metrics.
- **Empirical Validation Check (`n = 5,268`, `ConvNeXt-Tiny 4x TTA`, frozen weights)**:
  - **Implemented Q1 setting (`min_acc=0.80, w_sev=0.20` on Validation)**: Validation = **`80.16%` Acc, `81.86%` Severe Recall, `0.7932` QWK, `57.85%` Balanced Acc**, Held-Out Test = **`80.66%` Acc, `0.8054` QWK, `55.41%` Macro-F1, `57.25%` Balanced Acc, `0.8948` OvR-AUC, `79.24%` Severe (3+4) Recall**.
  - **Lowering threshold floor on Validation (`min_acc=0.75`)**: Raises Val Balanced Acc slightly (`57.85% -> 60.23%`), but drops Val Accuracy by `-5.0%` (`80.16% -> 75.15%`) and slightly lowers QWK (`0.7932 -> 0.7900`).
  - **Unconstrained max Balanced Acc (`min_acc=0.00`)**: Hits a natural ceiling at **`60.39%` Val Balanced Acc** while pulling Accuracy down to **`67.08%`**.
  - **Pure Balanced Bayes (`p / class_prior`)**: Gives `53.23%` Val Balanced Acc and drops Overall Accuracy to **`13.76%`**.
- **Final Call**: Because `Grade 1 (Mild DR)` represents `7.0%` of scans with subtle early dots overlapping heavily with `Grade 0` (and `<0.3%` of scans in the 35,126 dataset are dark/flat quality outliers), `70%+` or `80%+` 5-class Balanced Accuracy is not achievable cleanly on Kaggle EyePACS without invalid cherry-picking. Optimising **`ConvNeXt-Tiny (4x TTA)`** thresholds on Validation (`min_acc=0.80, w_sev=0.20`) lifts Severe (`3+4`) Recall cleanly (**`81.86%` Val / `79.24%` Test**) while keeping Overall Accuracy **`80.66%`**, QWK **`0.8054`**, and OvR-AUC **`0.8948`**.
