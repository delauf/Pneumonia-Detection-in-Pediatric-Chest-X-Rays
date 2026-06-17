[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/delauf/Pneumonia-Detection-in-Pediatric-Chest-X-Rays/blob/main/Pneumonia.ipynb)
# Pneumonia Detection in Pediatric Chest X-Rays

A complete medical-imaging pipeline — from raw scans to an interpretable deep-learning classifier — that distinguishes pneumonia from normal chest X-rays in pediatric patients. The project pairs a transfer-learning CNN with a Grad-CAM interpretability analysis that traces the model's failures back to a real anatomical confound rather than stopping at an accuracy number.

> **Key finding.** The CNN catches almost every case of pneumonia (99.5% recall) but over-diagnoses healthy children. Grad-CAM shows *why*: instead of reading the lung fields, the model fixates on the **central mediastinum** — apparently mistaking the prominent normal thymus of young children for disease. The same confound that fools the model fools human radiologists too.

**Stack:** Python · PyTorch · torchvision · OpenCV · scikit-image · scikit-learn · NumPy · Matplotlib (built and trained in Google Colab on a single T4 GPU)

---

## Why this project

Most chest X-ray classifiers are reported as a single accuracy figure. The more interesting questions are *where the model fails*, *why*, and *whether you should trust it*. I built the full pipeline end to end — preprocessing, a classical baseline, a CNN, and an interpretability layer — specifically so I could interrogate the model's reasoning rather than just its score.

The dataset is also a good stress test for a common trap: its validation split is tiny and drawn from the training distribution, so it badly overstates real-world performance. Watching that gap appear on my own data was one of the more valuable lessons here.

---

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) — ~5,800 pediatric chest X-rays (ages 1–5, Guangzhou Women and Children's Medical Center), labeled NORMAL or PNEUMONIA. License: CC BY 4.0.

Two properties shaped every design decision:

- **Class imbalance.** Training data is ~2.9:1 pneumonia-to-normal, so raw accuracy is misleading — a model that always guesses "pneumonia" scores ~74% while being clinically useless.
- **A broken validation split.** The dataset ships with only 16 validation images (8 per class), far too few to tune on. I discarded it and built a proper **stratified** split from the training pool, preserving the class ratio in both train and validation.

| Split | Total | NORMAL | PNEUMONIA | Ratio |
|-------|------:|-------:|----------:|:-----:|
| Train | 4,447 | 1,147 | 3,300 | 2.88 : 1 |
| Validation | 785 | 202 | 583 | 2.89 : 1 |
| Test (held out) | 624 | 234 | 390 | 1.67 : 1 |

The test set is independent and has a *different* class balance from train/val — which matters for the results below.

---

## Pipeline

**1. Preprocessing & signal filtering.** Load grayscale → resize to 224×224 → **CLAHE** (contrast-limited adaptive histogram equalization) → normalize. CLAHE boosts local contrast so lung markings and hazy opacities stand out without blowing out the bright regions — visibly crisper to the eye and to the model.

**2. Classical baseline.** Hand-crafted features (intensity statistics + **GLCM texture**: contrast, homogeneity, dissimilarity, etc.) fed to a class-balanced random forest. This establishes an honest number to beat and tests the hypothesis that pneumonia's signal lives in local texture.

**3. Transfer-learning CNN.** A **ResNet18** pretrained on ImageNet, with the backbone frozen, the final residual block (`layer4`) fine-tuned, and a fresh 2-class head. Trained with **class-weighted cross-entropy** to counter the imbalance, Adam (lr 1e-4), light augmentation (small rotations/translations), 5 epochs, best epoch selected by validation macro-F1.

**4. Interpretability.** **Grad-CAM** on the final convolutional block, used both as a portfolio visualization and as a diagnostic for the model's error pattern.

---

## Results

Both models evaluated on the same held-out test set.

| Model | Accuracy | Macro-F1 | NORMAL recall | PNEUMONIA recall |
|-------|:--------:|:--------:|:-------------:|:----------------:|
| Random Forest (classical) | 0.752 | 0.698 | 0.440 | 0.938 |
| **ResNet18 (transfer)** | **0.833** | **0.800** | **0.564** | **0.995** |

The CNN improves every metric, and the story behind the numbers matters more than the numbers:

- **The classical baseline confirmed the texture hypothesis.** Its most important features were all GLCM texture measures (dissimilarity, homogeneity, contrast) — intensity statistics barely registered. But aggregate texture can't tell "rough because of consolidation" from "rough because of normal anatomy," so it over-flagged badly: it missed **56% of healthy scans** (NORMAL recall 0.440).
- **The CNN nearly eliminated missed pneumonia** — only **2 of 390** pneumonia cases misclassified (recall 0.995) — and roughly halved the false-alarm rate on healthy scans. Learned spatial features beat hand-crafted ones, as expected.

*(Add `figures/confusion_baseline.png` and `figures/confusion_cnn.png` here.)*

---

## The interesting part: what the model actually learned

Despite the gains, the CNN still over-calls pneumonia — NORMAL recall is only 0.564, meaning it labels ~44% of healthy children as diseased. Grad-CAM explains the mechanism.

*(Add `figures/gradcam_grid.png` here — top row: false alarms; bottom row: correct catches.)*

- On **correctly classified pneumonia**, the heat concentrates over the lung fields and lower lobes — exactly where consolidation appears. The model is reasoning correctly.
- On **false alarms (healthy scans flagged as pneumonia)**, the heat sits over the **central mediastinum and cardiac shadow**, with the peripheral lung fields left cool. The model is reading the wrong anatomy.

The most plausible explanation is clinical: in children aged 1–5, the **thymus** is large and casts a prominent central mediastinal shadow that mimics opacity — a well-known source of confusion for human radiologists. The model appears to have learned "dense central shadow → pneumonia," a heuristic that works often but misfires on healthy toddlers with a normal large thymus.

Importantly, this is **not crude data leakage** — the orientation markers ("R") stay cool in every heatmap, so the model isn't shortcutting on text artifacts. It learned an anatomically plausible but imperfect rule.

---

## Honest limitations

- **Validation overstated performance.** Validation macro-F1 reached **0.988**, but test macro-F1 was **0.800** — a ~19-point gap. Because the validation set was carved from the training distribution, it acted as an optimistic mirror, not an independent check. The genuinely held-out test set (different patients, different class balance) is the number to trust. This is a textbook example of why a validation split drawn from training data flatters a model.
- **Persistent class bias.** Even with balanced class weights, the majority/more-salient class (pneumonia) wins close calls, leaving specificity weak. Clinically this fails in the "safer" direction — few missed diagnoses, many false alarms — but false alarms still carry real cost in a screening setting.
- **Coarse localization.** Grad-CAM at ResNet18's 7×7 final feature map is regional, not pixel-precise. The heatmaps support "the model looks centrally," not fine-grained claims.
- **Single architecture, no external validation.** Results are from one model on one dataset's distribution.

---

## Running it

1. Open the notebook in Google Colab and set the runtime to a **GPU** (Runtime → Change runtime type → T4 GPU).
2. Get a Kaggle API token (Account → Settings → API) and enter your username/key when prompted — the notebook downloads the dataset directly.
3. Run the cells in order (data setup → preprocessing → baseline → CNN → Grad-CAM). End-to-end runtime is ~5–7 minutes on a T4.

---

## What I took away

The accuracy number was the least interesting result. The lessons that stuck: a validation set is only as honest as its distribution; class imbalance quietly steers a model long after you "handle" it; and interpretability isn't decoration — Grad-CAM is what turned "the model is wrong 44% of the time on healthy kids" into "the model confuses the normal pediatric thymus for disease," which is an actionable, anatomically grounded finding.
