<p align="center">
  <img src="assets/banner.svg" alt="Breast Ultrasound Classification: explainable deep learning on the BUSI dataset" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Google%20Colab-notebooks-F9AB00?logo=googlecolab&logoColor=white" alt="Google Colab">
  <img src="https://img.shields.io/badge/status-model%20trained%2C%20test%20pending-2ea44f" alt="Status: model trained, test pending">
  <img src="https://img.shields.io/badge/not%20a%20medical%20device-research%20only-lightgrey" alt="Research only">
</p>

<p align="center">
  Classifying <b>breast ultrasound images</b> as <b>normal</b>, <b>benign</b> or <b>malignant</b>,<br>
  with heat maps that show <i>where</i> the model is looking, so a clinician can check its reasoning.
</p>

---

## Contents

- [Why this project](#why-this-project)
- [The task](#the-task)
- [Data](#data)
- [Data cleaning: 780 → 529 images](#data-cleaning-780--529-images)
- [Validation plan](#validation-plan)
- [Roadmap](#roadmap)
- [Notebooks](#notebooks)
- [Model and results](#model-and-results)
- [Limitations](#limitations)
- [References](#references)

## Why this project

Breast cancer is the most commonly diagnosed cancer among women worldwide, and survival depends heavily on finding it early. In many low-resource settings, including much of Ghana, mammography (breast X-ray) is limited and many women are diagnosed late.

Ultrasound machines are cheaper, portable and far more widely available in district hospitals, but reading breast ultrasound well takes specialist training. This project explores whether a model can look at a breast ultrasound image, flag lesions that look suspicious, and **show its reasoning** with a heat map so a clinician can check it.

## The task

**Three-class image classification:** given a breast ultrasound image, predict:

| Class | Meaning |
|---|---|
| 🔵 Normal (0) | No lesion visible |
| 🟠 Benign (1) | A lesion that is not cancer (e.g. fibroadenoma, cyst) |
| 🟢 Malignant (2) | A cancerous lesion |

Features that radiologists use to separate benign from malignant lesions (BI-RADS ultrasound lexicon):

| Feature | Usually benign | Usually malignant |
|---|---|---|
| Shape | Oval or round | Irregular |
| Margin | Smooth, well-defined | Spiculated (spiky) or indistinct |
| Orientation | Parallel to the skin (wider than tall) | Not parallel (taller than wide) |
| Posterior features | Enhancement or none | Shadowing |

These are tendencies, not rules: the final diagnosis comes from a biopsy. The model predicts benign vs malignant only; it does **not** predict cancer subtypes.

## Data

This project uses the **Breast Ultrasound Images (BUSI)** dataset: 780 PNG images (average size about 500 × 500 pixels) from 600 women aged 25–75, collected in 2018 at Baheya Hospital, Cairo, Egypt, using LOGIQ E9 ultrasound systems. Each image comes with a **segmentation mask** (a black-and-white outline of the lesion) drawn by radiologists; images with several lesions have one mask per lesion (454 benign masks for 437 benign images, 211 malignant masks for 210 malignant images).

- Source: Al-Dhabyani et al. (2020), *Data in Brief* (see [References](#references)); mirrored on Kaggle
- The dataset is **not included** in this repository. The notebooks download it into Google Colab.

## Data cleaning: 780 → 529 images

Before any training, the dataset was audited. **About a third of BUSI was removed** because the images were copies, had contradictory labels, or were not breast images.

<p align="center">
  <img src="assets/data_cleaning.svg" alt="Bar chart: BUSI cleaned from 780 to 735, then 656, then 529 images" width="90%">
</p>

| Step | What was removed | Why | Images left |
|---|---|---|---|
| 0. Original | – | – | **780** |
| 1. Perceptual-hash search | 45 images: extra copies of near-identical pictures (one of each kept), plus both copies of 3 pictures labelled benign **and** malignant | Copies in both training and test sets inflate scores; a picture can't have two labels | **735** |
| 2. Published review lists | 79 images: pictures in two classes, axilla (armpit) images, and images with a biopsy needle visible | Contradictory labels; armpit scans aren't breast tissue; a needle is an easy shortcut for the model | **656** |
| 3. Published duplicate list | 127 further duplicates missed by step 1 (shifted or resized copies), one of each kept | Same reason as step 1 | **529** |

**Final counts**

| Class | Original | After cleaning | Removed |
|---|---|---|---|
| Normal | 133 | **72** | 61 (46%) |
| Benign | 437 | **296** | 141 (32%) |
| Malignant | 210 | **161** | 49 (23%) |
| **Total** | **780** | **529** | **251 (32%)** |

**Why this matters:** many published BUSI results train and test on all 780 images. With this many duplicates, copies of the same picture are likely to land on both sides of a split, so the reported scores may be higher than a model would achieve on truly new images. Measuring how much scores change after cleaning is one of the questions this project will answer.

**Still to check:** text, calliper marks and other annotations burned into the images (the review counts about 126 images with text and 127 with measurement marks). These were kept, because removing them would cut the data too far; Grad-CAM heat maps will be used to check whether the model relies on them.

All decisions are recorded in `busi_clean_list.csv` (produced by notebook 01), so the cleaning can be reproduced or changed.

## Validation plan

BUSI has **no official train/test split and no patient IDs**, so the splits are built here (notebook 01, saved as `busi_splits.csv`):

- **Held-out test set:** a stratified 20% of the 529 images, used **once** at the very end
- **5-fold cross-validation** on the remaining 80%, stratified by class, reporting the mean ± standard deviation across folds
- Fixed random seed (`random_state=42`) so the splits are reproducible

| Split | Normal | Benign | Malignant | Total |
|---|---|---|---|---|
| Fold 0 | 11 | 48 | 26 | 85 |
| Fold 1 | 12 | 48 | 25 | 85 |
| Fold 2 | 12 | 47 | 26 | 85 |
| Fold 3 | 11 | 47 | 26 | 84 |
| Fold 4 | 11 | 47 | 26 | 84 |
| **Test** | **15** | **59** | **32** | **106** |
| All | 72 | 296 | 161 | 529 |

Every part keeps the same class mix as the full data (about 14% normal, 56% benign, 30% malignant). With only 11–12 normal images per fold, single-fold scores for the normal class are noisy, so results are reported as the average across folds.

## Roadmap

- [x] Choose the dataset (BUSI) and define the task: Normal vs. Benign vs. Malignant
- [x] Learn breast ultrasound basics (echogenicity, BI-RADS shape, margin and orientation features)
- [x] Download BUSI and explore it: class counts, masks, images with several lesions
- [x] Find and remove duplicate images (own perceptual-hash search + published list)
- [x] Remove contradictory labels, axilla (armpit) images and biopsy-needle images
- [ ] Check for burned-in annotations (text, calliper marks) with Grad-CAM
- [x] Build a stratified held-out test set and 5 cross-validation folds
- [x] Simple baselines (always-benign, plus logistic regression on pixels)
- [x] Train a CNN image classifier (ResNet-18, transfer learning) with 5-fold cross-validation
- [x] Handle class imbalance (class-weighted loss)
- [x] Grad-CAM heat maps, compared with the radiologist masks (first round)
- [x] Error analysis of cross-validation mistakes (missed cancers)
- [ ] Evaluate once on the held-out test set (per-class sensitivity, specificity, macro-F1)
- [ ] Compare results with and without data cleaning
- [ ] (Optional) Lesion segmentation with U-Net using the BUSI masks
- [ ] (Optional) Public web demo (Gradio on Hugging Face Spaces)

## Notebooks

| Notebook | Purpose | Status |
|---|---|---|
| [`BUSI_01_Explore_Data.ipynb`](BUSI_01_Explore_Data.ipynb) | Download BUSI, inspect images and masks, remove duplicates and problem images, build the splits | ✅ Done |
| `BUSI_02_Train_Model.ipynb` | Baselines, ResNet-18 with 5-fold cross-validation, error analysis and first Grad-CAM results (run on Kaggle) | 🔄 In progress |
| `BUSI_03_Explainability.ipynb` | Grad-CAM heat maps, error analysis, final test-set evaluation | 🔜 Planned |
| `BUSI_04_Segmentation.ipynb` | (Optional) Outline the lesion using the radiologist masks | 🔜 Planned |

Notebook 01 was run in **Google Colab** (data in Google Drive); notebook 02 runs on **Kaggle** with a GPU, reading `busi_splits.csv` from this repository.

## Model and results

All results below are from **5-fold cross-validation on the 423 non-test images**. The **106 test images have not been used yet**; they will be evaluated once, at the end.

<p align="center">
  <img src="assets/results_macro_f1.svg" alt="Macro-F1: always benign 0.24, logistic regression 0.51, ResNet-18 0.83" width="90%">
</p>

### Models compared

| Model | What it is | Macro-F1 | Malignant recall | Normal recall | Accuracy |
|---|---|---|---|---|---|
| Always predict benign | Guesses the most common class; learns nothing | 0.24 | 0.00 | 0.00 | 0.56 |
| Logistic regression | Weights the pixels of a 64 × 64 greyscale image, class-weighted | 0.51 | 0.67 | 0.21 | 0.61 |
| **ResNet-18** | Pretrained on ImageNet, last layer replaced with 3 outputs | **0.83 ± 0.05** | **0.83** | **0.84** | **0.84** |

Accuracy alone hides most of the difference: the "always benign" model reaches 56% accuracy while missing every cancer. Macro-F1 and malignant recall (the share of cancers caught) are the main measures.

### ResNet-18 training setup
- ResNet-18 pretrained on ImageNet; final layer replaced with a 3-class output (normal, benign, malignant)
- Images converted to 3 channels, resized to 224 × 224 and normalised with ImageNet statistics
- Training augmentation: random horizontal flip and rotation (±10°); no vertical flip, because the skin is always at the top of an ultrasound image
- Class-weighted cross-entropy loss (rarer classes count more), Adam optimiser, learning rate 1e-4, batch size 32
- **8 epochs for every fold**, chosen from the average validation curve across all folds (it peaked at epoch 8), rather than picking each fold's best epoch, which would overstate the score
- **Fixed random seed (42)**, so the run can be reproduced
- Trained on a Kaggle GPU (Tesla T4)

### ResNet-18 results per class

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Normal | 0.74 | 0.84 | 0.79 |
| Benign | 0.89 | 0.85 | 0.87 |
| Malignant | 0.82 | 0.83 | 0.82 |

Macro-F1 per fold: 0.855, 0.780, 0.899, 0.814, 0.780. The spread is wide because each fold holds only about 85 images.

**Confusion matrix** (rows = true class, columns = prediction):

| | Pred. normal | Pred. benign | Pred. malignant |
|---|---|---|---|
| True normal | 48 | 6 | 3 |
| True benign | 15 | 201 | 21 |
| True malignant | 2 | 20 | **107** |

**22 of 129 cancers were missed** (20 called benign, 2 called normal). Most errors are between benign and malignant, the hardest distinction for radiologists too.

### Error analysis: the missed cancers
Looking at the 22 missed cancers by eye, they fall into three groups:
1. **Cancers that look benign:** round or oval with smooth edges
2. **Cancers that look clearly malignant** (large, dark, irregular) but were still missed
3. **Faint or small lumps** that blend into the surrounding tissue (two were called normal)

A blind review of these images by a radiologist is planned, to check for label errors.

### Explainability: where does the model look?
Grad-CAM heat maps show which part of the image most influenced each prediction. Each image is explained by the fold model that never trained on it, and the heat map is compared with the radiologists' lesion mask, over all **366** benign and malignant images:

| Measure | All images | Correct predictions | Wrong predictions |
|---|---|---|---|
| Share of heat inside the lesion | 0.22 | 0.22 | 0.24 |
| Share of the image the lesion covers | 0.11 | 0.10 | 0.13 |
| Hottest point inside the lesion | **50%** | 52% | 41% |

- The model gives the lesion about **twice the attention** expected from its size, and its hottest point falls on the lesion in half of the images (a random point would land there about 1 time in 9).
- In the other half, its strongest attention lies **outside** the lesion, and these cases are more often wrong (41% vs 52%).
- Grad-CAM maps are coarse (a 7 × 7 grid stretched over the image), so they spread beyond small lesions. Heat just outside a lesion may also reflect its edges and the shadow below, which radiologists use too.

**Next:** inspect the images where the hottest point lies outside the lesion, to see whether the model looks at lesion edges (sensible), burned-in text and calliper marks (a shortcut), or unrelated tissue.

## Limitations

- **Small dataset** (529 images after cleaning) from **one hospital** and **one ultrasound manufacturer**; a model trained on it may not work on images from other machines or populations, including Ghanaian clinics.
- **No patient IDs**, so different images of the same woman may still end up in both training and test sets.
- Some label noise and burned-in annotations remain (see [Data cleaning](#data-cleaning-780--529-images)).
- Uses single still images; in clinical practice, radiologists scan in real time from many angles.
- Not validated clinically; see the disclaimer below.

## How to run

1. Open `BUSI_01_Explore_Data.ipynb` in Google Colab (a CPU runtime is enough for this notebook).
2. Run the cells in order. The notebook mounts Google Drive, downloads BUSI from Kaggle with `kagglehub`, cleans the data and saves two files to `MyDrive/Breast_Cancer_Project/`:
   - `busi_clean_list.csv`: the 529 images kept, with their labels
   - `busi_splits.csv`: the same images with their fold (0–4) or `test`
3. Later notebooks start from `busi_splits.csv`, so every experiment uses exactly the same images and splits. A copy is included in this repository ([`busi_splits.csv`](busi_splits.csv)); it lists file names, labels and splits only, no images.

## Disclaimer

This is an educational research project. It is **not a medical device** and must not be used for clinical diagnosis or treatment decisions.

## References

This project uses the BUSI dataset:

> Al-Dhabyani, W., Gomaa, M., Khaled, H., & Fahmy, A. (2020). Dataset of breast ultrasound images. *Data in Brief*, 28, 104863. https://doi.org/10.1016/j.dib.2019.104863

The duplicate, axilla and needle lists come from this data-quality review of BUSI:

> Pawłowska, A., Karwat, P., & Żołek, N. (2023). Letter to the Editor. Re: "Dataset of breast ultrasound images by W. Al-Dhabyani, M. Gomaa, H. Khaled & A. Fahmy, Data in Brief, 2020, 28, 104863". *Data in Brief*, 48, 109247. https://doi.org/10.1016/j.dib.2023.109247

## Author

**Henry Kofi Brandoh**, MPhil candidate, Intelligent Computing Systems, Ashesi University
