# KNN from Scratch: Breast Cancer Classification 🩺

Classifying breast tumors as **malignant** or **benign** with the **k-Nearest Neighbors** algorithm. I first implemented KNN from scratch with NumPy to understand how it really works, then validated it against scikit-learn and tuned it properly (scaling, choice of k, cross-validation, GridSearch).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aymanbmr/KNN-Project/blob/main/breastcancer.ipynb)
![Python](https://img.shields.io/badge/Python-3-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E) ![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-013243)

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-dataset), loaded with `sklearn.datasets.load_breast_cancer`:

- **569 patients**, **30 numeric features** computed from images of cell nuclei (radius, texture, area, concavity…)
- **2 classes:** 212 malignant · 357 benign (slightly unbalanced)
- Split: 80% train (455 patients) / 20% test (114 patients)

## What the notebook covers

| Part | Content |
|---|---|
| 1. Exploration | Shape, classes, feature ranges |
| 2. **KNN from scratch** | Euclidean distance, finding the k nearest neighbors, majority vote, then a reusable `MyKNN` class with `fit` / `predict` |
| 3. Validation | Compared with scikit-learn's `KNeighborsClassifier`: **same accuracy and identical predictions** |
| 4. Feature scaling | Why KNN needs it (`mean area` ranges over ~2,300 while `smoothness` ranges over ~0.1), with `StandardScaler` measured by 10-fold cross-validation |
| 5. Choosing k | Train vs test accuracy for k = 1…40, then k selected by 10-fold cross-validation |
| 6. Decision boundaries | 2D maps (worst radius × worst concave points) for k = 1, 5, 15, 50, showing overfitting vs underfitting |
| 7. GridSearch | `Pipeline(StandardScaler + KNN)` tuned over k, distance (euclidean / manhattan) and weighting (uniform / distance) |
| 8. Final evaluation | Confusion matrix, precision, recall and F1 on the untouched test set |

## Results

| Experiment | Accuracy |
|---|---|
| My KNN from scratch (k = 5, no scaling), test set | 95.6% |
| scikit-learn KNN (k = 5, no scaling), test set | 95.6% (identical predictions) |
| KNN without scaling, 10-fold CV | 93.0% |
| KNN **with** scaling, 10-fold CV | **96.7%** |
| Best k by cross-validation | k = 5 |
| GridSearch best model (tuned on the training set): euclidean, k = 7, uniform | 97.1% (CV) |
| **Final model on the test set** | **94.7%** |

**Final confusion matrix (114 test patients):**

| | Predicted malignant | Predicted benign |
|---|---|---|
| **Actually malignant** (43) | 40 | 3 |
| **Actually benign** (71) | 3 | 68 |

Recall on **malignant** tumors: **0.93**. In a medical context, a missed cancer (false negative) is much more serious than a false alarm. A next step would be to favor malignant recall, for example by adjusting the decision threshold.

## What I learned

- **How KNN works inside:** there's no real "training", only storing the data. Every prediction computes distances to all training points, so prediction is slow on large datasets.
- **Scaling is essential for distance-based models:** without it, large-valued features like `area` dominate the distance.
- **One train/test split can be misleading.** Cross-validation gives a more reliable estimate (scaling looked worse on one split but is clearly better with 10-fold CV).
- **Small k overfits, large k underfits.** The decision-boundary plots make this visible.
- **Avoid data leakage:** hyperparameters are tuned on the training set only, and the test set is used once, at the very end.

## Run it

Click the **Open in Colab** badge above, or run it locally:

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
jupyter notebook breastcancer.ipynb
```

## Author

**Ayman Bouamar**, Computer Engineering student (Artificial Intelligence) at EHEI Oujda
[LinkedIn](https://www.linkedin.com/in/ayman-bouamar-29309820b) · [Portfolio](https://aymanbmr.github.io/) · [GitHub](https://github.com/aymanbmr)
