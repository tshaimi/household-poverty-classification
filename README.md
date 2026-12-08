# Household Poverty Classification

Predicts whether a household in Costa Rica is **vulnerable** (extreme or moderate poverty) from housing, education, and demographic data. The goal is to help aid agencies decide where to send limited support. Data: Kaggle / Inter-American Development Bank "Costa Rican Household Poverty Level Prediction" (9,557 rows, about 140 features). Machine learning final project, Hult International Business School (Fall 2025).

## What I did
1. **Target**: turned the 4-level poverty label into a binary `vulnerable` flag (levels 1 to 3 = 1).
2. **Cleaning**: imputation, mixed yes/no/number columns converted to numbers, one-hot encoding, and highly correlated features (> 0.95) dropped.
3. **Feature selection with three methods**: SelectKBest (ANOVA F), L1 (LASSO) logistic regression, and random-forest importance. All three agreed on 10 features, including average adult education, dependency ratio, overcrowding, number of rooms, and wall and ceiling quality.
4. **Models**: logistic regression on each feature set, then decision tree, Naive Bayes, KNN, SVC, random forest, and gradient boosting on the LASSO features, with GridSearchCV tuning (5-fold).

## Results (20% held-out test set)

| Model (LASSO features) | Accuracy | F1 | ROC AUC |
|---|---|---|---|
| Logistic regression | 0.79 | 0.70 | 0.86 |
| Gaussian Naive Bayes | 0.73 | 0.68 | 0.80 |
| SVC | 0.87 | 0.82 | 0.93 |
| Decision tree (tuned) | 0.95 | 0.94 | 0.95 |
| KNN (tuned) | 0.95 | 0.93 | 0.97 |
| Random forest (tuned) | 0.95 | 0.94 | 0.99 |
| **Gradient boosting (tuned)** | **0.96** | **0.95** | **0.98** |

## Caveat worth knowing
Each row is a **person**, and several people share a household (`idhogar`). The train/test split was random, so members of the same household can appear in both sets, and household-level features are identical for them. Part of the high scores for the tree and neighbor models may come from that overlap. A split grouped by household (e.g., `GroupShuffleSplit`) would give a fairer estimate. This is the next step.

## Run it
Open the notebook in Colab and upload `train.csv` from the Kaggle competition.

**Stack:** Python, pandas, scikit-learn, seaborn
