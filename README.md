# Shopping — Purchase Intent Classifier

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![CS50 AI](https://img.shields.io/badge/CS50AI-Project%204a-A51C30)
![scikit-learn](https://img.shields.io/badge/scikit--learn-kNN-orange)
![Tests](https://img.shields.io/badge/Tests-unittest-blue)

A **k-nearest-neighbor (k = 1)** machine-learning classifier that predicts whether an online shopping session will end in a purchase, built for **CS50's Introduction to Artificial Intelligence with Python**.

## Overview
Given ~12,000 real user sessions (page visits, durations, Google Analytics rates, month, browser, visitor type, weekend, etc.), the model learns to predict the `Revenue` label — whether the user completed a purchase.

## Approach
- **load_data:** parses the CSV into numeric evidence vectors (17 features) and 0/1 labels, mapping month names, `VisitorType`, and `Weekend` to numbers.
- **train_model:** fits `KNeighborsClassifier(n_neighbors=1)` on the training split.
- **evaluate:** computes **sensitivity** (true positive rate) and **specificity** (true negative rate) — better measures than raw accuracy for imbalanced data.

## Results (example run)
```text
Correct: 4088
Incorrect: 844
True Positive Rate: 41.02%
True Negative Rate: 90.55%
```
Exact numbers vary between runs because the train/test split is randomized.

## Project Structure
```text
shopping/
├── shopping.py        # ML pipeline (my implementation)
├── shopping.csv       # Dataset (~12,000 sessions)
├── test_shopping.py   # Unit tests
├── .gitignore
└── README.md
```

## Run
```powershell
pip install scikit-learn
python shopping.py shopping.csv
python -m unittest discover -s . -p "test*.py" -v
```

## Author
**Nabeel Mirza** — [@nabeelmirza1105-a11y](https://github.com/nabeelmirza1105-a11y)

## References & Data
- [CS50 AI — Shopping Project](https://cs50.harvard.edu/ai/projects/4/shopping/)
- Dataset: Sakar, C.O., Polat, S.O., Katircioglu, M. et al. *Neural Comput & Applic* (2018)