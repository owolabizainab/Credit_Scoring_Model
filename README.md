# Loan Prediction

A machine learning project that predicts whether a loan application is likely to be approved or not approved from applicant and loan information. This project was created for learning and practice.

## Project overview

The notebook explores a loan application dataset, prepares features, and trains a `DecisionTreeClassifier`. The workflow uses a train/test split, `StandardScaler`, and `SelectKBest` feature selection before evaluating the model with accuracy, a classification report, and a confusion matrix.

The intended target encoding is:

- `N` (not approved) → `0`
- `Y` (approved) → `1`

The notebook also includes a `loan_prediction(...)` function for trying an applicant input with the fitted model.

## Dataset

The notebook expects the CSV file at:

```text
Data/loan_data.csv
```

Expected columns include:

```text
Loan_ID, Gender, Married, Dependents, Education, Self_Employed,
ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term,
Credit_History, Property_Area, Loan_Status
```

If the dataset is not included in this repository, add it locally at the expected path from a source you are allowed to use. Avoid committing personal or sensitive applicant information.

## Requirements

- Python 3.9 or later
- Jupyter Notebook or JupyterLab
- pandas
- numpy
- scikit-learn
- matplotlib (for plots, if used in the notebook)

Install packages with:

```bash
python -m pip install pandas numpy scikit-learn matplotlib jupyter
```

## Run the notebook

1. Clone this repository and open the project folder.
2. Place `loan_data.csv` in the `data/` directory.
3. Install the requirements above.
4. Start Jupyter and open the loan prediction notebook:

```bash
jupyter notebook
```

5. Restart the kernel and run notebook cells in order. Confirm that the target is encoded consistently (`N` as `0`, `Y` as `1`) and that the fitted `scaler`, `selector`, and model are the same objects used by the prediction function.

## Evaluation

The notebook reports accuracy, precision, recall, and F1 score, and displays a confusion matrix. Since the target classes may not be balanced, review the per-class metrics and confusion matrix instead of relying on accuracy alone.

## Limitations

- This is a learning project, not a credit scoring system or lending decision service.
- The model learns patterns in one dataset and may not generalize to other applicants, places, or time periods.
- Preprocessing must be fitted on training data only to avoid information leakage into the test set. A production-quality evaluation should put imputation, encoding, scaling, and feature selection inside a pipeline and assess it on held-out data.
- A predicted approval or rejection is only a model output and should not be treated as a real loan decision.

## Repository structure

```text
.
├── data/
│   └── loan_data.csv
└── Loan_Prediction.ipynb
```
