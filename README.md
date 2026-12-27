# Bank Marketing Term Deposit Predictor

Estimates whether a bank customer will open a term deposit, so the marketing team knows whom to call first.

## Demo

![Predict tab](images/predict.png)

| Data insights | Model performance | About |
|---|---|---|
| ![Data insights](images/insights.png) | ![Model performance](images/performance.png) | ![About](images/about.png) |

## Problem and impact

Calling every customer takes time and money. This project ranks customers by their chance of subscribing, so the team can call the most likely ones first.

## Dataset

- **Source:**[Bank Marketing Dataset (Kaggle)](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset)
- **Size:** 11,162 rows, 17 columns
- **Target:** `deposit` (yes: 47%, no: 53%)
- **Features:** customer details (age, job, marital status, education, balance, loans) and campaign details (contact type, date, number of contacts, earlier outcome)
- `duration` is excluded because it is only known after a call ends (data leakage).

## Approach

1. Explored the data (`01_eda.ipynb`).
2. Made a stratified 80/20 train-test split.
3. Scaled numeric columns and one-hot encoded text columns inside a scikit-learn `Pipeline`.
4. Compared four models with 5-fold cross-validation.
5. Tuned the random forest with `GridSearchCV`, then evaluated it on the test set.

## Results

Cross-validation on training data:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.703 | 0.737 | 0.580 | 0.649 | 0.762 |
| Decision tree | 0.637 | 0.616 | 0.618 | 0.617 | 0.636 |
| Random forest | 0.720 | 0.733 | 0.642 | 0.685 | 0.777 |
| Gradient boosting | 0.733 | 0.780 | 0.609 | 0.684 | 0.787 |

**Tuned random forest on the test set:** accuracy 0.72, precision 0.75, recall 0.63, F1 0.68, ROC-AUC 0.78.

## Key insights

- Customers whose earlier campaign succeeded subscribed about 91% of the time.
- Students (75%) and retired customers (66%) subscribed most often.
- May had the most calls and the lowest subscription rate (33%).
- Contact type and month influenced the model the most.
- The model misses many subscribers when the contact type is unknown (recall 0.13).

## Challenges

- **Data leakage:** `duration` looked very predictive, so it was removed.
- **Large model file:** the saved model was over GitHub's 100 MB limit, so it is listed in `.gitignore` and created by running the notebook.

## How to run

```
pip install -r requirements.txt jupyter
```

1. Create a folder named `models`, if it does not exist.
2. Run all cells in `02_modeling.ipynb` to create `models/model.joblib`.
3. Start the app:

```
streamlit run app.py
```

## Limitations and future improvements

- The data is historical, so customer behaviour may have changed.
- Recall is modest. Next steps are tuning gradient boosting, testing a lower decision threshold and collecting more customer history.

## Tech stack and contact

Python, pandas, matplotlib, scikit-learn, joblib, Streamlit

Sneha Sandeep | snehajollysandeep03@gmail.com
