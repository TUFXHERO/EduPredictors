# EduPredictors: Student Performance Prediction

Statistical Machine Learning course project.
Team: Adithyan Menon (S25CSEU2181), Anusha Agarwal (S25CSEU2340)

## Problem
Predict a student's final grade (G3, 0-20) and whether they will pass (G3 >= 10), so students at risk can be supported early.

## Dataset
UCI Student Performance dataset (`student-mat.csv`): 395 students, 33 attributes.
Source: P. Cortez and A. Silva (2008), Using Data Mining to Predict Secondary School Student Performance.

## Pipeline
1. Load and inspect data
2. EDA (distributions, correlation heatmap, study time / absences plots)
3. Preprocessing: one-hot encoding, standard scaling, Pass/Fail label
4. 80/20 train-test split
5. Models: Linear Regression, Decision Tree, Random Forest, Logistic Regression
6. Evaluation: RMSE, MAE, R2, accuracy, precision, recall, F1, 5-fold cross-validation
7. Feature importance and early-prediction experiment (without G1/G2)
8. Streamlit web app

## Results (test set, 79 students)
| Model | Task | Result |
|---|---|---|
| Linear Regression | Final grade | R2 0.72 |
| Decision Tree | Final grade | R2 0.66 |
| Random Forest | Final grade | R2 0.80, RMSE 2.01, MAE 1.20 |
| Logistic Regression | Pass/Fail | Accuracy 0.91, F1 0.93 |
| Random Forest (no G1/G2) | Final grade | R2 0.31 |

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Files needed in the same folder: `app.py`, `model_full.joblib`, `model_early.joblib`.

## Limitations
Small dataset (395 students, two Portuguese schools); early prediction without previous grades is weak; not for real-world decisions.
