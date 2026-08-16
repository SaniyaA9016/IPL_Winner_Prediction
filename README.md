# IPL Winning Team Prediction using Machine Learning

## Project Overview
This project implements the **IPL Winning Team Prediction** task described in the internship report.

The objective is to use historical Indian Premier League match information to predict the winning team. The problem is treated as a supervised **classification** task.

## Objectives
- Collect historical IPL match data.
- Select relevant features such as team performance, player performance, previous results and venue information.
- Preprocess numerical and categorical data.
- Train a machine learning classification model.
- Evaluate predictions using accuracy, precision, recall and F1-score.
- Use the trained model for future match predictions after suitable current-match features are supplied.

## Model
The included implementation uses **Random Forest Classifier**. Other suitable models mentioned in the internship report include:
- Logistic Regression
- Decision Tree
- Ensemble methods

## Dataset
Add your historical IPL dataset to this folder and name it:

`ipl_matches.csv`

The script expects a target column representing the winning team. It automatically checks common names such as:
- `winner`
- `winning_team`
- `winning team`
- `match_winner`

If your dataset uses another name, set `TARGET_COLUMN` in `ipl_winner_prediction.py`.

## Important
The IPL dataset was **not present in the files supplied in this chat**, so no fake or invented match data has been added to the repository.

## Workflow
1. Data collection
2. Feature selection
3. Data preprocessing
4. Model selection
5. Training
6. Evaluation
7. Feature importance / analysis
8. Future prediction
9. Continuous improvement

External factors such as venue statistics, player form, injuries and weather can also be considered when building a more advanced version.

## How to Run
```bash
pip install -r requirements.txt
python ipl_winner_prediction.py
```
