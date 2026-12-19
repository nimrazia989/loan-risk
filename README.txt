# Loan Risk Classification Project

**Student:** Nimra Zia | **Roll No:** 24PWAI0018 | **Section:** I24

## Files
- `Loan_Risk_Classification_SVM_DecisionTree.ipynb` — complete notebook with code, explanations and graph cells.
- `loan_risk_classification.py` — standalone Python script; saves graphs and a metric CSV.
- `Loan_Risk_Classification_Project_Report.docx` — university-style report; fill in the Results and Discussion section after running the code.
- `requirements.txt` — required Python packages.

## Run the notebook
1. Open the `.ipynb` file in Jupyter Notebook, JupyterLab or Google Colab.
2. Install packages: `pip install -r requirements.txt`
3. Run all cells from top to bottom. Internet is needed to fetch the official UCI dataset.
4. Review the printed metrics and graphs. Add the actual scores and interpretation to the report.

## Run the Python script
```bash
pip install -r requirements.txt
python loan_risk_classification.py
```
Output graphs and `model_comparison.csv` are saved in `loan_risk_outputs/`.

## Dataset
UCI Statlog German Credit Data: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

The project uses the official UCI fetch interface (`ucimlrepo.fetch_ucirepo(id=144)`), so the dataset is downloaded when the notebook/script runs.

## Important
This is a teaching project, not a real credit scoring system. Do not use it to make real lending decisions.
