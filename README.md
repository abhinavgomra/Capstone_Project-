# Alfido Tech Capstone - Business Use Case (Zomato Dataset)

## Objective
Provide an end-to-end data science project that interns can run and explain:
- data cleaning
- exploratory data analysis
- feature engineering
- supervised machine learning
- business recommendations and reporting

## Business Use Case
**Service demand forecasting for restaurant partnerships.**

We use restaurant metadata from the Zomato dataset to predict demand (`votes` as demand proxy) and identify where Alfido Tech should focus onboarding and campaign efforts.

## Deliverables
- Notebook: `alfido_capstone_zomato.ipynb`
- README: this file
- Presentation PDF: `outputs/Alfido_Capstone_Findings.pdf`

## Project Structure
- `capstone_pipeline.py`: reusable pipeline functions (cleaning, EDA, modeling, recommendations, PDF)
- `run_capstone_pipeline.py`: one-command runner for full pipeline
- `build_capstone_notebook.py`: generates the submission notebook
- `outputs/`: figures, model metrics, recommendation tables, cleaned export, and final PDF

## Dataset
Primary dataset path used by default:
- `../Zomato/data/zomato.csv`

If not found, fallback path:
- `../Zomato/outputs/cleaned_zomato.csv`

## Beginner-Level Tasks Covered
1. Loaded dataset into Python notebook pipeline.
2. Performed basic EDA:
- missing values
- data types
- summary statistics
3. Created at least 4 visualizations (this project generates 9).
4. Wrote dataset overview and initial observations.

## Visualizations Generated
- Missing values by column
- Aggregate rating distribution
- Top cuisines by count
- Votes vs rating (colored by delivery availability)
- Votes by online delivery status
- Correlation heatmap
- Model comparison chart
- Actual vs predicted demand
- Feature importance chart

## Modeling
Target variable:
- `log_votes = log1p(votes)`

Models compared:
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

Evaluation metrics:
- MAE (log scale)
- RMSE (log scale)
- R2 (log scale)
- MAE and RMSE in original votes scale

## Actionable Outputs for Alfido Tech
- `outputs/cuisine_demand_summary.csv`
- `outputs/opportunity_restaurants.csv`
- `outputs/underserved_cuisines.csv`

These files can be used by business teams to:
- prioritize partnerships
- target non-delivery restaurants with high predicted demand
- run cuisine-specific growth campaigns

## How to Run
Use your existing environment with pandas/sklearn/matplotlib.

From `internship/capstone`:

```bash
/home/abhinavgomra/project/pandas_env/bin/python build_capstone_notebook.py
/home/abhinavgomra/project/pandas_env/bin/python run_capstone_pipeline.py
```

Optional: open and run the notebook end-to-end:

```bash
jupyter notebook alfido_capstone_zomato.ipynb
```

## Git Setup
Initialize and track this capstone with Git:

```bash
cd internship/capstone
git init
git add .
git commit -m "Add Alfido Tech capstone deliverables"
```

Daily workflow:
- `git status` to check changes
- `git add <file>` to stage updates
- `git commit -m "your message"` to save progress

## Initial Observations
- Demand is heavily skewed: many restaurants have low vote counts while a smaller group captures most engagement.
- Online delivery penetration is limited relative to the full dataset, creating expansion room.
- Ratings and cuisine category are important demand signals.
- Mid-price bands and strong-rated categories contain many high-potential leads.

## Tech Stack
- Python 3.x
- Pandas / NumPy
- scikit-learn
- Matplotlib / Seaborn
- Jupyter Notebook
- Git
# Capstone_Project-
