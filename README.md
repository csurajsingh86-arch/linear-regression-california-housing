# California House Price Prediction using Linear Regression

## Problem Statement
Predict the median house value of a California district from census data
(income, location, rooms, population, etc.) using Linear Regression.

## Dataset
California Housing Prices dataset (Kaggle: "California House Price" by Shibu Mohapatra)
- 20,640 rows, 10 columns
- Target: `median_house_value`
- Missing values in `total_bedrooms`; `ocean_proximity` is categorical

## Approach

### Part 1: Simple Linear Regression
- Feature: `median_income`, Target: `median_house_value`
- 80/20 train-test split (`random_state=42`)
- Fitted with scikit-learn `LinearRegression`

![Best fit line](download.png)

### Part 2: Multiple Linear Regression
- All features used
- Pipeline: median imputation for missing values, `StandardScaler` for numeric
  features, `OneHotEncoder` for `ocean_proximity`
- Preprocessing inside a Pipeline so no data leakage happens during cross-validation
- Evaluated with a test split and 5-fold cross-validation (shuffled KFold)

## Results

| Model | RMSE | R² |
|---|---|---|
| Simple LR (median_income only) | 84,209 | 0.459 |
| Multiple LR (all features) | 70,059 | 0.625 |

- 5-fold CV R² (mean): 0.643 (fold scores range from 0.618 to 0.674)
- Simple LR slope: ~41,934 (each extra unit of median income adds about $41.9k to the predicted house value)

## Observations
- Using all features improved R² from 0.459 to 0.625 and reduced RMSE by about 14,000.
- House values in the dataset are capped at 500,000, so many points sit on a horizontal
  line and the linear model cannot fit them well.

## Assumptions of Linear Regression
1. Linearity between features and target
2. No (or low) multicollinearity among features
3. Homoscedasticity (constant variance of residuals)
4. Residuals are approximately normally distributed
5. Independence of observations

## Tech Stack
Python, pandas, NumPy, Matplotlib, scikit-learn (run on Google Colab)

## How to run
Open the notebook in Google Colab or Jupyter. The notebook loads the dataset directly from a public URL.
