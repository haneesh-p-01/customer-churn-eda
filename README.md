# Customer Churn Analysis — EDA

## Project Overview
Exploratory Data Analysis on a 500-customer telecom dataset to identify
key drivers of customer churn using Python.

## Key Findings
- Overall churn rate: ~38%
- Month-to-Month contracts churn 3x more than Two-Year contracts
- New customers (under 6 months) have the highest churn risk
- High monthly charges (above ₹1000) significantly increase churn probability
- Fiber internet users churn more than DSL users

## Statistical Tests Performed
- T-Test: Monthly charges vs churn (p < 0.05, significant)
- Chi-Square: Contract type vs churn (p < 0.05, significant)

## Features Engineered
- Tenure_Group, Charge_Group, High_Value, New_Customer, Risk_Score

## Tools Used
Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy

## Files
- churn_analysis.py — Full analysis code
- churn_analysis.png — EDA visualizations
- ![Churn Analysis](churn_analysis.png)
