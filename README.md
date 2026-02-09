# 12 Week Demand Forecasting for Production Planning

This project develops a time-series forecasting model to predict total weekly demand and support production planning decisions.

## Objective
Generate a 12-week demand forecast using historical weekly sales data and visualize results in an executive dashboard.

## Dataset
Walmart Sales dataset (2010–2012), aggregated at weekly level across all stores and departments.  
Target variable: `Weekly_Sales`.

## Approach
- Aggregated weekly sales data
- Created lag-based time-series features
- Applied time-aware train/test split (80/20)
- Trained Linear Regression model
- Evaluated using Mean Absolute Error (MAE ≈ 1.42M)
- Forecasted next 12 weeks
- Integrated results into Power BI dashboard

## Tech Stack
- Python (pandas, scikit-learn, matplotlib)  
- Power BI (dashboard visualization)

## Dashboard Preview

![Dashboard](dashboard/dashboard_preview.png)