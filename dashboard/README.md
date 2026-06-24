# Amsterdam Airbnb Market Explorer

This is a locally runnable Streamlit dashboard for the Amsterdam Airbnb assessment.

## What Streamlit Is

Streamlit is a Python tool for turning data analysis code into a simple web dashboard.
You write Python, run one command, and it opens a local browser page.

This dashboard is not deployed online. It runs only on your computer.

## What The Dashboard Shows

- Market overview metrics
- Listing supply by room type
- Price distribution
- Neighbourhood supply and median price
- Price by room type and property type
- Review frequency and review score sub-dimensions
- Host segment summaries
- Price prediction model comparison
- AI Analyst Assistant prototype status

## Data Used

The dashboard reads existing project outputs:

- `data/processed/listing_master.csv`
- `reports/4_5_score_dimension_summary.csv`
- `reports/4_5_high_review_low_score_summary.csv`
- `reports/4_4_host_segment_summary.csv`
- `reports/6_1_price_prediction_model_comparison.csv`
- `reports/6_1_best_model_error_by_price_segment.csv`
- `reports/7_8_ai_assistant_demo_validation_status.csv`
- `reports/7_8_ai_assistant_retrieval_tests.csv`

## Setup

Open PowerShell in the project folder:

```powershell
cd "C:\Users\sayu\Desktop\Expernetic Assessment"
```

Install Streamlit:

```powershell
pip install -r dashboard\requirements.txt
```

## Run

Run this command:

```powershell
python -m streamlit run dashboard\app.py
```

Streamlit will show a local URL like:

```text
http://localhost:8501
```

Open that URL in your browser.

## Easier Run Option

You can also double-click:

```text
dashboard\run_dashboard.bat
```

## Notes For The Report

This dashboard is an optional local deliverable. It is useful for demonstrating findings interactively, but it is not a production deployment.

Suggested wording:

> A locally runnable Streamlit dashboard was created to summarize the Amsterdam Airbnb market, including pricing patterns, neighbourhood differences, review signals, host segments, model results, and AI Analyst prototype status.
