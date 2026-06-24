# Amsterdam Airbnb Data Engineering and Analytics Assessment

This repository contains an end-to-end data engineering and analytics assessment using the Inside Airbnb Amsterdam dataset. The project covers dataset familiarization, validation, cleaning, enrichment, dimensional modeling, pipeline design, exploratory analysis, statistical testing, data science experiments, a local dashboard, and an AI Analyst Assistant prototype.

## Review Order

For the clearest review experience, inspect the artifacts in this order:

1. `reports/final report.pdf` or `reports/final_report_amsterdam_airbnb_analysis.docx`
2. `notebooks/02-dataset_familiarization.ipynb.ipynb`
3. `notebooks/03-data_engineering_challenges.ipynb.ipynb`
4. `notebooks/03-5-pipeline_design_automation.ipynb.ipynb`
5. `notebooks/04-exploratory_data_analysis.ipynb.ipynb`
6. `notebooks/05-statistical_analysis.ipynb.ipynb`
7. `notebooks/06-data_science_challenges.ipynb`
8. `notebooks/07_08_ai_analyst_assistant_rag.ipynb`
9. `dashboard/app.py`

## Project Structure

```text
.
├── config/
│   └── pipeline_config.json
├── dashboard/
│   ├── app.py
│   ├── README.md
│   ├── requirements.txt
│   └── run_dashboard.bat
├── notebooks/
│   ├── 02-dataset_familiarization.ipynb.ipynb
│   ├── 03-data_engineering_challenges.ipynb.ipynb
│   ├── 03-5-pipeline_design_automation.ipynb.ipynb
│   ├── 04-exploratory_data_analysis.ipynb.ipynb
│   ├── 05-statistical_analysis.ipynb.ipynb
│   ├── 06-data_science_challenges.ipynb
│   └── 07_08_ai_analyst_assistant_rag.ipynb
├── reports/
│   ├── final_report_amsterdam_airbnb_analysis.docx
│   ├── final_report_amsterdam_airbnb_analysis.pdf
│   ├── final_report_amsterdam_airbnb_analysis.md
│   └── supporting CSV outputs
├── scripts/
│   ├── generate_final_report.py
│   ├── generate_section_6.py
│   └── generate_07_08_ai_assistant.py
├── src/
│   └── run_pipeline.py
├── README.md
└── .gitignore
```

## Dataset

The analysis uses the Amsterdam Inside Airbnb dataset with these expected raw files:

```text
data/raw/listings.csv
data/raw/calendar.csv
data/raw/reviews.csv
data/raw/neighbourhoods.csv
data/raw/neighbourhoods.geojson
```

Raw and processed data files are excluded from Git because they are large. To reproduce the project, download the Amsterdam files from Inside Airbnb and place them in `data/raw/` using the filenames above.

## Environment Setup

Recommended Python version: Python 3.11 or later.

Install the main dependencies:

```powershell
pip install pandas numpy matplotlib seaborn scikit-learn scipy streamlit
```

For the dashboard only:

```powershell
pip install -r dashboard\requirements.txt
```

## How To Run The Project

### 1. Run The Notebooks

Open Jupyter Notebook or JupyterLab from the project folder and run the notebooks in this order:

```text
02-dataset_familiarization.ipynb.ipynb
03-data_engineering_challenges.ipynb.ipynb
03-5-pipeline_design_automation.ipynb.ipynb
04-exploratory_data_analysis.ipynb.ipynb
05-statistical_analysis.ipynb.ipynb
06-data_science_challenges.ipynb
07_08_ai_analyst_assistant_rag.ipynb
```

### 2. Run The Pipeline Script

The pipeline configuration is stored in:

```text
config/pipeline_config.json
```

Run the pipeline from the project root:

```powershell
python src\run_pipeline.py
```

### 3. Regenerate The Final Report

```powershell
python scripts\generate_final_report.py
```

This creates:

```text
reports/final_report_amsterdam_airbnb_analysis.docx
reports/final_report_amsterdam_airbnb_analysis.pdf
reports/final_report_amsterdam_airbnb_analysis.md
```

### 4. Run The Local Dashboard

The optional local dashboard is built with Streamlit.

Run:

```powershell
python -m streamlit run dashboard\app.py
```

Then open:

```text
http://localhost:8501
```

You can also double-click:

```text
dashboard/run_dashboard.bat
```

## Dashboard Scope

The dashboard is a local Amsterdam Airbnb Market Explorer. It includes:

- Market overview metrics
- Room type and price distribution
- Neighbourhood supply and median price analysis
- Pricing insights by room type, property type, and capacity
- Review and demand-side signals
- Host segment and model result summaries
- AI Analyst prototype status

The dashboard is local only. It is not a cloud deployment.

## AI Analyst Assistant Prototype

The Section 7+8 AI Analyst Assistant is implemented as a notebook-based RAG prototype:

1. Reads project report files and CSV outputs
2. Builds a text knowledge base
3. Retrieves relevant context using TF-IDF
4. Builds a guarded prompt with source files and limitations
5. Can call an external LLM API if a valid key and quota are available

API keys are not included in this repository. Live LLM generation depends on the evaluator/user providing a valid key locally.

## Demostration Video of most impressive components
Demo video of explaining Dashboard insights and AI analyst assistant ( Beacuase of an error, video starts at 0:10)

Google drive link - https://drive.google.com/file/d/1SeZP1NuV40XhyYpGpsccWUb2F_t709-7/view?usp=sharing

## Completed Work

- Dataset familiarization and schema profiling
- Data validation and quality checks
- Cleaning and standardization
- Aggregated tables and `listing_master` creation
- Feature enrichment
- SQLite dimensional model and SQL examples
- Pipeline design and automation
- Exploratory Data Analysis sections 4.1 to 4.5
- Statistical analysis sections 5.1 to 5.4
- Section 6 data science experiments
- Sections 7+8 AI Analyst Assistant RAG prototype
- Local Streamlit dashboard
- Final DOCX/PDF/Markdown report
- AI usage disclosure and reflection

## Not Completed / Out Of Scope

The following optional production-level deliverables were not implemented:

- Docker Compose
- Cloud deployment
- dbt models
- Formal unit test suite
- Cross-city comparison

These were intentionally left out because the project prioritized a complete, explainable, local single-city workflow.

## Key Data Limitations

- Calendar-level price fields are missing in the Amsterdam extract.
- Weekend/weekday pricing and daily revenue analysis were not performed.
- Availability is treated as supply status, not confirmed demand.
- Review counts are used as demand proxies, not booking counts.
- Price prediction is useful for rough benchmarking, not automated pricing.

## Security Notes

- API keys are excluded from this repository.
- Raw and processed data are excluded from Git because they are large.
- Local environment files such as `.env` are ignored.
- Before submission, confirm no credentials are present in notebooks, scripts, or reports.

## Author Notes

This project was completed as a data engineering intern assessment. AI tools were used for coding assistance, explanation, debugging, interpretation drafting, and report organization. Final scope decisions, validation, and interpretation review were performed by the candidate.
