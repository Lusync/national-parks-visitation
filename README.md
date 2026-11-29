# National Park Visitation Analysis

Interactive data science project analyzing annual recreation visits to the 63 U.S. National Parks (1979–2024). The full workflow — cleaning, EDA, statistical testing, machine learning, and AI-assisted interpretation — is presented in a Streamlit application.

## Research Question

Can we predict annual recreation visits to a U.S. National Park from its region, temporal patterns, and previous-year visits? How did visitation patterns change across the pre-pandemic (before 2020), pandemic (2020–2021), and recovery (2022–2024) periods?

## Dataset

- **Source**: U.S. National Park Service Visitor Use Statistics (publicly available cleaned version)
- **File**: `data/raw/US-National-Parks_RecreationVisits_1979-2024.csv`
- **Size**: 2,846 records, 63 parks, years 1979–2024
- **Target variable**: `RecreationVisits`

**Key cleaning decisions**
- 8 parks that open after 1979 were left unimputed (they did not exist yet)
- Strong right skew (≈ 3.42) addressed with log1p transformation
- Engineered features: `park_age`, `covid_period`, `log_visits`, `lag1_log_visits`

## Project Structure

```
national-parks-visitation/
├── data/
│   ├── raw/                  # Original dataset
│   └── processed/            # Cleaned data + engineered features
├── src/
│   ├── 01_load_and_clean.py
│   ├── 02_eda.py
│   ├── 03_statistical_tests.py
│   ├── 04_modeling.py
│   └── app.py                # Streamlit application
├── figures/                  # Generated visualizations
├── AI_INTERACTIONS.md        # Documented LangChain + Gemini interactions
├── requirements.txt
└── README.md
```

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set your Google API key
Create a file at `.streamlit/secrets.toml` (do **not** commit this file):

```toml
GOOGLE_API_KEY = "your_key_here"
```

Or set an environment variable:
```bash
# PowerShell
$env:GOOGLE_API_KEY = "your_key_here"

# Git Bash / Linux / Mac
export GOOGLE_API_KEY="your_key_here"
```

Get a free key at: https://aistudio.google.com/apikey

### 3. Launch the Streamlit app
```bash
streamlit run src/app.py
```

### Optional: Reproduce analysis scripts
```bash
python src/01_load_and_clean.py
python src/02_eda.py
python src/03_statistical_tests.py
python src/04_modeling.py
```

## Key Results

| Analysis | Finding |
|----------|---------|
| Regional differences | Strong and statistically significant (Kruskal-Wallis p ≈ 0) |
| COVID periods | Visible patterns; formal tests mixed due to only 2 pandemic years |
| Trend over time | Small but significant positive association |
| Best model (2020–2024 test) | Linear Regression — R² ≈ 0.895, RMSE ≈ 0.551 |
| Dominant predictor | Previous-year visits (`lag1_log_visits`) |

## AI-Assisted Analysis

The Streamlit app includes a LangChain + Google Gemini assistant that answers questions about the dataset, statistical tests, and modeling results. Example interactions (prompts, evaluations, and accept/reject decisions) are documented in [`AI_INTERACTIONS.md`](AI_INTERACTIONS.md).

## Requirements Covered

- Data acquisition, cleaning, and preprocessing
- Exploratory data analysis with multiple visualizations
- Formal statistical hypothesis testing
- Baseline + advanced machine learning models with temporal evaluation
- Interactive Streamlit report
- LangChain + LLM API integration with documented interactions
