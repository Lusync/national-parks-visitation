"""
National Park Visitation Analysis
Streamlit interactive report
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="National Park Visitation Analysis",
    page_icon="🏞️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "parks_visits_cleaned.csv"
FIG_DIR = ROOT / "figures"

sns.set_theme(style="whitegrid", palette="muted")

# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    return df

df = load_data()

# -----------------------------------------------------------------------------
# Sidebar navigation
# -----------------------------------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Project Overview",
        "Dataset & Cleaning",
        "Exploratory Analysis",
        "Statistical Tests",
        "Machine Learning",
        "AI Assistant (LangChain)",
        "Conclusions",
    ],
)

st.sidebar.markdown("---")
st.sidebar.info(
    "U.S. National Parks Recreation Visits (1979–2024)\n\n"
    "Interactive report for the full data science workflow."
)

# -----------------------------------------------------------------------------
# PAGE: Project Overview
# -----------------------------------------------------------------------------
if page == "Project Overview":
    st.title("🏞️ National Park Visitation Analysis")
    st.markdown("### Predicting and understanding recreation visits across U.S. National Parks")

    st.markdown("""
    **Research Question**  
    Can we predict annual recreation visits to a U.S. National Park from its region, 
    state, temporal patterns, and previous-year visits? How did visitation patterns 
    change across the pre-pandemic (before 2020), pandemic (2020–2021), and recovery 
    (2022–2024) periods?

    **Dataset**  
    Annual recreation visit counts for the 63 U.S. National Parks from 1979 to 2024.  
    Source: National Park Service Visitor Use Statistics (cleaned version).

    **Workflow covered in this app**
    - Data cleaning and feature engineering
    - Exploratory data analysis
    - Formal statistical hypothesis testing
    - Baseline and advanced machine learning models
    - Interpretation and conclusions
    """)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Parks", df["ParkName"].nunique())
    col2.metric("Years", f"{df['Year'].min()}–{df['Year'].max()}")
    col3.metric("Total Records", f"{len(df):,}")
    col4.metric("Avg Visits", f"{df['RecreationVisits'].mean()/1e6:.2f}M")

# -----------------------------------------------------------------------------
# PAGE: Dataset & Cleaning
# -----------------------------------------------------------------------------
elif page == "Dataset & Cleaning":
    st.title("Dataset & Cleaning")

    st.subheader("Raw structure after cleaning")
    st.dataframe(df.head(10))

    st.subheader("Key cleaning decisions")
    st.markdown("""
    - **No missing values** were present in the cleaned source file.
    - **8 parks** first appear after 1979 (they did not exist yet).  
      These earlier years were **not imputed**. Each park’s series begins at its first recorded year.
    - **4 zero-visit records** were flagged (`is_zero_visits`).
    - Created features:
        - `first_year` / `park_age`
        - `covid_period` (Pre-pandemic / Pandemic / Recovery)
        - `log_visits` (log1p transform to address strong right skew ≈ 3.42)
        - Later: `lag1_log_visits` (previous year’s visits)
    """)

    st.subheader("Parks that start after 1979")
    late = (
        df.groupby("ParkName")["first_year"]
        .min()
        .loc[lambda x: x > 1979]
        .sort_values()
    )
    st.dataframe(late.reset_index().rename(columns={"first_year": "First Year"}))

    st.subheader("Distribution: Raw vs Log-transformed")
    if (FIG_DIR / "04_visits_distribution.png").exists():
        st.image(str(FIG_DIR / "04_visits_distribution.png"))
    else:
        st.info("Figure not found — run the EDA script first.")

# -----------------------------------------------------------------------------
# PAGE: Exploratory Analysis
# -----------------------------------------------------------------------------
elif page == "Exploratory Analysis":
    st.title("Exploratory Data Analysis")

    st.subheader("Visits over time")
    if (FIG_DIR / "01_visits_over_time.png").exists():
        st.image(str(FIG_DIR / "01_visits_over_time.png"))

    st.subheader("Average visits by Region")
    if (FIG_DIR / "02_avg_visits_by_region.png").exists():
        st.image(str(FIG_DIR / "02_avg_visits_by_region.png"))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("COVID period distribution (log scale)")
        if (FIG_DIR / "03_covid_period_boxplot.png").exists():
            st.image(str(FIG_DIR / "03_covid_period_boxplot.png"))
    with col2:
        st.subheader("COVID impact by Region")
        if (FIG_DIR / "06_covid_by_region.png").exists():
            st.image(str(FIG_DIR / "06_covid_by_region.png"))

    st.subheader("Top parks by average annual visits")
    if (FIG_DIR / "05_top_parks.png").exists():
        st.image(str(FIG_DIR / "05_top_parks.png"))

    st.subheader("Summary statistics by COVID period")
    period_summary = (
        df.groupby("covid_period")["RecreationVisits"]
        .agg(["mean", "median", "count"])
        .round(0)
        .reindex(["Pre-pandemic", "Pandemic", "Recovery"])
    )
    st.dataframe(period_summary)

# -----------------------------------------------------------------------------
# PAGE: Statistical Tests
# -----------------------------------------------------------------------------
elif page == "Statistical Tests":
    st.title("Statistical Analysis & Hypothesis Testing")

    st.markdown("### Test 1: Do mean visits differ across NPS Regions?")
    st.markdown("""
    **H₀**: Mean recreation visits are equal across all regions.  
    **H₁**: At least one region differs.
    """)

    groups = [g["RecreationVisits"].values for _, g in df.groupby("Region")]
    f_stat, p_anova = stats.f_oneway(*groups)
    h_stat, p_kw = stats.kruskal(*groups)

    c1, c2 = st.columns(2)
    c1.metric("ANOVA F-statistic", f"{f_stat:.3f}")
    c1.metric("ANOVA p-value", f"{p_anova:.2e}")
    c2.metric("Kruskal-Wallis H", f"{h_stat:.3f}")
    c2.metric("Kruskal-Wallis p-value", f"{p_kw:.2e}")

    st.success("Result: Reject H₀. Strong evidence that visitation differs across regions.")

    st.markdown("---")
    st.markdown("### Test 2: Differences across COVID periods")
    st.markdown("""
    **H₀**: Mean visits are equal across Pre-pandemic, Pandemic, and Recovery.  
    **H₁**: At least one period differs.
    """)

    period_order = ["Pre-pandemic", "Pandemic", "Recovery"]
    groups_p = [df.loc[df["covid_period"] == p, "RecreationVisits"].values for p in period_order]
    f_p, p_anova_p = stats.f_oneway(*groups_p)
    h_p, p_kw_p = stats.kruskal(*groups_p)

    c1, c2 = st.columns(2)
    c1.metric("ANOVA F", f"{f_p:.3f}", help=f"p = {p_anova_p:.4f}")
    c2.metric("Kruskal-Wallis H", f"{h_p:.3f}", help=f"p = {p_kw_p:.4f}")

    st.markdown("**Pairwise Mann-Whitney U tests**")
    pairs = [("Pre-pandemic", "Pandemic"), ("Pre-pandemic", "Recovery"), ("Pandemic", "Recovery")]
    rows = []
    for a, b in pairs:
        x = df.loc[df["covid_period"] == a, "RecreationVisits"]
        y = df.loc[df["covid_period"] == b, "RecreationVisits"]
        u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        rows.append({"Comparison": f"{a} vs {b}", "U": round(u, 1), "p-value": f"{p:.4f}"})
    st.dataframe(pd.DataFrame(rows))

    st.info("Note: The pandemic period contains only two years, so statistical power is limited.")

    st.markdown("---")
    st.markdown("### Test 3: Association between Year and Visits")
    r_p, p_p = stats.pearsonr(df["Year"], df["RecreationVisits"])
    r_s, p_s = stats.spearmanr(df["Year"], df["RecreationVisits"])

    c1, c2 = st.columns(2)
    c1.metric("Pearson r", f"{r_p:.4f}", help=f"p = {p_p:.2e}")
    c2.metric("Spearman ρ", f"{r_s:.4f}", help=f"p = {p_s:.4f}")
    st.success("Small but statistically significant positive association over time.")

# -----------------------------------------------------------------------------
# PAGE: Machine Learning
# -----------------------------------------------------------------------------
elif page == "Machine Learning":
    st.title("Machine Learning Models")

    st.markdown("""
    **Target**: `log_visits` (log1p of RecreationVisits) to reduce skew.  
    **Features**: Year, park_age, Region, covid_period, lag1_log_visits (previous year).  
    **Validation**: Temporal split — train on years before 2020, test on 2020–2024.
    """)

    st.subheader("Model Performance (Test set: 2020–2024)")

    results = pd.DataFrame({
        "Model": ["Linear Regression (Baseline)", "Random Forest", "HistGradientBoosting"],
        "RMSE (log)": [0.5511, 0.5937, 0.6313],
        "MAE (log)": [0.3174, 0.3277, 0.3479],
        "R²": [0.8945, 0.8775, 0.8615],
    })
    st.dataframe(results)

    st.success("Best performing model on the temporal hold-out: **Linear Regression** (R² ≈ 0.89).")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Baseline predictions")
        if (FIG_DIR / "07_baseline_pred_vs_actual.png").exists():
            st.image(str(FIG_DIR / "07_baseline_pred_vs_actual.png"))
    with col2:
        st.subheader("Random Forest predictions")
        if (FIG_DIR / "08_rf_pred_vs_actual.png").exists():
            st.image(str(FIG_DIR / "08_rf_pred_vs_actual.png"))

    st.subheader("Feature Importance (Random Forest)")
    if (FIG_DIR / "09_rf_feature_importance.png").exists():
        st.image(str(FIG_DIR / "09_rf_feature_importance.png"))

    st.markdown("""
    **Interpretation**  
    The previous year’s visits dominate predictive power. Region and COVID period 
    contribute additional signal. The strong performance of the linear model suggests 
    that, once lag is accounted for, the remaining relationships are relatively linear 
    on the log scale.
    """)

# -----------------------------------------------------------------------------
# PAGE: AI Assistant (LangChain)
# -----------------------------------------------------------------------------
elif page == "AI Assistant (LangChain)":
    st.title("AI-Assisted Analysis")

    st.markdown("""
    This page uses **LangChain** + the **Google Gemini API** to answer questions about the 
    dataset, statistical tests, and modeling results.

    For the project requirement, document a few interactions:
    1. The prompt you used  
    2. How you evaluated the response  
    3. Whether you accepted, modified, or rejected the suggestion (and why)
    """)

    # ----- API key handling -----
    import os
    api_key = os.environ.get("GOOGLE_API_KEY", "") or os.environ.get("GEMINI_API_KEY", "")

    if not api_key:
        try:
            api_key = st.secrets.get("GOOGLE_API_KEY", "") or st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            api_key = ""

    if not api_key:
        st.warning(
            "No Google API key found. Set the environment variable `GOOGLE_API_KEY`.\n\n"
            "Get a free key at: https://aistudio.google.com/apikey"
        )
        st.code(
            '$env:GOOGLE_API_KEY="your_key_here"   # Windows PowerShell\n'
            'set GOOGLE_API_KEY=your_key_here      # Windows CMD\n'
            'export GOOGLE_API_KEY="your_key_here" # Git Bash / Linux / Mac',
            language="bash"
        )
    else:
        st.success("Google API key detected.")

        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        PROJECT_CONTEXT = f"""
You are a helpful data science assistant for a National Park visitation analysis project.

DATASET SUMMARY:
- 63 U.S. National Parks, annual recreation visits from 1979–2024
- {len(df)} total records after cleaning
- Strong right skew in visits (skewness ≈ 3.42)
- 8 parks start after 1979 (not imputed)
- Features engineered: park_age, covid_period (Pre-pandemic / Pandemic / Recovery), log_visits, lag1_log_visits

KEY STATISTICAL RESULTS:
- Significant differences in visitation across NPS regions (Kruskal-Wallis p ≈ 0)
- COVID period tests mixed; short pandemic window (only 2 years) limits power
- Small but significant positive association between Year and visits

MODELING RESULTS (temporal split: train < 2020, test 2020–2024):
- Target: log(Visits + 1)
- Features: Year, park_age, Region, covid_period, lag1_log_visits
- Linear Regression: R² ≈ 0.895, RMSE ≈ 0.551
- Random Forest: R² ≈ 0.878, RMSE ≈ 0.594
- HistGradientBoosting: R² ≈ 0.862, RMSE ≈ 0.631
- Previous-year visits (lag) is by far the strongest predictor

Answer clearly and concisely. If you are unsure, say so. Prefer interpretations grounded in the results above.
"""

        llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=api_key,
            temperature=0.2,
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", PROJECT_CONTEXT),
            ("human", "{question}")
        ])

        chain = prompt | llm | StrOutputParser()

        st.markdown("**Try one of these or write your own:**")
        examples = [
            "Why did Linear Regression outperform Random Forest on the 2020–2024 test set?",
            "How should we interpret the COVID period statistical tests?",
            "What are the main limitations of this analysis?",
            "Which features matter most for predicting park visits?",
        ]
        cols = st.columns(2)
        for i, ex in enumerate(examples):
            if cols[i % 2].button(ex, key=f"ex_{i}"):
                st.session_state["ai_question"] = ex

        user_q = st.text_area(
            "Your question:",
            value=st.session_state.get("ai_question", ""),
            height=100,
            placeholder="Ask something about the data, tests, or models..."
        )

        if st.button("Ask AI", type="primary") and user_q.strip():
            with st.spinner("Thinking..."):
                try:
                    response = chain.invoke({"question": user_q.strip()})
                    st.markdown("### AI Response")
                    st.markdown(response)

                    st.markdown("---")
                    st.markdown("#### Document this interaction (for your report)")
                    st.markdown(f"""
**Prompt used:**  
{user_q.strip()}

**Evaluation notes:** *(write whether the answer was accurate, useful, incomplete, etc.)*

**Decision:** Accept / Modify / Reject — *(and brief reason)*
                    """)
                except Exception as e:
                    st.error(f"Error calling the model: {e}")

# -----------------------------------------------------------------------------
# PAGE: Conclusions
# -----------------------------------------------------------------------------
elif page == "Conclusions":
    st.title("Conclusions")

    st.markdown("""
    ### Main Findings

    1. **Regional differences are large and statistically significant.**  
       Southeast and Northeast parks have substantially higher average visitation than Alaska.

    2. **COVID impact is visible but mixed in formal tests.**  
       Overall visitation recovered in 2022–2024; some pairwise comparisons reach significance, 
       but the short pandemic window limits power.

    3. **Previous-year visits are by far the strongest predictor.**  
       Adding a one-year lag raised test-set R² from ~0.45 to ~0.89 for the linear model.

    4. **A simple linear model currently generalizes best** across the COVID structural break, 
       outperforming Random Forest and HistGradientBoosting on the 2020–2024 hold-out.

    ### Limitations
    - Many external drivers (weather, economy, fuel prices, park-specific events, social media) 
      are not in the dataset.
    - The pandemic period contains only two years.
    - Park-level random effects or more sophisticated time-series models could be explored next.

    ### Next Steps for the Project
    - Complete LangChain + LLM integration and document AI interactions
    - Polish Streamlit UI and export options
    - Finalize README and GitHub repository structure
    """)

# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.caption("National Park Visitation Project")
