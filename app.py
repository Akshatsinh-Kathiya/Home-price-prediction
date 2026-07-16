# ============================================================
# app.py  —  Smart Home Value Estimator (Streamlit)
# ------------------------------------------------------------
# A dark-themed web app with 4 tabs:
#   🏠 Overview       – what the project is about + key numbers
#   📂 Explore Data   – the raw table, its size and statistics
#   📊 Charts         – simple visualizations of the data
#   💰 Estimate Price – a form that predicts a house price
#
# Start it with:   streamlit run app.py
# ============================================================

import streamlit as st            # the web framework
import pandas as pd               # data table
import matplotlib.pyplot as plt   # charts
import seaborn as sns             # prettier charts
import joblib                     # load the saved model

# ---- Page setup (title, icon, wide layout) -----------------
st.set_page_config(page_title="Smart Home Value Estimator",
                   page_icon="🏡", layout="wide")

# Charts should match the dark theme of the app.
plt.style.use("dark_background")
ACCENT = "#F97316"   # orange – main accent color
ACCENT2 = "#2DD4BF"  # teal   – secondary accent color


# ---- Load data and model only once (cached) ----------------
@st.cache_data
def get_data():
    """Read the dataset from the CSV file."""
    return pd.read_csv("house_price.csv")


@st.cache_resource
def get_model():
    """Load the trained Linear Regression model."""
    return joblib.load("model.pkl")


houses = get_data()
reg = get_model()
INPUT_COLS = ["area", "bedrooms", "bathrooms", "age", "location_score"]


# ---- App header --------------------------------------------
st.title("🏡 Smart Home Value Estimator")
st.caption("A beginner Machine Learning project — Linear Regression served through Streamlit")

# ---- Four tabs across the top ------------------------------
tab_home, tab_data, tab_charts, tab_predict = st.tabs(
    ["🏠 Overview", "📂 Explore Data", "📊 Charts", "💰 Estimate Price"]
)


# ============================================================
# TAB 1 — OVERVIEW
# ============================================================
with tab_home:
    st.subheader("What does this app do?")
    st.write(
        """
        This app estimates the **market value of a house** from five simple details:
        its **area**, number of **bedrooms** and **bathrooms**, its **age**, and a
        **location score** (1–10). A **Linear Regression** model was trained on
        1,000 past house records to learn how these details relate to the price.
        """
    )

    # Three quick facts shown as metric cards.
    c1, c2, c3 = st.columns(3)
    c1.metric("Houses in dataset", f"{houses.shape[0]:,}")
    c2.metric("Input features", len(INPUT_COLS))
    c3.metric("Algorithm", "Linear Regression")

    st.info("Use the tabs above: explore the data, view the charts, then try a prediction!")


# ============================================================
# TAB 2 — EXPLORE DATA
# ============================================================
with tab_data:
    st.subheader("A peek at the raw data")
    st.dataframe(houses.head(10), use_container_width=True)

    st.write(f"**Size:** {houses.shape[0]} rows × {houses.shape[1]} columns")

    st.subheader("Summary statistics")
    st.dataframe(houses.describe(), use_container_width=True)


# ============================================================
# TAB 3 — CHARTS
# ============================================================
with tab_charts:
    left, right = st.columns(2)

    # Chart 1: how the prices are spread out
    with left:
        st.subheader("Price distribution")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.histplot(houses["price"], kde=True, ax=ax1, color=ACCENT)
        ax1.set_xlabel("Price"); ax1.set_ylabel("Count")
        st.pyplot(fig1)

    # Chart 2: average price for each bedroom count
    with right:
        st.subheader("Average price by bedrooms")
        avg = houses.groupby("bedrooms")["price"].mean()
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.bar(avg.index, avg.values, color=ACCENT2)
        ax2.set_xlabel("Bedrooms"); ax2.set_ylabel("Average price")
        st.pyplot(fig2)

    left2, right2 = st.columns(2)

    # Chart 3: relationship between every pair of columns
    with left2:
        st.subheader("Correlation heatmap")
        fig3, ax3 = plt.subplots(figsize=(6, 4.6))
        sns.heatmap(houses.corr(), annot=True, fmt=".2f", cmap="magma", ax=ax3)
        st.pyplot(fig3)

    # Chart 4: bigger houses cost more — a clear straight-line trend
    with right2:
        st.subheader("Area vs price")
        fig4, ax4 = plt.subplots(figsize=(6, 4.6))
        ax4.scatter(houses["area"], houses["price"], s=12, alpha=0.55, color=ACCENT2)
        ax4.set_xlabel("Area (sq. ft)"); ax4.set_ylabel("Price")
        st.pyplot(fig4)


# ============================================================
# TAB 4 — ESTIMATE PRICE
# ============================================================
with tab_predict:
    st.subheader("Enter the house details")

    # A form groups the inputs so the app only reruns on submit.
    with st.form("estimate_form"):
        colA, colB = st.columns(2)

        with colA:
            area = st.number_input("Area (square feet)", 300, 6000, 2800, step=50)
            bedrooms = st.select_slider("Bedrooms", options=[1, 2, 3, 4, 5], value=3)
            bathrooms = st.select_slider("Bathrooms", options=[1, 2, 3, 4], value=2)

        with colB:
            age = st.slider("House age (years)", 0, 30, 12)
            location_score = st.slider("Location score (1 = poor, 10 = prime)", 1, 10, 6)

        submitted = st.form_submit_button("💰 Estimate Value", use_container_width=True)

    if submitted:
        # Build a one-row table with the same columns the model learned from.
        details = pd.DataFrame(
            [[area, bedrooms, bathrooms, age, location_score]],
            columns=INPUT_COLS,
        )

        # Ask the model for its estimate (never show a negative price).
        value = max(0, reg.predict(details)[0])

        st.metric("Estimated market value in $", f"{value:,.2f}")
        st.caption("Estimate produced by a simple Linear Regression model — for learning purposes only.")
        st.balloons()
