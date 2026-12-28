
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import kagglehub
import os

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Page Configuration

st.set_page_config(
    page_title="Unemployment Analysis",
    page_icon="📊",
    layout="wide"
)

# Load Dataset

@st.cache_data
def load_data():

    path = kagglehub.dataset_download(
        "gokulrajkmv/unemployment-in-india"
    )

    df = pd.read_csv(
        os.path.join(path, "Unemployment in India.csv")
    )

    df2 = pd.read_csv(
        os.path.join(path, "Unemployment_Rate_upto_11_2020.csv")
    )

    return df, df2


df, df2 = load_data()

# Data Cleaning

def clean_data(data):

    data = data.copy()
    data.columns = data.columns.str.strip()

    # Handle duplicate column names
    if list(data.columns).count("Region") > 1:
        columns = list(data.columns)
        positions = [
            i for i, col in enumerate(columns)
            if col == "Region"
        ]
        columns[positions[1]] = "Zone"
        data.columns = columns

    data = data.dropna(how="all")
    data = data.drop_duplicates().reset_index(drop=True)

    data = data.rename(columns={
        "Estimated Unemployment Rate (%)": "Unemployment_Rate",
        "Estimated Employed": "Employed",
        "Estimated Labour Participation Rate (%)":
            "Labour_Participation_Rate"
    })

    data["Date"] = pd.to_datetime(
        data["Date"].astype(str).str.strip(),
        dayfirst=True,
        errors="coerce"
    )

    data = data.dropna(
        subset=["Region", "Date", "Unemployment_Rate"]
    )

    data["Year"] = data["Date"].dt.year
    data["Month"] = data["Date"].dt.month
    data["Month_Name"] = data["Date"].dt.month_name()

    return data


df = clean_data(df)
df2 = clean_data(df2)

# Machine Learning Models

@st.cache_resource
def train_models(data):

    ml_df = data.copy().sort_values("Date")

    ml_df["Category"] = pd.cut(
        ml_df["Unemployment_Rate"],
        bins=[-np.inf, 5, 10, np.inf],
        labels=["Low", "Medium", "High"]
    )

    X = pd.get_dummies(
        ml_df[["Region", "Year", "Month"]],
        dtype=int
    )

    y_reg = ml_df["Unemployment_Rate"]
    y_clf = ml_df["Category"]

    dates = ml_df["Date"].unique()
    split = dates[int(len(dates) * 0.8)]

    train = ml_df["Date"] < split
    test = ml_df["Date"] >= split

    X_train, X_test = X[train], X[test]

    y_reg_train, y_reg_test = y_reg[train], y_reg[test]
    y_clf_train, y_clf_test = y_clf[train], y_clf[test]

    lr = LinearRegression()
    lr.fit(X_train, y_reg_train)

    rf = RandomForestClassifier(random_state=42)
    rf.fit(X_train, y_clf_train)

    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_clf_train)

    lr_pred = lr.predict(X_test)
    rf_pred = rf.predict(X_test)
    dt_pred = dt.predict(X_test)

    return (
        lr, rf, dt,
        X_train, y_reg_test, y_clf_test,
        lr_pred, rf_pred, dt_pred
    )


(
    lr, rf, dt,
    X_train, y_reg_test, y_clf_test,
    lr_pred, rf_pred, dt_pred
) = train_models(df2)

# Analysis Variables

state_rate = df.groupby("Region")["Unemployment_Rate"].mean()

monthly_rate = df.groupby("Date")["Unemployment_Rate"].mean()

seasonal_rate = df.groupby("Month")["Unemployment_Rate"].mean()

before_covid = df[df["Date"] < "2020-03-01"]
during_covid = df[df["Date"] >= "2020-03-01"]

covid_impact = pd.Series({
    "Before COVID": before_covid["Unemployment_Rate"].mean(),
    "During COVID": during_covid["Unemployment_Rate"].mean()
})

rf_accuracy = accuracy_score(y_clf_test, rf_pred)
dt_accuracy = accuracy_score(y_clf_test, dt_pred)

# Sidebar

st.sidebar.title("📊 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard Overview",
        "Dataset Overview",
        "Unemployment Analysis",
        "COVID-19 Impact",
        "Machine Learning Models",
        "Dynamic Prediction",
        "Policy Insights"
    ]
)

st.sidebar.divider()
st.sidebar.write("CodeAlpha Data Science Internship")
st.sidebar.write("Developed by Sourabh Singh Rajput")

# Dashboard Overview

if page == "Dashboard Overview":

    st.title("📊 Unemployment Analysis in India")

    st.write(
        "Analysis of unemployment trends, COVID-19 impact "
        "and machine learning predictions."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Average Unemployment",
        f"{df['Unemployment_Rate'].mean():.2f}%"
    )

    col2.metric("Total States / Regions", df["Region"].nunique())

    col3.metric(
        "Highest Average",
        f"{state_rate.max():.2f}%"
    )

    col4.metric(
        "Lowest Average",
        f"{state_rate.min():.2f}%"
    )

    st.subheader("Monthly Unemployment Trend")

    st.line_chart(monthly_rate)

    st.subheader("Top 5 Unemployment States")

    st.bar_chart(state_rate.nlargest(5))

    st.caption("Rates represent unweighted dataset averages.")

# Dataset Overview

elif page == "Dataset Overview":

    st.title("📁 Dataset Overview")

    dataset = st.selectbox(
        "Select Dataset",
        ["Unemployment in India", "Unemployment Rate 2020"]
    )

    data = df if dataset == "Unemployment in India" else df2

    col1, col2 = st.columns(2)

    col1.metric("Total Rows", data.shape[0])
    col2.metric("Total Columns", data.shape[1])

    st.subheader("Dataset")

    st.dataframe(data, width="stretch")

    st.subheader("Statistical Summary")

    st.dataframe(data.describe(), width="stretch")

    st.subheader("Missing Values")

    st.dataframe(
        data.isnull().sum().rename("Missing Values")
    )

# Unemployment Analysis

elif page == "Unemployment Analysis":

    st.title("📈 Unemployment Analysis")

    st.subheader("State-wise Unemployment Rate")

    fig, ax = plt.subplots(figsize=(10, 9))

    state_rate.sort_values().plot(
        kind="barh",
        color="royalblue",
        ax=ax
    )

    ax.set_xlabel("Unemployment Rate (%)")
    ax.set_ylabel("State")

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Monthly Unemployment Trends")

    st.line_chart(monthly_rate)

    st.subheader("Month-of-Year Patterns")

    st.line_chart(seasonal_rate)

    st.caption(
        "Limited historical data cannot establish "
        "recurring seasonal trends."
    )

    st.subheader("Individual State Analysis")

    region = st.selectbox(
        "Select State",
        sorted(df["Region"].unique())
    )

    state_data = df[df["Region"] == region]

    st.metric(
        "Average Unemployment Rate",
        f"{state_data['Unemployment_Rate'].mean():.2f}%"
    )

    st.line_chart(
        state_data.groupby("Date")["Unemployment_Rate"].mean()
    )

# COVID-19 Impact

elif page == "COVID-19 Impact":

    st.title("🦠 COVID-19 Impact Analysis")

    change = (
        covid_impact["During COVID"]
        - covid_impact["Before COVID"]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Before COVID",
        f"{covid_impact['Before COVID']:.2f}%"
    )

    col2.metric(
        "During COVID",
        f"{covid_impact['During COVID']:.2f}%"
    )

    col3.metric(
        "Increase",
        f"{change:.2f} pp"
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    covid_impact.plot(
        kind="bar",
        color=["green", "red"],
        ax=ax,
        rot=0
    )

    ax.set_ylabel("Unemployment Rate (%)")

    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "Unemployment increased substantially during "
        "the observed COVID-19 period."
    )

    st.caption(
        "March 2020 is used as the comparison cutoff. "
        "This comparison shows association, not causation."
    )

# Machine Learning Models

elif page == "Machine Learning Models":

    st.title("🤖 Machine Learning Models")

    model = st.selectbox(
        "Select Model",
        [
            "Linear Regression",
            "Random Forest Classifier",
            "Decision Tree Classifier",
            "Model Comparison"
        ]
    )

    if model == "Linear Regression":

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "MAE",
            f"{mean_absolute_error(y_reg_test, lr_pred):.2f}"
        )

        col2.metric(
            "RMSE",
            f"{np.sqrt(mean_squared_error(y_reg_test, lr_pred)):.2f}"
        )

        col3.metric(
            "R² Score",
            f"{r2_score(y_reg_test, lr_pred):.2f}"
        )

        result = pd.DataFrame({
            "Actual": y_reg_test.values,
            "Predicted": lr_pred
        })

        st.dataframe(result, width="stretch")

        st.line_chart(result)

        st.warning(
            "A negative R² indicates poor predictive performance."
        )

    elif model in [
        "Random Forest Classifier",
        "Decision Tree Classifier"
    ]:

        pred = (
            rf_pred if model == "Random Forest Classifier"
            else dt_pred
        )

        accuracy = accuracy_score(y_clf_test, pred)

        st.metric("Accuracy", f"{accuracy * 100:.2f}%")

        result = pd.DataFrame({
            "Actual": y_clf_test.values,
            "Predicted": pred
        })

        st.dataframe(result, width="stretch")

        counts = result.apply(
            pd.Series.value_counts
        ).reindex(
            ["Low", "Medium", "High"]
        ).fillna(0)

        st.bar_chart(counts)

    else:

        comparison = pd.DataFrame({
            "Model": ["Random Forest", "Decision Tree"],
            "Accuracy (%)": [
                rf_accuracy * 100,
                dt_accuracy * 100
            ]
        })

        st.dataframe(comparison, width="stretch")

        st.bar_chart(comparison.set_index("Model"))

        st.caption(
            "Linear Regression uses regression metrics, "
            "not classification accuracy."
        )

# Dynamic Prediction

elif page == "Dynamic Prediction":

    st.title("🔮 Dynamic Unemployment Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:

        region = st.selectbox(
            "Select State",
            sorted(df2["Region"].unique())
        )

    with col2:

        year = st.selectbox(
            "Select Year",
            sorted(df2["Year"].unique())
        )

    with col3:

        month = st.slider("Select Month", 1, 12, 8)

    if st.button("Predict Unemployment", type="primary"):

        input_data = pd.DataFrame({
            "Region": [region],
            "Year": [year],
            "Month": [month]
        })

        input_data = pd.get_dummies(
            input_data,
            dtype=int
        )

        input_data = input_data.reindex(
            columns=X_train.columns,
            fill_value=0
        )

        lr_result = lr.predict(input_data)[0]
        rf_result = rf.predict(input_data)[0]
        dt_result = dt.predict(input_data)[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Linear Regression",
            f"{lr_result:.2f}%"
        )

        col2.metric("Random Forest", str(rf_result))
        col3.metric("Decision Tree", str(dt_result))

        st.info(
            "Low: up to 5% | Medium: above 5% to 10% | "
            "High: above 10%"
        )

        st.warning(
            "These are experimental predictions based on "
            "limited historical data, not official forecasts."
        )

# Policy Insights

elif page == "Policy Insights":

    st.title("💡 Economic and Social Policy Insights")

    st.subheader("Key Findings")

    st.write(
        f"- Average unemployment: "
        f"{df['Unemployment_Rate'].mean():.2f}%"
    )

    st.write(
        f"- Highest unemployment: "
        f"{state_rate.idxmax()} ({state_rate.max():.2f}%)"
    )

    st.write(
        f"- Lowest unemployment: "
        f"{state_rate.idxmin()} ({state_rate.min():.2f}%)"
    )

    st.write(
        f"- COVID period increase: "
        f"{covid_impact.iloc[1] - covid_impact.iloc[0]:.2f} "
        "percentage points."
    )

    st.subheader("Policy Recommendations")

    st.markdown("""
    - Generate employment in high-unemployment states.
    - Promote skill development and vocational training.
    - Support small and medium-sized businesses.
    - Improve rural and urban employment opportunities.
    - Strengthen social security during economic crises.
    - Encourage data-driven employment policy planning.
    """)

    st.subheader("Conclusion")

    st.write(
        "Unemployment analysis can help identify regional "
        "disparities and economic challenges. Machine learning "
        "provides experimental insights, but reliable forecasts "
        "require more historical data."
    )

    st.caption(
        "The dataset covers a limited historical period. "
        "Results are not official population-weighted estimates."
    )

# Footer

st.divider()

st.caption(
    "CodeAlpha | Unemployment Analysis with Python | "
    "Sourabh Singh Rajput"
)
