import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="Data & Probability Analyzer", layout="wide")

st.title("📊 Data + Probability Analyzer")

# ===================== FILE UPLOAD =====================
uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])

# 🚨 ALL CODE MUST BE INSIDE THIS BLOCK
if uploaded_file is not None:

    # ===================== READ FILE =====================
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        # Fix datatype issues
        df = df.convert_dtypes()

        st.success("✅ File uploaded successfully!")

    except Exception as e:
        st.error(f"Error loading file: {e}")
        st.stop()

    # ===================== PREVIEW =====================
    st.subheader("📄 Dataset Preview")
    st.dataframe(df.head())

    # ===================== INFO =====================
    st.subheader("📊 Dataset Info")
    st.write("Rows:", df.shape[0])
    st.write("Columns:", df.shape[1])

    st.subheader("🔍 Data Types")
    st.write(df.dtypes)

    st.subheader("⚠️ Missing Values")
    st.write(df.isnull().sum())

    # ===================== HANDLE MISSING =====================
    st.subheader("🛠 Handle Missing Values")

    option = st.selectbox(
        "Choose method",
        ["None", "Drop", "Fill Mean", "Fill Median", "Fill Mode"]
    )

    if option == "Drop":
        df = df.dropna()

    elif option == "Fill Mean":
        df = df.fillna(df.select_dtypes(include=np.number).mean())

    elif option == "Fill Median":
        df = df.fillna(df.select_dtypes(include=np.number).median())

    elif option == "Fill Mode":
        df = df.fillna(df.mode().iloc[0])

    # ===================== COLUMN SELECTION =====================
    st.subheader("🎯 Select Columns for Analysis")
    columns = st.multiselect("Select columns", df.columns)

    if columns:
        selected_df = df[columns]

        st.subheader("📈 Statistics")
        st.write(selected_df.describe(include='all'))

    # ===================== VISUALIZATION =====================
    st.subheader("📊 Visualization")

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    if numeric_cols:
        col = st.selectbox("Select numeric column", numeric_cols)
        chart_type = st.selectbox("Chart Type", ["Histogram", "Boxplot"])

        if chart_type == "Histogram":
            fig, ax = plt.subplots()
            ax.hist(df[col].dropna())
            st.pyplot(fig)

        elif chart_type == "Boxplot":
            fig, ax = plt.subplots()
            ax.boxplot(df[col].dropna())
            st.pyplot(fig)
    else:
        st.warning("No numeric columns for visualization")

    # ===================== PROBABILITY =====================
    st.subheader("🎲 Probability Calculator")

    if numeric_cols:
        col_prob = st.selectbox("Select numeric column for probability", numeric_cols)
        value = st.number_input("Enter value")
        condition = st.selectbox("Condition", [">", "<", "=="])

        if st.button("Calculate Probability"):
            data = df[col_prob].dropna()

            if condition == ">":
                prob = (data > value).mean()
            elif condition == "<":
                prob = (data < value).mean()
            else:
                prob = (data == value).mean()

            st.success(f"Probability = {prob:.4f}")
    else:
        st.warning("No numeric columns for probability")

    # ===================== SIMULATION =====================
    st.subheader("🎯 Simulation")

    sim_type = st.selectbox("Choose Simulation", ["Coin Toss", "Dice Roll"])
    n = st.slider("Number of Trials", 10, 1000, 100)

    if st.button("Run Simulation"):

        if sim_type == "Coin Toss":
            results = np.random.choice(["H", "T"], size=n)
        else:
            results = np.random.randint(1, 7, size=n)

        values, counts = np.unique(results, return_counts=True)

        st.write("Results:", dict(zip(values, counts)))

        fig, ax = plt.subplots()
        ax.bar(values, counts)
        st.pyplot(fig)

else:
    st.info("👆 Please upload a file to start")