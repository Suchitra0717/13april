import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import sympy as sp

st.set_page_config(page_title="ML Visualizer", layout="wide")

st.title("📊 ML Foundations Visualizer")

# Sidebar menu
menu = st.sidebar.selectbox("Select Module", [
    "Vector Similarity",
    "Function & Derivative",
    "Gradient Descent"
])

# ===============================
# 🔹 MODULE 1: VECTOR SIMILARITY
# ===============================
if menu == "Vector Similarity":

    st.header("🔹 Vector Similarity")

    v1 = st.text_input("Enter Vector 1 (comma separated)", "1,2")
    v2 = st.text_input("Enter Vector 2 (comma separated)", "3,4")

    try:
        v1 = np.array([float(x) for x in v1.split(",")])
        v2 = np.array([float(x) for x in v2.split(",")])

        dot = np.dot(v1, v2)
        mag1 = np.linalg.norm(v1)
        mag2 = np.linalg.norm(v2)

        cosine = dot / (mag1 * mag2)
        euclidean = np.linalg.norm(v1 - v2)

        st.write(f"**Dot Product:** {dot}")
        st.write(f"**Cosine Similarity:** {cosine:.3f}")
        st.write(f"**Euclidean Distance:** {euclidean:.3f}")

        # Plot vectors
        fig, ax = plt.subplots()
        ax.quiver(0, 0, v1[0], v1[1], angles='xy', scale_units='xy', scale=1)
        ax.quiver(0, 0, v2[0], v2[1], angles='xy', scale_units='xy', scale=1)
        ax.set_xlim(-10, 10)
        ax.set_ylim(-10, 10)
        ax.grid()

        st.pyplot(fig)

    except:
        st.error("Enter valid vectors!")

# ========================================
# 🔹 MODULE 2: FUNCTION & DERIVATIVE
# ========================================
elif menu == "Function & Derivative":

    st.header("🔹 Function & Derivative Visualizer")

    x = sp.symbols('x')
    func_input = st.text_input("Enter function (e.g. x**2 + 3*x)", "x**2")

    try:
        func = sp.sympify(func_input)
        derivative = sp.diff(func, x)

        st.write(f"**Function:** {func}")
        st.write(f"**Derivative:** {derivative}")

        f = sp.lambdify(x, func, "numpy")
        df = sp.lambdify(x, derivative, "numpy")

        x_vals = np.linspace(-10, 10, 100)
        y_vals = f(x_vals)
        dy_vals = df(x_vals)

        fig, ax = plt.subplots()
        ax.plot(x_vals, y_vals, label="Function")
        ax.plot(x_vals, dy_vals, label="Derivative")
        ax.legend()
        ax.grid()

        st.pyplot(fig)

    except:
        st.error("Invalid function input!")

# =====================================
# 🔹 MODULE 3: GRADIENT DESCENT
# =====================================
elif menu == "Gradient Descent":

    st.header("🔹 Gradient Descent Simulation")

    lr = st.slider("Learning Rate", 0.001, 1.0, 0.1)
    epochs = st.slider("Iterations", 10, 200, 50)
    start = st.number_input("Starting Point", value=5.0)

    # Function: f(x) = x^2
    def f(x):
        return x**2

    def df(x):
        return 2*x

    x = start
    x_history = []
    y_history = []

    for i in range(epochs):
        grad = df(x)
        x = x - lr * grad

        x_history.append(x)
        y_history.append(f(x))

    st.write(f"**Final Value of x:** {x:.4f}")

    # Plot
    x_vals = np.linspace(-10, 10, 100)
    y_vals = f(x_vals)

    fig, ax = plt.subplots()
    ax.plot(x_vals, y_vals, label="f(x)=x^2")
    ax.scatter(x_history, y_history)
    ax.plot(x_history, y_history)
    ax.legend()
    ax.grid()

    st.pyplot(fig)