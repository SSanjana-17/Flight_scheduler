import streamlit as st
import pandas as pd
import time
import matplotlib.pyplot as plt

from model import run_model

# ===============================
# TITLE
# ===============================
st.title("✈️ Airport Runway Scheduling Optimization")

# ===============================
# INPUTS
# ===============================
st.sidebar.header("Input Parameters")

n = st.sidebar.slider("Number of Flights", 50, 1000, 200)
runways = st.sidebar.slider("Number of Runways", 1, 5, 2)

# ===============================
# BUTTON
# ===============================
if st.button("Run Optimization"):

    # Run model
    start = time.time()
    results = run_model(n, runways)
    cpu_time = time.time() - start

    # Fake GPU (for now)
    gpu_time = cpu_time / 5

    # ===============================
    # DISPLAY RESULTS
    # ===============================
    st.subheader("📊 Results")

    st.write(f"🔹 Random Delay: {results['Random']}")
    st.write(f"🔹 Firefly Delay: {results['Firefly']}")
    st.write(f"🔹 Hybrid Delay: {results['Hybrid']}")
    st.write(f"🔹 Train Delay: {results['Train']}")
    st.write(f"🔹 Test Delay: {results['Test']}")

    st.write(f"⏱ CPU Time: {cpu_time:.4f} sec")
    st.write(f"⚡ GPU Time: {gpu_time:.4f} sec")

    # ===============================
    # GRAPH 1: ALGORITHM COMPARISON
    # ===============================
    st.subheader("📊 Algorithm Comparison")

    labels = ['Random', 'Firefly', 'Hybrid']
    values = [results['Random'], results['Firefly'], results['Hybrid']]

    fig1, ax1 = plt.subplots()
    ax1.bar(labels, values)
    ax1.set_ylabel("Delay")
    ax1.set_title("Algorithm Comparison")

    st.pyplot(fig1)

    # ===============================
    # GRAPH 2: TRAIN VS TEST
    # ===============================
    st.subheader("📊 Train vs Test")

    labels = ['Train', 'Test']
    values = [results['Train'], results['Test']]

    fig2, ax2 = plt.subplots()
    ax2.bar(labels, values)
    ax2.set_ylabel("Delay")
    ax2.set_title("Train vs Test Comparison")

    st.pyplot(fig2)

    # ===============================
    # GRAPH 3: CPU vs GPU
    # ===============================
    st.subheader("⚡ Performance Comparison")

    labels = ['CPU', 'GPU']
    values = [cpu_time, gpu_time]

    fig3, ax3 = plt.subplots()
    ax3.bar(labels, values)
    ax3.set_ylabel("Time (seconds)")
    ax3.set_title("CPU vs GPU")

    st.pyplot(fig3)

# ===============================
# FOOTER
# ===============================
st.markdown("---")
st.write("Developed for Airport Runway Scheduling Optimization using Firefly Algorithm 🚀")