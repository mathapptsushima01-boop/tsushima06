import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.title("散布図・相関係数・回帰直線アプリ（CSV版）")

uploaded_file = st.file_uploader("CSVファイルをアップロードしてください", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.write("データ（先頭5行）")
    st.write(df.head())

    # 数値列のみ選択
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    x_col = st.selectbox("X軸に使う列", numeric_cols)
    y_col = st.selectbox("Y軸に使う列", numeric_cols)

    x = df[x_col]
    y = df[y_col]

    # 相関係数
    corr = np.corrcoef(x, y)[0, 1]

    # 回帰直線（最小二乗法）
    a, b = np.polyfit(x, y, 1)  # y = ax + b

    st.subheader("結果")
    st.write(f"**相関係数 r = {corr:.3f}**")
    st.write(f"**回帰直線： y = {a:.3f} x + {b:.3f}**")

    # 散布図＋回帰直線
    fig, ax = plt.subplots()
    ax.scatter(x, y, color="blue", label="データ点")
    ax.plot(x, a*x + b, color="red", label="回帰直線")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.legend()
    st.pyplot(fig)
