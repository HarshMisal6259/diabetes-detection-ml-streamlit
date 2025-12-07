import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report


# ---------------------------------------------
# Title
st.title("Diabetes Data Analysis & KNN Classifier")
st.write("An interactive Streamlit app for data exploration and model building.")

# ---------------------------------------------
# Upload dataset
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.write(data.head())

    # ---------------------------------------------
    # Basic Info
    st.subheader("Data Info")
    st.write("Shape of data:", data.shape)
    st.write("Summary statistics:")
    st.write(data.describe())
    st.write("Null values per column:")
    st.write(data.isna().sum())
    st.write("Duplicate rows:", data.duplicated().sum())

    # ---------------------------------------------
    # Visualizations
    st.subheader("Visualizations")

    # Outcome count
    st.write("### Outcome Distribution")
    fig1 = plt.figure(figsize=(8,5))
    sns.countplot(x='Outcome', data=data)
    st.pyplot(fig1)

    # Boxplots
    st.write("### Outlier Observation (Boxplots)")
    fig2 = plt.figure(figsize=(12,12))
    for i,col in enumerate(['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']):
        plt.subplot(3,3, i+1)
        sns.boxplot(x=col, data=data)
    st.pyplot(fig2)

    # Pairplot
    st.write("### Pairplot by Outcome")
    fig3 = sns.pairplot(data, hue="Outcome")
    st.pyplot(fig3)

    # Histograms
    st.write("### Feature Distributions")
    fig4 = plt.figure(figsize=(12,12))
    for i,col in enumerate(['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']):
        plt.subplot(3,3, i+1)
        sns.histplot(x=col, data=data, kde=True)
    st.pyplot(fig4)

    # Correlation heatmap
    st.write("### Correlation Heatmap")
    fig5 = plt.figure(figsize=(12,12))
    sns.heatmap(data.corr(), vmin=-1.0, center=0, cmap="RdBu_r", annot=True)
    st.pyplot(fig5)

    # ---------------------------------------------
    # Model Training
    st.subheader("KNN Model Training")

    # Scaling
    sc_X = StandardScaler()
    X = pd.DataFrame(sc_X.fit_transform(data.drop(["Outcome"], axis=1)))
    y = data['Outcome']

    # Train-test split
    test_size = st.slider("Select test size (%)", 10, 50, 30, step=5) / 100
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=0)

    # Choose K
    k_val = st.slider("Select number of neighbors (k)", 1, 20, 13)

    # Train model
    knn = KNeighborsClassifier(k_val)
    knn.fit(X_train, y_train)

    train_score = knn.score(X_train, y_train)
    test_score = knn.score(X_test, y_test)

    st.write(f"**Train Accuracy:** {train_score*100:.2f}%")
    st.write(f"**Test Accuracy:** {test_score*100:.2f}%")

    # Accuracy vs K plot
    test_scores = []
    train_scores = []
    for i in range(1, 15):
        knn_temp = KNeighborsClassifier(i)
        knn_temp.fit(X_train, y_train)
        train_scores.append(knn_temp.score(X_train, y_train))
        test_scores.append(knn_temp.score(X_test, y_test))

    fig6 = plt.figure(figsize=(10,5))
    sns.lineplot(x=range(1,15), y=train_scores, marker="*", label="Train Scores")
    sns.lineplot(x=range(1,15), y=test_scores, marker="o", label="Test Scores")
    plt.legend()
    st.pyplot(fig6)

    # Confusion matrix
    st.subheader("Confusion Matrix")
    y_pred = knn.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    st.write(cm)

    # Classification report
    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, output_dict=True)
    st.write(pd.DataFrame(report).transpose())
else:
    st.info("👆 Upload a `diabetes.csv` file to begin.")
