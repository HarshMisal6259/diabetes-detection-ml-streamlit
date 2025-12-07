# Diabetes Disease Detection – Data Analysis & KNN Classifier (Streamlit App)

This project is a **Machine Learning + Data Analysis web app** built with **Streamlit**.  
It allows users to:

- Upload a **diabetes dataset (CSV)**
- Explore the data (shape, summary, null values, duplicates)
- Visualize distributions, outliers, and correlations
- Train a **K-Nearest Neighbors (KNN)** classifier
- View model accuracy, confusion matrix, and classification report

The app is built around the popular **Pima Indians Diabetes Dataset** and is ideal for learning and demonstrating an end-to-end ML workflow – from EDA to model training and evaluation. :contentReference[oaicite:0]{index=0}

---

## ✨ Features

- 📂 **CSV File Uploader** – Upload any compatible diabetes dataset
- 📊 **Dataset Preview** – Head, shape, describe, null-value summary, duplicate check
- 📈 **Visualizations**
  - Outcome (0/1) count plot
  - Boxplots for all numerical features (outlier detection)
  - Histograms with KDE for feature distributions
  - Pairplot colored by Outcome
  - Correlation heatmap
- 🤖 **KNN Classification**
  - Standardization using `StandardScaler`
  - Train–test split with adjustable test size (slider)
  - Adjustable number of neighbors `k` (slider)
  - Train & test accuracy displayed
  - Accuracy vs `k` plot
  - Confusion matrix
  - Full classification report (precision, recall, F1-score)

---

## 🧠 Tech Stack

- **Language:** Python  
- **Framework:** Streamlit  
- **Libraries:**
  - `pandas`, `numpy`
  - `matplotlib`, `seaborn`
  - `scikit-learn` (StandardScaler, train_test_split, KNeighborsClassifier, metrics)

---

## 📁 Project Structure

```bash
diabetes-detection-ml-streamlit/
├── app.py                          # Main Streamlit app :contentReference[oaicite:1]{index=1}
├── diabetes.csv                    # Dataset (Pima Indians Diabetes dataset)
├── Diabetese.ipynb                 # Jupyter Notebook (EDA & model building)
├── Report.docx                     # Project report (editable)
├── diabetese disease detection Project Report.pdf  # Final report
├── itr presentation.pptx           # Project presentation
├── 1.png ... 9.png                 # Screenshots for documentation
└── README.md                       # Project documentation (this file)
