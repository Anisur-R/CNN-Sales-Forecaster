# CNN Sales Forecaster & Deal Size Classifier

An intelligent sales forecasting system built with **Deep Learning (1D-CNN)** to classify business deals based on various sales factors. This project features a high-accuracy neural network model and an interactive Graphical User Interface (GUI).

### 🚀 Key Features
- **Deep Learning Architecture:** Utilizes a 1D Convolutional Neural Network (CNN) for tabular data classification.
- **High Accuracy:** Achieved a test accuracy of **97.16%** on sales data.
- **Interactive GUI:** Built with `Tkinter`, allowing users to input sales factors and get real-time predictions.
- **Data Preprocessing:** Implements automated data cleaning, label encoding, and feature scaling.

### 🛠️ Tech Stack
- **Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (StandardScaler, LabelEncoder)
- **GUI:** Tkinter

### 📊 Dataset Attributes
The model predicts the `DEALSIZE` (Small, Medium, Large) based on:
- Order Number
- Quantity Ordered
- Price Each
- Order Line Number
- Total Sales

