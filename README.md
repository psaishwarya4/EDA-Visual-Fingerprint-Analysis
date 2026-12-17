## Visual Fingerprint Analysis of Everyday Objects Using Image Processing and EDA

## 1. Project Overview

This project focuses on analysing everyday objects using Image Processing, Exploratory Data Analysis (EDA), statistical techniques, and Machine Learning.

The aim is to identify and study the visual characteristics of different objects based on their colour, texture, edges, and shape.

This is a Machine Learning-based project that uses a Random Forest Classifier to classify everyday objects.

## 2. Dataset Information

The dataset contains 12,935 images belonging to five categories:

- Mobile
- Book
- Bottle
- Cup
- Bag

Image dimensions: 300 × 300 pixels.

## 3. Technologies Used

- Python
- Jupyter Notebook
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## 4. Project Methodology

The project follows these steps:

1. Dataset Collection
2. Image Preprocessing
3. Feature Extraction
4. Exploratory Data Analysis
5. Statistical Analysis
6. Principal Component Analysis (PCA)
7. Random Forest Classification
8. Model Evaluation

## 5. Visual Features Extracted

The following features were analysed:

- Average Red, Green, and Blue values
- Mean Grayscale
- Standard Deviation of Grayscale
- Edge Density
- Contour Area
- Laplacian Variance

## 6. Exploratory Data Analysis

EDA was performed to understand the visual characteristics of the five object categories.

Different visualizations were created, including:

- Category Distribution
- RGB Distribution
- Feature Correlation Heatmap
- Edge Density Analysis
- Texture Analysis
- Contour Area Analysis
- PCA Visualization

## 7. Machine Learning Model

A Random Forest Classifier was used to classify the objects based on their extracted visual features.

Model tuning was performed to improve classification performance.

### Final Model Results
## Image Prediction

The project includes an image prediction program using the trained Random Forest classifier.

- Accepts an input image.
- Extracts visual features.
- Predicts the object category.
- Displays model scores for all five categories.

Supported categories:
1. Mobile
2. Book
3. Bottle
4. Cup
5. Bag

Prediction script: `src/predict_image.py`

- Number of Images: 12,935
- Number of Categories: 5
- Final Model Accuracy: 58.29%
- Macro F1-Score: 58.01%
- Weighted F1-Score: 58.02%
- PCA Explained Variance: 80.44%

## 8. Project Files

This repository contains:

- Jupyter Notebook
- EDA Graphs and Visualizations
- Extracted Feature CSV Files
- Statistical Analysis Results
- PCA Results
- Random Forest Evaluation Results
- Model Parameters
- Image Prediction Python Script

## 9. Important Notes

- The original dataset is not included in this repository.
- The trained Random Forest model file is not uploaded because it exceeds GitHub's browser upload size limit.
- The prediction script requires the trained model file to run.

## 10. Conclusion

This project demonstrates how Image Processing, EDA, statistical analysis, and Machine Learning can be combined to study and classify everyday objects.

It provides practical experience in analysing image datasets, extracting visual features, understanding patterns, and applying Machine Learning techniques.

---

**Project Domain:** Artificial Intelligence and Machine Learning

**Developed by:** PS Aishwarya
