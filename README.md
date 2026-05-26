# Public Sentiment Analysis of KPU Performance Using Multi-Source Datasets, Machine Learning, and SHAP-LIME

## 📌 1. Project Overview
This project was developed during my tenure as a **Research Assistant** at Institut Teknologi PLN. The study explores and quantifies massive public sentiment and opinions regarding the performance of Indonesia's Election Commission (KPU) during the 2024 Election cycle.

The primary goal of this project is to construct an end-to-end NLP pipeline capable of absorbing cross-domain multi-source text data, performing automated sentiment classification, and mapping public perception into 4 critical dimensions of public governance: Trust, Transparency, Performance, and Accountability.

## ⚙️ 2. Pipeline Architecture & Data Engineering
The project implements a strict data engineering workflow to handle varying textual characteristics across multiple platforms:

1. **Multi-Source Data Discovery:** Integrating two distinct raw data domains: **Dataset X (Twitter)** consisting of 2,000 rows (characterized by short, informal text) and **Dataset News Portal** containing 1,224 rows (characterized by long, formal articles). After deduplicating retweets and syndicated news articles, a clean corpus of **2,222 documents** was established.

2. **Advanced Text Preprocessing:** Applying an intensive NLP pipeline consisting of HTML/link cleaning, case folding, tokenization, extensive colloquial/slang normalization, Indonesian stopword removal, and text stemming.

3. **Feature Selection (Chi-Square):** Text features were initially vectorized into a 1,000 max-feature TF-IDF matrix. This matrix was then optimized using a **Chi-Square ($\chi^2$)** statistical test to filter out redundant terms and retain features with the strongest dependent correlation to the sentiment labels.

4. **Handling Class Imbalance (SMOTE):** Due to a heavy skew towards positive sentiment (Positive: 1,635, Negative: 456, Neutral: 131), the **SMOTE (Synthetic Minority Oversampling Technique)** algorithm was deployed. SMOTE synthesized minority class examples through localized feature space interpolation, balancing the dataset perfectly at **1,635 samples per class** (Total: 4,905 rows).

## 📊 3. Benchmarking & Classification Results
The classification experiments evaluated 4 machine learning algorithms: **Support Vector Machine (SVM), Logistic Regression (LR), Random Forest (RF), and Decision Tree (DT)** across 3 data splitting scenarios.

### Key Research Findings:
* **Impact of Data Characteristics:** On the independent Twitter dataset, which features short and concise sentences, linear models excelled, with **Logistic Regression** reaching a top accuracy of **91.32%**

* **Superiority of Ensemble Models:** On the multi-source cross-domain Gabungan dataset, the **Random Forest** architecture achieved the peak performance on an 80:20 split, recording an **Accuracy of 93.48%** and a superb **AUC Score of 0.99**

* **Baseline Limitations:** The single-pohon Decision Tree consistently yielded the lowest performance metrics across all scenarios (Accuracy ~84%), highlighting its vulnerability to overfitting in high-dimensional text feature spaces

## 🧠 4. XAI Module (Global & Local Explanations)
To ensure accountability, the best-performing models were analyzed using a dual-level Explainable AI approach:

* **Global Interpretation (SHAP):** SHAP analysis on the Random Forest model revealed that context-driven structural words like `kerja`, `pkb`, and `papua` held the highest global feature importance. On the Logistic Regression model, critical negations like `tidak` and institutional governance words such as `akuntabilitas` and `transparansi` acted as primary drivers.

* **Local Interpretation (LIME):** LIME was used to analyze document-level predictions. In highly critical, negative text samples, LIME accurately assigned heavy weights to terms like `bobrok` and `tidak jurdil`. Conversely, in factual or objective statements declaring systemic support without strong emotional polarity, LIME successfully highlighted the combination of `jamin` and `laksana` as core anchors keeping the prediction within the neutral boundary.
