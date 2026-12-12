# 🛡️ SpamGuard AI – Email Spam Detection

An intelligent Email Spam Detection system built using Machine Learning and Natural Language Processing (NLP). It classifies email messages as **Spam** or **Ham (Not Spam)** using Logistic Regression.

## 📸 Dashboard Preview

![SpamGuard AI Dashboard](screenshot/dashboard.png)

## 🚀 Project Overview

SpamGuard AI is a machine learning web application that helps identify unwanted or suspicious emails. Users can enter an email message and instantly receive a prediction with confidence.

## ✨ Features

- Spam and Ham email classification.
- Text preprocessing and cleaning.
- TF-IDF feature extraction.
- Logistic Regression classification model.
- Prediction confidence display.
- Interactive Streamlit dashboard.
- Real-time email testing.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLP
- TF-IDF Vectorizer
- Logistic Regression
- Joblib
- Streamlit

## 📊 Model Performance

| Metric | Result |
|---|---|
| Machine Learning Model | Logistic Regression |
| Test Accuracy | 97.70% |
| Cleaned Dataset | 5,865 records |
| Feature Extraction | TF-IDF |

*Accuracy is based on the held-out test dataset. Real-world performance may vary.*

## ⚙️ Machine Learning Workflow

1. Dataset collection and loading.
2. Data cleaning and preprocessing.
3. Duplicate and missing value removal.
4. Text cleaning.
5. Train-test splitting.
6. TF-IDF feature extraction.
7. Model training using Logistic Regression.
8. Model evaluation.
9. Model deployment using Streamlit.

## 📁 Project Structure

```text
Email-Spam-Detection/
│
├── screenshot/
│   └── dashboard.png
│
├── dataset/
│   └── emails_raw.csv
│
├── app.py
├── train.py
├── spam_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
└── README.md
```

## ▶️ How to Run the Project

**Step 1: Clone the repository**

```bash
git clone https://github.com/gauravkatre55/Email-Spam-Detection.git
```

**Step 2: Open the project folder**

```bash
cd Email-Spam-Detection
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Run the Streamlit application**

```bash
streamlit run app.py
```

## 🧪 Example Predictions

**Spam Email:**

> Congratulations! You have won a $1,000 gift card. Click here to claim your prize!

**Expected Prediction:** Spam

**Normal Email:**

> Hello, the meeting is scheduled for tomorrow at 10 AM. Please prepare the presentation.

**Expected Prediction:** Ham (Not Spam)

## 👨‍💻 Author

**Gaurav Katre**

- GitHub: [gauravkatre55](https://github.com/gauravkatre55)
- LinkedIn: [Gaurav Katre](https://www.linkedin.com/in/gauravkatre/)

---

⭐ If you find this project useful, consider giving it a star!
