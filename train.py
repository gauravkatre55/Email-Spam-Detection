# =====================================
# EMAIL SPAM DETECTION USING ML
# =====================================

# Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset

df = pd.read_csv("dataset/emails_raw.csv")

print("Dataset Loaded Successfully!")

# Display First Five Records

print(df.head())

# Dataset Shape

print("Dataset Shape:")
print(df.shape)

# Column Names

print("Column Names:")
print(df.columns)

# Dataset Information

print("Dataset Information:")
print(df.info())

# =====================================
# STEP 1: DATA CLEANING
# =====================================

# Check Missing Values

print("Missing Values:")
print(df.isnull().sum())

# Check Duplicate Records

print("Duplicate Records:")
print(df.duplicated().sum())

# delete the duplicate records
df = df.drop_duplicates()

# Check Missing Values

df = df.dropna(subset=['text', 'label'])

# Remove Empty Email Messages

df = df[df['text'].str.strip() != '']

# Reset Index

df = df.reset_index(drop=True)

# Check Spam and Ham Distribution

print("Email Categories:")
print(df['label'].value_counts())

print("Dataset Shape After Cleaning:")
print(df.shape)

# =====================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# =====================================

# Count Spam and Ham Emails

print("Email Category Distribution:")

print(df['label'].value_counts())

# Spam vs Ham Distribution

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x='label')
plt.title("Spam vs Ham Email Distribution")
plt.xlabel("Email Category")
plt.ylabel("Number of Emails")
plt.tight_layout()
plt.show()

# Calculate Email Percentages

email_percentage = df['label'].value_counts(normalize=True) * 100
print("Email Category Percentage:")
print(email_percentage.round(2))

# Email Source Distribution

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x='source',
    order=df['source'].value_counts().index
)

plt.title("Email Distribution by Source")
plt.xlabel("Email Source")
plt.ylabel("Number of Emails")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# =====================================
# STEP 3: TEXT PREPROCESSING
# =====================================
import re
# Function to clean email text

def clean_text(text):

    # Convert text into lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# Apply cleaning function

df['clean_text'] = df['text'].apply(clean_text)

print("Original Email:")
print(df['text'].iloc[0])

print("Cleaned Email:")
print(df['clean_text'].iloc[0])

# =====================================
# STEP 4: FEATURE EXTRACTION
# =====================================
from sklearn.feature_extraction.text import TfidfVectorizer
# Input Features
X = df['clean_text']

# Target Variable
y = df['label']

print("Input Shape:", X.shape)
print("Target Shape:", y.shape)

# Initialize TF-IDF Vectorizer

tfidf = TfidfVectorizer(max_features=5000,stop_words='english')

# Convert Text into Numerical Features

X_tfidf = tfidf.fit_transform(X)

print("TF-IDF Transformation Completed!")

print("TF-IDF Shape:", X_tfidf.shape)

# Display TF-IDF Features

feature_names = tfidf.get_feature_names_out()

print("First 20 Features:")
print(feature_names[:20])


# =====================================
# STEP 5: TRAIN TEST SPLIT
# =====================================
from sklearn.model_selection import train_test_split

# Input and Target

X = df['clean_text']
y = df['label']

# Split Dataset

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("Training Labels:")
print(y_train.value_counts())

print("Testing Labels:")
print(y_test.value_counts())

# =====================================
# STEP 6: TF-IDF VECTORIZATION
# =====================================

tfidf = TfidfVectorizer(max_features=5000,stop_words='english',ngram_range=(1, 2))

# Fit only on training data

X_train_tfidf = tfidf.fit_transform(X_train)

# Transform testing data

X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF Transformation Completed!")

print("Training TF-IDF Shape:", X_train_tfidf.shape)

print("Testing TF-IDF Shape:", X_test_tfidf.shape)

# =====================================
# STEP 7: TRAIN NAIVE BAYES MODEL
# =====================================

from sklearn.naive_bayes import MultinomialNB

# Create the model
nb_model = MultinomialNB()

# Train the model
nb_model.fit(X_train_tfidf, y_train)

print("Naive Bayes Model Training Completed!")

# =====================================
# STEP 8: MODEL EVALUATION
# =====================================

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Predict test data
y_pred = nb_model.predict(X_test_tfidf)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")

# Classification report
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =====================================
# STEP 9: LOGISTIC REGRESSION
# =====================================

from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression(max_iter=1000)

# Train model
lr_model.fit(X_train_tfidf, y_train)

# Make predictions
lr_pred = lr_model.predict(X_test_tfidf)

# Evaluate model
lr_accuracy = accuracy_score(y_test, lr_pred)

print("Logistic Regression Accuracy:", lr_accuracy * 100, "%")

print("Classification Report:")
print(classification_report(y_test, lr_pred))

# =====================================
# STEP 10: MODEL COMPARISON
# =====================================

results = pd.DataFrame({
    'Model': ['Naive Bayes', 'Logistic Regression'],
    'Accuracy': [lr_accuracy * 0 + accuracy, lr_accuracy]
})

print("Model Comparison:")
print(results)

# =====================================
# STEP 11: SAVE MODEL
# =====================================

import joblib

# Save Logistic Regression model
joblib.dump(lr_model, 'spam_model.pkl')

# Save TF-IDF vectorizer
joblib.dump(tfidf, 'tfidf_vectorizer.pkl')

print("Model and Vectorizer Saved Successfully!")