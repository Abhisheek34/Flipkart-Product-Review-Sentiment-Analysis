# 📦 Flipkart Product Review Sentiment Analysis  
Sentiment analysis model for Flipkart product reviews using **TF-IDF + Logistic Regression**.  
The project builds a complete NLP pipeline — cleaning, vectorization, modeling, evaluation, and saving a reusable inference pipeline.

---

## 📝 Problem Statement  
E-commerce platforms receive thousands of product reviews daily.  
Manually analyzing them is slow and impractical.  
This project aims to automatically classify Flipkart reviews into:

- **Positive**  
- **Neutral**  
- **Negative**

This helps product teams quickly understand customer feedback, identify issues, and track sentiment trends across products.

---

## 📊 Dataset  
The dataset contains real Flipkart product reviews with the following key columns:

**Dataset stats**
- Shape: (30000, 7)
- Columns : ['product_name', 'product_price', 'Rate', 'Review', 'text', 'labels',
       'sentiment_code', 'clean_text']

Dataset = https://huggingface.co/datasets/ml-hub/flipkart-reviews-dataset

Columns used:
- `text` : full review text (feature)
- `labels` : sentiment label (target) — values: positive / neutral / negative




This dataset is **imbalanced**, so the model uses `class_weight='balanced'`.

---

## 🧹 Preprocessing Steps

1. Lowercase text  
2. Remove URLs  
3. Remove punctuation  
4. Tokenize  
5. Remove stopwords  
6. Lemmatize words  
7. Create a clean text column: `clean_text`

---

## ⚙️ Modeling Approach

### **Feature Extraction**
- TF-IDF Vectorizer  
- unigrams + bigrams  
- `min_df = 2`

### **Model**
- Logistic Regression  
- `max_iter = 1000`  
- `class_weight = 'balanced'`

### **Train/Test Split**
- 80% training  
- 20% testing  
- stratified by class labels  

---


## 🧪 Evaluation Results

Train Accuracy :  0.91  
Test Accuracy :  0.86

---

## Next steps & possible improvements

- Tune TF-IDF and LogisticRegression (GridSearchCV on C and ngram range).
- Try upsampling/SMOTE or focal loss alternatives for imbalance.
- Test tree-based models (XGBoost) or fine-tune a small BERT model for improved accuracy.
- Build a simple Flask / Streamlit demo to showcase live inference.



