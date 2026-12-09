# Banking Customer Queries: Multiclass Text Classification

NLP semester project: classifies customer banking queries into 6 intents and serves predictions through a Streamlit web app.

**Live app:** (paste your Streamlit link here)
**GitHub repository:** (paste your repository link here)

## Dataset
- Subset of BANKING77, Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders".
- Source: https://github.com/PolyAI-LDN/task-specific-datasets (banking_data folder), CC BY 4.0.
- Input column: `text`. Target column: `category`.
- 1,076 queries in 6 classes: card payment fee charged, cancel transfer, card arrival, top up failed, exchange rate, lost or stolen card. No missing values or duplicates.

## Method
1. Dataset info, class distribution, missing values and duplicate check
2. Cleaning: lowercase, remove URLs/punctuation/numbers, tokenization, stopword removal, Porter stemming
3. Text representation: TF-IDF (unigrams + bigrams)
4. Models: Multinomial Naive Bayes and Logistic Regression (stratified 80/20 split)
5. Evaluation: accuracy, precision, recall, F1-score, confusion matrix
6. Best model and vectorizer saved with joblib and used by the Streamlit app

## Results (test set, 215 queries)
- Multinomial Naive Bayes: accuracy 0.9721, F1 (weighted) 0.9720
- Logistic Regression: accuracy 0.9814, F1 (weighted) 0.9814 (best model, used in the app)

## Files
- `NLP_Project_Banking.ipynb`: complete pipeline with outputs
- `app.py`: Streamlit web app
- `model.pkl`, `tfidf_vectorizer.pkl`: trained model and vectorizer
- `banking_queries_dataset.xlsx`: dataset
- `confusion_matrix.png`, `class_distribution.png`, `evaluation_results.txt`: evaluation results
- `requirements.txt`: dependencies

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
