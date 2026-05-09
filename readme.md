# 📩 SMS Spam Detection System

## 📌 Overview

This project implements a complete **machine learning pipeline** to classify SMS messages as **Spam** or **Ham (Not Spam)** using Natural Language Processing (NLP) techniques.

It includes data preprocessing, feature engineering, model training, evaluation, and deployment with an interactive Gradio interface.

---

## ⚙️ Pipeline

1. **Data Preprocessing**

   * Text cleaning (lowercasing, removing punctuation, stopwords)
   * Tokenization and lemmatization

2. **Feature Engineering**

   * TF-IDF (Unigram + Bigram)
   * Additional features:

     * Word count
     * Character count
     * Punctuation count

3. **Model Training**

   * Logistic Regression
   * Support Vector Machine (SVM)
   * K-Nearest Neighbors (KNN)
   * Decision Tree
   * Random Forest

4. **Model Evaluation**

   * Accuracy
   * Precision
   * Recall
   * F1-score
   * ROC-AUC
   * Confusion Matrix

5. **Model Selection**

   * Best model selected based on **F1-score**

6. **Deployment**

   * Interactive web app using **Gradio**
   * Real-time prediction with:

     * Prediction label
     * Confidence score
     * LLM-based explanation
     * Similar messages

---

## 🏆 Best Model

The **Support Vector Machine (SVM)** achieved the best performance based on F1-score.

---

## 📊 Results

* Accuracy: ~97%
* High precision and recall for spam detection
* Low false positive rate

---

## 🤖 LLM Integration (Bonus)

A cloud-based Large Language Model (LLM) is integrated to:

* Explain why a message is classified as Spam or Ham
* Provide human-readable reasoning

---

## 🚀 How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the application

```bash
python app_gradio.py
```

### 3. Open in browser

```
http://127.0.0.1:7860
```

---

## 💡 Example

**Input:**

```
Congratulations! You have won $1000. Click now!
```

**Output:**

```
Prediction: Spam  

Confidence: 50.5%


Explanation: This SMS is classified as spam because it uses classic phishing tactics, such as unsolicited promises of large rewards and an urgent call-to-action link, to lure recipients into potential scams. The low confidence score (50.5%) likely reflects the message's brevity and lack of specific context, which makes it harder to distinguish from legitimate marketing.


Similar Messages: XXXMobileMovieClub: To use your credit, click the WAP link in the next txt message or click here>> http://wap. xxxmobilemovieclub.com?n=QJKGIGHJJGCBL

Lol they don't know about my awesome phone. I could click delete right now if I want.

Yeah just open chat and click friend lists. Then make the list. Easy as pie
```

---

## 📁 Project Structure

```
SMS-Spam-Detection/
│
├── src/                # Core logic (preprocessing, training, evaluation)
├── notebooks/          # Jupyter notebooks (EDA & experiments)
├── model/              # Saved model & vectorizer
├── data/               # Dataset
├── app_gradio.py       # Gradio application
├── requirements.txt    # Dependencies
└── README.md           # Project documentation
```

---

## 🧠 Technologies Used

* Python
* Scikit-learn
* NLTK
* Pandas & NumPy
* Matplotlib & Seaborn
* Gradio

---

## 📌 Notes

* F1-score and ROC-AUC were prioritized due to class imbalance in spam detection.
* TF-IDF was used as the main feature extraction technique.
* Additional features improved model performance.

---

## 🎯 Conclusion

This project demonstrates a complete end-to-end machine learning workflow, from data preprocessing to deployment, with additional enhancements such as explainability and user interaction.

---

## 👨‍💻 Author

SMS Spam Detection Project 
