<div align="center">

<img src="static/logo.png" width="100" alt="SMSpectra Logo">

# 🛡️ SMSpectra — SMS Spam Detection

</div>

Real-time machine-learning web application that detects **spam and phishing SMS** messages, explains which words drove the verdict, inspects suspicious links and urgency heuristics, and supports batch scanning.

---

## ✨ Key Features

- 🤖 **Real-Time SMS Classifier**: Scores spam probability using TF-IDF (unigrams & bigrams) and compares **Multinomial Naive Bayes**, **Logistic Regression**, **Linear SVM**, and **Random Forest** on the UCI SMS Spam Collection.
- 🔍 **Explainable Predictions**:
  - **Inline Word Highlighting**: Highlights spam- and safe-contributing tokens directly inside the analyzed message.
  - **Key Signal Words**: Displays per-word TF-IDF × model coefficient contributions.
- ⚠️ **URL & Phishing Heuristics**:
  - 🔗 Flags URL shorteners (`bit.ly`, `tinyurl.com`, etc.), raw IP hosts, unencrypted `http://` links, and suspicious phishing keywords.
  - 🚨 Detects social-engineering urgency patterns, prize lures, OTP + link combinations, and non-SMS code syntax.
- 📂 **Batch SMS & CSV Scanner**: Paste up to 100 messages or upload `.txt` / `.csv` files and export a summary `.csv` report.
- 📄 **Multi-Format Exports**: Download individual analysis reports as **TXT**, **JSON**, or **Print / PDF**.
- 📊 **Live Usage & User-Verified Confusion Matrix**: Persists page views, messages checked, safe/spam counts, and user-verified `TP / TN / FP / FN` feedback in `metrics.json`.
- 🕘 **Session History**: Stores recent checks in `localStorage` for quick one-click re-analysis.

---

## 📊 Model Performance (UCI SMS Spam Collection)

Evaluated on **1,034** unseen test messages (**4,135** training messages, stratified 80/20 split):

| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **Naive Bayes (Active)** | **98.9%** | **97.6%** | **93.9%** | **95.7%** |
| Logistic Regression | 98.4% | 93.9% | 93.1% | 93.5% |

> 💡 *Run `python3 train.py` to benchmark **Linear SVM** and **Random Forest** with `ROC-AUC` on your machine.*

---

## 🧰 Tech Stack

- **Backend**: Python, Flask, scikit-learn, pandas, numpy, joblib
- **Frontend**: HTML5, CSS3 (custom dark-teal theme `#031716` / `#032F30` / `#0A7075` / `#0C969C` / `#6BA3BE` / `#274D60`), Vanilla JavaScript

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/yashjadhav1812/SMSpectra-SMS-Spam-Detection.git
cd SMSpectra-SMS-Spam-Detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. *(Optional)* Train or retrain the model
`train.py` downloads the UCI SMS Spam Collection automatically. For offline training, place the Kaggle SMS Spam Collection CSV at `data/spam.csv`.
```bash
python3 train.py
```

### 4. Run the web app
```bash
python3 app.py
```
Open `http://127.0.0.1:5000` in your browser.

---

## 🔌 API Endpoints

| Endpoint | Method | Payload | Description |
| :--- | :---: | :--- | :--- |
| `/predict` or `/api/v1/scan` | `POST` | `{"text": "..."}` | Analyze a single SMS (rate-limited, max 2,000 chars) |
| `/batch` | `POST` | `{"messages": ["...", "..."]}` | Scan up to 100 messages in one request |
| `/feedback` | `POST` | `{"label": "spam"\|"ham", "correct": true\|false}` | Record user verification into the live confusion matrix |

---

## 📁 Project Structure

```text
SMSpectra-SMS-Spam-Detection/
├── app.py               # Flask server, URL/heuristic inspection & API routes
├── train.py             # Model training, comparison & evaluation pipeline
├── preprocess.py        # Text cleaning & normalization helpers
├── metrics.json         # Saved model benchmarks & live usage counters
├── model.joblib         # Serialized TF-IDF + classifier pipeline
├── requirements.txt     # Python dependencies
├── README.md            # Project documentation
├── .gitignore           # Git ignore rules
├── data/                # Dataset directory (auto-downloaded by train.py)
│   └── Spam.csv         # UCI SMS Spam Collection (created after training)
└── templates/
    └── index.html       # SMSentinel web UI
└── static/
    └── logo.png
```
---

<div align="center">
  
**Developed with ❤️ By Yash Jadhav**

⭐ If you find this project interesting, consider giving it a star!

</div>
