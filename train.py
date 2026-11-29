"""Train & compare spam classifiers on the UCI SMS Spam Collection (5,574 real SMS).
Dataset: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
(Kaggle mirror: 'SMS Spam Collection Dataset' -> save as data/spam.csv to use it offline.)
"""
import io, json, os, re, urllib.request, zipfile
import joblib, numpy as np, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from preprocess import clean

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

def load():
    if os.path.exists("data/spam.csv"):
        try:
            df = pd.read_csv("data/spam.csv", encoding="latin-1")
            if "v1" in df.columns:                            # Kaggle format (comma-separated)
                df = df[["v1", "v2"]]
                df.columns = ["label", "text"]
            elif "label" in df.columns:                       # UCI converted format
                df = df[["label", "text"]]
        except Exception:                                     # Tab-separated (renamed UCI file)
            df = pd.read_csv("data/spam.csv", sep="\t", names=["label", "text"], encoding="latin-1")
    else:                                                     # UCI auto-download
        raw = urllib.request.urlopen(URL).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            df = pd.read_csv(z.open("SMSSpamCollection"), sep="\t", names=["label", "text"])
        os.makedirs("data", exist_ok=True)
        df.to_csv("data/spam.csv", index=False)
        print("Saved dataset to data/spam.csv")
    df["y"] = (df.label == "spam").astype(int)
    return df.drop_duplicates("text").reset_index(drop=True)

def make(clf):
    vec = TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
    return Pipeline([("tfidf", vec), ("clf", clf)])

if __name__ == "__main__":
    df = load()
    print(f"Loaded {len(df)} unique messages | spam: {df.y.sum()} ({df.y.mean():.1%})")
    Xtr, Xte, ytr, yte = train_test_split(df.text, df.y, test_size=0.2, stratify=df.y, random_state=42)
    models = {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(C=10, class_weight="balanced", max_iter=1000),
        "Linear SVM": CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=42)),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
    }
    results, best, best_f1 = {}, None, -1
    for name, clf in models.items():
        p = make(clf).fit(Xtr, ytr); pred = p.predict(Xte)
        prob = p.predict_proba(Xte)[:, 1]
        r = dict(accuracy=accuracy_score(yte, pred), precision=precision_score(yte, pred),
                 recall=recall_score(yte, pred), f1=f1_score(yte, pred),
                 roc_auc=roc_auc_score(yte, prob))
        results[name] = {k: round(v, 4) for k, v in r.items()}
        print(name, results[name])
        if r["f1"] > best_f1: best, best_f1, best_name, best_pred = p, r["f1"], name, pred
    tn, fp, fn, tp = confusion_matrix(yte, best_pred).ravel()
    existing_live = {"views": 0, "total_checked": 0, "ham": 0, "spam": 0, "tp": 0, "tn": 0, "fp": 0, "fn": 0}
    if os.path.exists("metrics.json"):
        try:
            existing_live.update(json.load(open("metrics.json")).get("live_stats", {}))
        except Exception:
            pass
    joblib.dump(best, "model.joblib")
    json.dump({"best": best_name, "models": results, "confusion": dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)),
               "train_size": len(Xtr), "test_size": len(Xte), "live_stats": existing_live},
              open("metrics.json", "w"), indent=2)
    print("Saved model.joblib (best:", best_name + ")")
