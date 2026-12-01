from collections import defaultdict, deque
import json
import os
import re
import threading
import time
from urllib.parse import urlparse

from flask import Flask, jsonify, render_template, request
import joblib
import numpy as np
from preprocess import clean  # needed so joblib can load the model

app = Flask(__name__)
if not os.path.exists("model.joblib"):
    raise SystemExit("model.joblib not found - run `python train.py` first.")

pipe = joblib.load("model.joblib")
with open("metrics.json") as f:
    metrics = json.load(f)

DEFAULT_LIVE = {"views": 0, "total_checked": 0, "ham": 0, "spam": 0, "tp": 0, "tn": 0, "fp": 0, "fn": 0}
metrics["live_stats"] = {**DEFAULT_LIVE, **metrics.get("live_stats", {})}

_stats_lock = threading.Lock()
_rate_lock = threading.Lock()
_rate_buckets = defaultdict(deque)
RATE_LIMIT = 60
RATE_WINDOW = 60.0
MAX_SMS_LEN = 2000
MAX_BATCH = 100

vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
vocab = np.array(vec.get_feature_names_out())


def _extract_coef(model):
    """Extract per-feature linear weights (or importances) across supported classifiers."""
    if hasattr(model, "coef_") and model.coef_.shape[0] == 1:
        return model.coef_[0]
    if hasattr(model, "feature_log_prob_"):
        return model.feature_log_prob_[1] - model.feature_log_prob_[0]
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        base = model.calibrated_classifiers_[0].estimator
        if hasattr(base, "coef_"):
            return base.coef_[0]
    if hasattr(model, "feature_importances_"):
        return model.feature_importances_
    return np.zeros(len(vocab))


coef = _extract_coef(clf)

SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "rb.gy", "is.gd", "ow.ly", "cutt.ly", "buff.ly", "tiny.cc"}
SUSPICIOUS_URL_TERMS = ("claim", "prize", "winner", "verify", "login", "secure", "update", "bank", "reward", "free", "gift")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>'\"]+", re.IGNORECASE)
IP_HOST_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
CODE_SYNTAX_RE = re.compile(
    r"(?:^\s*(?:import|from|def|class|return|for|while|if|elif|else)\b|"
    r"[A-Za-z_]\w*\s*=\s*[A-Za-z_]\w*(?:\s*\(|\s*\[|\s*\.)|"
    r"[A-Za-z_]\w*\.[A-Za-z_]\w*\(|"
    r"\w+\[['\"][^'\"]+['\"]\])"
)

URGENCY_PATTERNS = [
    (re.compile(r"\b(act now|urgent|immediately|right now|expires? today|limited time|last chance)\b", re.I), "High-urgency pressure language"),
    (re.compile(r"\b(account\s+(?:suspended|locked|compromised|blocked)|verify\s+(?:your\s+)?account)\b", re.I), "Account suspension / verification lure"),
    (re.compile(r"\b(winner|won|prize|reward|jackpot|cash\s*prize|claim\s+(?:your|now))\b", re.I), "Prize / reward bait"),
    (re.compile(r"\b(call\s+now|text\s+back|reply\s+stop|click\s+(?:here|below|link))\b", re.I), "Direct call-to-action lure"),
]


def inspect_urls(text):
    """Extract URLs and assess phishing/risk indicators."""
    findings = []
    seen = set()
    for match in URL_RE.findall(text):
        raw = match.rstrip(".,!?:;)")
        if raw in seen:
            continue
        seen.add(raw)
        normalized = raw if raw.lower().startswith(("http://", "https://")) else f"http://{raw}"
        parsed = urlparse(normalized)
        host = (parsed.hostname or "").lower()
        flags = []
        if host in SHORTENERS:
            flags.append("URL shortener")
        if IP_HOST_RE.match(host):
            flags.append("Raw IP host")
        if raw.lower().startswith("http://"):
            flags.append("Unencrypted HTTP")
        if any(term in raw.lower() for term in SUSPICIOUS_URL_TERMS):
            flags.append("Suspicious keyword in link")
        findings.append({
            "url": raw,
            "host": host,
            "risky": len(flags) > 0,
            "flags": flags,
        })
    return findings


def inspect_heuristics(text, urls):
    """Detect social-engineering and urgency patterns in SMS text."""
    alerts = []
    for pattern, label in URGENCY_PATTERNS:
        if pattern.search(text):
            alerts.append(label)
    if re.search(r"\b(otp|pin|passcode|verification code)\b", text, re.I) and urls:
        alerts.append("OTP / PIN combined with clickable link")
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 12 and sum(1 for c in letters if c.isupper()) / len(letters) > 0.55:
        alerts.append("Excessive ALL-CAPS emphasis")
    return alerts


METRICS_PATH = "metrics.json"
RUNTIME_METRICS_PATH = "/tmp/metrics.json" if os.environ.get("VERCEL") else "metrics.json"

def _load_metrics():
    path = RUNTIME_METRICS_PATH if os.path.exists(RUNTIME_METRICS_PATH) else METRICS_PATH
    with open(path) as f:
        return json.load(f)

def _save_metrics(data):
    try:
        with open(RUNTIME_METRICS_PATH, "w") as f:
            json.dump(data, f, indent=2)
    except OSError:
        pass


def _check_rate_limit():
    ip = request.remote_addr or "local"
    now = time.monotonic()
    with _rate_lock:
        q = _rate_buckets[ip]
        while q and now - q[0] > RATE_WINDOW:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            return False
        q.append(now)
    return True


def _analyze_one(text):
    prob = float(pipe.predict_proba([text])[0][1])
    row = vec.transform([text])
    idx = row.nonzero()[1]
    contrib = sorted(((vocab[i], float(row[0, i] * coef[i])) for i in idx), key=lambda x: -abs(x[1]))[:8]
    urls = inspect_urls(text)
    heuristics = inspect_heuristics(text, urls)
    has_risk_signals = any(u["risky"] for u in urls) or len(heuristics) > 0

    # Guard against non-SMS code/technical lines and isolated single-token overconfidence
    if not has_risk_signals:
        if CODE_SYNTAX_RE.search(text):
            prob = min(prob, 0.15)
            heuristics.append("Non-SMS code syntax detected (treated as safe)")
        elif len(idx) <= 1 and prob > 0.45:
            prob = min(prob, 0.35)

    label = "spam" if prob >= 0.5 else "ham"
    return {
        "spam_probability": prob,
        "label": label,
        "reasons": [{"word": w, "weight": round(s, 3)} for w, s in contrib],
        "urls": urls,
        "heuristics": heuristics,
    }


@app.route("/")
def index():
    with _stats_lock:
        metrics["live_stats"]["views"] += 1
        _save_metrics()
    return render_template("index.html", m=metrics)


@app.route("/predict", methods=["POST"])
@app.route("/api/v1/scan", methods=["POST"])
def predict():
    if not _check_rate_limit():
        return jsonify(error="Rate limit exceeded. Please wait a moment."), 429
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if not text:
        return jsonify(error="Paste a message to check."), 400
    if len(text) > MAX_SMS_LEN:
        return jsonify(error=f"Message exceeds {MAX_SMS_LEN} character limit."), 400

    res = _analyze_one(text)
    with _stats_lock:
        metrics["live_stats"]["total_checked"] += 1
        metrics["live_stats"][res["label"]] += 1
        _save_metrics()
        res["live_stats"] = dict(metrics["live_stats"])
    return jsonify(res)


@app.route("/batch", methods=["POST"])
def batch():
    if not _check_rate_limit():
        return jsonify(error="Rate limit exceeded. Please wait a moment."), 429
    payload = request.get_json(silent=True) or {}
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return jsonify(error="Provide a non-empty list of messages."), 400

    cleaned = [str(m).strip()[:MAX_SMS_LEN] for m in messages if str(m).strip()][:MAX_BATCH]
    if not cleaned:
        return jsonify(error="No valid non-empty messages found."), 400

    results = []
    spam_count = 0
    ham_count = 0
    for msg in cleaned:
        res = _analyze_one(msg)
        if res["label"] == "spam":
            spam_count += 1
        else:
            ham_count += 1
        results.append({
            "text": msg,
            "label": res["label"],
            "spam_probability": res["spam_probability"],
            "risky_urls": sum(1 for u in res["urls"] if u["risky"]),
            "alerts": len(res["heuristics"]),
        })

    with _stats_lock:
        metrics["live_stats"]["total_checked"] += len(results)
        metrics["live_stats"]["spam"] += spam_count
        metrics["live_stats"]["ham"] += ham_count
        _save_metrics()
        stats_snapshot = dict(metrics["live_stats"])

    return jsonify(
        count=len(results),
        spam_count=spam_count,
        ham_count=ham_count,
        results=results,
        live_stats=stats_snapshot,
    )


@app.route("/feedback", methods=["POST"])
def feedback():
    payload = request.get_json(silent=True) or {}
    label = payload.get("label")
    correct = payload.get("correct")
    if label not in ("spam", "ham") or not isinstance(correct, bool):
        return jsonify(error="Invalid feedback payload."), 400

    if label == "spam":
        cell = "tp" if correct else "fp"
    else:
        cell = "tn" if correct else "fn"

    with _stats_lock:
        metrics["live_stats"][cell] += 1
        _save_metrics()
        stats_snapshot = dict(metrics["live_stats"])
    return jsonify(cell=cell, live_stats=stats_snapshot)


if __name__ == "__main__":
    app.run(debug=True)
