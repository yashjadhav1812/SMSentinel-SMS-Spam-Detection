import re

def clean(t):
    t = t.lower()
    t = re.sub(r"https?://\S+|www\.\S+", " urltoken ", t)
    t = re.sub(r"\b\d{5,}\b", " longnumber ", t)
    t = re.sub(r"[£$€]", " currency ", t)
    return t
