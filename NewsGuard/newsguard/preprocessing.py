import re
from functools import lru_cache
from nltk.tokenize import wordpunct_tokenize

@lru_cache(maxsize=1)
def resources():
    try:
        from nltk.corpus import stopwords
        stops=set(stopwords.words("english"))
    except LookupError:
        stops=set("a an the and or but if then is are was were be been to of in on for with by as at from".split())
    nlp=None
    try:
        import spacy
        try: nlp=spacy.load("en_core_web_sm",disable=["ner","parser"])
        except OSError: pass
    except ImportError: pass
    return stops,nlp

def clean_text(text):
    text=re.sub(r"https?://\\S+|www\\.\\S+"," ",str(text or "").lower())
    text=re.sub(r"[^a-z0-9\\s']+"," ",text)
    return re.sub(r"\\s+"," ",text).strip()

def preprocess_text(text):
    text=clean_text(text)
    if not text: return ""
    stops,nlp=resources()
    if nlp:
        doc=nlp(text)
        toks=[t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop and not t.is_punct]
    else:
        toks=[t for t in wordpunct_tokenize(text) if t.isalpha() and t not in stops]
    return " ".join(toks)
