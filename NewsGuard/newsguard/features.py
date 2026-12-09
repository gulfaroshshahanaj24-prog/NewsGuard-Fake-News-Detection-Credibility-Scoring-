import numpy as np
from sklearn.base import BaseEstimator,TransformerMixin

class TextPreprocessor(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None): return self
    def transform(self,X):
        from .preprocessing import preprocess_text
        return np.asarray([preprocess_text(x) for x in X],dtype=object)

class AuxiliaryFeatures(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None): return self
    def transform(self,X):
        from textblob import TextBlob
        try:
            from textstat import flesch_reading_ease,flesch_kincaid_grade
        except Exception: flesch_reading_ease=flesch_kincaid_grade=None
        rows=[]
        for raw in X:
            s=str(raw or ""); words=s.split()
            try: polarity=float(TextBlob(s).sentiment.polarity)
            except Exception: polarity=0.0
            try:
                ease=float(flesch_reading_ease(s)) if flesch_reading_ease else 0.0
                grade=float(flesch_kincaid_grade(s)) if flesch_kincaid_grade else 0.0
            except Exception: ease=grade=0.0
            rows.append([len(words),len(s),sum(c in "!?.,;:" for c in s)/max(len(s),1),
                         sum(c.isupper() for c in s)/max(len(s),1),polarity,ease,grade])
        return np.asarray(rows,dtype=np.float32)

class Word2VecSentenceFeatures(BaseEstimator,TransformerMixin):
    def __init__(self,vector_size=50,window=5,min_count=1,epochs=8,seed=42):
        self.vector_size=vector_size; self.window=window; self.min_count=min_count; self.epochs=epochs; self.seed=seed
    def fit(self,X,y=None):
        from gensim.models import Word2Vec
        sentences=[str(s).split() for s in X if str(s).strip()] or [["empty"]]
        self.model_=Word2Vec(sentences,vector_size=self.vector_size,window=self.window,min_count=self.min_count,
                             workers=1,seed=self.seed,epochs=self.epochs)
        return self
    def transform(self,X):
        rows=[]
        for s in X:
            vec=[self.model_.wv[w] for w in str(s).split() if w in self.model_.wv]
            rows.append(np.mean(vec,axis=0) if vec else np.zeros(self.vector_size,dtype=np.float32))
        return np.asarray(rows,dtype=np.float32)
