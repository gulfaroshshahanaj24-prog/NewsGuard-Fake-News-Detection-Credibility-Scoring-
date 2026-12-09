from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from .features import TextPreprocessor,AuxiliaryFeatures,Word2VecSentenceFeatures

def make_pipeline(classifier):
    features=FeatureUnion([
      ("tfidf",Pipeline([("prep",TextPreprocessor()),("tfidf",TfidfVectorizer(ngram_range=(1,2),max_features=20000,min_df=2,sublinear_tf=True))])),
      ("word2vec",Pipeline([("prep",TextPreprocessor()),("w2v",Word2VecSentenceFeatures())])),
      ("aux",Pipeline([("features",AuxiliaryFeatures()),("scale",StandardScaler())]))
    ])
    return Pipeline([("features",features),("classifier",classifier)])
