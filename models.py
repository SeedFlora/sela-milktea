"""All conditions use the same six partially observed tasks."""
import random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier

NAMES = ['M01 TF-IDF + LR','M02 TF-IDF + SVM','M03 TF-IDF + Ridge',
         'M04 TF-IDF + CNB','M05 TF-IDF + Extra Trees','M06 mBERT + LR',
         'M07 XLM-R + LR','M08 IndoBERTweet + LR','M09 IndoBERT P2 + LR',
         'M10 IndoBERT P2 FT','M11 IndoBERT P2 + AspectGate']

def vectorizer():
    kwargs = dict(ngram_range=(1,2),sublinear_tf=True,min_df=2)
    return FeatureUnion([('word',TfidfVectorizer(**kwargs)),
                         ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),
                                                min_df=2,sublinear_tf=True))])

def fit(idx,texts,y,pair,seed):
    random.seed(seed)
    np.random.seed(seed)
    if idx>=10:
        import torch
        from net import finetune
        torch.manual_seed(seed)
        return None,finetune(idx,pair,texts,y)
    if idx<6:
        pre = vectorizer()
        x = pre.fit_transform(texts)
    else:
        from net import features
        pre = StandardScaler()
        x = pre.fit_transform(features(pair,texts))
    estimators = []
    for j in range(y.shape[1]):
        keep = y[:,j]>=0
        target = y[keep,j]
        if len(target)==0:
            raise ValueError('An aspect has no observed training labels.')
        if len(np.unique(target))==1:
            model = DummyClassifier(strategy='most_frequent')
        elif idx==2:
            model = LinearSVC(C=1,random_state=seed)
        elif idx==3:
            model = RidgeClassifier(alpha=1)
        elif idx==4:
            model = ComplementNB(alpha=.3)
        elif idx==5:
            model = ExtraTreesClassifier(n_estimators=80,random_state=seed,n_jobs=4)
        else:
            model = LogisticRegression(C=4 if idx==1 else .02, max_iter=600)
        estimators.append(model.fit(x[keep],target))
    return pre,estimators

def infer(idx,fitted,pair,texts):
    pre,model = fitted
    if idx>=10:
        from net import predict_net
        return predict_net(pair,model,texts)
    if idx<=5:
        features_input = texts
    else:
        from net import features
        features_input = features(pair,texts)
    x = pre.transform(features_input)
    return np.column_stack([m.predict(x) for m in model])
