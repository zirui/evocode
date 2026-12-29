import json,numpy as n
from sklearn.feature_extraction.text import*
def train(p):
 t,y=zip(*map(dict.values,map(json.loads,open(p))))
 v=CountVectorizer(binary=True,ngram_range=(1,3),min_df=2,token_pattern=r"'?\w+|[!?]")
 X=v.fit_transform(t);y=n.array(y)
 a,b=X.T@y,X.T@(1-y)
 c=abs(n.log((a+1)/(b+1)))**1.5/(100+a+b)
 w=c*0
 for r,s in zip(X,(2*y-1)/(X@c+1e-12)**.5):
  i=r.indices;w[i]+=s*c[i]/(1+max(0,4*s*w[i].sum())**2)
 return lambda t:int([3,1,1]@(v.transform([t,t[:150],t[-150:]])@w)>0)
