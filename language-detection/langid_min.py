import re,math
from collections import Counter
def f(s):
 s=s.lower()
 return [s[i:i+n]for n in(3,4)for i in range(len(s))]+s.split()*5
def train(rows):
 d={}
 for s,l in rows:d.setdefault(l,Counter()).update(f(s))
 for c in d.values():
  k=1e6/c.total()
  for w in c:c[w]=math.log1p(c[w]*k)
 return d
def detect(s,d):
 for r,l in [('가-힣','Korean'),('ぁ-ヿ','Japanese'),('一-鿿','Chinese')]:
  if re.search(f'[{r}]',s):return l
 g=f(s)
 return max(d,key=lambda l:sum(d[l][w]for w in g))
