from numpy import *
i,j=ogrid[1.5:28:4,:28]
P=(4-abs(i-j)).clip(0)
def f(b):
 y,x=gradient(b,axis=(1,2))
 d=.7*hypot(x,y)
 h=hstack([P@(x*cos(a)+y*sin(a)-d).clip(0)@P.T for a in arange(8)*pi/4]).reshape(500,-1)
 return sqrt(h.T/h.sum(1)).T
def predict(train,y,test):
 X=vstack([*map(f,split(train,120))])
 T=vstack([*map(f,split(test,20))])
 Y=eye(10)[y]
 return hstack([((b@X.T)**128@Y).argmax(1) for b in split(T,40)])
