import numpy as n
def predict(p,prev):
 x,y,z=n.diff(p[1:].reshape(5,4,3),axis=1).T
 a=n.unwrap(n.arctan2(z,y),axis=0)
 c=(80-p[4,0])/126
 d=c*c
 q=[-.1-1.46*c,-.06-1.25*d,.7-1.45*c+1.88*d,-.36-.48*c,-.28-.27*c]
 for i in range(1,5):
  if i==4:q.append(0)
  b=x[0,i]/43-[0,.11,.02,-.08,-.16][i]
  q.extend([a[0,i]*(1-2*(i==4)),b,*-n.diff(a[:,i])])
 return q
