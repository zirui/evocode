import numpy as n
def predict(p,prev):
 x,y,z=n.diff(p[1:].reshape(5,4,3),axis=1).T
 a=n.unwrap(n.arctan2(z,y),axis=0)
 q=[-.5,-.4,.5,-.5,-.5]
 for i in range(1,5):
  if i==4:q.append(0)
  q.extend([a[0,i]*(1-2*(i==4)),0,*-n.diff(a[:,i])])
 return q
