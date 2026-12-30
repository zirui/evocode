import numpy as n
from math import *

def observe(I,ids):
 # Intersect four fitted tabletop edges, then project at letter-top height.
 R,G,B=I.transpose(2,0,1)
 m=(R>137)&(R<153)&(B>158)
 y,x=n.where(m)
 c=x+1j*y
 q=[c[(c*d).real.argmax()] for d in (-1+1j,1+1j,1-1j,-1-1j)]
 lines=[]
 for j,(a,b) in enumerate(zip(q,q[1:]+q[:1])):
  M=m.T if j%2 else m
  s=1 if j in (0,3) else -1
  u=n.where(M.any(0))[0]
  v=M[::s,u].argmax(0)
  v=(v if s>0 else len(M)-1-v)-s*.5
  z=u+1j*v if j%2==0 else v+1j*u
  k=abs(((z-a)/(b-a)).imag)*abs(b-a)<3
  l,h=n.polyfit(u[k],v[k],1)
  lines.append([l,-1,h] if j%2==0 else [-1,l,h])
 p=n.cross(n.roll(lines,1,0),lines)
 p=p[:,:2]/p[:,2:]-[639.5,419.5]
 A=[]
 for (u,v),x,y in zip(p,[610,-610,-610,610],[-420,-420,420,420]):
  for w,r in zip([u,v],[[x,y,1,0,0,0],[0,0,0,x,y,1]]):A.append(r+[-w*x,-w*y])
 H=n.r_[n.linalg.solve(A,p.ravel()),1].reshape(3,3)
 H[2]*=2000
 z=n.cross(H[:,0],H[:,1]);H[:,2]+=24*z/n.linalg.norm(H[:,0])
 H[2]/=2000
 inv=n.linalg.inv(H)
 masks=(R<75)&(B>155),(R<60)&(G>127),(R>170)&(G<90),(R>170)&(G>95)&(B<60)
 for i in ids:
  y,x=n.where(masks[i])
  X,Y,W=inv@n.array([x-639.5,y-419.5,n.ones(len(x))])
  z=(X+1j*Y)/W
  # Minimum-area upright box for E/P/A, principal axis for J.
  if i:
   angles=n.arange(-1.5,1.51,.01)
   r=z[:,None]*n.exp(-1j*angles)
   w,h=n.ptp(r.real,0),n.ptp(r.imag,0)
   a=angles[(w*h+1000*(w>h)).argmin()]
   r=z*n.exp(-1j*a)
   t=(r.real.max()+r.real.min()+1j*(r.imag.max()+r.imag.min()))/2
  else:
   a=(n.angle(((z-z.mean())**2).mean())/2-1.43+pi/2)%pi-pi/2
   t=z.mean()*n.exp(-1j*a)
  b=[17.3,0,12,-11][i]
  yield (t+1j*b)*n.exp(1j*a),a,100+b+1.7*(i==0)

def joints(s,p):
 x,y,z,a,g=p
 x-=s*200;y+=255
 r=hypot(x,y);j=atan2(y,x)-asin(1.41652/r)
 h=z+95;l=285.03;m=251.714
 u=acos((r*r+h*h-l*l-m*m)/(2*l*m))
 b=atan2(r,h)-atan2(m*sin(u),l+m*cos(u));d=u-1.483345
 return [j,b,d,0,pi/2-b-d,a-j+pi/2,-g/1000,-g/1000]

class Policy:
 # Observe once per pair after the latest possible shove has settled.
 pairs={51:(0,3),207:(1,2)}
 def __init__(self):
  self.t=0
  self.queue=iter(())
 def need(self):return self.t in self.pairs
 def command(self,I):
  if I is not None:
   ids=self.pairs[self.t]
   arms=[]
   for s,i,(p,a,y) in zip((-1,1),ids,observe(I,ids)):
    home=[s*200,-165,68,0,37]
    x=p.real;v=p.imag;g=i*160-240
    path=[];start=n.array(home)
    for k,end in [(29,[x,v,66,a,37]),(14,[x,v,16,a,37]),
                  (8,[x,v,16,a,18]),(15,[x,v,65,a,18]),
                  (35,[g,y,65,0,18]),(16,[g,y,17,0,18]),
                  (9,[g,y,17,0,37]),(12,[g,y,66,0,37]),(12,home)]:
     for f in n.arange(1,k+1)/k:path.append(joints(s,start+(end-start)*f*f*(3-2*f)))
     start=n.array(end)
    arms.append(path)
   self.queue=(l+r for l,r in zip(*arms))
  self.t+=1
  q=next(self.queue,self.previous)
  out=n.linspace(self.previous,q,6)[1:];self.previous=q
  return out
