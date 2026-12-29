def train(p):
 s=[];d=[b'']*3**16;n=len
 def f(b=None,t=1):
  w=[1e-6]*256
  for i in 12,8,6,4,3,2,1:
   k=bytes(s[-i:]);j=int.from_bytes(k)%n(d)
   a=d[j];a=a[i:]*(a[:i]==k)
   if b!=None:
    if a or n(d[j])<14:d[j]=k+a[-767:]+b'%c'%b
    if b in a:break
   elif a:
    u=set(a);r=.4*n(a)**.5;t/=n(a)+1.2*n(u)+r
    for x in u:w[x]+=t*(a.count(x)-.8)
    w[a[-1]]+=t*r;t*=2*n(u)
  if b==None:return[x**1.1 for x in w]
  s[:]=s[-11:]+[b]
 for b in p.read_bytes():f(b)
 return lambda b:f(b)or f()
