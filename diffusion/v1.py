from numpy import*
from scipy.ndimage import*
p=frombuffer(b"(=XrydI8()2:CL^fox7'*=Vnvzt.(4MKWjym%@[^a4Nhz,)&ILXjym+1AdxsXLR-(,=NV^owL7(4LjydLOUI/)=Wqy",'B',9,c*9)-36
for s in 64,16,4,1,.25,.0625:X+=s/(2+2*s)*(tanh(X/(1+s))-X)
a,h,w=X[18:]
y,x=mgrid[:28,:28]-13.5
q=zoom((p%9-4.+1j*(p//9-4.5))*2+.5*(X[:9]+1j*X[9:18]),6)
z=(x+y*(a/5+.1))*(1+h/10)+1j*y
X=clip(2+w/4-abs(z[...,None]-q).min(2),0,1)
