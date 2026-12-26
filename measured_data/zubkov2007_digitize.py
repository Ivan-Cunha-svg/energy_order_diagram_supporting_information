"""Digitization of Fig. 9 of Zubkov, Smith, Engstrom and Kay, J. Chem. Phys. 127, 184707 (2007): N2 from five films of amorphous ice.

The image of the article is not in this archive; pass its path. The five traces are followed on the image from guide points (G, in pixels
of the image at twice its size), and the scale comes from the ticks of the axes. The part of the tails where the traces merge (below about 0.05 ML/s) is
not separable: only its lower edge (50 ML) and upper edge (800 ML) are read, and give the rate zero and the N2 beyond the trace used in zubkov2007.py.
Usage: python3 zubkov2007_digitize.py IMAGE   (writes data/zubkov2007_fig9.csv and an overlay, check_fig9.png)"""
import sys
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, map_coordinates
im=Image.open(sys.argv[1]).convert('L'); D=(255-np.asarray(im,float))/255; H,Wd=D.shape; print(D.shape)
def groups(v,t,gap=2):
    g=np.where(v>t)[0]; q=np.split(g,np.where(np.diff(g)>gap)[0]+1); return np.array([(i*v[i]).sum()/v[i].sum() for i in q if len(i)])
fx=groups(D[20:640].mean(0),.6); fy=groups(D[:,90:890].mean(1),.6); print('frame x',fx,'y',fy)
xl,yb=fx[0],fy[-1]
v=D[int(yb)-11:int(yb)-7].mean(0); tx=groups(v[int(xl)+4:],.5)+int(xl)+4; h=D[:,int(xl)+8:int(xl)+12].mean(1); ty=groups(h[4:int(yb)-4],.5)+4; print('long ticks x',tx,'y',ty)
X=np.polyfit(tx[:6],35+5*np.arange(6),1); Y=np.polyfit(ty,[4,3.5,3,2.5,2,1.5,1,0],1)
print('T residuals',np.round(np.polyval(X,tx[:6])-(35+5*np.arange(6)),3),'r residuals',np.round(np.polyval(Y,ty)-np.array([4,3.5,3,2.5,2,1.5,1,0]),4),'px size',X[0],Y[0])
G={800:[(440,1150),(480,1030),(515,880),(545,700),(575,480),(600,330),(640,130),(660,102),(685,94),(710,98),(740,145),(765,185),(790,270),(820,385),(850,455),(875,515),(905,615),(950,750),(1000,880),(1030,950),(1080,1020),(1130,1085),(1200,1150),(1270,1195),(1340,1227),(1400,1246),(1500,1267),(1600,1278),(1700,1283)],
400:[(480,1065),(520,930),(560,780),(600,682),(625,657),(650,648),(680,667),(715,705),(765,785),(800,835),(835,908),(880,970),(930,1037),(970,1090),(1030,1146),(1100,1190),(1150,1214),(1220,1240),(1300,1255),(1400,1270),(1500,1278),(1650,1284)],
200:[(480,1105),(530,1010),(560,957),(580,942),(600,937),(630,943),(660,960),(690,987),(725,1028),(765,1060),(825,1115),(880,1148),(920,1172),(960,1198),(1020,1226),(1080,1243),(1200,1263),(1300,1272),(1400,1278),(1600,1284)],
100:[(470,1158),(510,1132),(550,1108),(575,1100),(600,1104),(660,1130),(735,1172),(765,1183),(810,1206),(880,1229),(960,1249),(1040,1262),(1150,1272),(1300,1279),(1500,1284)],
50:[(430,1222),(480,1200),(520,1194),(560,1190),(600,1194),(660,1213),(730,1234),(830,1255),(960,1271),(1060,1278),(1200,1282),(1400,1284)]}
out={}
for k,w in G.items():
    q=(np.array(w,float)-.5)/2; t=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))]; u=np.arange(0,t[-1],1.); Q=np.c_[PchipInterpolator(t,q[:,0])(u),PchipInterpolator(t,q[:,1])(u)]
    for h_,sm in ((4,4),(3,3),(2.2,2),(2,1.5),(2,1.5)):
        d=np.gradient(Q,axis=0); d/=np.hypot(*d.T)[:,None]; N=np.c_[-d[:,1],d[:,0]]; o=np.arange(-2*h_,2*h_+.01,.25)
        S=map_coordinates(D,[Q[:,1:]+o*N[:,1:],Q[:,:1]+o*N[:,:1]],order=1)*np.exp(-(o/h_)**2); off=(S*o).sum(1)/(S.sum(1)+.5); Q=Q+gaussian_filter1d(off,sm)[:,None]*N
    i=np.argsort(Q[:,0]); Q=Q[i]; out[str(k)]=np.c_[np.polyval(X,Q[:,0]),np.polyval(Y,Q[:,1])]
    T,r=out[str(k)].T; print(k,'peak %.3f at %.2f K, area above the first point %.2f ML (dose %.2f), last r %.4f, last shift %.2f px'%(r.max(),T[r.argmax()],np.trapezoid(r,T)/.6,4.3*k/50,r[-6:].mean(),abs(off).max()))
with open('data/zubkov2007_fig9.csv','w') as f:
    f.write('film_ML,T_K,rate_ML_s\n')
    for k in ('50','100','200','400','800'): f.writelines(f'{k},{t:.3f},{r:.5f}\n' for t,r in out[k])
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
f,a=plt.subplots(1,2,figsize=(18,9))
for x in a:
    x.imshow(1-D,cmap='gray',alpha=.5)
    for (k,z),c in zip(out.items(),'rbgmc'): x.plot((z[:,0]-X[1])/X[0],(z[:,1]-Y[1])/Y[0],c,lw=.8)
a[0].set(xlim=(180,560),ylim=(655,20)); a[1].set(xlim=(330,880),ylim=(655,540),aspect='auto'); f.tight_layout(); f.savefig('check_fig9.png',dpi=75)


# the band of merged tails: the 50 ML film is its lower edge, the 800 ML film its upper edge
def edge(x,up):
    c=D[600:652,int(x)]; i=np.where(c>.5)[0]; i=i[i<50]
    g=np.split(i,np.where(np.diff(i)>1)[0]+1); g=[q for q in g if len(q)]; q=g[0] if up else g[-1]
    if up: a=q[0]; return 600+a-(c[a]-.5)/(c[a]-c[a-1]) 
    a=q[-1]; return 600+a+(c[a]-.5)/(c[a]-c[a+1])
print('band thickness where one curve is alone, 800 at column 640 and band at the far end'); 
for x in (560,600,640,680,850,870,890): print(x,round(np.polyval(X,x),1),'upper %.2f lower %.2f'%(edge(x,1),edge(x,0)))
for up,nm,x0 in ((0,'50 lower',430),(1,'800 upper',640)):
    print(nm,[(round(float(np.polyval(X,x)),1),round(float(np.polyval(Y,edge(x,up))),4)) for x in range(x0,896,20)])
