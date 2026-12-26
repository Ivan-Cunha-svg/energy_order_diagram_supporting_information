"""Digitizes the measured points of Figs. 5 and 6 of Tait et al., J. Chem. Phys. 122, 164708 (2005).

Fig. 5: five initial coverages at 0.6 K/s. Fig. 6: one initial coverage and several heating rates. Six n-alkanes on
MgO(100); decane was left out. The curves at 0.3 K/s (C1 to C4) and 0.07 K/s (C6, C8) are too low on the scale of the
figure: they are in the CSV but not in the analysis.

The images of the PDF are 300 dpi, black and white. Each measured point is a disc of about 7 px; the line (the authors'
simulation) is about 3 px wide. Steps: axes from the ticks; discs by correlation with a filled disc minus a ring; path
that joins the discs of each curve from its maximum, with regular spacing in T and a convex tail. Where the tails of
Fig. 5 merge, the largest dose is the upper edge of the band, the smallest the lower edge, and the others stay between
them in the order of the doses.
Output: data/tait2005_fig5_fig6.csv and, with --show FOLDER, the overlays for a check by eye.
Usage: python3 tait2005_digitize.py ARTICLE.pdf [--show FOLDER]    (needs pdfimages, from poppler)
The PDF of the article is not distributed here; the CSV is, so this script is needed only to repeat the digitization.
"""
import csv, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

HERE = Path(__file__).parent
def images(pdf):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdfimages", "-png", str(pdf), d + "/i"], check=True)
        return {f: np.array(Image.open(f"{d}/i-{n}.png").convert("L")) < 128 for f, n in ((5, "007"), (6, "008"))}
IM = {}

P=('CH4','C2H6','C3H8','C4H10','C6H14','C8H18','C10H22')
def lin(p,v): 
    b,a=np.polyfit(p,v,1); return b,a,np.abs(np.polyval([b,a],p)-v).max()
# (box y0,y1,x0,x1) ; T ticks ; rate ticks (mean px, right/left)
F5={'CH4':((10,420,131,687),([240,352.5,466,578.5],[42,44,46,48]),([34,95.3,156.5,218,279.3,340.5,402],np.arange(6,-1,-1)*.03)),
'C2H6':((497,905,131,688),([239.5,353,465.5,578.5],[68,71,74,77]),([526.5,586.5,646,705.5,764.5,824,884],np.arange(6,-1,-1)*.02)),
'C3H8':((985,1394,134,691),([242.5,355.5,469,581.5],[84,88,92,96]),([1013,1085.3,1157.8,1230,1302,1375],np.arange(5,-1,-1)*.02)),
'C4H10':((1477,1884,137,694),([246.3,359,471.8,584.8],[100,105,110,115]),([1517.5,1605,1691.5,1778.8,1866],np.arange(4,-1,-1)*.02)),
'C6H14':((8,417,808,1364),([898,992,1085.8,1180,1273.8],[130,135,140,145,150]),([55.3,113.3,170.5,227.8,285.3,342.5,399.5],np.arange(6,-1,-1)*.01)),
'C8H18':((497,906,808,1366),([844.5,1006,1168,1329],[155,165,175,185]),([539.8,598.5,656,714.5,773,830.8,888.5],np.arange(6,-1,-1)*.01)),
'C10H22':((985,1394,808,1364),([945.3,1086,1227.3],[190,200,210]),([1016,1076,1136,1196,1255,1315],np.arange(6,0,-1)*.01))}
F6={'CH4':((9,421,109,670),([186,267.5,348.8,429.8,511.8,593],[42,44,46,48,50,52]),([47,119,190.8,262.3,333.3],np.arange(5,0,-1)*.1)),
'C2H6':((504,916,107,670),([292.8,388,483.3,577.8],[73,76,79,82]),([527,620.5,714,806.8],np.arange(4,0,-1)*.2)),
'C3H8':((1001,1413,106,669),([207.5,313.3,419.3,524.8,630.3],[85,90,95,100,105]),([1058.3,1171,1283.8],np.arange(3,0,-1)*.1)),
'C4H10':((1500,1913,105,668),([142.8,248.8,354.5,460.3,566],[100,105,110,115,120]),([1533.3,1624.5,1715,1805.5],np.arange(4,0,-1)*.1)),
'C6H14':((7,420,801,1363),([878.3,1041.5,1204],[130,140,150]),([28.3,82,136,189.5,242.5,296.3,350.5],np.arange(7,0,-1)*.01)),
'C8H18':((505,918,802,1364),([875.5,1029.5,1183.8,1337.5],[160,170,180,190]),([507,556,605.3,654.5,704.3,754,803,852.8],np.arange(8,0,-1)*.01)),
'C10H22':((999,1412,801,1364),([940,1082.5,1225],[190,200,210]),([1060.5,1170.8,1281.8],np.arange(3,0,-1)*.01))}
B6={**{k:(.3,.5,1.,3.,5.) for k in ('CH4','C2H6','C3H8','C4H10')},**{k:(.07,.3,.6,1.) for k in ('C6H14','C8H18','C10H22')}}
class Pan:
    def __init__(s,fig,g):
        s.box,(px,Tv),(py,rv)=(F5 if fig==5 else F6)[g]; s.fig=fig;s.g=g
        s.bT,s.aT,s.eT=lin(px,Tv); s.br,s.ar,s.er=lin(py,rv)
        s.A=IM[fig]
    def T(s,x): return s.aT+s.bT*np.asarray(x)
    def r(s,y): return s.ar+s.br*np.asarray(y)
    def x(s,T): return (np.asarray(T)-s.aT)/s.bT
    def y(s,r): return (np.asarray(r)-s.ar)/s.br
def score(A,rad=4.0):
    """dark fraction in a disc and in the ring around it"""
    yy,xx=np.mgrid[-7:8,-7:8];d=np.hypot(yy,xx)
    din=(d<=rad).astype(float);din/=din.sum();an=((d>rad+.8)&(d<=rad+2.3)).astype(float);an/=an.sum()
    a=A.astype(float);return fftconvolve(a,din,mode='same'),fftconvolve(a,an,mode='same')
S6={'C3H8':[(1060,43),(962,532),(793,956),(727,1066),(673,1113)],'C4H10':[(1144,58),(1048,476),(832,949),(724,1068),(661,1111)],
'C2H6':[(1156,40),(1048,487),(838,931),(694,1054),(622,1111)],'CH4':[(1072,88),(966,484),(790,928),(667,1054),(589,1105)],
'C6H14':[(959,43),(874,503),(742,829),(508,1096)],'C8H18':[(988,46),(876,532),(730,874),(514,1105)]}
S5={'C3H8':[(1117,55),(1057,406),(1000,643),(976,880),(1060,1024)],'C4H10':[(1081,64),(1045,283),(979,649),(964,871),(1225,1048)],
'C2H6':[(1123,43),(1090,238),(1042,532),(907,853),(1159,1080)],'CH4':[(1132,43),(1120,216),(1054,556),(927,844),(1138,1123)],
'C6H14':[(1087,37),(1042,310),(1009,598),(1007,880),(1159,1021)],'C8H18':[(1066,94),(1066,409),(1036,673),(1054,880),(1085,991)]}
DX={(5,g):[28/3.]*5 for g in S5}; DX[5,'C6H14']=[34/3]*5; DX[5,'C8H18']=[26.5/3]*5;DX[5,'C2H6']=[28.5/3]*5;DX[5,'CH4']=[27/3]*5
DX.update({(6,'C3H8'):[44/3,25/3,47/3,41/3,41/3],(6,'C4H10'):[37/3,22/3,35.5/3,50/3,51/3],(6,'C2H6'):[21.5/3,25.5/3,36/3,34/3,34/3],
(6,'CH4'):[50/3,30/3,61/3,63/3,57/3],(6,'C6H14'):[25.5/3,30/3,49/3,50/3],(6,'C8H18'):[27.5/3,32.5/3,49/3,48.5/3]})
def cand(p):
    I,O=score(p.A); S=I-.35*O; y0,y1,x0,x1=p.box
    pk=(I>.80)&(maximum_filter(S,3)==S)
    ys,xs=np.where(pk[y0+4:y1-8,x0+2:x1-1]); ys+=y0+4; xs+=x0+2
    # subpixel centre: centroid of the 3x3 score
    cy=[];cx=[]
    for y,x in zip(ys,xs):
        w=S[y-1:y+2,x-1:x+2]-S[y-1:y+2,x-1:x+2].min()+1e-6; w=w**2
        cy.append(y+(w.sum(1)@[-1,0,1])/w.sum()); cx.append(x+(w.sum(0)@[-1,0,1])/w.sum())
    return np.array(cx),np.array(cy),S[ys,xs]
def walk(C,i0,dx0,sg,xe,beam=60):
    X,Y,S=C
    B=[(0.,[i0])];done=[]
    while B:
        N=[]
        for c,pth in B:
            i=pth[-1]
            if (xe-X[i])*sg<dx0*.8: done.append((c/len(pth),pth));continue
            d=(X-X[i])*sg; J=np.where((d>.45*dx0)&(d<1.6*dx0)&(np.abs(Y-Y[i])<90))[0]
            if len(pth)==1: ye=np.full(len(J),Y[i]);sc=12.
            else:
                k=pth[-2];m1=(Y[i]-Y[k])/(X[i]-X[k])
                if len(pth)>2:
                    l=pth[-3];m0=(Y[k]-Y[l])/(X[k]-X[l]);m1=m1+.6*(m1-m0)
                ye=Y[i]+m1*(X[J]-X[i]);sc=2.5+.25*abs(m1)*dx0
            e=((Y[J]-ye)/sc)**2
            if len(pth)>5:
                yy=Y[pth];xx=X[pth];sl=(yy[2:]-yy[:-2])/np.abs(xx[2:]-xx[:-2]);mx=sl.max();cu=sl[-1]
                if mx>.5 and cu<.75*mx:   # convex tail: the fall cannot speed up again
                    sn=(Y[J]-yy[-2])/np.abs(X[J]-xx[-2]); e=e+np.where(sn>cu+.12,((sn-cu-.12)/.10)**2,0)
            e=np.where(e>9,9+np.sqrt(np.maximum(e-9,0))*3,e)
            m=(Y[J]-Y[i])
            mono=np.where(m<-(1.6+(3.0 if len(pth)<4 else 0)),6+((m+1.6)/2.)**2,0)
            q=mono+.5*e+((d[J]-dx0)/(.18*dx0))**2*.5+ (0.72-S[J])*14
            for j,a in zip(J,q): N.append((c+a,pth+[j]))
        N.sort(key=lambda t:t[0]/len(t[1])); seen=set();B=[]
        for c,p in N:
            key=tuple(p[-2:])
            if key in seen: continue
            seen.add(key);B.append((c,p))
            if len(B)>=beam: break
    return min(done,key=lambda t:t[0])[1] if done else [i0]
def tails(p,out):
    """Fig. 5: where the tails merge, use the band: the largest dose is the upper edge, the smallest the lower."""
    y0,y1,x0,x1=p.box;S=p.A[y0+14:y1-14,:]
    def env(x):
        c=S[:,int(round(x))-1:int(round(x))+2].any(1);w=np.where(c)[0]
        return (w[0]+y0+14+3.6,w[-1]+y0+14-3.6) if len(w) else (np.nan,np.nan)
    ap=out[0][0][np.argmin(out[0][1])]
    new=[None]*5
    gx=np.arange(ap,x1-9);G=np.array([env(v) for v in gx])
    for k in (0,4):
        x,y=out[k][0].copy(),out[k][1].copy();bad=False
        for i in range(len(x)):
            if x[i]>ap+4:
                j=int(np.clip(round(x[i]-ap),0,len(gx)-1));t,b=G[j]
                if k==0:
                    bad=bad or np.hypot(gx-x[i],G[:,0]-y[i]).min()>4.5
                    if bad: y[i]=t
                elif y[i]<b-3.5: y[i]=b
        new[k]=(x,y)
    for k in (1,2,3):
        x,y=out[k][0].copy(),out[k][1].copy();pk=x[np.argmin(y)];f=None;fu=k/4.
        for i in range(len(x)):
            if x[i]<=pk+10: continue
            t=np.interp(x[i],*new[0]);b=np.interp(x[i],*new[4]);up=np.interp(x[i],*new[k-1]);lo=np.interp(x[i],*out[k+1])
            if f is None and x[i]>ap and (y[i]-up<4 or lo-y[i]<5 or b-t<14) or f is None and b-y[i]<5:
                f=(k/4.+np.clip(fu,0,1))/2
            if f is not None: y[i]=t+f*(b-t)
            else: fu=(y[i]-t)/(b-t)
        new[k]=(x,y)
    return new
def run(f,g,show=None):
    p=Pan(f,g);C=cand(p);y0,y1,x0,x1=p.box;out=[]
    for n,(sx,sy) in enumerate((S5 if f==5 else S6)[g]):
        i0=np.argmin(np.hypot(C[0]-x0-sx/3+.3,C[1]-y0-sy/3+.3)); dx=DX[f,g][n]
        a=walk(C,i0,dx,1,x1-3);b=walk(C,i0,dx,-1,x0+3)
        idx=b[::-1]+a[1:]; out.append((C[0][idx],C[1][idx]))
    if f==5: out=tails(p,out)
    if show:
        k=3;im=np.repeat(np.repeat(np.where(p.A[y0:y1,x0:x1,None],np.uint8([190]*3),np.uint8([255]*3)),k,0),k,1).copy()
        im=Image.fromarray(im);d=ImageDraw.Draw(im);col=['red','blue','green','magenta','black']
        for (x,y),c in zip(out,col):
            q=[((a-x0+.5)*k,(b-y0+.5)*k) for a,b in zip(x,y)];d.line(q,fill=c)
            for a,b in q:d.ellipse((a-4,b-4,a+4,b+4),outline=c,width=2)
        im.save(f'{show}/tait_fig{f}_{g}.png')
    return p,out

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    IM.update(images(sys.argv[1]))
    show = sys.argv[sys.argv.index("--show") + 1] if "--show" in sys.argv else None
    with open(HERE / "data/tait2005_fig5_fig6.csv", "w", newline="") as h:
        w = csv.writer(h); w.writerow(["figure", "gas", "curve", "beta_K_s", "T_K", "rate_ML_s", "px_T_K", "px_rate_ML_s"])
        for f, S in ((5, S5), (6, S6)):
            for g in S:
                p, o = run(f, g, show); bs = [.6] * 5 if f == 5 else B6[g][::-1]
                for k, ((x, y), b) in enumerate(zip(o, bs)):
                    for T, r in sorted(zip(p.T(x), p.r(y))):
                        w.writerow([f, g, k + 1, b, f"{T:.3f}", f"{r:.5f}", f"{abs(p.bT):.4f}", f"{abs(p.br):.6f}"])
                print(f, g, "error of the axes: T %.3f K, rate %.5f ML/s; points per curve" % (p.eT, p.er), [len(x) for x, _ in o])
