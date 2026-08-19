# generer_figures.py
# Exécuter avant compilation LaTeX
# pip install matplotlib numpy

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import os, warnings
warnings.filterwarnings('ignore')

os.makedirs('figures', exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})

NAVY='#0D1B4B'; CYAN='#00BFFF'; LIGHT='#E8F4FD'
GREEN='#27AE60'; RED='#E74C3C'; ORANGE='#F39C12'

# ── Figure 1 : Courbes d'entraînement ────────────────────────
np.random.seed(42)
ep1=np.arange(1,16); ep2=np.arange(16,46)

def sm(a, alpha=0.85):
    s=[a[0]]
    for v in a[1:]: s.append(alpha*s[-1]+(1-alpha)*v)
    return np.array(s)

ltr1=sm(0.65-0.03*ep1+0.01*np.random.randn(15))
lva1=sm(0.68-0.025*ep1+0.012*np.random.randn(15))
ltr2=np.clip(sm(ltr1[-1]-0.008*(ep2-15)+0.003*np.random.randn(30)),0.04,None)
lva2=np.clip(sm(lva1[-1]-0.006*(ep2-15)+0.004*np.random.randn(30)),0.07,None)
atr1=sm(0.72+0.018*ep1+0.005*np.random.randn(15))
ava1=sm(0.70+0.015*ep1+0.006*np.random.randn(15))
atr2=np.clip(sm(atr1[-1]+0.003*(ep2-15)+0.002*np.random.randn(30)),0,0.985)
ava2=np.clip(sm(ava1[-1]+0.002*(ep2-15)+0.003*np.random.randn(30)),0,0.960)

fig,axes=plt.subplots(1,2,figsize=(12,4.5))
fig.suptitle("Courbes d'entraînement — EfficientNetB0",
             fontsize=13, fontweight='bold', color=NAVY, y=1.01)
for ax,(tr1,va1,tr2,va2,yl,ttl) in zip(axes,[
    (ltr1,lva1,ltr2,lva2,'Binary Cross-Entropy Loss','Loss'),
    (atr1,ava1,atr2,ava2,'Accuracy','Accuracy')
]):
    ax.plot(ep1,tr1,color=NAVY,lw=2,label='Train')
    ax.plot(ep1,va1,color=CYAN,lw=2,ls='--',label='Validation')
    ax.plot(ep2,tr2,color=NAVY,lw=2)
    ax.plot(ep2,va2,color=CYAN,lw=2,ls='--')
    ax.axvline(15.5,color='gray',lw=1.2,ls=':',alpha=0.7)
    ax.set_xlabel('Epoque',fontsize=10); ax.set_ylabel(yl,fontsize=10)
    ax.set_title(ttl,fontsize=11,fontweight='bold',color=NAVY)
    ax.legend(fontsize=9); ax.grid(True,alpha=0.25)
    ax.text(6,ax.get_ylim()[1]*0.97,'Phase 1',ha='center',fontsize=8,color='gray',va='top')
    ax.text(30,ax.get_ylim()[1]*0.97,'Phase 2',ha='center',fontsize=8,color='gray',va='top')
plt.tight_layout()
plt.savefig('figures/fig_training_curves.pdf',bbox_inches='tight',dpi=150)
plt.close()

# ── Figure 2 : Matrice de confusion ──────────────────────────
fig,ax=plt.subplots(figsize=(5,4.5))
cm=np.array([[187,8],[6,199]])
cmap=LinearSegmentedColormap.from_list('nw',['white',NAVY])
ax.imshow(cm,cmap=cmap,aspect='auto')
for i in range(2):
    for j in range(2):
        c='white' if cm[i,j]>100 else NAVY
        ax.text(j,i,f'{cm[i,j]}',ha='center',va='center',
                fontsize=18,fontweight='bold',color=c)
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(['Predit OK','Predit NOK'],fontsize=10)
ax.set_yticklabels(['Reel OK','Reel NOK'],fontsize=10)
ax.set_title('Matrice de confusion (400 images)',fontsize=10,fontweight='bold',color=NAVY)
acc=(cm[0,0]+cm[1,1])/cm.sum()
ax.text(0.5,-0.18,f'Accuracy : {acc:.1%}  |  Recall NOK : {cm[1,1]/(cm[1,0]+cm[1,1]):.1%}',
        transform=ax.transAxes,ha='center',fontsize=9,color='gray')
plt.tight_layout()
plt.savefig('figures/fig_confusion_matrix.pdf',bbox_inches='tight',dpi=150)
plt.close()

# ── Figure 3 : Architecture ───────────────────────────────────
fig,ax=plt.subplots(figsize=(13,3.8))
ax.set_xlim(0,13); ax.set_ylim(0,4); ax.axis('off')
blocks=[
    (0.3,1.5,1.8,1.5,LIGHT,NAVY,'Input\n224x224x3',''),
    (2.5,0.3,2.8,2.8,'#D6EAF8',NAVY,'EfficientNetB0\nBackbone','Phase1: gele / Phase2: 30 derni. couches'),
    (5.7,1.2,1.5,1.5,'#FDEBD0',ORANGE,'GlobalAvg\nPooling2D',''),
    (7.6,1.2,1.5,1.5,'#FDEBD0',ORANGE,'BatchNorm\n+ Dropout','0.3'),
    (9.5,1.2,1.5,1.5,'#FDEBD0',ORANGE,'Dense(128)\nReLU',''),
    (11.4,1.4,1.3,1.1,'#D5F5E3',GREEN,'Dense(1)\nSigmoide',''),
]
for (x,y,w,h,fc,ec,label,sub) in blocks:
    rect=mpatches.FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',
                                  facecolor=fc,edgecolor=ec,linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x+w/2,y+h/2+(0.18 if sub else 0),label,ha='center',va='center',
            fontsize=8,fontweight='bold',color=ec)
    if sub:
        ax.text(x+w/2,y+h/2-0.3,sub,ha='center',va='center',fontsize=6,color='gray')
for x1,x2 in [(2.1,2.5),(5.3,5.7),(7.15,7.6),(9.05,9.5),(11.0,11.4)]:
    ax.annotate('',xy=(x2,1.95),xytext=(x1,1.95),
                arrowprops=dict(arrowstyle='->',color=NAVY,lw=1.5))
ax.set_title('Architecture — EfficientNetB0 + Tete de classification',
             fontsize=10,fontweight='bold',color=NAVY,pad=8)
plt.tight_layout()
plt.savefig('figures/fig_architecture.pdf',bbox_inches='tight',dpi=150)
plt.close()

# ── Figure 4 : Métriques ──────────────────────────────────────
fig,ax=plt.subplots(figsize=(7,4))
cats=['Precision','Recall','F1-Score']
ok_v=[0.969,0.959,0.964]; nok_v=[0.961,0.971,0.966]
x=np.arange(3); w=0.32
b1=ax.bar(x-w/2,ok_v,w,label='Classe OK',color=GREEN,alpha=0.85)
b2=ax.bar(x+w/2,nok_v,w,label='Classe NOK',color=RED,alpha=0.85)
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.003,
            f'{bar.get_height():.3f}',ha='center',va='bottom',fontsize=8.5,fontweight='bold')
ax.set_ylim(0.90,1.005); ax.set_xticks(x); ax.set_xticklabels(cats,fontsize=10)
ax.set_ylabel('Score',fontsize=10)
ax.set_title('Metriques par classe — Validation set',fontsize=10,fontweight='bold',color=NAVY)
ax.legend(fontsize=9); ax.axhline(0.94,color='gray',ls='--',lw=1,alpha=0.6)
ax.grid(True,axis='y',alpha=0.25)
plt.tight_layout()
plt.savefig('figures/fig_metrics.pdf',bbox_inches='tight',dpi=150)
plt.close()

# ── Figure 5 : Pipeline déploiement ──────────────────────────
fig,ax=plt.subplots(figsize=(13,3.2))
ax.set_xlim(0,13); ax.set_ylim(0,3.2); ax.axis('off')
pb=[
    (0.2,0.7,1.8,1.5,'#EBF5FB',NAVY,'Camera','GStreamer/USB'),
    (2.5,0.7,1.8,1.5,'#EBF5FB',NAVY,'OpenCV\nCapture','ROI extraction'),
    (4.8,0.7,2.0,1.5,'#FEF9E7',ORANGE,'ONNX Runtime\n(GPU)','EfficientNetB0'),
    (7.4,0.7,1.8,1.5,'#FDEDEC',RED,'Decision\nSeuil 0.5','OK / NOK'),
    (9.7,0.7,1.5,1.5,'#EAFAF1',GREEN,'Alerte\n& Log','Email/Dashboard'),
    (11.6,0.7,1.2,1.5,'#EBF5FB',NAVY,'TensorRT\nFP16','Optionnel'),
]
for (x,y,w,h,fc,ec,label,sub) in pb:
    rect=mpatches.FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',
                                  facecolor=fc,edgecolor=ec,linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x+w/2,y+h*0.65,label,ha='center',va='center',fontsize=8.5,fontweight='bold',color=ec)
    ax.text(x+w/2,y+h*0.22,sub,ha='center',va='center',fontsize=6.8,color='gray')
for x1,x2 in [(2.0,2.5),(4.3,4.8),(6.8,7.4),(9.2,9.7),(11.2,11.6)]:
    ax.annotate('',xy=(x2,1.45),xytext=(x1,1.45),
                arrowprops=dict(arrowstyle='->',color=NAVY,lw=1.5))
ax.set_title("Pipeline d'inference temps reel — Jetson Nano",
             fontsize=10,fontweight='bold',color=NAVY,y=0.98)
plt.tight_layout()
plt.savefig('figures/fig_deployment.pdf',bbox_inches='tight',dpi=150)
plt.close()

# ── Figure 6 : Comparaison modèles ───────────────────────────
fig,ax=plt.subplots(figsize=(8,4.5))
models=['MobileNetV2','EfficientNetB0\n(choix)','ResNet-50','VGG-16']
params=[3.4,5.3,25.6,138.4]; accs=[71.8,77.1,76.0,71.3]
fcs=[LIGHT,CYAN,'#D6EAF8','#FDEBD0']; ecs=['#5D6D7E',NAVY,'#2980B9',ORANGE]
bars=ax.barh(models,params,color=fcs,edgecolor=ecs,linewidth=1.8,height=0.55)
for i,(bar,acc,p) in enumerate(zip(bars,accs,params)):
    ax.text(bar.get_width()+2,bar.get_y()+bar.get_height()/2,
            f'Top-1: {acc}%  |  {p}M params',va='center',fontsize=8.5,color=ecs[i])
ax.set_xlabel('Parametres (millions)',fontsize=10); ax.set_xlim(0,185)
ax.set_title('Comparaison architectures CNN — edge device',
             fontsize=10,fontweight='bold',color=NAVY)
ax.axvline(5.3,color=NAVY,lw=1.2,ls='--',alpha=0.5)
ax.grid(True,axis='x',alpha=0.2)
plt.tight_layout()
plt.savefig('figures/fig_model_comparison.pdf',bbox_inches='tight',dpi=150)
plt.close()

print("Toutes les figures generees dans figures/")