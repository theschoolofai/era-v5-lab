"""Render the explanatory DT3 experiment map; no new experimental measurements."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT=Path(__file__).resolve().parent
fig,ax=plt.subplots(figsize=(17,11));fig.patch.set_facecolor('#ffffff');ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
blue='#245ea8';orange='#b56618';ink='#172b42';gray='#526174'
def box(x,y,w,h,title,body,color=blue,fill='#eef4fc',size=12):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.009',facecolor=fill,edgecolor=color,linewidth=1.5,zorder=2))
 ax.text(x+.012,y+h-.025,title,ha='left',va='top',fontsize=14,fontweight='bold',color=color,zorder=3)
 ax.text(x+.012,y+h-.064,body,ha='left',va='top',fontsize=size,color=ink,linespacing=1.5,zorder=3)
def arrow(a,b,color=blue,dashed=False):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=15,linewidth=1.8,color=color,linestyle='--' if dashed else '-',zorder=1))
ax.text(.025,.98,'G5 growth study: where each comparison enters',fontsize=23,fontweight='bold',color=ink,va='top')
ax.text(.025,.935,'Run 2 reuses the trained Run 1 dense checkpoints. Arrows show checkpoint ancestry, not distributed execution.',fontsize=12,color=gray,va='top')
for x,title,count in [( .03,'1  DENSE SOURCE','52.63M parameters'),(.255,'2  UPCYCLE','52.67M parameters'),(.50,'3  DEPTH GROWTH','62.91M parameters'),(.78,'4  EXPERT GROWTH','92.46M parameters')]:
 ax.text(x,.885,title,fontsize=12,fontweight='bold',color=ink);ax.text(x,.858,count,fontsize=11,color=gray)
box(.03,.47,.17,.26,'Trained dense','8 layers; width 768\nOne FFN, width 1,536\n~1M targets per seed\n\nSame seed-matched parent\nfor both sharing branches',size=11.5)
box(.255,.66,.19,.17,'Fixed shared channels','Copy first 256 channels\n8 routed experts, top-2\nOne always-on shared expert',size=11.5)
box(.255,.375,.19,.17,'Informed shared channels','Training-only calibration\nSame routed/shared widths\nDifferent inherited selection',orange,'#fff5e9',11.5)
box(.50,.66,.21,.17,'Test two depth maps','8 → 10 layers\nTerminal and interior endings\nTerminal parent predeclared\nfor the next growth stage',size=11.5)
box(.50,.375,.21,.17,'Test two depth maps','Same depth comparison\nwithin informed lineage\nInterior stays diagnostic',orange,'#fff5e9',11.5)
box(.78,.66,.19,.17,'Final policies A / C','8 → 16 routed experts\nA: protected sampling\nC: + distinct-family rule\nSame expansion initializer',size=11.5)
box(.78,.375,.19,.17,'Final policies B / D','8 → 16 routed experts\nB: protected sampling\nD: + distinct-family rule\nSame expansion initializer',orange,'#fff5e9',11.5)
arrow((.20,.65),(.25,.745));arrow((.20,.53),(.25,.46),orange)
arrow((.447,.745),(.496,.745));arrow((.447,.46),(.496,.46),orange)
arrow((.714,.745),(.775,.745));arrow((.714,.46),(.775,.46),orange)
# Run 3 starts from the trained depth parent, not a trained final-policy endpoint.
ax.plot([.72,.743,.743],[.70,.70,.282],color=blue,linewidth=1.7,linestyle='--',zorder=1)
arrow((.743,.282),(.743,.264),blue,True)
box(.49,.105,.48,.15,'Run 3: separate LR warm-up screen','Reuse fixed terminal-depth parent; fresh 8 → 16 conversion\nCold-reset all optimizer groups; compare 0% / 1% / 5% warm-up\nSame initializer, data prefix and exposure within each seed',size=11.5)
box(.03,.105,.40,.15,'How to read the quality experiments','Run 2: 20 continuations, 4 final policies, 2 seeds\n2.75M requested targets per continuation; early screens\nAlways-on shared expert retained at all MoE stages',color='#526174',fill='#f4f6f8',size=11.5)
ax.text(.03,.32,'A/C and B/D compare protection within a lineage.\nB/A compares the shared-selection lineage.\nAcross Run 1 and Run 2, other conditions also changed.',fontsize=11,color=gray,va='top',linespacing=1.5)
ax.add_patch(FancyBboxPatch((.03,.015),.94,.055,boxstyle='round,pad=0.008',facecolor='#f4f6f8',edgecolor='#8b97a4'))
ax.text(.042,.054,'SEPARATE ENGINEERING EVIDENCE',fontsize=10,fontweight='bold',color=gray,va='top')
ax.text(.042,.033,'Earlier trained-stage recovery + current tiny synthetic GPU kill/resume checks. These do not establish growth quality or eight-GPU fit.',fontsize=10.5,color=ink,va='top')
fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
out=ROOT/'figures';out.mkdir(exist_ok=True)
for ext in ['png','svg']:fig.savefig(out/f'study-overview.{ext}',dpi=170,facecolor='white')
plt.close(fig)
