"""Plot all paired folds from independently verified diagnostic results."""
from __future__ import annotations

import os
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def main():
    root=Path(os.environ.get('CRISP_CONTEXT_OUTPUT', str(Path(__file__).resolve().parents[2]/'outputs/r2-context-20261110')))
    verification=json.loads((root/'independent-result-verification.json').read_text())
    assert verification['formal_runs_verified']==30 and verification['verification_complete']
    pairs=read(root/'paired-results.csv')
    summary={r['environment']:r for r in read(root/'environment-summary.csv')}
    font=FontProperties(family='DejaVu Sans')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.spines.bottom':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,3,figsize=(10.8,4.7),sharey=True)
    colors=('#21618C','#C25B32')
    rooms={'E1':'Living room','E2':'Bedroom','E3':'Bathroom'}
    for ax,(env,name) in zip(axes,rooms.items()):
        group=[r for r in pairs if r['environment']==env]
        for i,r in enumerate(group):
            jitter=(i-2)*0.035
            y=[100*float(r['seen_macro_f1']),100*float(r['unseen_macro_f1'])]
            ax.plot([jitter,1+jitter],y,color='#C9D0D6',linewidth=1.1,zorder=2)
            ax.scatter([jitter,1+jitter],y,c=colors,s=32,edgecolors='white',linewidths=.5,zorder=4)
        for x,condition in enumerate(('seen','unseen')):
            mean=100*float(summary[env][condition+'_macro_f1_mean'])
            sd=100*float(summary[env][condition+'_macro_f1_std_population'])
            ax.errorbar(x,mean,yerr=sd,fmt='D',ms=7,color=colors[x],ecolor=colors[x],capsize=4,
                        elinewidth=1.8,markeredgecolor='white',markeredgewidth=.8,zorder=5)
        ax.set_xlim(-.3,1.3);ax.set_ylim(-1,105)
        ax.set_xticks([0,1],['Seen-environment training','Unseen-environment training'],fontproperties=font)
        ax.set_yticks([0,20,40,60,80,100]);ax.grid(axis='y',color='#E9EDF0',lw=.8,zorder=0)
        ax.tick_params(axis='both',length=0,pad=8)
        ax.set_title(f'{name}({env})',fontproperties=font,fontsize=12,pad=24)
        delta=float(summary[env]['delta_macro_f1_pp_mean'])
        ax.text(.5,1.015,f'Mean difference {delta:+.1f} percentage points',transform=ax.transAxes,
                ha='center',color='#52606A',fontproperties=font,fontsize=9)
    axes[0].set_ylabel('Macro-F1 (%)',labelpad=10)
    fig.suptitle('Recognition in an unseen room',fontproperties=font,fontsize=15,y=.985)
    fig.text(.5,.065,'Lines connect matched test groups; difference = seen minus unseen. Diamonds/error bars: five-fold mean +/- population SD.',
             ha='center',fontproperties=font,fontsize=9,color='#52606A')
    fig.text(.5,.025,'R3D-18; four activities shared by three rooms; test participants excluded from training and validation.',
             ha='center',fontproperties=font,fontsize=9,color='#52606A')
    fig.subplots_adjust(left=.075,right=.98,top=.79,bottom=.2,wspace=.16)
    out=root/'figures';out.mkdir(exist_ok=True)
    fig.savefig(out/'paired-environment-diagnostic-en.png',dpi=220,facecolor='white')
    fig.savefig(out/'paired-environment-diagnostic-en.pdf',facecolor='white')
    plt.close(fig)
    print(str((out/'paired-environment-diagnostic-en.png').resolve()))


if __name__=='__main__':
    main()
