"""Render committed validation data without W&B access or training dependencies.

Usage from the repository root: python docs/results/plot_learning_curves.py
Requires matplotlib; numpy is installed as a matplotlib dependency.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

docs = Path(__file__).resolve().parents[1]
out = docs / "assets"
out.mkdir(exist_ok=True)
data = json.loads((Path(__file__).parent / "learning-curves.json").read_text())
labels = {"trajectory_grpo":"Trajectory GRPO", "ppo_gae":"PPO-GAE", "double_dqn":"Double DQN", "ppo_mc":"PPO-MC", "a2c":"A2C"}
colors = {"trajectory_grpo":"#00876c", "ppo_gae":"#3268b8", "double_dqn":"#db8e16", "ppo_mc":"#9253a1", "a2c":"#cf514c"}
curves = {a:np.array([(r["collections"],r["mean_cost"],r["seed_sd"],r["seeds"]) for r in data["curves"][a]]) for a in labels}
perseed = {a:{seed:[(r["collections"],r["mean_cost"]) for r in rows] for seed,rows in data["per_seed"][a].items()} for a in labels}

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.grid':True,'grid.alpha':.2,'figure.facecolor':'white'})
def draw(ax,a,subset=None,label=True):
 q=curves[a];q=q if subset is None else q[q[:,0]>=subset]
 xx=q[:,0]*384/1e6;mean=q[:,1];sd=q[:,2];c=colors[a]
 if len(q)>1:
  ax.plot(xx,mean,color=c,lw=2,ls='--' if a=='ppo_gae' else '-',marker='o',ms=3,label=labels[a] if label else None)
  ax.fill_between(xx,mean-sd,mean+sd,color=c,alpha=.11)
 else:ax.errorbar(xx,mean,yerr=sd,color=c,fmt='D',ms=7,capsize=5,label=labels[a]+' (final only)' if label else None)
 ax.axhline(616.458984375,color='#69717c',lw=1,ls=':',label='CBS' if a=='trajectory_grpo' and label else None)
 ax.set_xlabel('Environment decisions (millions)');ax.set_ylabel('Mean 14-day validation cost (lower is better)')
fig,axs=plt.subplots(1,2,figsize=(13.6,5.5),layout='constrained')
for a in labels:draw(axs[0],a);draw(axs[1],a,1000)
axs[0].set_title('Full recorded validation comparison');axs[1].set_title('Later training: 1,000 collections onward')
axs[0].set_xlim(-.02,1.19);axs[1].set_xlim(.36,1.19)
axs[0].set_ylim(250,1850);axs[1].set_ylim(330,1200)
axs[0].legend(loc='upper right',fontsize=9)
for ax in axs:
 sec=ax.secondary_xaxis('top',functions=(lambda v:v*1e6/384,lambda v:v*384/1e6));sec.set_xlabel('Collection count (32 episodes / 384 decisions each)');sec.set_xticks([0,1000,2000,3000] if ax is axs[0] else [1000,1500,2000,2500,3000])
fig.suptitle('Inventory RL: does more training still help?',fontsize=17,fontweight='bold')
fig.supxlabel('Mean ± seed SD (5 seeds), same 512 validation cases. Dashed PPO-GAE: independent budget trials, not one continuous run.\nPPO-MC has only final validation; intermediate validation is unavailable. Beyond 2,200: PPO-GAE only. History: 2026-11-27; final metrics checked: 2026-11-30 KST.',fontsize=9)
fig.savefig(out/'validation-overview.png',dpi=180);fig.savefig(out/'validation-overview.svg');plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(12.4,8),layout='constrained')
for ax,a in zip(axs.flat,['trajectory_grpo','double_dqn','a2c','ppo_gae']):
 for seed,points in perseed[a].items():
  q=np.array(sorted((u,v) for u,v in points if u>=1000));ax.plot(q[:,0],q[:,1],color=colors[a],alpha=.17,lw=.8)
 q=curves[a];q=q[q[:,0]>=1000];ax.plot(q[:,0],q[:,1],color=colors[a],lw=2.3,marker='o',ms=4,ls='--' if a=='ppo_gae' else '-')
 ax.fill_between(q[:,0],q[:,1]-q[:,2],q[:,1]+q[:,2],color=colors[a],alpha=.13)
 ax.set(title=labels[a],xlabel='Collection count',ylabel='Validation cost');ax.set_xticks([1000,1400,1800,2200,2600,3000] if a=='ppo_gae' else [1000,1400,1800,2200])
 ax.annotate(f'Final: {q[-1,1]:.1f}',xy=q[-1,:2],xytext=(-85,18),textcoords='offset points',color=colors[a],fontweight='bold',arrowprops={'arrowstyle':'-','color':colors[a]})
fig.suptitle('Late-stage validation: separate y-axis scales',fontsize=16,fontweight='bold')
fig.supxlabel('Thin lines: individual seeds. Thick lines: mean; bands: seed SD. All points are observed, with no curve fitting.\nPPO-GAE points are independent budget trials. PPO-MC omitted here because it lacks intermediate validation.',fontsize=9)
fig.savefig(out/'validation-late-stage.png',dpi=180);plt.close(fig)
svg = out / "validation-overview.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
print("Rendered validation-overview.png, validation-overview.svg, validation-late-stage.png")
