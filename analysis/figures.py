"""Box plots for the fixed mechanisms and the structured online comparison."""
import hashlib, math
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,Patch
from matplotlib.colors import to_rgb,to_rgba
from matplotlib.ticker import FuncFormatter
import numpy as np
from .methods import COLORS, FAMILY, FOCUS, GUIDE, LABELS, na, order, ratio, tag, estimator, tau
INK='#192F40'; AXIS='#62778B'; GRID='#DFE6EB'
WIDTH=7.
TITLES=['Stationary','Deterministic switching','Random piecewise stationary']
HEAD=['80 actions, 30 mediators','30 actions, 80 mediators','60 actions, 60 mediators']
GUIDE_COLOR=COLORS[GUIDE]; DASH=(0,(3.4,2.7)); ALPHA=.52
mpl.rcParams.update({
    'figure.facecolor':'white','savefig.facecolor':'white','figure.dpi':124,
    'font.family':'DejaVu Sans','font.size':8.3,'mathtext.fontset':'dejavusans',
    'text.color':INK,'axes.labelcolor':INK,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':AXIS,'axes.linewidth':.53,'xtick.color':INK,'ytick.color':'#364F61',
    'pdf.fonttype':42,'ps.fonttype':42,'axes.axisbelow':True,'hatch.linewidth':.38,
    'axes.formatter.useoffset':False,'svg.fonttype':'none',
})
def tint(c,f):return 1-f*(1-np.array(to_rgb(c)))
def fill(a):
    f=a.startswith('frv_')
    return dict(facecolor=tint(COLORS[a],.105 if f else .24),edgecolor=COLORS[a],
                hatch='/////' if f else None)
def key(a):
    if a=='guide':
        h=Line2D([],[],ls=(0,(2.25,1.9)),lw=.86,color=to_rgba(GUIDE_COLOR,ALPHA),marker='o',ms=3,mew=.36,
                 mec='white',mfc=to_rgba(GUIDE_COLOR,.9))
        return h,'FRV median, τ = 0.0001'
    if a in FAMILY:
        return Patch(**fill(a),lw=.72),estimator(a)+'  τ = '+tau(a)
    return Patch(**fill(a),lw=.72),LABELS[a]
def keyrow(fig,series,height,heading=None,font=8.05,pad=1.3):
    handles,labs=zip(*[key(a) for a in series])
    leg=fig.legend(handles,labs,loc='center',bbox_to_anchor=(.50,height/fig.get_figheight()),
                   frameon=False,ncol=len(labs),handlelength=1.17,handletextpad=.43,
                   columnspacing=pad,fontsize=font,borderaxespad=0,borderpad=0)
    if heading:
        # Keep the family name on the same line as both pairs of methods.
        t=fig.text(0,height/fig.get_figheight(),heading,fontsize=font+.12,weight='normal',
                   ha='left',va='center')
        ren=fig.canvas.get_renderer()
        lw=leg.get_window_extent(ren).width
        tw=t.get_window_extent(ren).width
        gap=fig.dpi*.12
        pos=.5-(tw+gap+lw)/(2*fig.bbox.width)
        t.set_x(pos)
        leg.set_bbox_to_anchor((.5+(tw+gap)/(2*fig.bbox.width),height/fig.get_figheight()))
def legend(fig,mode='all',online=False):
    if mode=='focus':
        keyrow(fig,['CTsallis-Action','CTsallis-Context','guide'],.295)
        keyrow(fig,FAMILY,.095,heading='CTsallis-INF')
    else:
        keyrow(fig,order('online_' if online else '')[:3]+['guide'],.495)
        keyrow(fig,FAMILY,.295,heading='CTsallis-INF')
        keyrow(fig,order('online_' if online else '')[7:],.095,pad=1.65)
def base(ax,ylim,step=500,labels=True):
    ax.set_ylim(*ylim)
    if step=='log':
        ax.set_yscale('log')
        ticks=[10.**k for k in range(math.ceil(math.log10(ylim[0])),math.floor(math.log10(ylim[1]))+1)]
        ax.set_yticks(ticks,[f'{y:,.0f}' if y>=1 else f'{y:g}' for y in ticks])
        ax.minorticks_off()
    else:
        ticks=np.arange(0,ylim[1],step)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:,.0f}' if step>1 else f'{x:.1f}'))
    ax.tick_params(axis='y',length=0,pad=3,labelsize=7.65,labelleft=labels)
    ax.set_xticks([]);ax.grid(axis='y',color=GRID,lw=.46)
    if not labels:ax.spines['left'].set_visible(False)
def ylabel(fig,txt='Cumulative pseudo-regret',x=.012,y=.55,size=8.9):
    fig.text(x,y,txt,fontsize=size,rotation=90,ha='center',va='center')
def title(ax,txt,pad=4,fs=9.0):
    ax.set_title(txt,pad=pad,fontsize=fs,weight='normal',color=INK)
def spacing(series):
    xs=[];x=0.
    for i,a in enumerate(series):
        if i and ((a in FAMILY)!=(series[i-1] in FAMILY)):x+=.38
        xs.append(x);x+=1
    return np.array(xs)
class Plot:
    def __init__(self,results,output):
        self.output=output
        self.results=results
        self.figs=[];self.plotted=set();self.guides=[]
    def group(self,ax,p,series=None,positions=None,w=.62,pts=3.25,lw=.62,range_x=None):
        series=series or order(p)
        if positions is None:positions=spacing(series)
        if range_x is None:
            range_x=positions[0]-.63,positions[-1]+.63
            ax.set_xlim(*range_x)
        assert len(series)==len(positions)
        for j,(a,x) in enumerate(zip(series,positions)):
            v=self.results.get(p,a);color=COLORS[a]
            assert (p,a) not in self.plotted
            self.plotted.add((p,a))
            if not len(v):
                assert na(p,a)
                # The missing rightmost box is labeled at the baseline.
                ax.text(x,.155 if p.startswith('random') else .09,'N/A',transform=ax.get_xaxis_transform(),ha='center',va='center',
                    fontsize=6.0 if len(series)>10 else 7.0,color=AXIS,rotation=90 if p.startswith('transpose') else 0)
                continue
            # Keep the original axes unless a new run would be clipped.
            lo,hi=ax.get_ylim()
            if np.min(v)<lo or np.max(v)>hi:
                smallest=float(np.min(v))
                if ax.get_yscale()=='log' and smallest<=0:
                    raise ValueError(f"{p}/{a}: log axis requires positive regret")
                ax.set_ylim(min(lo,smallest*.95),max(hi,float(np.max(v))*1.05))
            q1,mid,q3=np.quantile(v,[.25,.5,.75]);span=q3-q1
            low=v[v>=q1-1.5*span].min();hi=v[v<=q3+1.5*span].max()
            ax.plot([x,x],[low,hi],color=color,lw=lw*.78,zorder=1)
            for y in [low,hi]:
                ax.plot([x-w*.25,x+w*.25],[y,y],color=color,lw=lw,zorder=1)
            ax.add_patch(Rectangle((x-w/2,q1),w,q3-q1,**fill(a),lw=lw,zorder=2,joinstyle='miter'))
            # A common offset for the same trajectory across matched RV and FRV boxes.
            label=p.split('__fit')[0]+a.replace('frv_', 'smooth_')
            seed=int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'little')
            rng=np.random.default_rng(seed)
            jitter=rng.permutation(np.linspace(-.40,.40,5)) if len(v)==5 else rng.uniform(-.375,.375,len(v))
            marker='D' if a.startswith('frv_') else 'o'
            ax.scatter(x+w*jitter,v,s=pts*(.85 if marker=='D' else 1),c=color,marker=marker,
                       alpha=.91 if len(v)==5 else .77 if len(v)<40 else .65,
                       ec='#ffffff',lw=.14 if pts<4 else .22,zorder=3)
            ax.plot([x-w/2,x+w/2],[mid,mid],lw=lw*1.38,color=INK,solid_capstyle='butt',zorder=4)
        src=positions[series.index(GUIDE)]
        level=self.results.references[p]
        assert level==np.median(self.results.get(p,GUIDE))
        self.guides.append(p)
        ax.plot(range_x,[level]*2,lw=.74,ls=DASH,c=GUIDE_COLOR,alpha=ALPHA,
                dash_capstyle='butt',zorder=.85,scalex=False,scaley=False)
        ax.plot([src],[level],marker='o',ms=2.85 if pts<4.2 else 3.45,mew=.36,mec='white',
                mfc=to_rgba(GUIDE_COLOR,.93),zorder=4.5,scalex=False,scaley=False)
    def finish(self,fig,name,panels,style='all'):
        legend(fig,style,online=name=='M')
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        objs=[x for x in fig.findobj(mpl.text.Text) if x.get_visible() and x.get_text().strip()]
        for x in objs:
            rect=x.get_window_extent(renderer)
            assert rect.x0>=-1 and rect.x1<=fig.bbox.x1+1 and rect.y0>=-1 and rect.y1<=fig.bbox.y1+1,(name,x.get_text(),rect,fig.bbox)
        assert len(self.guides)==len(set(self.guides))==panels,(name,self.guides)
        for p in self.guides:
            assert {a for pp,a in self.plotted if pp==p}==set(FOCUS if style=='focus' else order(p))
        count=sum(len(self.results.get(p,a)) for p,a in self.plotted)
        na_count=sum(na(p,a) for p,a in self.plotted)
        print(name,panels,'groups,',count,'data points,',na_count,'N/A',flush=True)
        self.figs.append(dict(name=name,width_in=fig.get_figwidth(),height_in=fig.get_figheight(),panels=panels,
                              observations=count,inapplicable=na_count,guide=GUIDE))
        self.guides.clear();self.plotted.clear()
        fig.savefig(self.output / (name+'.pdf'), metadata={'Title': name, 'CreationDate': None, 'ModDate': None})
        plt.close(fig)
    def pair(self,random=False,name=None):
        fig,axes=plt.subplots(1,2,figsize=(WIDTH,2.77))
        fig.subplots_adjust(left=.095,right=.991,bottom=.252,top=.893,wspace=.07)
        top=2.59 if random else 2220
        for j,ax in enumerate(axes):
            p=(['random_stationary','random_deterministic_baseline_switching'][j] if random else tag(0,j))
            base(ax,(0,top),.5 if random else 500,j==0)
            self.group(ax,p,w=.62,pts=3.62 if random else 4.52,lw=.70)
            suffix='  ·  '+str(len(self.results.get(p,'Tsallis-INF')))+' graphs' if random else ''
            title(ax,TITLES[j]+suffix,fs=9.55)
        ylabel(fig,'Normalized pseudo-regret' if random else 'Cumulative pseudo-regret',.015,.571,8.75)
        self.finish(fig, name or ('R' if random else 'E_main'), 2)
    def matrix(self):
        fig,axes=plt.subplots(3,3,figsize=(WIDTH,5.25))
        fig.subplots_adjust(left=.096,right=.991,bottom=.137,top=.915,wspace=.071,hspace=.36)
        for j in range(3):
            for i in range(3):
                ax=axes[j,i]
                base(ax,(0,2220),500,i==0)
                self.group(ax,tag(i,j))
                if j==0:title(ax,HEAD[i],pad=5,fs=8.65)
            y=axes[j,1].get_position().y1
            if j>0:fig.text(.543,y+.019,TITLES[j],ha='center',va='bottom',fontsize=8.9,weight='bold')
        fig.text(.543,.989,TITLES[0],ha='center',va='top',fontsize=8.9,weight='bold')
        ylabel(fig,y=.53)
        self.finish(fig,'E',9)
    def transposed(self,full):
        fig,axes=plt.subplots(2,3,figsize=(WIDTH,4.16 if full else 3.96))
        fig.subplots_adjust(left=.095,right=.991,bottom=.176 if full else .129,top=.871,
                            wspace=.075,hspace=.33)
        for j,side in enumerate(['vertex','edge']):
            for i,n in enumerate([8,12,16]):
                ax=axes[j,i]
                base(ax,(0,1060) if not j else (0,1820),250 if not j else 400,i==0)
                self.group(ax,f'transpose_{side}_n{n}',series=None if full else FOCUS,
                           w=.62 if full else .58,pts=3.2 if full else 5.3,lw=.62 if full else .80)
                q=ratio(side,n)
                title(ax,side.capitalize()+' actions  ·  '+fr'$S_{{\mathcal{{A}}}}/S_{{\mathcal{{Z}}}}^{{\mathrm{{a}}}}={q:.3g}$',pad=5,fs=7.8)
                if j==0:
                    x=axes[0,i].get_position()
                    fig.text((x.x0+x.x1)/2,.983,fr'$v={n}$',fontsize=10.4,ha='center',va='top')
        ylabel(fig,y=.522 if full else .502)
        self.finish(fig,'A_all' if full else 'A',6,'all' if full else 'focus')
    def empirical(self):
        fig,ax=plt.subplots(figsize=(WIDTH,2.70))
        fig.subplots_adjust(left=.098,right=.991,bottom=.26,top=.975)
        base(ax,(.083,1300),'log')
        self.group(ax,'star_stationary',w=.515,pts=13,lw=.83)
        ylabel(fig,x=.015,y=.613)
        self.finish(fig,'STAR_log',1)
    def fitted(self):
        fig=plt.figure(figsize=(WIDTH,7.44))
        axes=np.empty((6,3),dtype=object)
        # Two families of three rows preserve an entire 14-method panel for every fit.
        gs=fig.add_gridspec(7,3,height_ratios=[1,1,1,.235,1,1,1],left=.18,right=.991,bottom=.098,top=.935,wspace=.061,hspace=.235)
        labels=['Known $M$','Online $\\widehat M$\n500 pairs','Online $\\widehat M$\n2,000 pairs']
        for j in range(2):
            for k in range(3):
                for i in range(3):
                    ax=fig.add_subplot(gs[j*4+k,i])
                    axes[3*j+k,i]=ax
                    base(ax,(0,2260),1000,i==0)
                    self.group(ax,tag(i,j,k),w=.626,pts=2.65,lw=.57)
                    if j==0 and k==0:title(ax,HEAD[i],pad=5,fs=8.15)
                    if i==0:
                        box=ax.get_position()
                        fig.text(.075,(box.y0+box.y1)/2,labels[k],fontsize=7.5,va='center',ha='center',linespacing=1.08)
        fig.text(.585,.986,TITLES[0],ha='center',va='top',fontsize=9.1,weight='bold')
        mid=(axes[2,1].get_position().y0+axes[3,1].get_position().y1)/2
        fig.text(.585,mid,TITLES[1],ha='center',va='center',fontsize=9.1,weight='bold')
        ylabel(fig,x=.011,y=.514,size=8.55)
        self.finish(fig,'M',18)
