"""Three-row plots of known, 500-pair and 2,000-pair conditions."""
from . import figures as r
from .methods import order, ratio

plt = r.plt
series = order('online_')
fits = [0,500,2000]
names = [r'Known $M$', r'Online $\widehat M$'+'\n500 pairs',
         r'Online $\widehat M$'+'\n2,000 pairs']


def tag(panel, n):
    return f"{panel}__fit{n}"


def finish(plot, fig, name, panels, points):
    r.legend(fig, 'all', online=True)
    assert len(set(plot.guides)) == len(plot.guides) == panels
    assert len(plot.plotted) == panels*14
    assert sum(len(plot.results.get(p,a)) for p,a in plot.plotted) == points
    fig.savefig(plot.output / (name+'.pdf'),
                metadata={'Title': name, 'CreationDate': None, 'ModDate': None})
    print(f"{name} {panels} groups, {points} data points", flush=True)
    plt.close(fig)


def label(fig,ax,index,x=.074):
    rect=ax.get_position()
    fig.text(x,(rect.y0+rect.y1)/2,names[index],fontsize=7.65,va='center',ha='center',linespacing=1.16)
def star(data, out):
    plot=r.Plot(data, out)
    fig,axes=plt.subplots(3,1,figsize=(7.,4.99))
    fig.subplots_adjust(left=.18,right=.991,bottom=.139,top=.930,hspace=.172)
    for i,n in enumerate(fits):
        ax=axes[i]
        r.base(ax,(.039,1500),'log')
        plot.group(ax,tag('star_stationary',n),series,w=.55,pts=10.4,lw=.82)
        label(fig,ax,i)
    r.title(axes[0],'Project STAR  ·  5 paired runs',pad=6,fs=9.7)
    r.ylabel(fig,x=.012,y=.539,size=8.9)
    finish(plot, fig, 'STAR-online', 3, 210)
def random_graphs(data, out):
    plot=r.Plot(data, out)
    fig,axes=plt.subplots(3,2,figsize=(7.,5.17))
    fig.subplots_adjust(left=.165,right=.992,bottom=.134,top=.932,wspace=.07,hspace=.174)
    for j,p in enumerate(('random_stationary','random_deterministic_baseline_switching')):
        for i,n in enumerate(fits):
            ax=axes[i,j]
            r.base(ax,(0,2.59),.5,j==0)
            plot.group(ax,tag(p,n),series,w=.63,pts=3.35,lw=.675)
            if not j:label(fig,ax,i)
        r.title(axes[0,j],r.TITLES[j]+'  ·  70 graphs',pad=6,fs=9.2)
    r.ylabel(fig,'Normalized pseudo-regret',x=.012,y=.535,size=8.8)
    finish(plot, fig, 'R70-online', 6, 5740)
def adaptive(data, out):
    plot=r.Plot(data, out)
    fig=plt.figure(figsize=(7.,7.72))
    gs=fig.add_gridspec(7,3,height_ratios=[1,1,1,.39,1,1,1],left=.181,right=.991,bottom=.094,top=.932,wspace=.075,hspace=.22)
    for j,side in enumerate(('vertex','edge')):
        for i,v in enumerate((8,12,16)):
            for k,n in enumerate(fits):
                ax=fig.add_subplot(gs[j*4+k,i])
                r.base(ax,(0,1060 if not j else 2120),250 if not j else 500,i==0)
                plot.group(ax,tag(f'transpose_{side}_n{v}',n),series,w=.63,pts=2.64,lw=.57)
                if i==0:label(fig,ax,k)
                if not k:
                    r.title(ax,fr'$v={v}$  ·  $S_{{\mathcal{{A}}}}/S_{{\mathcal{{Z}}}}^{{\mathrm{{a}}}}={ratio(side,v):.3g}$',pad=4.5,fs=8.1)
                    if i==1:
                        fig.text(.586,ax.get_position().y1+.375/fig.get_figheight(),side.capitalize()+' actions',ha='center',va='center',fontsize=9.6,weight='bold')
    r.ylabel(fig,x=.012,y=.506,size=8.9)
    finish(plot, fig, 'A-online-all', 18, 7380)
