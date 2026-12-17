"""Create print-sized figures from the v1 project data. Run with the project data root and output folder."""
from pathlib import Path
import argparse
import geopandas as gp
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle

mpl.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','pdf.fonttype':42})
green,blue,ink='#007864','#285ba0','#203449'
names=['Bến Thành','Bình Tân','Dĩ An','Vũng Tàu']
def main(data,out):
    out.mkdir(exist_ok=True,parents=True)
    def save(fig,stem):
        fig.savefig(out/(stem+'.pdf'),bbox_inches='tight',pad_inches=.035,dpi=360)
        plt.close(fig)
    wards=gp.read_file(data/'processed/study_area.gpkg',layer='wards')
    island=wards[wards.ten_xa=='Côn Đảo']
    mainland=wards[wards.ten_xa!='Côn Đảo']
    sample=wards[wards.ten_xa.isin(names)]
    sites=gp.read_parquet(data/'validation/hcmgis/v1/services_v1.parquet').dropna(subset=['ma_xa'])
    pop=gp.read_parquet(data/'processed/accessibility/population.parquet')
    pop=pop[pop.total>0]
    bins=[0,100,500,2000,5000,np.inf]
    colors=['#d5e9eb','#92c9cf','#3f96a7','#176282','#092f54']
    cells=pop.groupby([pop.geometry.x.floordiv(500).rename('x'),pop.geometry.y.floordiv(500).rename('y')]).total.sum().reset_index()
    cells['color']=pd.cut(cells.total,bins,labels=colors)
    for kind in ['population','sites','sample']:
        fig=plt.figure(figsize=(6.2,4.7 if kind!='sites' else 4.15))
        for j,key in enumerate(['park','school'] if kind=='sites' else ['all']):
            ax=fig.add_axes([j*.51,.09,.49 if kind=='sites' else .73,.81 if kind=='sites' else .9])
            small=ax.inset_axes([.02,.015,.225,.22])
            for area,axis in [(mainland,ax),(island,small)]:
                area.plot(ax=axis,facecolor='#f7f8f7',edgecolor='#94a4ae',linewidth=.32)
                xmin,ymin,xmax,ymax=area.total_bounds
                margin=.025*(xmax-xmin)
                axis.set(xlim=(xmin-margin,xmax+margin),ylim=(ymin-margin,ymax+margin))
                axis.set_xticks([])
                axis.set_yticks([])
                if axis==ax:
                    axis.set_axis_off()
                else:
                    for spine in axis.spines.values():
                        spine.set_color('#8fa3ad')
                    axis.set_title('Côn Đảo',fontsize=8,pad=2)
                if kind=='population':
                    u=cells[(cells.y*500>ymin-500)&(cells.y*500<ymax)]
                    axis.scatter(u.x*500+250,u.y*500+250,c=u.color.astype(str),s=1 if axis==ax else 2,marker='s',lw=0,rasterized=True)
                if kind=='sites':
                    sub=sites[sites.service==key]
                    axis.scatter(sub.geometry.x,sub.geometry.y,s=3.5 if axis==ax else 8,color=green if key=='park' else blue,alpha=.76,lw=0)
            if kind=='sites':
                ax.set_title('Công viên (1.105)' if key=='park' else 'Trường tiểu học (726)',fontsize=10,pad=6)
            if kind=='sample':
                sample.plot(ax=ax,color=blue,edgecolor=ink,linewidth=.6)
                for w,off in zip(names,[(42,-14),(-46,10),(45,20),(34,-25)]):
                    pt=sample[sample.ten_xa==w].representative_point().iloc[0]
                    ax.annotate(w,(pt.x,pt.y),xytext=off,textcoords='offset points',ha='center',fontsize=9,
                                bbox=dict(fc='white',ec='none',pad=1.2),arrowprops=dict(arrowstyle='-',color=ink,lw=.8))
            if kind=='population':
                fig.legend(handles=[Patch(fc=c,label=t) for c,t in zip(colors,['Đến 100','100–500','500–2.000','2.000–5.000','Trên 5.000'])],title='Người / ô 500 m',loc='center right',frameon=False,fontsize=9)
        save(fig,kind)
    from ward_maps import draw
    draw(data,out/'wards',report=out)
    d=pd.read_csv(data/'processed/pipeline_v1/sensitivity.csv')
    fig,ax=plt.subplots(figsize=(6.1,2.65))
    for k,m,c,label in [('park','o',green,'Công viên'),('school','^',blue,'Trường tiểu học')]:
        q=d[(d.cap==100)&(d.service==k)]
        ax.plot(q.limit,q.yes/q.total*100,m+'-',lw=1.6,ms=5,c=c,label=label)
    ax.set(xticks=[300,400,500,800,1000],xticklabels=['300','400','500','800','1.000'],ylim=(0,60),ylabel='Tỷ lệ tiếp cận được (%)',xlabel='Ngưỡng hành trình (m)')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',lw=.55,color='#d4dee5')
    ax.legend(frameon=False,fontsize=9)
    save(fig,'coverage')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    main(**vars(p.parse_args()))

