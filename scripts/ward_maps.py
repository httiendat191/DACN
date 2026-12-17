"""Print maps for chapter 4. All distances in UTM 48N."""
import argparse
from pathlib import Path
import geopandas as gp
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
import matplotlib.patheffects as effects
import shapely as sh

mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'hatch.linewidth':.45})
names=['Bến Thành','Bình Tân','Dĩ An','Vũng Tàu']
files=['ben_thanh','binh_tan','di_an','vung_tau']
ink='#17384b'
colors=['#117452','#a13b15']
def draw(data,out,report=None,atlas=None):
    out.mkdir(exist_ok=True,parents=True)
    r=report or out/'report'
    r.mkdir(exist_ok=True)
    v=data/'validation/hcmgis/v1'
    wards=gp.read_file(data/'processed/study_area.gpkg',layer='wards')
    sites=gp.read_parquet(v/'services_v1.parquet')
    audit=pd.read_csv(v/'audit.csv')
    audit=audit[audit.osm_id.isin(sites.osm_key)]
    assert len(audit)==73
    pts=gp.GeoDataFrame(audit,geometry=gp.points_from_xy(audit.lon,audit.lat),crs=4326).to_crs(32648)
    pop=gp.read_parquet(data/'processed/accessibility/population.parquet')
    roads=gp.read_file(data/'processed/accessibility/walk.gpkg',columns=['highway'])
    land=gp.read_file(data/'validation/hcmgis/quality_review.gpkg',layer='review_areas',columns=['osm_key']).to_crs(32648)
    assert all(x.crs.to_epsg()==32648 for x in [pop,roads,wards])
    def panel(ax,i):
        ward=names[i]
        poly=wards[wards.ten_xa==ward].geometry.iloc[0]
        points=pts[pts.ward==ward]
        x,y,X,Y=poly.bounds
        cx,cy=(x+X)/2,(y+Y)/2
        width=max((X-x)*1.09,(Y-y)*.89)
        height=width*1.25
        x,X=cx-width/2,cx+width/2
        y,Y=cy-height/2,cy+height/2
        box=sh.box(x,y,X,Y)
        ax.set(xlim=(x,X),ylim=(y,Y),aspect='equal',xticks=[],yticks=[],facecolor='#f2f4f3')
        for spine in ax.spines.values():spine.set_color('#90a4aa')
        def paint(g,**kw):
            if not g.is_empty:gp.GeoSeries([g]).plot(ax=ax,**kw)
        paint(poly,color='#fbf9ed',zorder=1)
        u=pop.cx[x:X,y:Y]
        u=u[u.geometry.within(poly)&(u.total>0)]
        xx,yy=u.geometry.x.to_numpy(),u.geometry.y.to_numpy()
        a,b=np.floor(x/250)*250,np.floor(y/250)*250
        grid=np.histogram2d(yy,xx,bins=[np.arange(b,Y+251,250),np.arange(a,X+251,250)],weights=u.total)
        z,ye,xe=grid
        mesh=ax.pcolormesh(xe,ye,np.digitize(np.rint(z),[1,250,1000]),cmap=ListedColormap(['#fbf9ed','#f4eacb','#f0d399','#deae68']),vmin=0,vmax=3,zorder=2)
        from matplotlib.path import Path as MPath
        parts=sh.get_parts(poly)
        mesh.set_clip_path(MPath.make_compound_path(*[MPath(np.asarray(ring.coords)) for part in parts for ring in [part.exterior,*part.interiors]]),ax.transData)
        sub=roads.cx[x:X,y:Y]
        major=sub.highway.str.match('primary|secondary|tertiary|trunk',na=False)
        paths=sub.highway.isin(['steps','footway','path','pedestrian','cycleway'])
        for mask,c,lw,style in [(~major&~paths,'#788991',.37,'solid'),(paths,'#637981',.44,(0,(2.5,2))),(major,'#425663',1.3,'solid'),(major,'white',.62,'solid')]:
            lines=[np.asarray(g.coords)[:,:2] for g in sub.geometry[mask]]
            ax.add_collection(LineCollection(lines,colors=c,linewidths=lw,linestyles=style,zorder=3))
        paint(box.difference(poly),color='#f4f6f6',alpha=.75,zorder=4)
        paint(poly,facecolor='none',edgecolor='white',lw=3,zorder=5)
        paint(poly,facecolor='none',edgecolor=ink,lw=1.4,zorder=6)
        for j,(service,marker) in enumerate([('park','o'),('school','^')]):
            p=points[points.service==service]
            g=land[land.osm_key.isin(p.osm_id)]
            if len(g):g.plot(ax=ax,facecolor=['#94d9ad','#ffb796'][j],hatch=['////','....'][j],edgecolor=colors[j],lw=.65,zorder=7)
            ax.scatter(p.geometry.x,p.geometry.y,marker=marker,s=[32,50][j],c=colors[j],edgecolors='white',lw=.85,zorder=8)
        ax.text(.035,.961,ward,ha='left',va='center',transform=ax.transAxes,fontsize=12.5,weight='bold',color=ink,zorder=10,bbox=dict(fc='white',ec='none',pad=3))
        ax.text(.94,.963,'B',ha='center',transform=ax.transAxes,color=ink,weight='bold',fontsize=9,zorder=10,path_effects=[effects.withStroke(linewidth=3,foreground='white')])
        ax.fill([.94,.92,.94,.96],[.95,.898,.914,.898],color=ink,ec='white',transform=ax.transAxes,zorder=10)
        length=500 if width<3000 else 1000
        f=length/width
        ax.add_patch(Rectangle((.025,.017),f+.045,.066,transform=ax.transAxes,color='white',zorder=9))
        for k in range(4):
            ax.add_patch(Rectangle((.047+k*f/4,.031),f/4,.011,transform=ax.transAxes,fc=ink if k%2==0 else 'white',ec=ink,lw=.55,zorder=10))
        ax.text(.047+f/2,.052,'500 m' if length==500 else '1 km',ha='center',fontsize=8,color=ink,transform=ax.transAxes,zorder=10)
        ax.set(xlim=(x,X),ylim=(y,Y))
    def sheet(ids):
        n=len(ids)
        fig=plt.figure(figsize=(4*n,6.08 if n==1 else 5.72))
        for pos,i in enumerate(ids):panel(fig.add_axes([(pos+.015)/n,1-4.94/fig.get_figheight(),.97/n,4.85/fig.get_figheight()]),i)
        h=[Line2D([],[],marker=m,ls='',color=c,label=t,ms=6) for m,c,t in zip(['o','^'],colors,['Công viên','Tiểu học'])]
        h+=[Line2D([],[],lw=lw,color=c,ls=ls,label=t) for lw,c,ls,t in [(1.6,ink,'-','Ranh phường'),(1.2,'#425663','-','Đường chính'),(.6,'#788991','-','Đường khác'),(.8,'#637981','--','Lối nhỏ')]]
        fig.legend(handles=h,loc='lower center',bbox_to_anchor=(.5,.061 if n==2 else .082),frameon=False,ncol=3*n,fontsize=8.4,handlelength=1.3,columnspacing=1.05,handletextpad=.45)
        fig.legend(handles=[Patch(fc=c,label=t) for c,t in zip(['#f4eacb','#f0d399','#deae68'],['1–249','250–999','≥ 1.000'])],title='Dân số ước tính / ô 250 m' if n==1 else None,loc='lower center',bbox_to_anchor=(.5 if n==1 else .64,.002),frameon=False,ncol=3,fontsize=8.3,title_fontsize=8.3)
        if n==2:fig.text(.435,.034,'Dân số ước tính / ô 250 m',ha='right',va='center',fontsize=8.5,color=ink)
        return fig
    with PdfPages(out/'ward_atlas.pdf') as book:
        for i,f in enumerate(files):
            fig=sheet([i])
            fig.savefig(out/(f+'.png'),dpi=400)
            fig.savefig(out/(f+'.pdf'))
            book.savefig(fig)
            if atlas is not None:atlas.savefig(fig)
            plt.close(fig)
        for i in [0,2]:
            fig=sheet([i,i+1])
            fig.savefig(r/f'wards{i}.pdf')
            fig.savefig(r/f'wards{i}.png',dpi=150)
            plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    draw(args.data,args.out)

