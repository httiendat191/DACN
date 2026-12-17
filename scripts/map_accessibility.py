"""Render report maps and field sheets from the current processed data."""
from review_services import ROOT,D,V,WARDS
import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
import textwrap

OUT=ROOT/'maps'
OUT.mkdir(exist_ok=True)
ink='#122e43';teal='#007861';red='#b54420';muted='#415f71'
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.titlecolor':ink,'text.color':ink})
w=gpd.read_file(D.parent/'study_area.gpkg',layer='wards')
main=w[w.ten_xa!='Côn Đảo']
island=w[w.ten_xa=='Côn Đảo']
s=gpd.read_file(D/'services.gpkg')
s=s[s.ma_xa.notna()]
p=gpd.read_parquet(D/'population.parquet')
p=p[p.total>0]
key=pd.read_csv(V/'map_key.csv',keep_default_na=False)
roads=gpd.read_file(D/'walk.gpkg',columns=['highway'])
def text(x,y,t,size=10,col=ink,b=False,**kw):
    fig.text(x,y,t,fontsize=size,color=col,weight='bold' if b else 'normal',**kw)
def page(n,title,desc):
    global fig
    fig=plt.figure(figsize=(9,10.4),facecolor='white')
    text(.055,.954,f'TP.HCM    /    DỮ LIỆU TIẾP CẬN ĐI BỘ                                       {n:02d}    /    08',10,teal,True)
    text(.055,.904,title,21,ink,True)
    text(.055,.87,desc,9.5,muted)
    text(.055,.029,'HCMGIS 2025   ·   WorldPop 2026   ·   © OpenStreetMap contributors, 16/12/2026   ·   UTM 48N',8,muted)
def extent(ax,bounds,pad=.03):
    x,y,X,Y=bounds
    a=(X-x)*pad;b=(Y-y)*pad
    ax.set(xlim=(x-a,X+a),ylim=(y-b,Y+b),aspect='equal',xticks=[],yticks=[])
    ax.set_facecolor('#f2f6f7')
    for sp in ax.spines.values(): sp.set_visible(False)
def scale(ax,dist):
    x,X=ax.get_xlim();y,Y=ax.get_ylim()
    a=x+(X-x)*.055;b=y+(Y-y)*.052
    ax.plot([a,a+dist],[b,b],color=ink,lw=2,zorder=10,path_effects=[pe.withStroke(linewidth=4,foreground='white'),pe.Normal()])
    ax.text(a,b+.014*(Y-y),f'{dist//1000} km' if dist>=1000 else f'{dist} m',fontsize=8,zorder=11,bbox=dict(fc='white',ec='none',pad=1))
def save(n):
    fig.savefig(OUT/(n+'.pdf'))
    fig.savefig(OUT/(n+'.png'),dpi=150)
    pdf.savefig(fig)
    plt.close(fig)
def north(ax):
    ax.annotate('B',xy=(.95,.957),xytext=(.95,.882),xycoords='axes fraction',ha='center',weight='bold',arrowprops=dict(arrowstyle='-|>',color=ink))
def dot(x,y,c,label):
    fig.add_artist(plt.Line2D([x],[y],transform=fig.transFigure,marker='o',markersize=7,color=c))
    text(x+.018,y-.004,label,9)
def num(n):return f'{n:,}'.replace(',','.')
palette=['#d8eee6','#9fd7c2','#57b4a9','#287f8d','#1c526f','#152644']
bins=[0,100,500,1500,3000,6000,1e8]
def paint(ax,area,n):
    x,y,X,Y=area.total_bounds
    area.geometry.simplify(55).plot(ax=ax,facecolor='#fff',edgecolor='none',aspect=None)
    if n==1:
        edges=[np.arange(np.floor(k/500)*500,h+501,500) for k,h in [(x,X),(y,Y)]]
        counts=np.histogram2d(px,py,bins=edges,weights=p.total)[0].T
        ax.pcolormesh(*edges,np.ma.masked_equal(counts,0),cmap=ListedColormap(palette),norm=BoundaryNorm(bins,6),rasterized=True)
    if n==4:
        area[area.ten_xa.isin(WARDS)].plot(ax=ax,color=teal,aspect=None) if area.ten_xa.isin(WARDS).any() else None
    area.geometry.simplify(45).boundary.plot(ax=ax,color='#8199a3',linewidth=.38,aspect=None)
    if n in [2,3]:
        pts=s[s.primary_hint] if n==2 else s[s.service=='park']
        pts=pts[pts.ten_xa.isin(area.ten_xa)]
        ax.scatter(pts.geometry.x,pts.geometry.y,s=8 if n==2 else 6,c=red if n==2 else teal,alpha=.79,edgecolors='white',linewidths=.25)
    extent(ax,area.total_bounds)
def overview(n,title,desc):
    page(n,title,desc)
    ax=fig.add_axes([.05,.16,.90,.69])
    paint(ax,main,n)
    scale(ax,20000);north(ax)
    sub=fig.add_axes([.071,.245,.245,.106])
    paint(sub,island,n)
    sub.set_title('Côn Đảo  ·  tỷ lệ riêng',fontsize=8,loc='left')
    scale(sub,20000)
    if n==4:
        for k,pos in zip(WARDS,[(.43,.18),(.12,.37),(.68,.52),(.81,.17)]):
            q=w.loc[w.ten_xa==k].geometry.iloc[0].representative_point()
            ax.annotate(k,(q.x,q.y),xytext=pos,textcoords='axes fraction',arrowprops=dict(arrowstyle='-',color=ink),bbox=dict(fc='white',ec='none',pad=2),fontsize=10,weight='bold',ha='center')
        dot(.07,.125,teal,'Bốn phường đối chiếu dịch vụ')
        text(.06,.078,'Mẫu chọn có chủ đích. Kết quả kiểm tra chỉ áp dụng cho phạm vi đã đối chiếu.',9)
    elif n==1:
        text(.06,.142,'Số người ước tính trong ô 500 × 500 m',10,ink,True)
        for i,t in enumerate(['>0 – <100','100 – <500','500 – <1.500','1.500 – <3.000','3.000 – <6.000','≥6.000']):
            x=.06+i*.148
            fig.add_artist(Rectangle((x,.112),.137,.016,facecolor=palette[i],transform=fig.transFigure))
            text(x,.094,t,8)
        text(.06,.063,'Cộng trọng số theo tâm ô gốc. Vùng trắng không có ô dân số dương hoặc thiếu dữ liệu.',8.5)
    else:
        dot(.07,.124,red if n==2 else teal,'Điểm đại diện của bản ghi ứng viên')
        text(.06,.079,'Các điểm có thể chồng lên nhau. Chưa xác minh đầy đủ lối vào, giờ mở cửa và quyền sử dụng.',9)
    save(['','population','primary_schools','parks','sample_wards'][n])

if __name__=='__main__':
    px=p.geometry.x.to_numpy()
    py=p.geometry.y.to_numpy()
    with PdfPages(OUT/'accessibility_maps.pdf') as pdf:
        overview(1,'Phân bố dân số ước tính',f'WorldPop 2026   /   {num(len(p))} tâm ô có dân số dương   /   {num(round(p.total.sum()))} người')
        overview(2,'Phân bố trường tiểu học ứng viên',f'{num(s.primary_hint.sum())} bản ghi có dấu hiệu cấp tiểu học trong ranh thành phố, chưa gộp trùng.')
        overview(3,'Phân bố công viên ứng viên',f'{num((s.service=="park").sum())} bản ghi có thẻ leisure=park trong ranh thành phố, chưa gộp trùng.')
        overview(4,'Vị trí bốn phường kiểm định','Bến Thành, Bình Tân, Dĩ An và Vũng Tàu trong phạm vi 168 đơn vị hành chính cấp xã.')
        from ward_maps import draw
        draw(ROOT/'data',OUT,atlas=pdf)
