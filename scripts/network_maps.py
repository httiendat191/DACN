"""Static map plates with a separate island panel."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

INK='#123149'
TEAL='#008774'
RED='#c54024'


def render(out,wards,nodes,c,close,conflicts,p,s,points):
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':INK,'axes.titlecolor':INK})
    island = wards.ten_xa=='Côn Đảo'
    def page(title,subtitle,draw,legend,name):
        fig = plt.figure(figsize=(12,9))
        fig.text(.045,.955,title,size=20,weight='bold')
        fig.text(.045,.912,subtitle,size=11)
        for bounds,part,label in [([.04,.09,.65,.78],wards[~island],'Đất liền và vùng ven biển'),
                                  ([.715,.51,.25,.30],wards[island],'Côn Đảo')]:
            if part.empty:
                continue
            ax=fig.add_axes(bounds)
            part.plot(ax=ax,color='#edf2f4',edgecolor='#aabdc5',linewidth=.45)
            x,y,X,Y=part.total_bounds
            pad=.04*max(X-x,Y-y)
            ax.set(xlim=(x-pad,X+pad),ylim=(y-pad,Y+pad),aspect='equal',xticks=[],yticks=[])
            ax.set_autoscale_on(False)
            ax.set_title(label,loc='left',fontsize=10)
            for spine in ax.spines.values():
                spine.set_color('#d6e1e6')
            draw(ax,part)
            scale=10**int(np.floor(np.log10((X-x)/3)))
            ax.plot([x,x+scale],[y,y],lw=2,c=INK,zorder=10)
            ax.text(x,y+pad*.3,f'{scale/1000:g} km',size=8,bbox=dict(fc='white',ec='none',pad=1),zorder=11)
        fig.legend(handles=[Line2D([],[],linestyle='',marker='o',color=color,label=label)
                           for color,label in legend],loc='center left',bbox_to_anchor=(.705,.32),
                   frameon=False,fontsize=10,labelspacing=1.3)
        fig.text(.045,.032,'HCMGIS   /   WorldPop   /   © OpenStreetMap contributors     •     UTM 48N     •     Bắc ở phía trên',size=9)
        fig.savefig(out/(name+'.png'),dpi=170)
        plt.close(fig)

    def plot(ax,frame,color,size):
        x,X=ax.get_xlim()
        y,Y=ax.get_ylim()
        sub=frame[frame.x.between(x,X)&frame.y.between(y,Y)]
        ax.scatter(sub.x,sub.y,c=color,s=size,linewidths=0)
    def network(ax,part):
        plot(ax,nodes,'#aaa6a0',.45)
        for key,col in zip(c.index[:2],[TEAL,'#5a45a2']):
            plot(ax,nodes[nodes.component==key],col,.28)
    page('Cấu trúc mạng đi bộ','Mỗi điểm biểu diễn một đỉnh. Màu phân biệt hai thành phần liên thông lớn nhất.',
         network,[(TEAL,'Lớn nhất'),('#5a45a2','Lớn thứ hai'),('#aaa6a0','Các thành phần còn lại')],'components')
    def review(ax,part):
        plot(ax,close,'#e58929',5)
        plot(ax,nodes.iloc[conflicts],RED,12)
    page('Vị trí cần kiểm tra kết nối','Đầu cụt cách đường thuộc thành phần khác tối đa 10 m chỉ là ứng viên cần rà soát.',
         review,[('#e58929','Đầu cụt gần mạng khác'),(RED,'Xung đột ID và tọa độ')],'topology')
    colors=['#e1f1ed','#95d4c4','#399f90','#f39c56','#ad3526']
    def rates(ax,part):
        part.plot(column='pct',cmap=ListedColormap(colors),norm=BoundaryNorm([0,1,2,5,10,101],5),
                  edgecolor='white',linewidth=.45,ax=ax)
        bad=s[s.node<0]
        ax.scatter(bad.geometry.x,bad.geometry.y,c=INK,s=19,edgecolors='white',linewidths=.5)
    page('Dân số chưa nối được vào mạng','Tỷ lệ theo dân số từng địa bàn khi giới hạn đoạn nối tới đỉnh ở 100 m.',
         rates,list(zip(colors,['Dưới 1%','1 đến dưới 2%','2 đến dưới 5%','5 đến dưới 10%','Từ 10%']))+
         [(INK,'Dịch vụ chưa nối được')],'unmatched')
    def gaps(ax,part):
        for mask,col in [(points.line_m>100,'#8899a3'),(points.line_m<=100,RED)]:
            g=p[(p.node<0)&mask].geometry
            ax.scatter(g.x,g.y,s=.7,c=col,linewidths=0)
    page('Khoảng cách đến đỉnh và đoạn đường','Chỉ hiển thị tâm ô không nối được tới đỉnh trong 100 m. Khoảng cách tới đường đo theo đường thẳng.',
         gaps,[('#8899a3','Cách đường trên 100 m'),(RED,'Cách đường tối đa 100 m')],'snap_gaps')
    results=pd.read_csv(out/'sensitivity.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    for ax,key,title in zip(axes,['unmatched_weight','yes'],['Chưa nối được vào mạng','Có tiếp cận trong 500 m']):
        for k,col,label in [('park',TEAL,'Công viên · toàn dân'),('school',RED,'Trường học · trẻ 5–9')]:
            t=results[results.service==k]
            ax.plot(t.cap_m,100*t[key]/t.total,'o-',lw=2,c=col,label=label)
        ax.set(title=title,xlabel='Ngưỡng nối đỉnh (m)',ylabel='Tỷ lệ (%)',xticks=[50,100,150,200])
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
    fig.savefig(out/'sensitivity.png',dpi=170)
    plt.close(fig)
