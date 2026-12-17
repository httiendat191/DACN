"""Name screening and spatial checks. No inferred TP, FP or FN."""
from pathlib import Path
import unicodedata as ud
import json
import re
import pandas as pd
import geopandas as gpd
import shapely

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/"data/processed/accessibility"
V=ROOT/"data/validation/hcmgis"
WARDS=['Bến Thành','Bình Tân','Dĩ An','Vũng Tàu']
# Snapshot consulted 2026-12-17. Institutions, not a complete list of campuses.
schools=[
('https://phuongbenthanh.hcm.edu.vn/dsdonvi.aspx?code=phuongbenthanh&codekhoi=th',
 'Nguyễn Huệ|Nguyễn Thái Bình|Khai Minh|Nguyễn Thái Học|Kết Đoàn|Lê Ngọc Hân'),
('https://phuongbinhtan.hcm.edu.vn/dsdonvi?code=phuongbinhtan&codekhoi=th',
 'Tân Tạo|Kim Đồng|Trần Văn Ơn|Ngô Quyền|Hoàng Văn Thụ|Trần Cao Vân'),
('https://baocaonhanh.hcm.edu.vn/hoc-ba-so/don-vi/39',
 'Việt Mỹ|Quê Hương|Lý Thường Kiệt|Dĩ An B|Nhị Đồng|An Bình B|An Bình|Dĩ An|Lê Quý Đôn|Dĩ An C|Tân Đông Hiệp B'),
('https://baocaonhanh.hcm.edu.vn/tieu-hoc/don-vi/108',
 'Việt Mỹ|Thắng Nhì|Hòa Bình|Đoàn Kết|Bàu Sen|Thắng Tam|Hạ Long|Nguyễn Thái Học|Việt Anh|Bùi Thị Xuân')]
park_links={
'r14939719':'https://dantri.com.vn/thoi-su/canh-nhech-nhac-bua-vay-cong-vien-o-trung-tam-tphcm-20251217033457665.htm',
'w500888743':'https://thanhnien.vn/cong-vien-tao-dan-chuyen-it-biet-ve-vuon-ong-thuong-giua-sai-gon-185260717183355629.htm',
'w1313688027':'https://tramcongdanso.vn/tin-tuc/ra-mat-tram-cong-dan-so-phuong-binh-tan/',
'w1024130334':'https://www.foody.vn/binh-duong/cong-vien-di-an/binh-luan',
'w220617816':'https://thuvienphapluat.vn/van-ban/Thuong-mai/Quyet-dinh-4462-QD-UBND-2026-Danh-muc-dia-diem-duoc-to-chuc-hoi-cho-thuong-mai-Ho-Chi-Minh-722803.aspx',
}
for oid in ('w220617822','w215166891'):
    park_links[oid]='https://svvn.tienphong.vn/chu-tich-phuong-noi-gi-ve-viec-hang-tram-ghe-da-o-vung-tau-bi-boi-ban-sau-1-dem-post1582429.tpo'

def norm(s):
    s=ud.normalize('NFC',s).lower().strip().replace('hoà','hòa')
    return re.sub(r'^(?:tru?ường\s*)?(?:tiểu học|th|cấp 1)\s+','',s)

def save(df,name):
    df.to_csv(V/name,index=False,encoding='utf-8-sig')

def review():
    a=pd.read_csv(D/'audit_template.csv',keep_default_na=False)
    assert a.osm_id.is_unique
    g=gpd.read_file(D/'services.gpkg').set_index('osm_key').loc[a.osm_id]
    src=gpd.read_file(V/'quality_review.gpkg',layer='review_areas').set_index('osm_key')
    assert set(src.index)<=set(a.osm_id), "Cập nhật lại khuôn viên theo ranh mới"
    a['code']=''
    a['map']='https://www.google.com/maps/search/?api=1&query='+a.lat.astype(str)+','+a.lon.astype(str)
    a['osm']='https://www.openstreetmap.org/'+a.osm_id.str[0].map({'n':'node','w':'way','r':'relation'})+'/'+a.osm_id.str[1:]
    a['evidence']=''
    a['screen']=''
    a['key']=a.name.map(norm)
    a['is_candidate']=a.service.eq('park')|a.primary_hint
    a['repaired']=g.repaired.values
    a['area_m2']=a.osm_id.map(src.geometry.make_valid().area.round())
    refs=[]
    for ward,(url,names) in zip(WARDS,schools):
        mask=a.ward.eq(ward)
        school=mask&a.service.eq('school')
        a.loc[school,'evidence']=url
        for service,prefix in [('park','P'),('school','S')]:
            sel=a[mask&a.service.eq(service)].sort_values(['is_candidate','osm_id'],ascending=[False,True])
            for j,i in enumerate(sel.index,1):
                a.loc[i,'code']=['BE','BI','DA','VT'][WARDS.index(ward)]+f'-{prefix}{j:02}'
        for name in names.split('|'):
            hits=a[school&a.primary_hint&a.key.eq(norm(name))]
            refs.append(dict(ward=ward,reference_name=name,matched_records=len(hits),
                             codes=' '.join(hits.code),url=url))
            a.loc[hits.index,'screen']='Khớp tên' if len(hits)==1 else 'Nhiều vị trí cùng tên'
    for i,row in a.iterrows():
        if row.service=='park':
            a.loc[i,'evidence']=park_links.get(row.osm_id,'')
            a.loc[i,'screen']='Có nguồn đối chiếu' if row.osm_id in park_links else ('Cần kiểm tra tên' if row["name"] else 'Chưa có tên')
            if row.osm_id in ['n6657302657','n11601268350']:
                a.loc[i,'screen']='Tên tổ chức, kiểm tra sai loại'
        elif not row.screen:
            a.loc[i,'screen']=('Chưa khớp danh mục' if row.primary_hint else
                'Rà soát cấp 1' if 'cấp 1' in row["name"] else
                'Chưa có tên' if not row["name"] else 'Ngoài bộ lọc tiểu học')
        if 'Khai Minh' in row["name"]:
            a.loc[i,'evidence']='https://thkhaiminh.hcm.edu.vn/phong-hieu-pho/cctcmb/10919'
            a.loc[i,'notes']='Hai cơ sở: 44 Phó Đức Chính và 15 Lê Công Kiều. Xác nhận từng vị trí.'
    refs=pd.DataFrame(refs)
    save(refs,'school_reference.csv')
    stats=refs.assign(matched=refs.matched_records.gt(0)).groupby('ward').agg(names=('matched','size'),matched=('matched','sum'))
    stats['ratio']=stats.matched/stats.names
    print(stats)
    save(stats.reset_index(),'name_coverage.csv')
    a['nearby']=''
    for i,r in a[a.is_candidate].iterrows():
        others=a[a.is_candidate&a.service.eq(r.service)&a.osm_id.ne(r.osm_id)]
        dist=g.loc[others.osm_id].distance(g.loc[r.osm_id].geometry)
        a.loc[i,'nearby']=' '.join(others[others.osm_id.isin(dist[dist<60].index)].code)
    cols='code ward service name screen nearby area_m2 map evidence osm osm_id ref_id status source date notes lon lat is_candidate repaired'.split()
    a=a.sort_values('code')[cols]
    save(a,'screening.csv')
    flag=a.is_candidate & (~a.screen.eq('Khớp tên') | a.nearby.ne('')) | a.screen.eq('Rà soát cấp 1')
    save(a[flag],'priority.csv')
    print(len(a),flag.sum(),a[a.is_candidate].screen.value_counts())
    print(a[a.nearby.ne('')][['name','code','nearby']])
    save(a[a.is_candidate|a.screen.eq('Rà soát cấp 1')],'map_key.csv')
    html=Path(__file__).with_name("review_template.html").read_text(encoding="utf8")
    for token,frame in [('__RECORDS__',a.assign(priority=flag)),('__REFS__',refs[refs.matched_records==0])]:
        html=html.replace(token,frame.to_json(orient="records",force_ascii=False).replace("<",r"\u003c"))
    (V/'review.html').write_text(html,encoding='utf8')

if __name__=='__main__':
    review()


