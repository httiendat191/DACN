"""Apply the December 2026 desk review and replay both service sets."""
from pathlib import Path
import pandas as pd
import geopandas as gp
import argparse
from replay_accessibility import replay
from hourly_pilot import run

def audit(base, graph, out):
    out.mkdir(exist_ok=True,parents=True)
    a=pd.read_csv(base/'documents/DoiChieu46.csv',dtype=str,keep_default_na=False).set_index('code')
    s=gp.read_parquet(base/'data/validation/hcmgis/v1/services_v1.parquet')
    assert len(a)==46 and a.osm_id.is_unique and a.osm_id.isin(s.osm_key).all()
    a['reviewer']='Codex (tra cứu công khai)'
    a['date']='2026-12-17'
    a['verdict']='UNRESOLVED'
    a['notes']='Thiếu tên và bằng chứng định vị độc lập.' 
    school='https://filethcs.hcm.edu.vn/data/doc/2025/thcsquangtrunggovap/2025_11/28/phu-luc-iiima-truong-dong-dien-01-12-2025_2811202515.pdf'
    for ward,ids in [('BE','79760416 79760404 79760409 79760402 79760410'),('BI','7977702005 7977702008 79777423 79777408 79777407'),('DA','74724412 74724421 74724416 74724401 74724411 74724403 74724419 74724420'),('VT','77747410 77747418 77747414 77747417 77747413 77747415 77747423 77747410 - 77747411')]:
        for code,num in zip(a.index[a.index.str.startswith(ward+'-S')],ids.split(),strict=True):
            if num=='-':continue
            a.loc[code,['ref_school','source','verdict','notes']]=[num,school,'NAME_WARD','Khớp tên và phường trong danh mục. Chưa xác minh cổng.']
    a.loc['VT-S03','source']='https://baocaonhanh.hcm.edu.vn/tieu-hoc/truong/77747414'
    for code in ['VT-S01','VT-S08','VT-S10']:
        a.loc[code,['source','verdict','notes']]=[school+' | https://www.sggp.org.vn/phuong-vung-tau-thanh-lap-8-truong-hoc-post869442.html','CAMPUS_UNCLEAR','Hai điểm Thắng Nhì và một Hòa Bình. Mã trước hợp nhất, chưa rõ điểm học hiện nay.']
    a.loc['VT-S09',['source','notes']]=['https://baocaonhanh.hcm.edu.vn/tieu-hoc/don-vi/108','Chưa xác nhận tên Sao Mai ở cấp tiểu học.']
    for code in ['VT-P02','VT-P15','VT-P16']:
        a.loc[code,'notes']='Chưa xác nhận chức năng công viên công cộng tại tọa độ.'
    for n in [3,9,10,11,13]:
        url={3:'https://nhandan.vn/xay-dung-cong-vien-tao-diem-nhan-cho-do-thi-o-phia-dong-thanh-pho-ho-chi-minh-post955246.html',10:'https://www.sggp.org.vn/khai-mac-le-hoi-nghinh-ong-thang-tam-nam-2026-tai-vung-tau-post873489.html'}.get(n,'https://dantri.com.vn/thoi-su/vung-tau-dau-tu-hang-chuc-ty-dong-nang-cap-cac-cong-vien-20261105133447713.htm')
        a.loc[f'VT-P{n:02}',['source','verdict','notes']]=[url,'NAME_WARD','Có nguồn ghi nhận công viên ở Vũng Tàu. Chưa xác minh ranh và cổng.']
    print(pd.crosstab(a.ward,a.verdict))
    a.to_csv(out/'review46.csv',encoding='utf-8-sig')
    s['web_review']=s.osm_key.map(a.set_index('osm_id').verdict).fillna('OUTSIDE_SAMPLE')
    for name,x in [('main',s),('stress',s[~s.web_review.isin(['UNRESOLVED','CAMPUS_UNCLEAR'])])]:
        path=out/(name+'.parquet')
        x.to_parquet(path)
        replay(graph,path,out/(name+'.csv'))
        if name=='main':run(graph,path,out/'hours.csv')
    pd.testing.assert_frame_equal(pd.read_csv(out/'hours.csv'),pd.read_csv(base/'documents/hourly_pilot.csv'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['base','graph','out']:p.add_argument(k,type=Path)
    audit(**vars(p.parse_args()))

