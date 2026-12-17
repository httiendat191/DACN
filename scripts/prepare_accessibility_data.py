"""Chuẩn bị và kiểm tra dữ liệu tiếp cận đi bộ tại TP.HCM."""
import math
from rasterio.warp import transform_bounds
import argparse
import re
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.features import geometry_window, rasterize
import shapely

CRS = 32648
SAMPLE = ["Bến Thành", "Bình Tân", "Dĩ An", "Vũng Tàu"]
TAGS = "name amenity leisure building access foot highway opening_hours entrance barrier bridge tunnel layer oneway:foot area isced:level school operator".split()
HSTORE = re.compile(r'"((?:\\.|[^"\\])*)"=>"((?:\\.|[^"\\])*)"')


def one(root, pattern):
    matches = list(root.rglob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Cần đúng một tệp {root}/{pattern}, tìm thấy {len(matches)}")
    return matches[0]


def csv_out(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def write(g, path, layer):
    g.to_file(path, layer=layer, driver="GPKG", index=False, engine="pyogrio")


def normalize_wards(w):
    """Chuẩn hóa trên bản sao, giữ mã HCMGIS gốc để truy vết."""
    if not {"madvhc", "tendvhc"}.issubset(w.columns):
        return w
    w = w.copy()
    w["ten_xa"] = (w.tendvhc.str.normalize("NFC").str.strip()
                   .str.replace(r"(?i)^(phường|xã|đặc khu)\s+", "", regex=True))
    if w.ten_xa.nunique() != 168 or not set(SAMPLE).issubset(w.ten_xa):
        raise ValueError("Cần kiểm tra tên 168 đơn vị TP.HCM")
    w["ma_tinh"] = "79"  # phạm vi dự án TP.HCM
    w["ma_xa"] = pd.to_numeric(w.madvhc, errors="raise").astype("Int64").astype("string")
    # Đối chiếu theo tên với danh mục 168 đơn vị năm 2025:
    # https://thuvienphapluat.vn/phap-luat-nha-dat/cap-nhat-ma-so-168-don-vi-hanh-chinh-cap-xa-tai-tphcm-sau-sap-nhap-moi-nhat-2025-9803.html
    fixes = {
        ("An Khánh","27118"):"27094", ("An Nhơn","26887"):"26876",
        ("Bàn Cờ","27160"):"27154", ("Bình Phú","27385"):"27364",
        ("Hiệp Bình","26812"):"26809", ("Hạnh Thông","26902"):"26890",
        ("Linh Xuân","26794"):"26800", ("Phú Thuận","27022"):"27484",
        ("Tam Bình","26797"):"26803", ("Thông Tây Hội","26899"):"26898",
        ("Tân Sơn Nhì","27010"):"27019",
    }
    original = w.ma_xa.copy()
    for (name,old),new in fixes.items():
        w.loc[w.ten_xa.eq(name) & original.eq(old),"ma_xa"] = new
    w["code_changed"] = w.ma_xa.ne(original)
    print(f"HCMGIS: {original.nunique()} mã gốc riêng biệt, {w.code_changed.sum()} mã được hiệu chỉnh.")
    if w.ma_xa.isna().any():
        raise ValueError("Thiếu mã hành chính")
    return w


def inspect_inputs(args):
    issues = []
    bounds = None
    for folder, pattern in [("boundary", "*.gpkg"), ("osm", "*.osm.pbf"), ("worldpop", "*.tif")]:
        files = sorted((args.raw / folder).rglob(pattern))
        print(f"\n[{folder}] {len(files)} tệp")
        if not files:
            issues.append(f"Thiếu {folder}")
        if folder == "worldpop":
            break
        for path in files:
            try:
                print(path.name, round(path.stat().st_size / 1048576, 2), "MiB")
                layers = pyogrio.list_layers(path)
                for layer, geometry in layers:
                    if not geometry:
                        continue
                    if folder == "osm":
                        print("  ", layer, geometry)
                        continue
                    w = normalize_wards(gpd.read_file(path, layer=layer))
                    print(layer, len(w), w.crs, list(w.columns))
                    bad = (~w.is_valid | w.is_empty).sum()
                    codes = w["ma_xa"].nunique() if "ma_xa" in w else None
                    print("Hình học lỗi/rỗng:", bad, "| Mã xã riêng biệt:", codes)
                    if len(w) != 168 or codes != 168 or bad:
                        issues.append(f"Kiểm tra ranh {layer}")
                    bounds = w.to_crs(4326).total_bounds
                    print("Khung bao WGS84:", bounds.round(5))
                if folder == "osm":
                    if "lines" not in layers[:, 0]:
                        issues.append(f"Thiếu lớp lines: {path.name}")
                        continue
                    if not args.sample_osm:
                        print("Đã kiểm tra danh sách lớp OSM. Bỏ qua đọc đường mẫu.")
                        continue
                    print("Đang đọc đường mẫu từ PBF", flush=True)
                    sample = pyogrio.read_dataframe(path, layer="lines", max_features=1)
                    if sample.empty or sample.geometry.isna().any():
                        issues.append("Không đọc được đường mẫu")
                    else:
                        print("Đọc được 1 đường mẫu, chưa kiểm tra toàn bộ PBF.")
            except Exception as exc:
                issues.append(f"{path.name}: {exc}")

    grid = None
    for code in ("T_F", "T_M", "t_05"):
        name = f"vnm_{code}_{args.year}_CN_100m_R2025A_v1.tif"
        matches = [p for p in files if p.name.lower() == name.lower()]
        if not matches:
            print("Không thấy:", name)
            issues.append(f"Thiếu {name}")
            continue
        if len(matches) > 1:
            issues.append(f"Trùng tên {name}")
            continue
        try:
            with rasterio.open(matches[0]) as ds:
                print(ds.name, ds.crs, ds.shape, "độ phân giải:", ds.res, "NoData:", ds.nodata)
                if ds.count != 1 or not ds.crs:
                    raise ValueError("Cần một band và CRS hợp lệ")
                current = (ds.crs, ds.shape, ds.transform)
                if grid is None:
                    grid = current
                elif current != grid:
                    issues.append(f"Lệch lưới {name}")
                if bounds is not None:
                    l, b, r, t = transform_bounds(ds.crs, 4326, *ds.bounds)
                    if not (l <= bounds[0] and b <= bounds[1] and r >= bounds[2] and t >= bounds[3]):
                        issues.append(f"Khung raster chưa bao trọn ranh: {name}")
        except Exception as exc:
            issues.append(f"{name}: {exc}")
    print("\nKiểm tra sơ bộ:", issues or "Không phát hiện lỗi ở các đầu vào bắt buộc.")
    return int(bool(issues))


def study_area(data, target, buffer_m):
    if not math.isfinite(buffer_m) or buffer_m <= 0:
        raise ValueError("--buffer-m phải là số dương hữu hạn")
    src = None
    if src is None:
        files = list((data / "raw" / "boundary").glob("*.gpkg"))
        if len(files) != 1:
            raise ValueError("Cần đúng một tệp ranh GPKG")
        src = files[0]
    wards = normalize_wards(gpd.read_file(src))
    if not {"ma_xa", "ma_tinh"}.issubset(wards.columns) or wards.crs is None:
        raise ValueError("Thiếu ma_xa, ma_tinh hoặc hệ tọa độ")
    codes = wards.ma_xa.fillna("").astype(str).str.strip()
    if (len(wards) != 168 or codes.nunique() != 168 or codes.eq("").any()
            or not wards.ma_tinh.astype(str).str.strip().eq("79").all()):
        raise ValueError("Cần 168 mã xã riêng biệt thuộc TP.HCM (79)")
    wards = wards.to_crs(32648)
    if (not wards.geom_type.isin(["Polygon", "MultiPolygon"]).all()
            or not wards.is_valid.all() or wards.is_empty.any()):
        raise ValueError("Kiểm tra hình học vùng trước khi gộp")

    # Gộp trước khi tạo vùng đệm để bỏ đường biên nội bộ, giữ các đảo.
    city = wards.geometry.union_all()
    search = city.buffer(buffer_m)
    if not search.covers(city):
        raise ValueError("Vùng tìm kiếm không bao phủ hết vùng thống kê")
    overlap = max(0.0, wards.area.sum() - city.area)
    layers = {
        "wards": wards,
        "city": gpd.GeoDataFrame({"area_km2": [city.area / 1e6]}, geometry=[city], crs=wards.crs),
        "search_area": gpd.GeoDataFrame({"buffer_m": [buffer_m]}, geometry=[search], crs=wards.crs),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        temp = Path(tmp) / "area.gpkg"
        for name, frame in layers.items():
            frame.to_file(temp, layer=name, driver="GPKG", index=False)
            check = gpd.read_file(temp, layer=name)
            if (len(check) != len(frame) or check.crs != wards.crs
                    or not check.is_valid.all() or check.is_empty.any()):
                raise ValueError(f"Lỗi kiểm tra lớp {name}")
        temp.replace(target)
    print(f"wards: {len(wards)} đơn vị | EPSG:32648")
    print(f"city: {city.area / 1e6:.2f} km² theo hình học")
    print(f"search_area: vùng đệm {buffer_m:g} m")
    print(f"Tổng diện tích từng đơn vị trừ diện tích gộp: {overlap:.2f} m²")
    print(target)


def extract(raw, out, area):
    """03. GDAL đọc theo lô. Giữ nguyên hình học giao vùng, không cắt đứt đường."""
    src = one(raw / "osm", "*.osm.pbf")
    extract_file(src, out, area)


def extract_file(src, out, area):
    shapely.prepare(area)
    counts = {}
    box = shapely.box(*area.bounds)
    for layer in ["points", "lines", "multipolygons"]:
        print("  Đang đọc", layer, "từ", src.name, flush=True)
        n = 0
        with pyogrio.open_arrow(src, layer=layer, use_pyarrow=True, batch_size=32768) as (meta, reader):
            for i, batch in enumerate(reader, 1):
                if i == 1 or i % 10 == 0:
                    print(f"  {layer}: {i} lô, đã giữ {n:,} đối tượng", flush=True)
                df = batch.to_pandas()
                geom = shapely.from_wkb(df.pop(meta["geometry_name"] or "wkb_geometry").values)
                mask = shapely.intersects(geom, box)
                if not mask.any():
                    continue
                df = df.loc[mask].copy()
                geom = geom[mask]
                mask = shapely.intersects(area, geom)
                if not mask.any():
                    continue
                df = df.loc[mask].copy()
                df["geometry"] = geom[mask]
                other = df["other_tags"].fillna("")
                if layer == "points":
                    df = df.loc[other.str.contains(r'"(?:amenity|leisure|entrance)"=>') | df.barrier.notna()].copy()
                elif layer == "lines":
                    df = df.loc[df.highway.notna()].copy()
                else:
                    df = df.loc[df.amenity.notna() | df.leisure.notna() | df.building.notna()].copy()
                if df.empty:
                    continue
                tags = [dict(HSTORE.findall(s)) for s in df.other_tags.fillna("")]
                for k in TAGS:
                    if k not in df:
                        df[k] = [d.get(k) for d in tags]
                if layer == "multipolygons":
                    df["osm_key"] = ("r" + df.osm_id).fillna("w" + df.osm_way_id)
                else:
                    df["osm_key"] = ("n" if layer == "points" else "w") + df.osm_id
                if df.osm_key.isna().any():
                    raise ValueError("Thiếu mã OSM")
                g = gpd.GeoDataFrame(df[["osm_key", *TAGS, "geometry"]], geometry="geometry", crs=4326).to_crs(CRS)
                for col in ["osm_key", *TAGS]:
                    g[col] = g[col].astype("string")
                g.to_file(out/"osm.gpkg", layer=layer, driver="GPKG", append=n>0, index=False, engine="pyogrio")
                n += len(g)
        counts[layer] = n
        if not n:
            raise ValueError(f"Không có đối tượng {layer} trong vùng. Kiểm tra tệp OSM.")
    print(counts)


def population(raw, out, wards, year=2026):
    """04. Rasterize mã phường trên lưới gốc, quy tắc tâm ô."""
    paths = [one(raw/"worldpop", f"vnm_{code}_{year}_CN_100m_R2025A_v1.tif")
             for code in ("T_F", "T_M", "t_05")]
    with rasterio.open(paths[0]) as ds:
        ref = ds.crs, ds.transform, ds.shape
        w = wards.to_crs(ds.crs)
        win = geometry_window(ds, list(w.geometry))
        transform = ds.window_transform(win)
        labels = rasterize(((g, j+1) for j, g in enumerate(w.geometry)),
                           out_shape=(int(win.height), int(win.width)), transform=transform, dtype="uint16")
    rows, cols = np.nonzero(labels)
    ids = labels[rows, cols]-1
    values = []
    for path in paths:
        with rasterio.open(path) as ds:
            if (ds.crs, ds.transform, ds.shape) != ref:
                raise ValueError(f"Lệch lưới {path}")
            v = ds.read(1, window=win, masked=True)[rows, cols].astype("float64").filled(np.nan)
            if (v<0).any() or np.isinf(v).any():
                raise ValueError(f"Giá trị bất thường {path}")
            values.append(v)
    total = values[0]+values[1]
    young = values[2]
    x,y = rasterio.transform.xy(transform, rows, cols)
    points = gpd.GeoDataFrame(dict(cell_id=(rows+int(win.row_off))*ref[2][1]+cols+int(win.col_off),
        ma_xa=w.ma_xa.to_numpy()[ids], total=total, age_05=young),
        geometry=gpd.points_from_xy(x,y), crs=ref[0]).to_crs(CRS)
    points.to_parquet(out/"population.parquet", index=False)
    grouped = points.groupby("ma_xa")[["total","age_05"]]
    stats = grouped.sum(min_count=1).join(grouped.count().add_suffix("_valid")).join(grouped.size().rename("cells"))
    csv_out(w[["ma_xa","ten_xa"]].join(stats,on="ma_xa"), out/"population_by_ward.csv")
    print(f"  {len(points):,} tâm ô. Thiếu tổng: {np.isnan(total).sum():,}, thiếu 5–9: {np.isnan(young).sum():,}")
    print("  Ô có số trẻ vượt tổng dân số:", int((young>total).sum()))


def services(out, wards, source=None):
    """05. Không tự xác nhận cấp học, quyền vào hay gộp trùng theo tên."""
    layers = []
    for layer in ["points","multipolygons"]:
        g = gpd.read_file((source or out)/"osm.gpkg",layer=layer,
            where="leisure='park' OR amenity='school' OR building='school'")
        g["source_geometry"] = g.geom_type
        g["repaired"] = ~g.is_valid
        if g.repaired.any():
            g.loc[g.repaired, "geometry"] = g.loc[g.repaired].geometry.make_valid()
        g.geometry = g.representative_point()
        layers.append(g)
    s = pd.concat(layers,ignore_index=True)
    if s.empty:
        raise ValueError("Không có ứng viên dịch vụ")
    s["service"] = np.where(s.leisure.eq("park").fillna(False),"park","school")
    name = s.name.fillna("").str.lower().str.replace(r"\s+"," ",regex=True).str.strip()
    primary = name.str.contains(r"tiểu học|\bprimary\b|\bth\b") | s["isced:level"].fillna("").str.contains(r"\b1\b")
    s["primary_hint"] = primary & s.service.eq("school")
    s["has_hours"] = s.opening_hours.fillna("").str.strip().ne("")
    s = s.sjoin(wards[["ma_xa","ten_xa","geometry"]], how="left",predicate="intersects")
    s["ambiguous"] = s.index.duplicated(keep=False)
    s.loc[s.ambiguous,["ma_xa","ten_xa"]] = None
    s = s[~s.index.duplicated()].drop(columns="index_right").reset_index(drop=True)
    s["same_name"] = name.ne("") & s.assign(norm=name).duplicated(["ma_xa","service","norm"],keep=False)
    write(s,out/"services.gpkg","candidates")
    csv_out(s.groupby("service").agg(records=("osm_key","size"),with_hours=("has_hours","sum"),
        primary_hint=("primary_hint","sum")).reset_index(),out/"service_counts.csv")
    print("  Bản ghi ứng viên, gồm vùng đệm và có thể trùng:",s.service.value_counts().to_dict())


def roads(out, source=None):
    """06. Sàng lọc hình học, không suy ra nút giao từ giao cắt 2D."""
    r = gpd.read_file((source or out)/"osm.gpkg",layer="lines")
    walk = "footway pedestrian path steps living_street residential service unclassified track primary secondary tertiary primary_link secondary_link tertiary_link road".split()
    explicit = r.foot.isin(["yes","designated","permissive","official"])
    blocked = r.foot.isin(["no","private","use_sidepath"]) | (r.access.isin(["no","private"]) & ~explicit)
    keep = (r.highway.isin(walk) | explicit) & ~blocked & ~r.highway.isin(["construction","proposed"])
    keep &= ~r["area"].isin(["yes"]) & r.is_valid & (r.length>0)
    csv_out(r.assign(kept=keep).groupby("highway").agg(raw=("osm_key","size"),kept=("kept","sum")).reset_index(),out/"road_counts.csv")
    r = r.loc[keep].copy()
    r["length_m"] = r.length
    write(r,out/"walk.gpkg","walk_candidates")
    print(f"  {len(r):,} đường ứng viên. Chưa dựng đồ thị.")

def audit(out, wards, reviewed, source=None):
    """07. Xuất danh sách rà soát. Chỉ tính khi có đối chiếu độc lập."""
    missing = set(SAMPLE)-set(wards.ten_xa)
    if missing:
        raise ValueError(f"Thiếu phường mẫu: {missing}")
    s = gpd.read_file((source or out)/"services.gpkg",layer="candidates")
    s = s.loc[s.ten_xa.isin(SAMPLE)].copy()
    coords = s.to_crs(4326)
    s["lon"], s["lat"] = coords.geometry.x, coords.geometry.y
    s = s.rename(columns={"ten_xa":"ward","osm_key":"osm_id"})
    for col in ["ref_id","status","source","date","notes"]:
        s[col] = ""
    fields = "ward service osm_id ref_id status source date notes name primary_hint same_name access opening_hours lon lat".split()
    csv_out(s[fields].sort_values(["ward","service","name"]),out/"audit_template.csv")
    if not reviewed:
        print("  Đã tạo audit_template.csv. Chưa có danh sách đối chiếu, chưa tính precision/recall.")
        return
    d = pd.read_csv(reviewed,dtype=str,keep_default_na=False)
    d = d[fields[:7]].apply(lambda x:x.str.strip())
    if not d.ward.isin(SAMPLE).all() or not d.service.isin(["park","school"]).all():
        raise ValueError("Kiểm tra ward/service")
    d["status"] = d.status.str.upper().replace("", "PENDING")
    has_date = pd.to_datetime(d.date, format="%Y-%m-%d", errors="coerce").notna()
    d["documented"] = (d.status.ne("PENDING") & d.source.ne("") & has_date &
                       (~d.status.isin(["TP","FN"]) | d.ref_id.ne("")))
    for col in ["osm_id","ref_id"]:
        if d[d[col]!=""].duplicated(["service",col]).any():
            raise ValueError(f"Trùng {col}")
    keys = ["ward","service","osm_id"]
    if set(map(tuple,d.loc[d.osm_id!="",keys].values)) != set(map(tuple,s[keys].values)):
        raise ValueError("Danh sách mã OSM chưa khớp mẫu, giữ cả dòng EXCLUDE")
    for i,row in d.iterrows():
        if row.status not in ("PENDING","TP","FP","FN","EXCLUDE") or (
                row.status!="PENDING" and bool(row.osm_id) != (row.status!="FN")):
            raise ValueError(f"Kiểm tra trạng thái và mã tại dòng {i+2}")
    idx = pd.MultiIndex.from_product([SAMPLE,["park","school"]],names=["ward","service"])
    t = d.groupby(["ward","service","status"]).size().unstack(fill_value=0).reindex(
        index=idx,columns=["TP","FP","FN","EXCLUDE","PENDING"],fill_value=0)
    t["documented"] = d.groupby(["ward","service"]).documented.sum().reindex(idx,fill_value=0)
    t["reviewed"] = t[["TP","FP","FN","EXCLUDE"]].sum(axis=1)
    complete = t.PENDING.eq(0) & t.reviewed.eq(t.documented)
    for col, err in [("precision",t.FP),("recall",t.FN)]:
        t[col] = t.TP/(t.TP+err).replace(0,np.nan)
    t["f1"] = 2*t.TP/(2*t.TP+t.FP+t.FN).replace(0,np.nan)
    t.loc[~complete,["precision","recall","f1"]] = np.nan
    print(f"Đã ghi nhận {t.reviewed.sum()} dòng, còn {t.PENDING.sum()} dòng chưa xét. Chỉ số trống nếu thiếu đối chiếu.")
    candidates = gpd.read_file((source or out)/"services.gpkg",layer="candidates")
    candidates = candidates[candidates.service.eq("park") | candidates.primary_hint.eq(True)].copy()
    candidates["review_status"] = candidates.osm_key.map(
        d[d.osm_id.ne("")].set_index("osm_id").status).fillna("PENDING")
    candidates = candidates[~candidates.review_status.isin(["FP","EXCLUDE"])]
    candidates.to_parquet(out/"service_candidates.parquet",index=False)
    csv_out(t.reset_index(),out/"metrics.csv")


def summarize(out, source):
    """08. Thống kê theo phạm vi và ghi lại lỗi hình học ở lớp nguồn."""
    invalid = []
    counts = {}
    for layer in ["points", "lines", "multipolygons"]:
        g = gpd.read_file(source/"osm.gpkg", layer=layer, columns=["osm_key","name","amenity","building","leisure"])
        bad = g.loc[~g.is_valid | g.is_empty].copy()
        bad["reason"] = shapely.is_valid_reason(bad.geometry)
        invalid.append(bad.drop(columns="geometry").assign(layer=layer))
        counts[layer] = len(g)
        counts[layer+"_invalid"] = len(bad)
    csv_out(pd.concat(invalid,ignore_index=True),out/"geometry_issues.csv")
    pop = pd.read_parquet(source/"population.parquet",columns=["cell_id","ma_xa","total","age_05"])
    w = pd.read_csv(source/"population_by_ward.csv",dtype={"ma_xa":str})
    if pop.cell_id.duplicated().any() or len(w)!=168 or w.ma_xa.nunique()!=168:
        raise ValueError("Kiểm tra mã ô và mã phường")
    for col in ["total","age_05"]:
        if not np.isclose(pop[col].sum(), w[col].sum()):
            raise ValueError(f"Tổng trọng số không khớp: {col}")
        counts[col+"_sum"] = pop[col].sum()
        counts[col+"_missing"] = pop[col].isna().sum()
        counts[col+"_zero"] = pop[col].eq(0).sum()
        counts[col+"_positive"] = pop[col].gt(0).sum()
        w[col+"_missing"] = w.cells-w[col+"_valid"]
    counts["cells"] = len(pop)
    counts["age_above_total"] = (pop.age_05>pop.total).sum()
    counts["walk_candidates"] = pyogrio.read_info(source/"walk.gpkg",layer="walk_candidates")["features"]
    csv_out(w,out/"ward_quality.csv")
    csv_out(pd.DataFrame(list(counts.items()),columns=["metric","value"]),out/"dataset_summary.csv")
    s = gpd.read_file(source/"services.gpkg",layer="candidates")
    rows = []
    for scope, group in [("search_area",s), ("city",s[s.ma_xa.notna()])]:
        for category, df in [("park",group[group.service=="park"]),
                             ("all_school",group[group.service=="school"]),
                             ("primary_hint",group[group.primary_hint==True])]:
            rows.append(dict(scope=scope,category=category,records=len(df),
                             with_hours=int(df.has_hours.sum()),same_name=int(df.same_name.sum())))
    csv_out(pd.DataFrame(rows),out/"service_coverage.csv")
    print(counts)
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path(__file__).resolve().parents[1]/"data")
    p.add_argument("--from-step",type=int,choices=range(1,9),default=1)
    p.add_argument("--to-step",type=int,choices=range(1,9),default=8)
    p.add_argument("--reviewed",type=Path)
    p.add_argument("--year",type=int,default=2026)
    p.add_argument("--sample-osm",action="store_true")
    p.add_argument("--buffer-m",type=float,default=2000)
    args = p.parse_args()
    if args.from_step > args.to_step:
        p.error("Bước bắt đầu phải đứng trước hoặc bằng bước kết thúc")
    args.raw = args.data/"raw"
    saved_review = args.data/"validation"/"hcmgis"/"reviewed.csv"
    if args.from_step <= 7 <= args.to_step and args.reviewed is None and saved_review.is_file():
        args.reviewed = saved_review
        print("Dùng bản rà soát đã lưu:", saved_review)
    base = args.data/"processed"
    out = base/"accessibility"
    out.mkdir(parents=True,exist_ok=True)
    if args.reviewed and args.reviewed.resolve().parent==out.resolve():
        p.error("Lưu bản đối chiếu riêng trong data/validation trước khi chạy.")
    region = base/"study_area.gpkg"
    if args.from_step==1 and inspect_inputs(args):
        return 1
    if args.from_step<=2<=args.to_step:
        study_area(args.data,region,args.buffer_m)
    if args.to_step<3:
        return 0
    wards = gpd.read_file(region,layer="wards").to_crs(CRS)
    area = gpd.read_file(region,layer="search_area").to_crs(4326).geometry.union_all()
    jobs = [("Trích OSM",lambda:extract(args.raw,tmp,area)),
            ("Dân số",lambda:population(args.raw,tmp,wards,args.year)),
            ("Dịch vụ",lambda:services(tmp,wards,out)),
            ("Đường đi bộ",lambda:roads(tmp,out)),
            ("Kiểm định",lambda:audit(tmp,wards,args.reviewed,out)),
            ("Thống kê dữ liệu",lambda:summarize(tmp,out))]
    for step,(title,fn) in enumerate(jobs,3):
        if not args.from_step <= step <= args.to_step:
            continue
        print(f"[0{step}] {title}",flush=True)
        start = time.monotonic()
        with TemporaryDirectory(dir=out) as folder:
            tmp = Path(folder)
            fn()
            for path in tmp.iterdir():
                path.replace(out/path.name)
        print(f"  Xong bước {step} sau {time.monotonic()-start:.1f}s",flush=True)
    print("Kết quả:",out)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
