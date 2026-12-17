"""Rebuild the dated four-ward audit from the output of preparation step 7."""
from pathlib import Path
import pandas as pd
import geopandas as gpd
from review_services import norm, D, V


def main():
    out = V / "v1"
    out.mkdir(exist_ok=True)
    keys = pd.read_csv(V/"map_key.csv", keep_default_na=False).set_index("code")
    keys = keys[keys.is_candidate].copy()
    review = pd.read_csv(V/"reviewed.csv", keep_default_na=False).set_index("osm_id")
    ref = pd.read_csv(V/"school_reference.csv")
    base = gpd.read_parquet(D/"service_candidates.parquet").set_index("osm_key")
    areas = gpd.read_file(V/"quality_review.gpkg", layer="review_areas").set_index("osm_key")
    assert base.index.is_unique and review.index.is_unique and keys.osm_id.is_unique
    keys["manual"] = review.loc[keys.osm_id, "status"].values
    keys["keep"] = keys.osm_id.isin(base.index)
    assert keys.keep.equals(~keys.manual.isin(["FP","EXCLUDE"]))
    keys["evidence_v1"] = ""
    keys["decision"] = keys.manual.replace({"":"PENDING"})
    node = keys.loc["VT-P01","osm_id"]
    assert node == "n11601268350" and "VTH3" in base.loc[node,"name"]
    keys.loc["VT-P01",["keep","decision","evidence_v1"]] = [
        False,"EXCLUDE_GROUP","https://www.vungtauhash.com/about.html"]
    final = base.drop(index=node).copy()
    keys["snapshot"] = "2026-12-17"
    keys["area_available"] = keys.osm_id.isin(areas.index)
    keys["norm_name"] = keys.name.map(norm)
    keys["reference_match"] = False
    keys["related_area"] = ""
    point, polygon = keys.loc[["DA-S01","DA-S08"],"osm_id"]
    assert areas.crs == final.crs and areas.loc[polygon,"geometry"].covers(final.loc[point,"geometry"])
    keys.loc["DA-S01","related_area"] = polygon
    rows = []
    for ward, group in ref.groupby("ward"):
        names = set(group.reference_name.map(norm))
        sel = (keys.ward == ward) & (keys.service == "school")
        keys.loc[sel,"reference_match"] = keys.loc[sel,"norm_name"].isin(names)
        for version, mask in [("raw",sel),("v1",sel & keys.keep)]:
            found = set(keys.loc[mask,"norm_name"])
            assert "" not in found
            rows.append([version,ward,len(found),len(names),len(found & names)])
    stats = pd.DataFrame(rows,columns=["version","ward","found","reference","matched"])
    totals = stats.groupby("version",as_index=False).sum(numeric_only=True).assign(ward="TOTAL")
    stats = pd.concat([stats,totals],ignore_index=True)
    stats["name_precision"] = stats.matched / stats.found
    stats["name_recall"] = stats.matched / stats.reference
    missing = ref[ref.matched_records.eq(0)].copy()
    missing["snapshot"] = "2026-12-17"
    missing["decision"] = "NO_VERIFIED_LOCATION"
    missing["extra_source"] = ""
    missing.loc[missing.reference_name.eq("Kim Đồng"),"extra_source"] = (
        "https://thkimdongbinhtan.hcm.edu.vn/lich-su-thanh-lap-truong/cmb/40139")
    missing.loc[missing.reference_name.eq("Dĩ An"),"decision"] = "POSSIBLE_ALIAS_DA-S09"
    missing.loc[missing.reference_name.eq("Việt Anh"),"extra_source"] = (
        "https://baocaonhanh.hcm.edu.vn/tieu-hoc/truong/77747422")
    for name, frame in [("name_metrics",stats),("audit",keys.reset_index()),
                        ("unmatched",missing)]:
        frame.to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig")
    final.reset_index().to_parquet(out/"services_v1.parquet",index=False)
    audit = keys.reset_index()
    audit["geometry"] = gpd.points_from_xy(audit.lon,audit.lat,crs=4326)
    gpd.GeoDataFrame(audit,geometry="geometry").to_crs(final.crs).to_file(
        out/"audit.gpkg",layer="audit",driver="GPKG",mode="w",index=False)
    print(stats.to_string(index=False))
    print(final.groupby("service").ma_xa.agg(["size","count"]))
    print(keys.groupby(["ward","service"]).keep.sum())


if __name__ == "__main__":
    main()
