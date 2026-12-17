"""Inspect Chapter 4 inputs before designing pedestrian routing."""
import argparse
import json
from pathlib import Path

import geopandas as gpd


def profile(frame, keys, tags):
    geom = frame.geometry
    return {
        "rows": len(frame),
        "crs": str(frame.crs),
        "geometry": geom.geom_type.value_counts().to_dict(),
        "missing_or_empty": int((geom.isna() | geom.is_empty).sum()),
        "invalid_nonempty": int((geom.notna() & ~geom.is_empty & ~geom.is_valid).sum()),
        "missing_keys": int(frame[keys].isna().any(axis=1).sum()),
        "duplicate_keys_after_first": int(frame.duplicated(keys).sum()),
        "tags": {tag: frame[tag].fillna("<missing>").value_counts().to_dict()
                 for tag in tags},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--services", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix.lower() != ".json":
        parser.error("--out must be a JSON file")
    pop = gpd.read_parquet(args.data / "population.parquet")
    sites = gpd.read_parquet(args.services or args.data.parents[1]/"validation/hcmgis/v1/services_v1.parquet")
    roads = gpd.read_file(args.data / "walk.gpkg", layer="walk_candidates")
    result = {
        "population": profile(pop, ["cell_id"], []),
        "services": profile(sites, ["osm_key", "service"],
                            ["service", "review_status", "entrance", "source_geometry"]),
        "roads": profile(roads, ["osm_key"], ["oneway:foot", "bridge", "tunnel", "layer"]),
        "road_fields": list(roads.columns),
        "nonpositive_or_missing_length": int((roads.length_m.isna() | (roads.length_m <= 0)).sum()),
        "excluded_still_present": int(sites.review_status.isin(["FP", "EXCLUDE"]).sum()),
        "same_known_crs": pop.crs is not None and pop.crs == sites.crs == roads.crs,
    }
    report = json.dumps(result, indent=2, ensure_ascii=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
