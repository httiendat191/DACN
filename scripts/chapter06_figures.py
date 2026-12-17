"""Check Chapter 6 inputs, then render report figures from a selected run."""
import argparse
import hashlib
import json
from pathlib import Path

import geopandas as gp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

ink = "#173549"
teal = "#007766"
rust = "#bd481e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                     "text.color": ink, "axes.labelcolor": ink, "axes.titlecolor": ink,
                     "xtick.color": ink, "ytick.color": ink})


def checked(path):
    info = json.loads((path / "run.json").read_text())
    if info["checks"] != "PASS":
        raise ValueError(path)
    return info


def check_city(run, data):
    info = checked(run)
    source = data / "validation/hcmgis/v1/services_v1.parquet"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == info["services_sha256"]
    sites = gp.read_parquet(run / "sites.parquet")
    target = gp.read_parquet(source)
    assert len(sites) == sites.osm_key.nunique() == 1887
    assert sites[target.columns].equals(target.reset_index(drop=True))
    raw = pd.read_csv(run / "measurements.csv")
    assert len(raw) == 144 and raw.checks.eq("PASS").all()
    assert raw.groupby(["service", "limit_m", "engine"]).iteration.nunique().eq(6).all()
    a = pd.read_csv(run / "accessibility.csv")
    assert len(a) == 1352 and not a.duplicated(["service", "limit_m", "ma_xa"]).any()
    np.testing.assert_allclose(a.yes + a.no + a.unknown, a.total)
    pop = pd.read_parquet(run / "origins.parquet")
    for k, weight in [("park", "total"), ("school", "age_05")]:
        previous = np.zeros(len(pop), bool)
        for radius in sorted(info["limits"]):
            status = pop[f"{k}_{radius}"]
            yes = status.eq("yes")
            assert not (previous & ~yes).any()
            previous = yes
            rows = a[(a.service == k) & (a.limit_m == radius)].set_index("ma_xa")
            for category in ["yes", "no", "unknown"]:
                totals = pop[weight].where(status.eq(category), 0).groupby(pop.ma_xa).sum()
                totals.loc["CITY"] = totals.sum()
                np.testing.assert_allclose(rows[category], totals.loc[rows.index], atol=1e-7, rtol=1e-12)
    return a[(a.ma_xa != "CITY") & (a.limit_m == 500)].copy()


def maps(data, city, dest):
    wards = gp.read_file(data / "processed/study_area.gpkg", layer="wards")
    colors = ["#eff4f4", "#c1e2db", "#76c4b3", "#32958c", "#11616b", "#0c334d"]
    levels = [0, 5, 10, 20, 40, 60, 100]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, len(colors), clip=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.85))
    fig.subplots_adjust(left=.01, right=.99, top=.91, bottom=.15, wspace=.035)
    for ax, k, title in zip(axes, ("park", "school"), ("Công viên · Toàn dân", "Trường tiểu học · Trẻ 5–9 tuổi")):
        frame = wards.merge(city[city.service == k], on="ma_xa", validate="one_to_one")
        assert len(frame) == 168 and frame.total.gt(0).all()
        frame["pct"] = 100 * frame.yes / frame.total
        frame["uncertain"] = frame.unknown / frame.total >= .2
        frame.geometry = frame.geometry.simplify(40)
        island = frame.ten_xa == "Côn Đảo"
        sub = ax.inset_axes([.012, .016, .21, .205])
        for panel, part in [(ax, frame[~island]), (sub, frame[island])]:
            part.plot(ax=panel, column="pct", cmap=cmap, norm=norm, edgecolor="#688088", linewidth=.34)
            flagged = part[part.uncertain]
            if len(flagged):
                flagged.plot(ax=panel, facecolor="none", edgecolor=rust, linewidth=.65, hatch="///")
            panel.set(xticks=[], yticks=[])
            panel.margins(.02)
            for spine in panel.spines.values():
                spine.set_color("#c8d3d7")
        sub.set_title("Côn Đảo", fontsize=9, pad=2)
        ax.set_title(title, fontsize=12, weight="bold", pad=8)
        x, y = ax.get_xlim()[0]+5500, ax.get_ylim()[0]+32000
        ax.plot([x, x+20000], [y,y], color=ink, lw=2)
        ax.text(x+10000, y+1700, "20 km", ha="center", fontsize=9)
    labels = ["< 5%", "5 – <10%", "10 – <20%", "20 – <40%", "40 – <60%", "≥ 60%"]
    handles = [Patch(facecolor=c, edgecolor="#688088", linewidth=.4, label=l) for c,l in zip(colors,labels)]
    fig.legend(handles=handles, ncol=6, frameon=False, loc="lower center", bbox_to_anchor=(.5,.072))
    fig.legend(handles=[Patch(facecolor="white", edgecolor=rust, hatch="///",
                label="Tỷ lệ chưa xác định từ 20% trở lên")], frameon=False, loc="lower center", bbox_to_anchor=(.5,.018))
    fig.savefig(dest / "ch06-coverage.pdf", bbox_inches="tight", pad_inches=.03)
    plt.close(fig)


def scaling(run, graph, dest):
    info = checked(run)
    assert info["graph"] == graph.name and not info["smoke"]
    raw = pd.read_csv(run / "measurements.csv")
    assert len(raw) == 406 and raw.checks.eq("PASS").all()
    summary = pd.read_csv(run / "strong_scaling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
    fig.subplots_adjust(left=.085, right=.98, bottom=.27, top=.89, wspace=.08)
    for ax,k,title in zip(axes, ["park","school"], ["Công viên","Trường tiểu học"]):
        g = summary[summary.service == k]
        ax.axhline(g.seq_s.iloc[0], color=ink, ls="--", label="Tuần tự", lw=1.3)
        for e,name,c,marker in [("mp","Multiprocessing",teal,"o"),("spark","Spark",rust,"s")]:
            x = g[g.engine == e].sort_values("workers")
            ax.errorbar(np.arange(5), x.median_s, yerr=[x.median_s-x.min_s, x.max_s-x.median_s],
                        label=name, color=c, marker=marker, lw=1.8, ms=5, capsize=4, elinewidth=1)
        ax.set_xticks(range(5), [1,2,4,8,16])
        ax.set_xlabel("Số đơn vị xử lý")
        ax.set_ylim(bottom=0)
        ax.set_title(title, weight="bold")
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:.2f}".replace(".",",")))
    axes[0].set_ylabel("Thời gian (giây)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(dest / "ch06-scaling.pdf", bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--scaling", type=Path)
    parser.add_argument("--dest", type=Path, default=Path(__file__).resolve().parents[1]/"thesis/Images")
    args = parser.parse_args()
    data = args.graph.resolve().parents[2]
    city = check_city(args.graph, data)
    args.dest.mkdir(parents=True, exist_ok=True)
    maps(data, city, args.dest)
    if args.scaling:
        scaling(args.scaling, args.graph, args.dest)
    print("Validated", args.graph, args.scaling)
