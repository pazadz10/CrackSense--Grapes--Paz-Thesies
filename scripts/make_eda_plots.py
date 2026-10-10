"""Generate report figures for the thesis Results section (5.1 EDA / descriptive).
Saves PNGs into ../plots/.

Style matches the two reference figures already in plots/:
- 2023 treatments: 1 day low (Black), 3 days low (Pink), 1 day high (Yellow),
  3 days high (Blue), Supplant (Green).
- 2024/2025 treatments: High (Blue), Low to high (Yellow), High to low (Red), Low (Pink).
- Time series = line + error bars; consistent treatment colors.
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB   = os.path.join(ROOT, "data", "WP3_DataBase_2025.xlsx")
YALL = os.path.join(ROOT, "data", "Yearly_all.xlsx")
OUT  = os.path.join(ROOT, "plots", "eda")
os.makedirs(OUT, exist_ok=True)

# ── Treatment colour maps ───────────────────────────────────────────────
COLORS_2023 = {
    "Black":  "#000000",   # 1 day low
    "White":  "#F4A6C0",   # 3 days low -> pink (White == 3-day-low protocol in 2023)
    "Yellow": "#F4C430",   # 1 day high
    "Blue":   "#1F77E0",   # 3 days high
    "Green":  "#2CA02C",   # Supplant
}
COLORS_MOD = {              # 2024, 2025 - same protocol names
    "Blue":   "#1F77E0",    # High
    "Yellow": "#F4C430",    # Low -> High
    "Red":    "#D62728",    # High -> Low
    "White":  "#F4A6C0",    # Low  (rendered pink to match existing figure)
    "Pink":   "#F4A6C0",
}
LABEL_2023 = {"Black":"1 day low","White":"3 days low","Yellow":"1 day high",
              "Blue":"3 days high","Green":"Supplant"}
LABEL_MOD  = {"Blue":"High","Yellow":"Low to high","Red":"High to low","White":"Low"}

def color_for(treatment, year):
    t = str(treatment).strip()
    if year == 2023:
        return COLORS_2023.get(t, "#888888")
    return COLORS_MOD.get(t, "#888888")

def label_for(treatment, year):
    t = str(treatment).strip()
    if year == 2023:
        return LABEL_2023.get(t, t)
    return LABEL_MOD.get(t, t)

def clean_tid(x):
    s = str(x).strip()
    return re.sub(r"_[ew]$", "", s, flags=re.IGNORECASE)

# ── Load monthly (SWP / SC / Firmness) ───────────────────────────────────
monthly = pd.read_excel(DB, sheet_name=" Field Monthly measurements")
monthly.columns = monthly.columns.str.strip()
monthly = monthly.rename(columns={
    "Treatment":"Treatment", "Study year":"Year",
    "Flight date":"Date", "Stotmatal CondUctance":"SC",
    "Firmness (N)":"Firm",
})
monthly["TreeID_clean"] = monthly["TreeID"].apply(clean_tid)
monthly["Date"] = pd.to_datetime(monthly["Date"], errors="coerce", dayfirst=True)
monthly["Year"] = pd.to_numeric(monthly["Year"], errors="coerce").astype("Int64")
monthly = monthly.dropna(subset=["Date","Year","Treatment"])
# Drop rows where the parsed date's calendar year doesn't match the Study year
# (day/month ambiguity in the raw Excel dates for a subset of 2025 rows).
monthly = monthly[monthly["Date"].dt.year == monthly["Year"].astype(int)]
# average duplicated (tree, date) rows
num_cols = ["SWP","SC","Firm"]
monthly = (monthly
    .groupby(["Year","Treatment","TreeID_clean","Date"], as_index=False)[num_cols]
    .mean(numeric_only=True))
monthly["Treatment"] = monthly["Treatment"].astype(str).str.strip()
# Week = ISO growing-season week counted from Jan 1 (comparable across years)
monthly["Week"] = (monthly["Date"].dt.dayofyear // 7 + 1).astype(int)

# ── Helper: seasonal plot (mean ± SE by treatment × date) ────────────────
def seasonal_panel(ax, sub, var, year, ylabel):
    if sub[var].dropna().empty:
        ax.set_title(f"{year} (no data)"); return
    g = sub.dropna(subset=[var]).groupby(["Treatment","Date"])[var].agg(['mean','sem']).reset_index()
    for t, s in g.groupby("Treatment"):
        s = s.sort_values("Date")
        ax.errorbar(s["Date"], s["mean"], yerr=s["sem"].fillna(0),
                    marker="o", ms=4, lw=1.5, capsize=3,
                    color=color_for(t, year), label=label_for(t, year))
    ax.set_title(str(year)); ax.set_ylabel(ylabel)
    ax.grid(alpha=.25)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    for lb in ax.get_xticklabels(): lb.set_rotation(35); lb.set_ha("right")

def seasonal_fig(var, ylabel, fname, title):
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5), sharey=True)
    for ax, yr in zip(axes, [2023, 2024, 2025]):
        sub = monthly[monthly["Year"]==yr]
        seasonal_panel(ax, sub, var, yr, ylabel if yr==2023 else "")
    # combined legend
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles[l] = h
    fig.legend(handles.values(), handles.keys(), loc="center right",
               title="Treatment", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle(title, fontsize=14, y=1.02)
    fig.tight_layout(rect=[0,0,0.9,1])
    p = os.path.join(OUT, fname)
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)

# ── Figures 2, 3, 4 — Seasonal SWP / SC / Firmness (all 3 years) ─────────
seasonal_fig("SWP",  "SWP (MPa)",                          "fig2_seasonal_SWP_all_years.png",  "Seasonal SWP by treatment")
seasonal_fig("SC",   "Stomatal Conductance (mol m^-2 s^-1)","fig3_seasonal_SC_all_years.png",   "Seasonal Stomatal Conductance by treatment")
seasonal_fig("Firm", "Firmness (N)",                        "fig4_seasonal_Firmness_all_years.png","Seasonal berry firmness by treatment")

# ── Figure 1 — Data coverage matrix ──────────────────────────────────────
def coverage_matrix(target_col, fname, title):
    """Rows = tree-season sorted by (year, treatment, tree), cols = week 1..15.
    Cell shaded if a measurement exists that week."""
    df = monthly.dropna(subset=[target_col]).copy()
    df["ts"] = df["TreeID_clean"] + "_" + df["Year"].astype(str)
    grid = (df.groupby(["ts","Week"]).size().unstack(fill_value=0) > 0).astype(int)
    # Show only weeks that ever have data (drop empty leading/trailing weeks)
    weeks_used = sorted([w for w in grid.columns if grid[w].sum() > 0])
    grid = grid[weeks_used]
    # Order rows
    order = df[["ts","Year","Treatment","TreeID_clean"]].drop_duplicates()
    order = order.sort_values(["Year","Treatment","TreeID_clean"])
    grid = grid.reindex(order["ts"].values)
    # Row colours by treatment
    row_colors = [color_for(t, y) for t, y in zip(order["Treatment"], order["Year"])]

    fig, ax = plt.subplots(figsize=(9, max(4, 0.16*len(grid))))
    ax.imshow(grid.values, aspect="auto", cmap="Greys", vmin=0, vmax=1,
              interpolation="nearest")
    ax.set_xticks(range(len(grid.columns)))
    ax.set_xticklabels(grid.columns)
    ax.set_xlabel("Season week")
    ax.set_ylabel("Tree-season (grouped by year & treatment)")
    ax.set_yticks(range(len(grid)))
    ax.set_yticklabels(grid.index, fontsize=6)
    for tk, c in zip(ax.get_yticklabels(), row_colors):
        tk.set_color(c)
    # Horizontal separators between years
    ys = order["Year"].values
    for i in range(1, len(ys)):
        if ys[i] != ys[i-1]:
            ax.axhline(i-0.5, color="red", lw=0.7)
    ax.set_title(f"{title}   (n = {len(grid)} tree-seasons)")
    fig.tight_layout()
    p = os.path.join(OUT, fname)
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)

coverage_matrix("SWP",  "fig1a_coverage_SWP.png",  "Data coverage — SWP")
coverage_matrix("SC",   "fig1b_coverage_SC.png",   "Data coverage — Stomatal Conductance")
coverage_matrix("Firm", "fig1c_coverage_Firmness.png","Data coverage — Firmness")

# ── Load yearly (yield + cracking) ───────────────────────────────────────
raw = pd.read_excel(DB, sheet_name="Field Yearly Information", header=None)
# real header = row 0; data starts row 3
hdr = raw.iloc[0].astype(str).str.strip().tolist()
raw.columns = hdr
raw = raw.iloc[3:].reset_index(drop=True)
raw = raw.rename(columns={"Treatment":"Treatment","Study year":"Year",
                          "Total Weight":"TotalWeight",
                          "Clusters per vine":"ClustersPerVine",
                          "Weight of berry (final), g":"BerryWeight"})
raw["Year"] = pd.to_numeric(raw["Year"], errors="coerce")
raw = raw.dropna(subset=["Year","Treatment"])
raw["Year"] = raw["Year"].astype(int)
raw["Treatment"] = raw["Treatment"].astype(str).str.strip()
for c in ["TotalWeight","ClustersPerVine","BerryWeight"]:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")

# ── Figure 6 — Yield & quality by treatment (all 3 years) ────────────────
def yield_fig():
    metrics = [("TotalWeight","Total Weight (kg)"),
               ("ClustersPerVine","Clusters per vine"),
               ("BerryWeight","Berry weight (g)")]
    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex=False)
    for j, yr in enumerate([2023, 2024, 2025]):
        sub = raw[raw["Year"]==yr]
        for i, (col, ylab) in enumerate(metrics):
            ax = axes[i, j]
            g = sub.dropna(subset=[col]).groupby("Treatment")[col].agg(['mean','sem'])
            if g.empty:
                ax.set_title(f"{yr} — {ylab} (no data)"); continue
            colors = [color_for(t, yr) for t in g.index]
            ax.bar(g.index, g["mean"], yerr=g["sem"].fillna(0),
                   color=colors, edgecolor="black", capsize=4)
            if i == 0: ax.set_title(str(yr), fontsize=13)
            if j == 0: ax.set_ylabel(ylab)
            ax.grid(axis="y", alpha=.25)
            for lb in ax.get_xticklabels(): lb.set_rotation(25); lb.set_ha("right")
    fig.suptitle("Yield & berry quality by treatment", fontsize=15, y=1.01)
    fig.tight_layout()
    p = os.path.join(OUT, "fig6_yield_quality_all_years.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)

yield_fig()

# ── Cracking distributions from Yearly_all.xlsx (end-of-season = last date) ──
def load_cracking():
    out = []
    xl = pd.ExcelFile(YALL)
    for kind in ["HC","Sev"]:
        for yr in [2023, 2024, 2025]:
            sh = f"{kind}_{yr}"
            if sh not in xl.sheet_names: continue
            d = pd.read_excel(xl, sheet_name=sh)
            d.columns = [str(c).strip() for c in d.columns]
            date_cols = [c for c in d.columns if c not in ("Treatment","TreeID")]
            # Per-tree last non-NaN value across date columns
            # (in 2023 some treatments have no measurement on the final date;
            # taking the global last column would silently drop them.)
            vals = d[date_cols].apply(pd.to_numeric, errors="coerce")
            last_val = vals.ffill(axis=1).iloc[:, -1]
            tmp = pd.DataFrame({
                "Treatment": d["Treatment"], "TreeID": d["TreeID"],
                "value": last_val,
            })
            tmp["Year"] = yr
            tmp["Metric"] = "Healthy %" if kind=="HC" else "Severity"
            out.append(tmp)
    return pd.concat(out, ignore_index=True)

crack = load_cracking()
crack["Treatment"] = crack["Treatment"].astype(str).str.strip()
crack["value"] = pd.to_numeric(crack["value"], errors="coerce")
crack = crack.dropna(subset=["value"])

# ── Figure 7 — Cracking outcome boxplots (per treatment, per year) ──────
def cracking_boxplots():
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey="row")
    for i, metric in enumerate(["Healthy %","Severity"]):
        for j, yr in enumerate([2023, 2024, 2025]):
            ax = axes[i, j]
            sub = crack[(crack["Metric"]==metric) & (crack["Year"]==yr)]
            if sub.empty:
                ax.set_title(f"{yr} — no data"); continue
            treats = sorted(sub["Treatment"].unique(),
                            key=lambda t: list(COLORS_2023 if yr==2023 else COLORS_MOD).index(t)
                            if t in (COLORS_2023 if yr==2023 else COLORS_MOD) else 99)
            data = [sub[sub["Treatment"]==t]["value"].values for t in treats]
            bp = ax.boxplot(data, patch_artist=True, widths=0.6,
                            medianprops=dict(color="black", lw=1.5))
            for patch, t in zip(bp["boxes"], treats):
                patch.set_facecolor(color_for(t, yr)); patch.set_alpha(0.75)
            ax.set_xticks(range(1, len(treats)+1))
            ax.set_xticklabels([label_for(t, yr) for t in treats],
                               rotation=25, ha="right")
            if i == 0: ax.set_title(str(yr), fontsize=13)
            if j == 0: ax.set_ylabel(metric)
            ax.grid(axis="y", alpha=.25)
    fig.suptitle("End-of-season cracking outcomes by treatment", fontsize=15, y=1.02)
    fig.tight_layout()
    p = os.path.join(OUT, "fig7_cracking_boxplots_all_years.png")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)

cracking_boxplots()

print("\nDone.")
