"""
Generate an interactive HTML report for experiment results.
"""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv("data/summary_table.csv")

GROUPS_ALL  = ["B1","N1","N2","N3","N4","N5","R1","S1","S2","S3"]
GROUPS_NO_R1 = [g for g in GROUPS_ALL if g != "R1"]
FORMULAS = df["FittingFormulaId"].unique().tolist()

COLOR_MAP = {
  "PhonakDigital": "#007FBE",
  "NalNl2":        "#ff7f0e",
}
BEST_COLORS = ["#007FBE", "#3399CC", "#80C5DF"]
SIDE_BY_SIDE_BLUE = {
  "NalNl2": "#ff9f40",
  "PhonakDigital": "#007FBE",
}

# ── Aggregate per run ──────────────────────────────────────────────────────────
def aggregate(df_in, groups, suffix):
    sub = df_in[df_in["Group"].isin(groups)]
    agg = sub.groupby(["Folder","FittingFormulaId","DirectSound","DirectSoundWeight","Offset"]).agg(
        OverallPct=("IdenticalPercentage","mean"),
        OverallMSE=("MSE_ProposedMinusAI","mean"),
    ).reset_index()
    agg.columns = [c + suffix if c in ["OverallPct","OverallMSE"] else c for c in agg.columns]
    return agg

agg_all   = aggregate(df, GROUPS_ALL,    "")
agg_no_r1 = aggregate(df, GROUPS_NO_R1, "_noR1")
runs = agg_all.merge(agg_no_r1[["Folder","OverallPct_noR1","OverallMSE_noR1"]], on="Folder")

# Score: high pct good, low MSE good → combine as pct - 100*MSE (normalised later)
for suffix in ["", "_noR1"]:
    runs[f"Score{suffix}"] = runs[f"OverallPct{suffix}"] - 100 * runs[f"OverallMSE{suffix}"]

# Per-group pivot for heatmaps / breakdown
grp_all   = df.pivot_table(index="Folder", columns="Group", values="IdenticalPercentage", aggfunc="first").reset_index()
grp_mse   = df.pivot_table(index="Folder", columns="Group", values="MSE_ProposedMinusAI",  aggfunc="first").reset_index()
runs = runs.merge(grp_all,  on="Folder").merge(grp_mse, on="Folder", suffixes=("_pct","_mse"))

# Rename _pct columns back to plain group names for readability
for g in GROUPS_ALL:
    if f"{g}_pct" in runs.columns:
        runs.rename(columns={f"{g}_pct": g}, inplace=True)

runs["Label"] = runs.apply(lambda r: f"DSW={r.DirectSoundWeight} Off={int(r.Offset)}", axis=1)
runs["ShortLabel"] = runs["Label"]
runs["ParamKey"] = runs.apply(
  lambda r: f"dsw={r.DirectSoundWeight}|off={int(r.Offset)}|ds={r.DirectSound}",
  axis=1,
)

# ── Select best 3 per formula ──────────────────────────────────────────────────
def top3(formula, score_col):
    sub = runs[runs["FittingFormulaId"] == formula].nlargest(3, score_col).copy()
    sub["Rank"] = [1,2,3]
    return sub

best_all   = {f: top3(f, "Score")        for f in FORMULAS}
best_no_r1 = {f: top3(f, "Score_noR1")   for f in FORMULAS}


def top3_nalnl2(score_col):
  sub = runs[runs["FittingFormulaId"] == "NalNl2"].nlargest(3, score_col).copy()
  sub["Rank"] = [1, 2, 3]
  return sub


def paired_rows_for_nalnl2(top3_nal):
  paired = {}
  for _, nal_row in top3_nal.iterrows():
    rank = int(nal_row["Rank"])
    mask = (
      (runs["DirectSoundWeight"] == nal_row["DirectSoundWeight"])
      & (runs["Offset"] == nal_row["Offset"])
      & (runs["DirectSound"] == nal_row["DirectSound"])
    )
    subset = runs[mask & runs["FittingFormulaId"].isin(["NalNl2", "PhonakDigital"])].copy()
    paired[rank] = {
      row["FittingFormulaId"]: row
      for _, row in subset.iterrows()
    }
  return paired


# ══════════════════════════════════════════════════════════════════════════════
# CHART HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def short_label(folder):
    """Extract DSW and Offset from folder name for a short label."""
    parts = folder.split("_")
    dsw = next((p for p in parts if p.startswith("0") or p.replace(".","").isdigit()), "?")
    offset_idx = next((i for i,p in enumerate(parts) if p == "OffsetSet"), None)
    offset = parts[offset_idx+1] if offset_idx is not None else "?"
    formula = next((p for p in parts if p in FORMULAS), "?")
    return f"{formula}\nDSW={parts[parts.index(formula)+2] if formula in parts else '?'} Off={offset}"

LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Segoe UI, Arial", size=13),
    paper_bgcolor="white",
    plot_bgcolor="#f8f9fa",
)

# ── 1. Scatter: OverallPct vs OverallMSE (all runs) ───────────────────────────
def chart_scatter(score_col, pct_col, mse_col, title):
    fig = go.Figure()
    pair_base = ["DirectSoundWeight", "Offset"]
    if "DirectSound" in runs.columns:
        pair_base.append("DirectSound")
    pair_table = runs.pivot_table(
        index=pair_base,
        columns="FittingFormulaId",
        values=[mse_col, pct_col],
        aggfunc="first"
    )
    if len(FORMULAS) >= 2:
        f1, f2 = FORMULAS[0], FORMULAS[1]
        x1_col = (mse_col, f1)
        x2_col = (mse_col, f2)
        y1_col = (pct_col, f1)
        y2_col = (pct_col, f2)
        if all(col in pair_table.columns for col in [x1_col, x2_col, y1_col, y2_col]):
            pairs = pair_table[[x1_col, x2_col, y1_col, y2_col]].dropna().reset_index()
            for _, row in pairs.iterrows():
                dsw_val = row["DirectSoundWeight"]
                offset_val = row["Offset"]
                if hasattr(dsw_val, "iloc"):
                    dsw_val = dsw_val.iloc[0]
                if hasattr(offset_val, "iloc"):
                    offset_val = offset_val.iloc[0]
                fig.add_trace(go.Scatter(
              x=[row[x1_col], row[x2_col]],
              y=[row[y1_col], row[y2_col]],
              mode="lines",
              line=dict(color="#94a3b8", width=1, dash="dash"),
              showlegend=False,
              hovertemplate=(
                f"Matched params: DSW={dsw_val}, Offset={int(float(offset_val))}"
                "<extra></extra>"
              ),
            ))

    for formula in FORMULAS:
        sub = runs[runs["FittingFormulaId"] == formula]
        fig.add_trace(go.Scatter(
            x=sub[mse_col], y=sub[pct_col],
            mode="markers", name=formula,
            marker=dict(size=10, color=COLOR_MAP[formula], opacity=0.8),
            text=sub["ShortLabel"],
        customdata=sub["ParamKey"],
        hovertemplate="<b>%{text}</b><br>Pct: %{y:.1f}%<br>MSE: %{x:.3f}<extra></extra>",
        ))
    # Mark best 3 for each formula
    for formula in FORMULAS:
        best = runs[runs["FittingFormulaId"] == formula].nlargest(3, score_col)
        for rank, (_, row) in enumerate(best.iterrows(), 1):
            fig.add_annotation(
                x=row[mse_col], y=row[pct_col],
                text=f"#{rank}", showarrow=True, arrowhead=2,
                font=dict(size=11, color="black"),
                arrowcolor=BEST_COLORS[rank-1], arrowwidth=2,
            )
    fig.update_layout(**LAYOUT, title=title,
                      xaxis_title="Mean MSE (lower=better)",
                      yaxis_title="Mean Identical % (higher=better)",
                      legend_title="Formula", height=500)
    return fig

# ── 2. Bar chart: per-group breakdown for best runs ───────────────────────────
def chart_group_bars(best_pairs, groups, title):
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[f"Rank #{r}" for r in [1, 2, 3]],
        shared_yaxes=True,
    )
    for col_idx, rank in enumerate([1, 2, 3], 1):
        pair = best_pairs.get(rank, {})
        for formula in ["NalNl2", "PhonakDigital"]:
            row = pair.get(formula)
            if row is None:
                continue
            vals = [row[g] if g in row.index else None for g in groups]
            fig.add_trace(
                go.Bar(
                    name=formula,
                    x=groups,
                    y=vals,
                    marker_color=SIDE_BY_SIDE_BLUE[formula],
                    legendgroup=formula,
                    showlegend=(col_idx == 1),
                    hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
                ),
                row=1,
                col=col_idx,
            )
    fig.update_layout(
        **LAYOUT,
        title=title,
        barmode="group",
        yaxis_title="Identical %",
        height=500,
        legend_title="Formula",
    )
    return fig

# ── 3. Bar chart: MSE per group for best runs ─────────────────────────────────
def chart_group_mse(best_pairs, groups, title):
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[f"Rank #{r}" for r in [1, 2, 3]],
        shared_yaxes=True,
    )
    for col_idx, rank in enumerate([1, 2, 3], 1):
        pair = best_pairs.get(rank, {})
        for formula in ["NalNl2", "PhonakDigital"]:
            row = pair.get(formula)
            if row is None:
                continue
            vals = [row[g+"_mse"] if g+"_mse" in row.index else None for g in groups]
            fig.add_trace(
                go.Bar(
                    name=formula,
                    x=groups,
                    y=vals,
                    marker_color=SIDE_BY_SIDE_BLUE[formula],
                    legendgroup=formula,
                    showlegend=(col_idx == 1),
                    hovertemplate="%{x}: %{y:.3f}<extra></extra>",
                ),
                row=1,
                col=col_idx,
            )
    fig.update_layout(
        **LAYOUT,
        title=title,
        barmode="group",
        yaxis_title="MSE",
        height=500,
        legend_title="Formula",
    )
    return fig

# ── 4. Heatmap: all runs × groups ─────────────────────────────────────────────
def chart_heatmap(formula, groups, metric_cols, title, colorscale="RdYlGn"):
    sub = runs[runs["FittingFormulaId"] == formula].sort_values("Score", ascending=False)
    z = sub[metric_cols].values.tolist()
    y_labels = sub["ShortLabel"].tolist()
    fig = go.Figure(go.Heatmap(
        z=z, x=groups, y=y_labels,
        colorscale=colorscale, text=[[f"{v:.1f}" for v in row] for row in z],
        texttemplate="%{text}", hovertemplate="Run: %{y}<br>Group: %{x}<br>Value: %{z:.2f}<extra></extra>",
    ))
    fig.update_layout(**LAYOUT, title=title, height=max(400, 60*len(y_labels)),
                      xaxis_title="Group", yaxis_title="Run (sorted by score)")
    return fig

# ── 5. Comparison: formula vs formula, best 3 each ───────────────────────────
def chart_compare_best(best_dict_a, best_dict_b, groups, pct_suffix, mse_suffix, title):
    """Grouped bar: for each group show best-1 of each formula."""
    fig = go.Figure()
    for formula in FORMULAS:
        best_dict = best_dict_a if formula == FORMULAS[0] else best_dict_b
        row = best_dict[formula].iloc[0]
        vals = [row[g] if g in row.index else None for g in groups]
        fig.add_trace(go.Bar(
            name=f"{formula} #1",
            x=groups, y=vals,
            marker_color=COLOR_MAP[formula],
            hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
        ))
    fig.update_layout(**LAYOUT, title=title, barmode="group",
                      yaxis_title="Identical %", height=460,
                      legend_title="Formula")
    return fig

# ── 6. Radar chart: best run per formula across groups ────────────────────────
def chart_radar(best_dict, groups, title):
    fig = go.Figure()
    cats = groups + [groups[0]]
    for formula in FORMULAS:
        row = best_dict[formula].iloc[0]
        vals = [row[g] if g in row.index else 0 for g in groups] + [row[groups[0]] if groups[0] in row.index else 0]
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=cats, fill="toself",
            name=f"{formula} #1 ({row['ShortLabel']})",
            line_color=COLOR_MAP[formula],
            opacity=0.7,
        ))
    fig.update_layout(**LAYOUT, title=title, height=500,
                      polar=dict(radialaxis=dict(visible=True, range=[0, 100])))
    return fig

# ── 7. Summary table (best 3 each) ───────────────────────────────────────────
def build_summary_table(best_dict, groups, label, use_no_r1_metrics=False):
    rows = []
    pct_col = "OverallPct_noR1" if use_no_r1_metrics else "OverallPct"
    mse_col = "OverallMSE_noR1" if use_no_r1_metrics else "OverallMSE"
    for formula in FORMULAS:
        for _, row in best_dict[formula].iterrows():
            entry = {
                "Formula": formula,
                "Rank": int(row.get("Rank", 0)),
                "DSW": row["DirectSoundWeight"],
                "Offset": int(row["Offset"]),
                "Overall%": round(row[pct_col], 2),
                "MSE": round(row[mse_col], 4),
                "Overall%_inclR1": round(row["OverallPct"], 2),
            }
            for g in groups:
                if g in row.index:
                    entry[g] = row[g]
            rows.append(entry)
    tbl = pd.DataFrame(rows)
    cols = ["Formula","Rank","DSW","Offset","Overall%","MSE","Overall%_inclR1"] + groups
    tbl = tbl[[c for c in cols if c in tbl.columns]]
    return tbl

def build_nalnl2_summary_table(top3_nal, use_no_r1_metrics=False):
    pct_col = "OverallPct_noR1" if use_no_r1_metrics else "OverallPct"
    mse_col = "OverallMSE_noR1" if use_no_r1_metrics else "OverallMSE"
    rows = []
    for _, row in top3_nal.iterrows():
        rows.append({
            "Rank": int(row["Rank"]),
            "DSW": row["DirectSoundWeight"],
            "Offset": int(row["Offset"]),
            "Overall%": round(row[pct_col], 2),
            "MSE": round(row[mse_col], 4),
            "Overall%_inclR1": round(row["OverallPct"], 2),
        })
    return pd.DataFrame(rows)

top3_nal_all = top3_nalnl2("Score")
top3_nal_no_r1 = top3_nalnl2("Score_noR1")
pair_all = paired_rows_for_nalnl2(top3_nal_all)
pair_no_r1 = paired_rows_for_nalnl2(top3_nal_no_r1)

tbl_all = build_nalnl2_summary_table(top3_nal_all, use_no_r1_metrics=False)
tbl_no_r1 = build_nalnl2_summary_table(top3_nal_no_r1, use_no_r1_metrics=True)

def df_to_html_table(df_in, highlight_formula=None):
  rows_html = ""
  for _, row in df_in.iterrows():
    formula_class = "formula-nal"
    rank_badge = f'<span class="rank-badge rank-{int(row["Rank"])}"># {int(row["Rank"])}</span>'
    cols_html = "".join(
      f'<td class="num">{v:.1f}' + ("%" if col == "Overall%" else "") + "</td>"
      if isinstance(v, float) else f"<td>{v}</td>"
      for col, v in row.items()
      if col not in ["Rank"]
    )
    rows_html += f'<tr class="{formula_class}"><td>{rank_badge}</td>{cols_html}</tr>\n'

  headers = "".join(f"<th>{c}</th>" for c in df_in.columns)
  return f"""
  <table class="results-table">
    <thead><tr>{headers}</tr></thead>
    <tbody>{rows_html}</tbody>
  </table>"""

# ══════════════════════════════════════════════════════════════════════════════
# BUILD ALL CHARTS
# ══════════════════════════════════════════════════════════════════════════════

def fig_to_html(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True})

charts = {}

# Scatter: all runs
charts["scatter_all"]   = fig_to_html(chart_scatter("Score","OverallPct","OverallMSE",
    "All Runs — Overall % vs MSE (incl. R1)"))

# Bar: per-group % breakdown
charts["bars_all"]    = fig_to_html(chart_group_bars(pair_all,   GROUPS_ALL,   "Best 3 for NalNl2 Parameter Sets — Side-by-Side % (incl. R1)"))
charts["bars_no_r1"]  = fig_to_html(chart_group_bars(pair_no_r1, GROUPS_NO_R1, "Best 3 for NalNl2 Parameter Sets — Side-by-Side % (excl. R1)"))

# Bar: per-group MSE breakdown
charts["mse_all"]    = fig_to_html(chart_group_mse(pair_all,   GROUPS_ALL,   "Best 3 for NalNl2 Parameter Sets — Side-by-Side MSE (incl. R1)"))
charts["mse_no_r1"]  = fig_to_html(chart_group_mse(pair_no_r1, GROUPS_NO_R1, "Best 3 for NalNl2 Parameter Sets — Side-by-Side MSE (excl. R1)"))

# Heatmap per formula (sorted by score)
for formula in FORMULAS:
    key = formula.lower().replace(" ","_")
    pct_cols = [g for g in GROUPS_ALL if g in runs.columns]
    mse_cols = [g+"_mse" for g in GROUPS_ALL if g+"_mse" in runs.columns]
    charts[f"heatmap_{key}_pct"] = fig_to_html(chart_heatmap(
        formula, GROUPS_ALL, pct_cols,
        f"{formula} — All Runs Heatmap: Per-Group % (sorted by score)"))
    charts[f"heatmap_{key}_mse"] = fig_to_html(chart_heatmap(
        formula, GROUPS_ALL, mse_cols,
        f"{formula} — All Runs Heatmap: Per-Group MSE (sorted by score)",
        colorscale="RdYlGn_r"))

# Cross-formula comparison
charts["compare_best1"]   = fig_to_html(chart_compare_best(best_all,   best_all,   GROUPS_ALL,   "","", "Best #1 per Formula — Per-Group % (incl. R1)"))

# Radar
charts["radar_all"]   = fig_to_html(chart_radar(best_all,   GROUPS_ALL,   "Radar — Best Run per Formula (incl. R1)"))


# ══════════════════════════════════════════════════════════════════════════════
# RENDER HTML
# ══════════════════════════════════════════════════════════════════════════════

import plotly
plotly_js_url = "https://cdn.plot.ly/plotly-2.35.2.min.js"

hover_js = """
<script>
(function () {
  function attachLinkedHover(plot) {
    if (!plot || !plot.on) {
      return;
    }

    function markerTraceIndexes() {
      var indexes = [];
      for (var i = 0; i < plot.data.length; i += 1) {
        var trace = plot.data[i];
        if (trace && trace.customdata && trace.mode && trace.mode.indexOf("markers") !== -1) {
          indexes.push(i);
        }
      }
      return indexes;
    }

    function clearHighlight() {
      var indexes = markerTraceIndexes();
      if (!indexes.length) {
        return;
      }
      var resetSelected = indexes.map(function () { return null; });
      Plotly.restyle(plot, {
        selectedpoints: resetSelected,
        "unselected.marker.opacity": 0.8
      }, indexes);
    }

    plot.on("plotly_hover", function (eventData) {
      var point = eventData && eventData.points && eventData.points.length ? eventData.points[0] : null;
      var key = point ? point.customdata : null;
      if (!key) {
        return;
      }

      var indexes = markerTraceIndexes();
      if (!indexes.length) {
        return;
      }

      var selectedByTrace = [];
      for (var i = 0; i < indexes.length; i += 1) {
        var trace = plot.data[indexes[i]];
        var selected = [];
        for (var j = 0; j < trace.customdata.length; j += 1) {
          if (trace.customdata[j] === key) {
            selected.push(j);
          }
        }
        selectedByTrace.push(selected);
      }

      Plotly.restyle(plot, {
        selectedpoints: selectedByTrace,
        "selected.marker.size": 16,
        "selected.marker.opacity": 1,
        "selected.marker.line.width": 2,
        "selected.marker.line.color": "#0f172a",
        "unselected.marker.opacity": 0.2
      }, indexes);
    });

    plot.on("plotly_unhover", clearHighlight);
  }

  function initOverviewHoverLinks() {
    var overviewSection = document.getElementById("overview");
    if (!overviewSection) {
      return;
    }
    var overviewPlots = overviewSection.querySelectorAll(".js-plotly-plot");
    for (var i = 0; i < overviewPlots.length; i += 1) {
      attachLinkedHover(overviewPlots[i]);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initOverviewHoverLinks);
  } else {
    initOverviewHoverLinks();
  }
})();
</script>
"""

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Experiment Results Report</title>
<script src="{plotly_js_url}"></script>
<style>
  :root {{
    --accent: #3b82f6;
    --accent2: #f59e0b;
    --bg: #f0f4f8;
    --card: #ffffff;
    --text: #1e293b;
    --muted: #64748b;
    --phonak: #1f77b4;
    --nal:    #ff7f0e;
  }}
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: "Segoe UI", system-ui, Arial, sans-serif; background: var(--bg); color: var(--text); }}
  header {{
    background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%);
    color: #fff; padding: 2.5rem 2rem 2rem;
    box-shadow: 0 4px 16px rgba(0,0,0,.18);
  }}
  header h1 {{ font-size: 2rem; font-weight: 700; letter-spacing: -0.5px; }}
  header p  {{ margin-top: .5rem; opacity: .85; font-size: 1rem; }}
  nav {{
    background: #fff; border-bottom: 1px solid #e2e8f0;
    padding: .6rem 2rem; display: flex; gap: 1.2rem; flex-wrap: wrap;
    position: sticky; top: 0; z-index: 100;
    box-shadow: 0 2px 8px rgba(0,0,0,.06);
  }}
  nav a {{ color: var(--accent); text-decoration: none; font-size: .9rem; font-weight: 500;
            padding: .3rem .7rem; border-radius: 6px; transition: background .15s; }}
  nav a:hover {{ background: #eff6ff; }}
  main {{ max-width: 1400px; margin: 0 auto; padding: 2rem 1.5rem; }}
  section {{ margin-bottom: 3rem; }}
  section h2 {{
    font-size: 1.35rem; font-weight: 700; color: #1e293b;
    border-left: 4px solid var(--accent); padding-left: .85rem;
    margin-bottom: 1.2rem;
  }}
  section h3 {{ font-size: 1.05rem; font-weight: 600; color: var(--muted); margin: 1.2rem 0 .6rem; }}
  .card {{
    background: var(--card); border-radius: 14px;
    box-shadow: 0 2px 12px rgba(0,0,0,.08); padding: 1.5rem 1.5rem 1rem;
    margin-bottom: 1.5rem;
  }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }}
  @media (max-width: 900px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .pill {{
    display: inline-block; padding: .2rem .75rem; border-radius: 999px;
    font-size: .78rem; font-weight: 600; margin-right: .4rem;
  }}
  .pill-phonak {{ background: #dbeafe; color: var(--phonak); }}
  .pill-nal    {{ background: #fef3c7; color: var(--nal); }}

  /* ── Results table ── */
  .results-table {{ width: 100%; border-collapse: collapse; font-size: .88rem; }}
  .results-table th {{
    background: #f1f5f9; text-align: center; padding: .55rem .8rem;
    border-bottom: 2px solid #cbd5e1; font-weight: 600; white-space: nowrap;
  }}
  .results-table td {{ padding: .48rem .8rem; border-bottom: 1px solid #e2e8f0; text-align: center; }}
  .results-table td:first-child {{ text-align: left; font-weight: 600; }}
  .formula-phonak {{ border-left: 3px solid var(--phonak); }}
  .formula-nal    {{ border-left: 3px solid var(--nal);    }}
  .results-table tr:hover {{ background: #f8fafc; }}
  .rank-badge {{
    display: inline-block; width: 2.2rem; text-align: center;
    padding: .12rem .3rem; border-radius: 6px; font-weight: 700; font-size: .82rem;
  }}
  .rank-1 {{ background: #d1fae5; color: #065f46; }}
  .rank-2 {{ background: #fef3c7; color: #92400e; }}
  .rank-3 {{ background: #fee2e2; color: #991b1b; }}
  .num {{ font-variant-numeric: tabular-nums; }}

  /* ── Section tint ── */
  .section-tint {{ background: #f8faff; border-radius: 10px; padding: 1rem 1.2rem; margin-bottom: 1rem; }}
  footer {{ text-align: center; padding: 2rem; color: var(--muted); font-size: .85rem; }}
</style>
</head>
<body>

<header>
  <h1>Experiment Results Report</h1>
  <p>Comparing fitting formulas across parameter configurations &mdash;
     <span style="opacity:.9">NalNl2</span> vs
     <span style="opacity:.9">PhonakDigital</span>
  </p>
</header>

<nav>
  <a href="#overview">Overview</a>
  <a href="#best-incl">Best Runs (incl. R1)</a>
  <a href="#best-excl">Best Runs (excl. R1)</a>
  <a href="#breakdown">Per-Group Breakdown</a>
  <a href="#comparison">Formula Comparison</a>
  <a href="#heatmaps">Heatmaps</a>
</nav>

<main>

<!-- ════════════════ OVERVIEW ════════════════ -->
<section id="overview">
  <h2>Overview</h2>
  <p style="margin-bottom:1rem;color:var(--muted)">
    Scatter plots of all runs. Ideal runs appear in the <strong>top-left</strong> region
    (high identical&nbsp;% and low MSE). Best-3 runs per formula are annotated.
    Hovering a point also highlights the corresponding point with the same parameters
    for the other fitting formula.
  </p>
  <div class="card"><h3>Including R1</h3>{charts["scatter_all"]}</div>
</section>

<!-- ════════════════ BEST RUNS – INCL R1 ════════════════ -->
<section id="best-incl">
  <h2>Best 3 for NalNl2 &mdash; Including R1</h2>
  <p style="margin-bottom:1rem;color:var(--muted)">
    Ranked using NalNl2 score = <em>OverallPct &minus; 100 &times; OverallMSE</em>.
    Bar charts compare NalNl2 and PhonakDigital side by side using NalNl2-selected parameter sets.
  </p>
  <div class="card">
    {df_to_html_table(tbl_all)}
  </div>
  <div class="card">{charts["bars_all"]}</div>
  <div class="card">{charts["mse_all"]}</div>
</section>

<!-- ════════════════ BEST RUNS – EXCL R1 ════════════════ -->
<section id="best-excl">
  <h2>Best 3 for NalNl2 &mdash; Excluding R1</h2>
  <p style="margin-bottom:1rem;color:var(--muted)">
    Ranked using NalNl2 no-R1 score. Bar charts compare NalNl2 and PhonakDigital
    side by side for the same NalNl2-selected parameter sets.
  </p>
  <div class="card">
    {df_to_html_table(tbl_no_r1)}
  </div>
  <div class="card">{charts["bars_no_r1"]}</div>
  <div class="card">{charts["mse_no_r1"]}</div>
</section>

<!-- ════════════════ RADAR + COMPARE ════════════════ -->
<section id="comparison">
  <h2>Formula Comparison</h2>
  <p style="margin-bottom:1rem;color:var(--muted)">
    Direct side-by-side comparison of the top-1 NalNl2 vs PhonakDigital.
  </p>
  <div class="grid-2">
    <div class="card"><h3>Including R1</h3>{charts["compare_best1"]}</div>
    <div class="card"><h3>Radar — Including R1</h3>{charts["radar_all"]}</div>
  </div>
</section>

<!-- ════════════════ PER-GROUP BREAKDOWN ════════════════ -->
<section id="breakdown">
  <h2>Per-Group Breakdown Detail</h2>
  <p style="margin-bottom:1rem;color:var(--muted)">
    Full group-level results for each top-3 run.
  </p>
</section>

<!-- ════════════════ HEATMAPS ════════════════ -->
<section id="heatmaps">
  <h2>Heatmaps — All Runs</h2>
  <p style="margin-bottom:1rem;color:var(--muted)">
    Every parameter configuration across all groups. Runs are sorted by composite score (best at top).
    Red = low performance, green = high performance.
  </p>
  <h3><span class="pill pill-phonak">PhonakDigital</span> — Identical %</h3>
  <div class="card">{charts["heatmap_phonakdigital_pct"]}</div>
  <h3><span class="pill pill-phonak">PhonakDigital</span> — MSE</h3>
  <div class="card">{charts["heatmap_phonakdigital_mse"]}</div>
  <h3><span class="pill pill-nal">NalNl2</span> — Identical %</h3>
  <div class="card">{charts["heatmap_nalnl2_pct"]}</div>
  <h3><span class="pill pill-nal">NalNl2</span> — MSE</h3>
  <div class="card">{charts["heatmap_nalnl2_mse"]}</div>
</section>

</main>
<footer>Generated on {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")} &mdash; Result Visualizer</footer>
{hover_js}
</body>
</html>"""

out_path = "report.html"
with open(out_path, "w", encoding="utf-8") as f:
    f.write(html)

print(f"Report written to {out_path}")
# Print quick summary
print("\n=== Best runs (incl R1) ===")
print(tbl_all.to_string(index=False))
print("\n=== Best runs (excl R1) ===")
print(tbl_no_r1.to_string(index=False))

