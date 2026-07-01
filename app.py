import io, re, warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import (classification_report, mean_absolute_error, mean_squared_error, r2_score, silhouette_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
warnings.filterwarnings("ignore")
# ─────────────────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sales Analytics",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)
# ─────────────────────────────────────────────────────────────────────────────
# CSS — Gemini Dark
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',-apple-system,sans-serif;}
.stApp{background:#0F0E0E;color:#e3e3e3;}

/* Sidebar */
section[data-testid="stSidebar"]{background:#111 !important;border-right:1px solid #222;}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div{color:#c4c4c4 !important;}
section[data-testid="stSidebar"] h3{color:#fff !important;}

/* Hero */
.gemini-hero{
    position:relative;
    background:linear-gradient(135deg,#6c757d 0%,#343a40 45%,#adb5bd 100%);
    border:1px solid #222;border-radius:28px;
    padding:60px 56px 52px;margin-bottom:28px;overflow:hidden;
}
.gemini-hero::before{
    content:'';position:absolute;top:-140px;left:50%;transform:translateX(-50%);
    width:800px;height:480px;
    background:conic-gradient(from 180deg at 50% 50%,
        rgba(138,180,248,.12) 0deg,rgba(197,138,249,.10) 72deg,
        rgba(248,138,138,.08) 144deg,rgba(138,248,197,.10) 216deg,
        rgba(138,180,248,.12) 288deg,transparent 360deg);
    border-radius:50%;filter:blur(50px);pointer-events:none;
}
.hero-eyebrow{font-size:11px;font-weight:600;letter-spacing:3px;text-transform:uppercase;
    background:linear-gradient(90deg,#8ab4f8,#c58af9);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
    background-clip:text;margin-bottom:16px;}
.hero-title{font-size:56px;font-weight:600;line-height:1.08;color:#e8eaed;
    margin:0 0 8px;letter-spacing:-1.5px;}
.hero-title .gw{background:linear-gradient(135deg,#8ab4f8 0%,#c58af9 50%,#f8a8a8 100%);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;}
.hero-sub{font-size:16px;color:#9aa0a6;line-height:1.65;max-width:600px;margin:14px 0 26px;}
.hero-chips{display:flex;gap:8px;flex-wrap:wrap;}
.chip{background:rgba(138,180,248,.08);border:1px solid rgba(138,180,248,.2);
    border-radius:100px;padding:6px 16px;font-size:12px;font-weight:500;color:#8ab4f8;}

/* KPI */
.kpi-row{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:28px;}
.kpi-card{flex:1 1 155px;background:#1a1a1a;border:1px solid #222;border-radius:20px;
    padding:20px 22px;transition:border-color .2s,transform .2s;position:relative;overflow:hidden;}
.kpi-card::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;
    background:linear-gradient(90deg,#f2e9e4,#f2e9e4);opacity:0;transition:opacity .2s;}
.kpi-card:hover{border-color:#3a3a3a;transform:translateY(-2px);}
.kpi-card:hover::before{opacity:1;}
.kpi-label{font-size:10px;font-weight:600;letter-spacing:1.5px;text-transform:uppercase;color:#5f6368;margin-bottom:5px;}
.kpi-value{font-size:26px;font-weight:600;color:#e8eaed;letter-spacing:-.5px;}
.kpi-sub{font-size:11px;color:#8ab4f8;margin-top:5px;}
.kpi-up{font-size:11px;color:#81c995;margin-top:5px;font-weight:500;}
.kpi-down{font-size:11px;color:#f28b82;margin-top:5px;font-weight:500;}

/* Section */
.sec-title{font-size:22px;font-weight:500;color:#e8eaed;margin:32px 0 4px;letter-spacing:-.3px;}
.sec-sub{font-size:13px;color:#5f6368;margin-bottom:18px;}

/* Cards */
.g-card {
  background: #111111;                 /* Deep black background */
  border: 1px solid rgba(255,255,255,0.08); /* Subtle light border */
  border-radius: 16px;                 /* Smooth, modern corners */
  padding: 20px 24px;                  /* Comfortable spacing */
  margin-bottom: 18px;                 /* Balanced vertical rhythm */
  box-shadow: 0 8px 24px rgba(0,0,0,0.6); /* Strong shadow for floating effect */
  color: #f5f5f5;                      /* Light text for readability */
  transition: transform 0.3s ease, box-shadow 0.3s ease;
}

.g-card:hover {
  transform: translateY(-6px);         /* Lift on hover */
  box-shadow: 0 12px 32px rgba(0,0,0,0.8); /* Deeper shadow when hovered */
}

/* Schema card */
.schema-card{background:#161616;border:1px solid #1f1f1f;border-radius:14px;padding:16px 18px;margin-bottom:8px;}
.schema-row{display:flex;align-items:center;gap:10px;margin-bottom:6px;flex-wrap:wrap;}
.schema-role{font-size:10px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;
    background:rgba(138,180,248,.12);border:1px solid rgba(138,180,248,.2);
    color:#8ab4f8;padding:2px 10px;border-radius:100px;white-space:nowrap;}
.schema-col{font-size:13px;color:#e8eaed;font-weight:500;}
.schema-sample{font-size:11px;color:#5f6368;font-family:monospace;}
.schema-dtype{font-size:10px;color:#c58af9;padding:1px 8px;background:rgba(197,138,249,.08);
    border:1px solid rgba(197,138,249,.15);border-radius:100px;}

/* Clean report */
.clean-row{display:flex;align-items:center;gap:8px;font-size:13px;color:#9aa0a6;
    padding:6px 0;border-bottom:1px solid #1a1a1a;}
.clean-tag{font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;
    padding:2px 8px;border-radius:100px;}
.clean-tag.fixed{background:rgba(129,201,149,.12);color:#81c995;border:1px solid rgba(129,201,149,.2);}
.clean-tag.dropped{background:rgba(242,139,130,.12);color:#f28b82;border:1px solid rgba(242,139,130,.2);}
.clean-tag.kept{background:rgba(138,180,248,.08);color:#8ab4f8;border:1px solid rgba(138,180,248,.15);}

/* Insight */
.insight{background:#161616;border:1px solid #222;border-radius:14px;
    padding:14px 18px;margin-bottom:10px;font-size:14px;color:#c4c7c9;line-height:1.7;}
.insight.blue  {border-left:3px solid #8ab4f8;}
.insight.green {border-left:3px solid #81c995;}
.insight.amber {border-left:3px solid #fdd663;}
.insight.red   {border-left:3px solid #f28b82;}
.insight.purple{border-left:3px solid #c58af9;}

/* ML badge */
.ml-badge{display:inline-flex;align-items:center;background:rgba(138,180,248,.12);
    border:1px solid rgba(138,180,248,.25);color:#8ab4f8;font-size:10px;font-weight:700;
    letter-spacing:1.5px;text-transform:uppercase;padding:4px 12px;border-radius:100px;margin-right:8px;}
.ml-badge.green {background:rgba(129,201,149,.12);border-color:rgba(129,201,149,.25);color:#81c995;}
.ml-badge.amber {background:rgba(253,214,99,.12); border-color:rgba(253,214,99,.25); color:#fdd663;}
.ml-badge.purple{background:rgba(197,138,249,.12);border-color:rgba(197,138,249,.25);color:#c58af9;}
.ml-badge.red   {background:rgba(242,139,130,.12);border-color:rgba(242,139,130,.25);color:#f28b82;}

/* Pills */
.pill-row{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0 8px;}
.mpill{background:#111;border:1px solid #222;border-radius:14px;padding:14px 20px;
    text-align:center;min-width:110px;}
.mpill-lbl{font-size:9px;color:#5f6368;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:5px;}
.mpill-val{font-size:22px;font-weight:600;color:#e8eaed;letter-spacing:-.3px;}

/* Tabs */
.stTabs [data-baseweb="tab"]{font-weight:500;font-size:13px;color:#5f6368;padding:10px 20px;}
.stTabs [aria-selected="true"]{color:#8ab4f8 !important;}
.stTabs [data-baseweb="tab-list"]{border-bottom:1px solid #222;}
hr{border:none;border-top:1px solid #1f1f1f;margin:24px 0;}

/* Animations */
            
/* Fade Down Animation */
@keyframes fadeDown {
  from {
    opacity: 0;
    transform: translateY(-30px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

/* Initial Hidden State */
.gemini-hero,
.kpi-row,
.sec-title,
.sec-sub,
.g-card,
.schema-card,
.clean-row,
.insight,
.ml-badge,
.pill-row,
.stTabs {
  opacity: 0;
  animation: fadeDown 1s ease forwards;
}

/* Sequential Order */
.gemini-hero {
  animation-delay: 0s;
}

.kpi-row {
  animation-delay: 0.5s;
}

.sec-title,
.sec-sub {
  animation-delay: 0.5s;
}

.g-card {
  animation-delay: 2.4s;
}

.schema-card {
  animation-delay: 0.5s;
}

.clean-row {
  animation-delay: 0.5s;
}

.insight {
  animation-delay: 0.5s;
}

.ml-badge {
  animation-delay: 0.5s;
}

.pill-row {
  animation-delay: 0.5s;
}

.stTabs {
  animation-delay: 0.5s;
}

/* Fade-down animation */
@keyframes fadeDown {
  0% {
    opacity: 0;
    transform: translateY(-30px);
  }
  100% {
    opacity: 1;
    transform: translateY(0);
  }
}

/* Apply staggered animation to all element containers */
.stElementContainer {
  opacity: 0;
  animation: fadeDown 1s ease forwards;
}

/* Stagger sequence for each container */
.stElementContainer:nth-child(4) { animation-delay: 3.3s; }
/* …and so on */


</style>
""", unsafe_allow_html=True)
# ─────────────────────────────────────────────────────────────────────────────
# Plotly Dark Theme
# ─────────────────────────────────────────────────────────────────────────────
THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#111111",
    font=dict(family="Inter, sans-serif", color="#9aa0a6", size=12),
    xaxis=dict(gridcolor="#1f1f1f", linecolor="#2a2a2a", tickfont=dict(color="#5f6368", size=11), zerolinecolor="#2a2a2a"),
    yaxis=dict(gridcolor="#1f1f1f", linecolor="#2a2a2a", tickfont=dict(color="#5f6368", size=11), zerolinecolor="#2a2a2a"),
    legend=dict(bgcolor="rgba(26,26,26,.9)", bordercolor="#2a2a2a", borderwidth=1, font=dict(color="#9aa0a6", size=12)),
    margin=dict(t=50, b=44, l=52, r=28),
    colorway=["#8ab4f8","#81c995","#fdd663","#f28b82","#c58af9","#78d9ec","#ff8bcb"],
    hoverlabel=dict(bgcolor="#1f2937", bordercolor="#3a3a3a", font=dict(family="Inter", color="#e8eaed", size=12)),
)
BLUE_CS   = [[0,"#1a2540"],[1,"#8ab4f8"]]
GREEN_CS  = [[0,"#1a2e22"],[1,"#81c995"]]
PURPLE_CS = [[0,"#271a40"],[1,"#c58af9"]]
DIVG_CS   = [[0,"#f28b82"],[0.5,"#1f2937"],[1,"#81c995"]]

def th(fig): fig.update_layout(**THEME); return fig

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def fc(v, sym="$"):
    try:
        v=float(v)
        if v>=1_000_000: return f"{sym}{v/1_000_000:.2f}M"
        if v>=1_000: return f"{sym}{v/1_000:.1f}K"
        return f"{sym}{v:.2f}"
    except: return str(v)
def fn(v):
    try:
        v=float(v)
        if v>=1_000_000: return f"{v/1_000_000:.2f}M"
        if v>=1_000: return f"{v/1_000:.1f}K"
        return f"{v:,.0f}"
    except: return str(v)
def kpi_html(icon, label, value, sub="", delta=None, neg=False):
    d = f'<div class="{"kpi-down" if neg else "kpi-up"}">{"▼" if neg else "▲"} {delta}</div>' if delta else ""
    s = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (f'<div class="kpi-card"><div class="kpi-icon">{icon}</div>'
            f'<div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{s}{d}</div>')
def ins_html(text, kind="blue"): return f'<div class="insight {kind}">{text}</div>'
def mpill(lbl, val): return f'<div class="mpill"><div class="mpill-lbl">{lbl}</div><div class="mpill-val">{val}</div></div>'
def badge(txt, color=""): return f'<span class="ml-badge {color}">{txt}</span>'
# ─────────────────────────────────────────────────────────────────────────────
# ✦ SMART AUTO-COLUMN DETECTION ENGINE
# ─────────────────────────────────────────────────────────────────────────────
ROLE_PATTERNS = [
    # (role, [(pattern, weight), ...], dtype_hint, priority)
    # Higher priority = assigned first; conflict-free (each col used once)
    ("order_id",    [("invoiceno",10),("orderid",10),("order_id",10),("transactionid",9),
                     ("orderno",8),("invoice",6),("tid",5),("order",4)],        "any", 1),
    ("customer_id", [("customerid",10),("customer_id",10),("custid",9),("clientid",9),
                     ("userid",8),("accountid",7),("memberid",7)],              "any", 1),
    ("date",        [("invoicedate",10),("orderdate",10),("order_date",10),
                     ("purchasedate",9),("transactiondate",9),("date",7),
                     ("datetime",7),("timestamp",6),("time",4)],                "datetime", 1),
    ("revenue",     [("sales",10),("revenue",10),("amount",9),("total",8),
                     ("gmv",9),("turnover",8),("income",7),("netsales",9),
                     ("grossrevenue",9),("totalrevenue",9),("totalsales",9)],   "numeric", 2),
    ("unit_price",  [("unitprice",10),("unit_price",10),("price",9),("sellingprice",9),
                     ("rate",8),("unitcost",8),("listprice",8)],                "numeric", 2),
    ("quantity",    [("quantity",10),("qty",10),("units",9),("qtyordered",9),
                     ("itemcount",8),("pieces",8),("volume",6),("count",5)],    "numeric", 2),
    ("discount",    [("discount",10),("discountrate",10),("rebate",8),
                     ("promo",6),("discountpct",9),("off",4)],                  "numeric", 2),
    ("profit",      [("profit",10),("netprofit",10),("grossprofit",9),
                     ("gain",8),("margin",8),("earning",7)],                    "numeric", 2),
    ("cost",        [("cost",10),("cogs",10),("cog",9),("costofgoods",10),
                     ("expense",8),("spend",7),("purchasing",6)],               "numeric", 2),
    ("category",    [("category",10),("productcategory",10),("dept",8),
                     ("department",9),("division",8),("producttype",9),
                     ("productgroup",9),("class",6)],                           "any", 3),
    ("sub_cat",     [("subcategory",10),("sub-category",10),("subcat",9),
                     ("productsubcategory",10),("subcategorylevel",9)],         "any", 3),
    ("product",     [("productname",10),("description",10),("itemname",10),
                     ("itemdescription",10),("product",9),("item",8),
                     ("sku",8),("productdesc",9),("prodname",9),("title",6)],   "any", 3),
    ("segment",     [("segment",10),("customersegment",10),("tier",8),
                     ("customertier",9),("level",6),("grade",6)],               "any", 3),
    ("region",      [("region",10),("area",8),("zone",8),("territory",9),
                     ("salesregion",10),("district",8),("geo",7)],              "any", 3),
    ("country",     [("country",10),("countryname",10),("nation",8)],           "any", 4),
    ("state",       [("state",10),("province",10),("stateprovince",10),
                     ("county",7)],                                             "any", 4),
    ("city",        [("city",10),("town",9),("municipality",8)],                "any", 4),
    ("postal",      [("postalcode",10),("zipcode",10),("zip",9),("postcode",9)],"any", 5),
    ("ship_mode",   [("shipmode",10),("shippingmode",10),("shipmethod",9),
                     ("deliverymethod",9),("delivery",7),("dispatch",7)],       "any", 4),
    ("ship_date",   [("shipdate",10),("ship_date",10),("deliverydate",10),
                     ("dispatchdate",9)],                                       "datetime", 4),
    ("customer_name",[("customername",10),("customer name",10),("clientname",9),
                      ("buyername",9),("fullname",8)],                          "any", 5),
    ("product_id",  [("productid",10),("product_id",10),("sku",9),("itemid",9),
                     ("stockcode",9),("asin",8),("upc",8)],                    "any", 5),
]

def _col_score(col_lower: str, patterns: list[tuple]) -> int:
    c = re.sub(r'[\s\-_]', '', col_lower)
    sc = 0
    for pat, w in patterns:
        p = re.sub(r'[\s\-_]', '', pat)
        if p == c:          sc = max(sc, w + 5)   # exact
        elif c.startswith(p) or p.startswith(c): sc = max(sc, w)
        elif p in c or c in p: sc = max(sc, w - 2)
    return sc

def detect_columns(df: pd.DataFrame) -> dict[str, str]:
    """
    Priority-ordered, conflict-free semantic column detection.
    Returns {role: column_name} for every detected role.
    dtype_hint validation skips false matches (e.g. 'Country' for 'quantity').
    """
    sample = df.head(200)
    used   = set()
    result = {}
    for role, patterns, dtype_hint, _pri in sorted(ROLE_PATTERNS, key=lambda x: x[3]):
        best_col, best_sc = None, 0
        for col in df.columns:
            if col in used:
                continue
            sc = _col_score(col.lower().strip(), patterns)
            if sc <= 0:
                continue
            # dtype gate
            if dtype_hint == "numeric":
                try:
                    pd.to_numeric(sample[col].dropna().head(10), errors="raise")
                except Exception:
                    continue
            elif dtype_hint == "datetime":
                try:
                    pd.to_datetime(sample[col].dropna().head(5).astype(str), errors="raise")
                except Exception:
                    continue
            if sc > best_sc:
                best_sc, best_col = sc, col
        if best_col and best_sc >= 3:
            result[role] = best_col
            used.add(best_col)

    return result
# ─────────────────────────────────────────────────────────────────────────────
# ✦ AUTO CLEANING ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def auto_clean(df_raw: pd.DataFrame, col_map: dict[str, str]) -> tuple[pd.DataFrame, list[dict]]:
    """
    Cleans the dataframe based on detected column roles.
    Returns (cleaned_df, cleaning_report).
    """
    df = df_raw.copy()
    report = []   # list of {action, column, detail}
    def log(action, column, detail):
        report.append({"action": action, "column": column, "detail": detail})
    # ── 1. Strip whitespace from all string columns ─────────────────────────
    for col in df.select_dtypes(include="object").columns:
        before = df[col].str.strip() if hasattr(df[col], "str") else df[col]
        if (before != df[col]).any():
            df[col] = before
            log("fixed", col, "Stripped leading/trailing whitespace")
    # ── 2. Parse date column ─────────────────────────────────────────────────
    date_col = col_map.get("date")
    if date_col and date_col in df.columns:
        before_nulls = df[date_col].isna().sum()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        after_nulls  = df[date_col].isna().sum()
        new_nulls    = after_nulls - before_nulls
        if new_nulls > 0:
            log("fixed", date_col, f"Parsed to datetime; {new_nulls} unparseable values → NaT")
        else:
            log("fixed", date_col, "Parsed to datetime successfully")
        invalid_dates = df[date_col].isna().sum()
        if invalid_dates > 0:
            df = df.dropna(subset=[date_col])
            log("dropped", date_col, f"Dropped {invalid_dates} rows with invalid dates")
    # ── 3. Coerce numeric columns ─────────────────────────────────────────────
    for role in ["revenue","unit_price","quantity","discount","profit","cost"]:
        col = col_map.get(role)
        if not col or col not in df.columns:
            continue
        before = df[col].dtype
        df[col] = pd.to_numeric(df[col], errors="coerce")
        nulls = df[col].isna().sum()
        if nulls > 0:
            df[col] = df[col].fillna(0)
            log("fixed", col, f"Coerced to numeric; {nulls} non-numeric values → 0")
        elif str(before) != str(df[col].dtype):
            log("fixed", col, f"Coerced dtype {before} → {df[col].dtype}")
    # ── 4. Remove cancellations (InvoiceNo starting with 'C') ────────────────
    oid = col_map.get("order_id")
    if oid and oid in df.columns:
        mask = df[oid].astype(str).str.startswith("C")
        n = mask.sum()
        if n > 0:
            df = df[~mask]
            log("dropped", oid, f"Removed {n} cancellation records (prefix 'C')")
    # ── 5. Remove negative/zero quantity or price ─────────────────────────────
    for role, label in [("quantity","Quantity"), ("unit_price","Unit Price")]:
        col = col_map.get(role)
        if col and col in df.columns:
            n = (df[col] <= 0).sum()
            if n > 0:
                df = df[df[col] > 0]
                log("dropped", col, f"Removed {n} rows with {label} ≤ 0")

    # ── 6. Compute Revenue if missing ─────────────────────────────────────────
    if "revenue" not in col_map or col_map["revenue"] not in df.columns:
        qty = col_map.get("quantity"); price = col_map.get("unit_price")
        if qty and price and qty in df.columns and price in df.columns:
            df["_Revenue"] = df[qty] * df[price]
            col_map["revenue"] = "_Revenue"
            log("fixed", "_Revenue", f"Computed Revenue = {qty} × {price}")

    # ── 7. Cap outliers in revenue (> 99.9th percentile → flag, not drop) ─────
    rev_col = col_map.get("revenue")
    if rev_col and rev_col in df.columns:
        cap = df[rev_col].quantile(0.999)
        n   = (df[rev_col] > cap).sum()
        if n > 0:
            log("kept", rev_col, f"{n} extreme outliers detected (>{fc(cap)}) — retained for analysis")

    # ── 8. Drop rows with all-NaN key columns ─────────────────────────────────
    key_cols = [v for k, v in col_map.items()
                if k in ("revenue","date","customer_id") and v in df.columns]
    if key_cols:
        before = len(df)
        df = df.dropna(subset=key_cols, how="all")
        dropped = before - len(df)
        if dropped:
            log("dropped", ", ".join(key_cols), f"Removed {dropped} rows missing all key columns")

    # ── 9. Deduplicate ─────────────────────────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates()
    dupes = before - len(df)
    if dupes:
        log("dropped", "ALL", f"Removed {dupes} exact duplicate rows")

    # ── 10. Derive temporal features ──────────────────────────────────────────
    date_col = col_map.get("date")
    if date_col and date_col in df.columns and pd.api.types.is_datetime64_any_dtype(df[date_col]):
        df["_date"]      = df[date_col]
        df["_month"]     = df[date_col].dt.to_period("M").astype(str)
        df["_quarter"]   = df[date_col].dt.to_period("Q").astype(str)
        df["_year"]      = df[date_col].dt.year
        df["_month_num"] = df[date_col].dt.month
        df["_dow"]       = df[date_col].dt.day_name()
        df["_hour"]      = df[date_col].dt.hour
        log("fixed", date_col, "Derived _month, _quarter, _year, _dow, _hour features")

    # ── 11. Profit margin derived feature ─────────────────────────────────────
    rev_col = col_map.get("revenue"); pft_col = col_map.get("profit")
    if rev_col and pft_col and rev_col in df.columns and pft_col in df.columns:
        df["_profit_margin"] = (df[pft_col] / df[rev_col]).replace([np.inf,-np.inf],0).fillna(0)
        log("fixed", "_profit_margin", "Derived profit_margin = profit / revenue")

    # ── 12. Ship time derived ─────────────────────────────────────────────────
    ship = col_map.get("ship_date"); ord_dt = col_map.get("date")
    if ship and ord_dt and ship in df.columns and ord_dt in df.columns:
        try:
            df[ship] = pd.to_datetime(df[ship], errors="coerce")
            df["_days_to_ship"] = (df[ship] - df[ord_dt]).dt.days.fillna(0).clip(0, 90)
            log("fixed", "_days_to_ship", "Derived days_to_ship = ship_date - order_date")
        except Exception:
            pass

    return df, report

# ─────────────────────────────────────────────────────────────────────────────
# Universal Loader
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_any(file_bytes: bytes, file_name: str):
    """Load CSV/Excel → raw DataFrame."""
    import io as _io
    buf = _io.BytesIO(file_bytes)
    name = file_name.lower()
    try:
        if name.endswith(".csv"):
            try:    return pd.read_csv(buf, encoding="ISO-8859-1")
            except: return pd.read_csv(_io.BytesIO(file_bytes), encoding="utf-8", errors="replace")
        elif name.endswith((".xlsx",".xls")):
            return pd.read_excel(buf)
        else:
            return pd.read_csv(buf, sep=None, engine="python", encoding="ISO-8859-1")
    except Exception as e:
        return None

# ─────────────────────────────────────────────────────────────────────────────
# ML Models
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def ml_profit_margin(df, col_map):
    rev=col_map.get("revenue"); pft=col_map.get("profit"); disc=col_map.get("discount")
    qty=col_map.get("quantity"); cat=col_map.get("category"); sub=col_map.get("sub_cat")
    seg=col_map.get("segment"); reg=col_map.get("region"); shp=col_map.get("ship_mode")
    if not all([rev,pft,rev in df.columns,pft in df.columns]): return None
    df2 = df.copy()
    if "_profit_margin" in df2.columns:
        df2["_pm"] = df2["_profit_margin"].clip(-3,3)
    else:
        df2["_pm"] = (df2[pft]/df2[rev]).replace([np.inf,-np.inf],0).fillna(0).clip(-3,3)
    feat, X_base = [], df2.copy()
    for col in [disc,qty]:
        if col and col in df2.columns:
            feat.append(col)
    if "_month_num" in df2.columns: feat.append("_month_num")
    if "_year" in df2.columns:      feat.append("_year")
    for col in [cat,sub,seg,reg,shp]:
        if col and col in df2.columns:
            enc = col+"_enc"
            df2[enc] = LabelEncoder().fit_transform(df2[col].astype(str))
            feat.append(enc)
    if rev in df2.columns: feat.append(rev)
    if not feat: return None
    X = df2[feat].fillna(0)
    y = df2["_pm"]
    if len(X) < 50: return None
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42)
    mdl = GradientBoostingRegressor(n_estimators=350,learning_rate=0.05,max_depth=4,subsample=0.85,random_state=42)
    mdl.fit(Xtr,ytr); ypred=mdl.predict(Xte)
    cv_r2 = cross_val_score(mdl,X,y,cv=min(5,len(X)//50+1),scoring="r2").mean()
    fi_df = pd.DataFrame({"Feature":feat,"Importance":mdl.feature_importances_}).sort_values("Importance",ascending=False)
    disc_eff = None
    if disc and disc in df2.columns:
        df2["_disc_bin"] = pd.cut(df2[disc],bins=[0,.001,.11,.21,.31,.41,.51,1.0],
                                  labels=["0%","1-10%","11-20%","21-30%","31-40%","41-50%","51%+"])
        disc_eff = df2.groupby("_disc_bin",observed=True).agg(
            Avg_Margin=("_pm","mean"), Orders=(rev,"count"), Avg_Profit=(pft,"mean") if pft else (rev,"count"),
        ).reset_index().rename(columns={"_disc_bin":"Discount Tier"})
    return {"r2":round(r2_score(yte,ypred),3),"cv_r2":round(cv_r2,3),
            "mae":round(mean_absolute_error(yte,ypred),4),
            "fi":fi_df,"disc_eff":disc_eff,"ypred":ypred,"yte":yte.values}


@st.cache_data(show_spinner=False)
def ml_revenue_forecast(df, col_map):
    rev = col_map.get("revenue")
    if not rev or rev not in df.columns or "_month" not in df.columns: return {}
    monthly = df.groupby("_month")[rev].sum().reset_index().sort_values("_month")
    monthly.columns=["Period","Revenue"]
    if len(monthly)<6: return {}
    monthly["t"]=range(len(monthly)); monthly["month"]=monthly["Period"].str[-2:].astype(int)
    monthly["is_q4"]=(monthly["month"]>=10).astype(int); monthly["is_q1"]=(monthly["month"]<=3).astype(int)
    monthly["t_sq"]=monthly["t"]**2; monthly["sin_m"]=np.sin(2*np.pi*monthly["month"]/12)
    monthly["cos_m"]=np.cos(2*np.pi*monthly["month"]/12)
    feat=["t","month","is_q4","is_q1","t_sq","sin_m","cos_m"]
    X,y=monthly[feat],monthly["Revenue"]
    split=max(1,int(len(monthly)*0.78))
    Xtr,Xte,ytr,yte=X.iloc[:split],X.iloc[split:],y.iloc[:split],y.iloc[split:]
    mdl=GradientBoostingRegressor(n_estimators=400,learning_rate=0.04,max_depth=3,subsample=0.9,random_state=42)
    mdl.fit(Xtr,ytr); ypred=mdl.predict(Xte)
    last_t=len(monthly); last_pr=monthly["Period"].iloc[-1]
    future_periods=pd.period_range(start=last_pr,periods=4,freq="M")[1:].astype(str).tolist()
    fm=[int(p[-2:]) for p in future_periods]
    fX=pd.DataFrame({"t":[last_t+i for i in range(1,4)],"month":fm,
        "is_q4":[1 if m>=10 else 0 for m in fm],"is_q1":[1 if m<=3 else 0 for m in fm],
        "t_sq":[(last_t+i)**2 for i in range(1,4)],
        "sin_m":[np.sin(2*np.pi*m/12) for m in fm],"cos_m":[np.cos(2*np.pi*m/12) for m in fm]})
    future_rev=mdl.predict(fX)
    yte_a=yte.values if len(yte)>0 else np.array([y.mean()])
    yp_a=ypred if len(ypred)>0 else np.array([y.mean()])
    return {"monthly":monthly,"yte":yte_a,"ypred":yp_a,
            "mae":round(mean_absolute_error(yte_a,yp_a),0),
            "rmse":round(np.sqrt(mean_squared_error(yte_a,yp_a)),0),
            "r2":round(r2_score(yte_a,yp_a),3) if len(yte_a)>1 else 0,
            "future_months":future_periods,"future_rev":future_rev}


@st.cache_data(show_spinner=False)
def ml_rfm_kmeans(df, col_map, n=4):
    cid=col_map.get("customer_id"); rev=col_map.get("revenue"); oid=col_map.get("order_id")
    if not cid or not rev or "_date" not in df.columns: return None,0
    if cid not in df.columns or rev not in df.columns: return None,0
    snapshot=df["_date"].max()+pd.Timedelta(days=1)
    agg={"Recency":("_date",lambda x:(snapshot-x.max()).days),"Monetary":(rev,"sum")}
    agg["Frequency"]=(oid,"nunique") if oid and oid in df.columns else (rev,"count")
    rfm=df.groupby(cid).agg(**agg).reset_index()
    rfm=rfm[rfm["Monetary"]>0]
    if len(rfm)<max(10,n): return None,0
    X=StandardScaler().fit_transform(rfm[["Recency","Frequency","Monetary"]])
    km=KMeans(n_clusters=n,random_state=42,n_init=12); rfm["Cluster"]=km.fit_predict(X)
    sil=silhouette_score(X,rfm["Cluster"])
    seg_order=rfm.groupby("Cluster")["Monetary"].mean().sort_values()
    tiers=["At Risk","Needs Attention","Loyal","Champions"]
    tier_map={seg:tiers[min(i,len(tiers)-1)] for i,seg in enumerate(seg_order.index)}
    rfm["Segment"]=rfm["Cluster"].map(tier_map)
    rfm.rename(columns={cid:"CustomerID"},inplace=True)
    return rfm,round(sil,3)


@st.cache_data(show_spinner=False)
def ml_churn(df, col_map):
    rfm,_=ml_rfm_kmeans(df,col_map,4)
    if rfm is None or len(rfm)<60: return None
    rfm=rfm.copy(); rfm["Churned"]=(rfm["Recency"]>90).astype(int)
    if rfm["Churned"].nunique()<2: return None
    X,y=rfm[["Recency","Frequency","Monetary"]],rfm["Churned"]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.25,random_state=42,stratify=y)
    clf=RandomForestClassifier(n_estimators=250,max_depth=8,random_state=42,class_weight="balanced")
    clf.fit(Xtr,ytr); ypred=clf.predict(Xte)
    rpt=classification_report(yte,ypred,output_dict=True)
    fi_df=pd.DataFrame({"Feature":X.columns,"Importance":clf.feature_importances_}).sort_values("Importance",ascending=False)
    rfm["Churn_Prob"]=clf.predict_proba(rfm[["Recency","Frequency","Monetary"]])[:,1]
    rfm["Risk"]=pd.cut(rfm["Churn_Prob"],bins=[0,.33,.66,1.0],labels=["Low","Medium","High"])
    return {"acc":round(rpt["accuracy"],3),"f1":round(rpt["1"]["f1-score"],3),
            "prec":round(rpt["1"]["precision"],3),"rec":round(rpt["1"]["recall"],3),
            "fi":fi_df,"rfm":rfm,"yte":yte.values,"ypred":ypred}

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ✦ Business Sales Analytics Toolkit")
    st.markdown("<hr style='border-color:#1f1f1f'>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload any dataset", type=["csv","xlsx","xls"],
                                 help="Any CSV or Excel — columns auto-detected")
    st.markdown("<hr style='border-color:#1f1f1f'>", unsafe_allow_html=True)
    st.markdown("**Sample datasets**")
    st.markdown("""<small style='color:#5f6368'>
📦 <a href='https://www.kaggle.com/datasets/vivek468/superstore-dataset-final' style='color:#8ab4f8'>Superstore (Kaggle)</a><br>
🛒 <a href='https://www.kaggle.com/datasets/carrie1/ecommerce-data' style='color:#8ab4f8'>Online Retail (Kaggle)</a>
</small>""", unsafe_allow_html=True)
  

# ─────────────────────────────────────────────────────────────────────────────
# Hero
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="gemini-hero">
  <div class="hero-eyebrow">  DS INTELLECT</div>
  <div class="hero-title">BUSINESS SALES PERFORMANCE<br><span class="gw">ANALYZER</span></div>
  <div class="hero-sub">
    The practice of tracking, measuring, and analyzing sales data to evaluate engine effectiveness and drive revenue growth.
  </div>

</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Landing
# ─────────────────────────────────────────────────────────────────────────────
if uploaded is None:
    c1,c2,c3 = st.columns(3)
    for col,title,desc in [
        (c1,"UNIVERSAL COLUMN DETECTION",
         "Scores every column against 20+ semantic roles using weighted pattern matching + dtype validation. Zero config."),
        (c2,"AUTO CLEANING ENGINE",
         "Strips whitespace, coerces types, removes cancellations, handles missing values, computes derived features — all logged."),
        (c3,"5 ML MODELS",
         "Profit margin prediction, revenue forecasting with seasonality, RFM clustering, churn classification, and discount analysis."),
    ]:
        with col:
            st.markdown(f"""<div class="g-card" style="padding:28px;min-height:140px;">
              <div style="font-size:15px;font-weight:600;color:#e8eaed;margin-bottom:8px;text-align:center;">{title}</div>
              <div style="font-size:13px;color:#5f6368;line-height:1.7;text-align:center;">{desc}</div>
            </div>""", unsafe_allow_html=True)
        st.info("Upload any CSV or Excel from the sidebar to begin.")
        st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Load → Detect → Clean
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("Loading file…"):
    file_bytes = uploaded.read()
    df_raw = load_any(file_bytes, uploaded.name)

if df_raw is None or len(df_raw) == 0:
    st.error("Could not parse this file. Please ensure it's a valid CSV or Excel.")
    st.stop()

# Auto-detect
with st.spinner("Detecting column schema…"):
    col_map_auto = detect_columns(df_raw)

# ── Column mapping override UI ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("<hr style='border-color:#1f1f1f'>", unsafe_allow_html=True)
    st.markdown("<div style='text-align: center;font-color:#f8f9fa'>Column Mapping</div>", unsafe_allow_html=True)
    st.caption("Auto-detected. Override if needed.")
    all_cols = ["(auto)"] + list(df_raw.columns)
    col_map = dict(col_map_auto)

    DISPLAY_ROLES = [
        ("revenue","Revenue / Sales"), ("profit","Profit"), ("quantity","Quantity"),
        ("discount","Discount"), ("date","Date"), ("unit_price","Unit Price"),
        ("product","Product"), ("category","Category"), ("sub_cat","Sub-Category"),
        ("region","Region"), ("country","Country"), ("segment","Segment"),
        ("customer_id","Customer ID"), ("order_id","Order ID"),
    ]
    changed = False
    for role, label in DISPLAY_ROLES:
        current = col_map.get(role, "(auto)")
        options  = ["(none)"] + list(df_raw.columns)
        default  = current if current in options else "(none)"
        sel = st.selectbox(label, options, index=options.index(default), key=f"cm_{role}")
        if sel == "(none)":
            if role in col_map: del col_map[role]; changed = True
        else:
            if col_map.get(role) != sel: col_map[role] = sel; changed = True

# Clean
with st.spinner("Cleaning data…"):
    df, clean_report = auto_clean(df_raw, col_map)

if len(df) == 0:
    st.error("No data remained after cleaning. Please check your file.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Schema + Cleaning Summary (expandable)
# ─────────────────────────────────────────────────────────────────────────────
rev_col   = col_map.get("revenue")
cid_col   = col_map.get("customer_id")
oid_col   = col_map.get("order_id")
qty_col   = col_map.get("quantity")
pft_col   = col_map.get("profit")
geo_col   = col_map.get("country") or col_map.get("region") or col_map.get("state")
has_profit= pft_col is not None and pft_col in df.columns

with st.expander("Auto-Detected Schema & Report", expanded=False):
    tab_schema, tab_clean = st.tabs([" Schema", " Report Log"])

    with tab_schema:
        st.markdown('<div class="sec-sub">Every column mapped to a semantic role with confidence scoring.</div>', unsafe_allow_html=True)
        role_icons = {
            "revenue":"💰","profit":"📈","quantity":"📦","discount":"🏷️","date":"📅",
            "unit_price":"💲","product":"🛍️","category":"🗂️","sub_cat":"🏷️","region":"🗺️",
            "country":"🌍","state":"📍","city":"🏙️","segment":"👤","customer_id":"🪪",
            "customer_name":"👤","order_id":"🧾","ship_mode":"🚚","ship_date":"📅",
            "product_id":"🆔","cost":"💸","postal":"📮",
        }
        if col_map:
            rows_html = ""
            for role, col in sorted(col_map.items()):
                if col not in df_raw.columns: continue
                sample_vals = df_raw[col].dropna().head(3).astype(str).tolist()
                sample_str  = " · ".join(sample_vals[:3])
                dtype_str   = str(df_raw[col].dtype)
                icon = role_icons.get(role, "📌")
                rows_html += f"""
                <div class="schema-card">
                  <div class="schema-row">
                    <span class="schema-role">{icon} {role.replace("_"," ").upper()}</span>
                    <span class="schema-col">{col}</span>
                    <span class="schema-dtype">{dtype_str}</span>
                  </div>
                  <div class="schema-sample">Samples: {sample_str}</div>
                </div>"""
            st.markdown(rows_html, unsafe_allow_html=True)
            # Unmapped columns
            mapped_cols = set(col_map.values())
            unmapped    = [c for c in df_raw.columns if c not in mapped_cols]
            if unmapped:
                st.markdown(f'<div class="sec-sub" style="margin-top:12px;">⚠️ {len(unmapped)} unmapped columns: {", ".join(unmapped[:10])}{"…" if len(unmapped)>10 else ""}</div>', unsafe_allow_html=True)
        else:
            st.warning("No columns auto-detected. Please use the sidebar to map columns manually.")

    with tab_clean:
        st.markdown('<div class="sec-sub">All transformations applied to your data — fully transparent.</div>', unsafe_allow_html=True)
        stats = {"fixed":0,"dropped":0,"kept":0}
        for r in clean_report: stats[r["action"]] = stats.get(r["action"],0)+1
        st.markdown(
            '<div class="pill-row">'
            + mpill("FIXED",   str(stats["fixed"]))
            + mpill("DROPPED", str(stats["dropped"]))
            + mpill("FLAGGED", str(stats["kept"]))
            + mpill("ROWS OUT", fn(len(df)))
            + '</div>', unsafe_allow_html=True)
        for r in clean_report:
            tag_color = {"fixed":"fixed","dropped":"dropped","kept":"kept"}.get(r["action"],"kept")
            st.markdown(
                f'<div class="clean-row"><span class="clean-tag {tag_color}">{r["action"].upper()}</span>'
                f'<b style="color:#e8eaed;font-size:13px">{r["column"]}</b> — {r["detail"]}</div>',
                unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Dataset badge
# ─────────────────────────────────────────────────────────────────────────────
n_mapped = len([v for v in col_map.values() if v in df.columns])
st.markdown(f"""
<div style="background:#161616;border:1px solid #222;border-radius:14px;padding:14px 20px;
    margin-bottom:24px;display:flex;align-items:center;gap:14px;">
  <div style="font-size:26px;">📁</div>
  <div>
    <div style="font-size:13px;font-weight:600;color:#e8eaed;">{uploaded.name}</div>
    <div style="font-size:11px;color:#5f6368;">
      <b style='color:#8ab4f8'>{len(df):,}</b> rows ·
      <b style='color:#8ab4f8'>{len(df.columns)}</b> columns ·
      <b style='color:#81c995'>{n_mapped}</b> roles detected ·
      <b style='color:#fdd663'>{len(clean_report)}</b> cleaning steps
    </div>
  </div>
</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# KPIs (fully dynamic from col_map)
# ─────────────────────────────────────────────────────────────────────────────
total_rev  = df[rev_col].sum()    if rev_col and rev_col in df.columns else 0
total_ord  = df[oid_col].nunique() if oid_col and oid_col in df.columns else len(df)
total_qty  = int(df[qty_col].sum()) if qty_col and qty_col in df.columns else 0
total_cust = df[cid_col].nunique() if cid_col and cid_col in df.columns else 0
total_pft  = df[pft_col].sum()   if has_profit else 0
pft_margin = total_pft / total_rev * 100 if has_profit and total_rev else 0
top_geo    = df[geo_col].value_counts().index[0] if geo_col and geo_col in df.columns else "N/A"
avg_ord    = total_rev / total_ord if total_ord else 0

st.markdown('<div class="sec-title">Key Performance Indicators</div>', unsafe_allow_html=True)
kpis = [
    kpi_html("","Total Revenue",    fc(total_rev),  "Gross"),
    kpi_html("","Orders",           fn(total_ord),  "Unique"),
    kpi_html("","Units Sold",       fn(total_qty),  "Quantity"),
    kpi_html("","Customers",        fn(total_cust), "Unique IDs"),
    kpi_html("","Avg Order Value",  fc(avg_ord),    "Per order"),
]
if has_profit:
    kpis.append(kpi_html("📈","Total Profit", fc(total_pft),
                          delta=f"{pft_margin:.1f}% margin", neg=(total_pft<0)))
else:
    kpis.append(kpi_html("","Top Market", top_geo, "By revenue"))
st.markdown('<div class="kpi-row">'+"".join(kpis)+'</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
(tab_trend, tab_prod, tab_geo_tab, tab_cust_tab,
 tab_ml, tab_insights, tab_data_tab) = st.tabs([
    "REVENUE TRENDS","PRODUCTS",
    "GEOGRAPHY","CUSTOMERS",
    "ML MODELS","INSIGHTS","RAW DATA",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Revenue Trends
# ════════════════════════════════════
with tab_trend:
    st.markdown('<div class="sec-title">Revenue &amp; Volume Over Time</div>', unsafe_allow_html=True)
    if "_month" not in df.columns or not rev_col:
        st.warning("Date or Revenue column not detected.")
    else:
        period_opt = st.radio("Group by", ["Month","Quarter","Year"], horizontal=True, key="tr_p")
        pc = {"Month":"_month","Quarter":"_quarter","Year":"_year"}[period_opt]
        agg_d = {"Revenue":(rev_col,"sum"),"Orders":(rev_col,"count")}
        if qty_col and qty_col in df.columns: agg_d["Qty"]=(qty_col,"sum")
        if has_profit: agg_d["Profit"]=(pft_col,"sum")
        grp=(df.groupby(pc).agg(**agg_d).reset_index().rename(columns={pc:"Period"}).sort_values("Period"))

        fig=go.Figure()
        fig.add_trace(go.Scatter(x=grp["Period"],y=grp["Revenue"],name="Revenue",
            mode="lines+markers",fill="tozeroy",line=dict(color="#8ab4f8",width=2.5),
            fillcolor="rgba(138,180,248,.07)",marker=dict(size=6,color="#8ab4f8",line=dict(width=2,color="#0d0d0d")),
            hovertemplate="<b>%{x}</b><br>$%{y:,.0f}<extra>Revenue</extra>"))
        if "Profit" in grp:
            fig.add_trace(go.Scatter(x=grp["Period"],y=grp["Profit"],name="Profit",
                mode="lines+markers",line=dict(color="#81c995",width=2,dash="dot"),
                marker=dict(size=5),hovertemplate="<b>%{x}</b><br>$%{y:,.0f}<extra>Profit</extra>"))
        fig.update_layout(title="Revenue & Profit Trend",**THEME)
        st.plotly_chart(fig,use_container_width=True)

        col_a,col_b=st.columns(2)
        with col_a:
            grp["PoP %"]=grp["Revenue"].pct_change()*100
            fig2=px.bar(grp.dropna(subset=["PoP %"]),x="Period",y="PoP %",color="PoP %",
                        color_continuous_scale=DIVG_CS,title="Period-over-Period Growth (%)")
            th(fig2); st.plotly_chart(fig2,use_container_width=True)
        with col_b:
            if "Profit" in grp:
                grp["Margin %"]=(grp["Profit"]/grp["Revenue"]*100).fillna(0)
                fig3=px.line(grp,x="Period",y="Margin %",markers=True,title="Profit Margin %",
                             color_discrete_sequence=["#81c995"])
                fig3.add_hline(y=0,line_dash="dash",line_color="#f28b82",opacity=.5)
                th(fig3); st.plotly_chart(fig3,use_container_width=True)
            elif "Qty" in grp:
                fig3=px.bar(grp,x="Period",y="Qty",title="Units Sold",color_discrete_sequence=["#c58af9"])
                th(fig3); st.plotly_chart(fig3,use_container_width=True)

        if "_dow" in df.columns and "_hour" in df.columns:
            dow_order=["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            heat=df.groupby(["_dow","_hour"])[rev_col].sum().reset_index()
            heat["_dow"]=pd.Categorical(heat["_dow"],categories=dow_order,ordered=True)
            pivot=(heat.sort_values(["_dow","_hour"]).pivot(index="_dow",columns="_hour",values=rev_col).fillna(0))
            fig4=px.imshow(pivot,color_continuous_scale=BLUE_CS,title="Revenue Heatmap — Day × Hour",
                           aspect="auto",labels=dict(x="Hour",y="Day",color="Revenue"))
            th(fig4); st.plotly_chart(fig4,use_container_width=True)

        if "_year" in df.columns and df["_year"].nunique()>1:
            yr_grp=df.groupby(["_year","_month_num"]).agg(Revenue=(rev_col,"sum")).reset_index()
            yr_grp.columns=["Year","Month","Revenue"]; yr_grp["Year"]=yr_grp["Year"].astype(str)
            fig5=px.line(yr_grp,x="Month",y="Revenue",color="Year",markers=True,
                         title="Monthly Revenue by Year",
                         color_discrete_sequence=["#8ab4f8","#81c995","#fdd663","#c58af9"])
            fig5.update_xaxes(tickvals=list(range(1,13)),
                ticktext=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
            th(fig5); st.plotly_chart(fig5,use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Products
# ══════════════════════════════════════════════════════════════════════════════
with tab_prod:
    prod_col=col_map.get("product"); cat_col=col_map.get("category"); sub_col=col_map.get("sub_cat")
    if not prod_col and not cat_col: st.info("No product/category column detected.")
    else:
        st.markdown('<div class="sec-title">Product Performance</div>', unsafe_allow_html=True)
        if prod_col and prod_col in df.columns and rev_col:
            n=st.slider("Top N products",5,30,12,key="pn")
            agg2={"Revenue":(rev_col,"sum"),"Orders":(rev_col,"count")}
            if qty_col and qty_col in df.columns: agg2["Qty"]=(qty_col,"sum")
            if has_profit: agg2["Profit"]=(pft_col,"sum")
            pg=(df.groupby(prod_col).agg(**agg2).reset_index().sort_values("Revenue",ascending=False).head(n))
            c1,c2=st.columns([3,2])
            with c1:
                fp=px.bar(pg,x="Revenue",y=prod_col,orientation="h",color="Revenue",
                          color_continuous_scale=BLUE_CS,title=f"Top {n} Products by Revenue")
                fp.update_layout(**THEME); fp.update_yaxes(autorange="reversed")
                st.plotly_chart(fp,use_container_width=True)
            with c2:
                if "Profit" in pg and "Orders" in pg:
                    fsc=px.scatter(pg,x="Revenue",y="Profit",size="Orders",hover_name=prod_col,
                                   color="Profit",color_continuous_scale=DIVG_CS,title="Revenue vs Profit")
                    th(fsc); st.plotly_chart(fsc,use_container_width=True)

        if cat_col and cat_col in df.columns and rev_col:
            st.markdown('<div class="sec-title" style="font-size:17px;">Category Breakdown</div>', unsafe_allow_html=True)
            cat_agg={"Revenue":(rev_col,"sum"),"Orders":(rev_col,"count")}
            if has_profit: cat_agg["Profit"]=(pft_col,"sum")
            cg=df.groupby(cat_col).agg(**cat_agg).reset_index()
            c3,c4=st.columns(2)
            with c3:
                fp2=px.pie(cg,names=cat_col,values="Revenue",title="Revenue by Category",
                           color_discrete_sequence=["#8ab4f8","#81c995","#fdd663","#c58af9","#f28b82"])
                fp2.update_traces(textinfo="percent+label",pull=[.03]*len(cg))
                th(fp2); st.plotly_chart(fp2,use_container_width=True)
            with c4:
                if "Profit" in cg:
                    fg=px.bar(cg.sort_values("Revenue",ascending=False),x=cat_col,
                              y=["Revenue","Profit"],barmode="group",title="Revenue vs Profit by Category",
                              color_discrete_sequence=["#8ab4f8","#81c995"])
                    th(fg); st.plotly_chart(fg,use_container_width=True)

        if cat_col and sub_col and sub_col in df.columns and has_profit:
            sub_agg=df.groupby([cat_col,sub_col]).agg(Revenue=(rev_col,"sum"),Profit=(pft_col,"sum")).reset_index()
            fsun=px.sunburst(sub_agg,path=[cat_col,sub_col],values="Revenue",color="Profit",
                             color_continuous_scale=DIVG_CS,title="Category → Sub-Category Sunburst")
            th(fsun); st.plotly_chart(fsun,use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Geography
# ══════════════════════════════════════════════════════════════════════════════
with tab_geo_tab:
    st.markdown('<div class="sec-title">Geographic Performance</div>', unsafe_allow_html=True)
    if not geo_col or geo_col not in df.columns:
        st.info("No geography column detected.")
    else:
        geo_agg={"Revenue":(rev_col,"sum"),"Orders":(rev_col,"count")}
        if has_profit: geo_agg["Profit"]=(pft_col,"sum")
        if cid_col and cid_col in df.columns: geo_agg["Customers"]=(cid_col,"nunique")
        gg=(df.groupby(geo_col).agg(**geo_agg).reset_index().sort_values("Revenue",ascending=False))
        fgg=px.bar(gg.head(20),x="Revenue",y=geo_col,orientation="h",color="Revenue",
                   color_continuous_scale=BLUE_CS,title="Top 20 Markets by Revenue")
        fgg.update_layout(**THEME); fgg.update_yaxes(autorange="reversed")
        st.plotly_chart(fgg,use_container_width=True)
        cg1,cg2=st.columns(2)
        with cg1:
            ftree=px.treemap(gg,path=[geo_col],values="Revenue",
                             color="Profit" if "Profit" in gg.columns else "Revenue",
                             color_continuous_scale=DIVG_CS if "Profit" in gg.columns else BLUE_CS,
                             title="Revenue Treemap")
            th(ftree); st.plotly_chart(ftree,use_container_width=True)
        with cg2:
            if "Customers" in gg.columns:
                gg["Rev_per_Cust"]=gg["Revenue"]/gg["Customers"]
                frpc=px.scatter(gg.head(30),x="Customers",y="Revenue",size="Rev_per_Cust",
                                hover_name=geo_col,color="Revenue",color_continuous_scale=BLUE_CS,
                                title="Customers vs Revenue")
                th(frpc); st.plotly_chart(frpc,use_container_width=True)
        reg_col2=col_map.get("region")
        if reg_col2 and reg_col2 in df.columns and "_month" in df.columns:
            reg_tr=df.groupby(["_month",reg_col2])[rev_col].sum().reset_index()
            frt=px.line(reg_tr,x="_month",y=rev_col,color=reg_col2,title="Revenue by Region Over Time",
                        color_discrete_sequence=["#8ab4f8","#81c995","#fdd663","#c58af9"])
            th(frt); st.plotly_chart(frt,use_container_width=True)
        st.dataframe(gg.reset_index(drop=True),use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Customers
# ══════════════════════════════════════════════════════════════════════════════
with tab_cust_tab:
    if not cid_col or cid_col not in df.columns:
        st.info("No customer ID column detected.")
    else:
        st.markdown('<div class="sec-title">Customer Analysis</div>', unsafe_allow_html=True)
        c_agg={"Revenue":(rev_col,"sum"),"Orders":(rev_col,"count")}
        if has_profit: c_agg["Profit"]=(pft_col,"sum")
        cg2=df.groupby(cid_col).agg(**c_agg).reset_index()
        cg2["Avg_Order"]=cg2["Revenue"]/cg2["Orders"]
        top15=cg2.sort_values("Revenue",ascending=False).head(15)
        ftop=px.bar(top15,x="Revenue",y=cid_col,orientation="h",color="Revenue",
                    color_continuous_scale=BLUE_CS,title="Top 15 Customers by Revenue")
        ftop.update_layout(**THEME); ftop.update_yaxes(autorange="reversed")
        st.plotly_chart(ftop,use_container_width=True)
        cc1,cc2=st.columns(2)
        with cc1:
            fh=px.histogram(cg2,x="Revenue",nbins=40,color_discrete_sequence=["#8ab4f8"],title="Revenue Distribution")
            th(fh); st.plotly_chart(fh,use_container_width=True)
        with cc2:
            fsc2=px.scatter(cg2,x="Orders",y="Revenue",color="Avg_Order",color_continuous_scale=GREEN_CS,
                            title="Orders vs Revenue",hover_data=[cid_col])
            th(fsc2); st.plotly_chart(fsc2,use_container_width=True)
        seg_col=col_map.get("segment")
        if seg_col and seg_col in df.columns and has_profit and oid_col:
            sg=df.groupby(seg_col).agg(Revenue=(rev_col,"sum"),Profit=(pft_col,"sum"),
                Orders=(oid_col,"nunique"),Customers=(cid_col,"nunique")).reset_index()
            fsg=px.bar(sg,x=seg_col,y=["Revenue","Profit"],barmode="group",
                       title="Revenue & Profit by Segment",color_discrete_sequence=["#8ab4f8","#81c995"])
            th(fsg); st.plotly_chart(fsg,use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — ML Models
# ══════════════════════════════════════════════════════════════════════════════
with tab_ml:
    st.markdown('<div class="sec-title">Machine Learning Models</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-sub">All models train on your uploaded data using the auto-detected columns.</div>', unsafe_allow_html=True)

    # ── MODEL 1 ───────────────────────────────────────────────────────────────
    st.markdown(f"#### {badge('Model 1')} Profit Margin Predictor — Gradient Boosting", unsafe_allow_html=True)
    pm=ml_profit_margin(df,col_map)
    if pm is None:
        st.markdown(ins_html("ℹ️ Needs Revenue + Profit columns to train. Detection found: "
                             + (f"<b>revenue={rev_col}</b>" if rev_col else "no revenue")
                             + ", " + (f"<b>profit={pft_col}</b>" if pft_col else "no profit") + ".", "amber"), unsafe_allow_html=True)
    else:
        st.markdown('<div class="g-card"><div class="pill-row">'
                    + mpill("R² SCORE", str(pm["r2"])) + mpill("CV R²", str(pm["cv_r2"]))
                    + mpill("MAE", f"{pm['mae']:.4f}") + '</div></div>', unsafe_allow_html=True)
        c1,c2=st.columns(2)
        with c1:
            ffi=px.bar(pm["fi"],x="Importance",y="Feature",orientation="h",
                       color="Importance",color_continuous_scale=BLUE_CS,title="Feature Importance")
            ffi.update_layout(**THEME); ffi.update_yaxes(autorange="reversed")
            st.plotly_chart(ffi,use_container_width=True)
        with c2:
            fap=px.scatter(x=pm["yte"],y=pm["ypred"],opacity=.45,
                           labels={"x":"Actual Margin","y":"Predicted Margin"},
                           title="Actual vs Predicted",color_discrete_sequence=["#8ab4f8"])
            mn=min(pm["yte"].min(),pm["ypred"].min()); mx=max(pm["yte"].max(),pm["ypred"].max())
            fap.add_shape(type="line",x0=mn,x1=mx,y0=mn,y1=mx,line=dict(color="#f28b82",dash="dash",width=1.5))
            th(fap); st.plotly_chart(fap,use_container_width=True)
        if pm["disc_eff"] is not None:
            st.markdown("##### 💰 Discount Impact on Profit Margin")
            de=pm["disc_eff"]
            fdi=px.bar(de,x="Discount Tier",y="Avg_Margin",color="Avg_Margin",
                       color_continuous_scale=DIVG_CS,title="Average Profit Margin by Discount Level",
                       text=de["Avg_Margin"].map(lambda v:f"{v:.1%}"))
            fdi.update_traces(textposition="outside"); fdi.add_hline(y=0,line_dash="dash",line_color="#f28b82",opacity=.6)
            th(fdi); st.plotly_chart(fdi,use_container_width=True)
    st.divider()

    # ── MODEL 2 ───────────────────────────────────────────────────────────────
    st.markdown(f"#### {badge('Model 2','green')} Revenue Forecasting — GBR + Seasonal Features", unsafe_allow_html=True)
    with st.spinner("Training…"):
        fc_r=ml_revenue_forecast(df,col_map)
    if not fc_r:
        st.markdown(ins_html("ℹ️ Need ≥ 6 months of dated revenue data. Detected date: "
                             + (f"<b>{col_map.get('date')}</b>" if col_map.get('date') else "none") + ".", "amber"), unsafe_allow_html=True)
    else:
        st.markdown('<div class="g-card"><div class="pill-row">'
                    + mpill("R²",str(fc_r["r2"])) + mpill("MAE",fc(fc_r["mae"]))
                    + mpill("RMSE",fc(fc_r["rmse"])) + mpill("FORECAST","3 months")
                    + '</div></div>', unsafe_allow_html=True)
        monthly=fc_r["monthly"]
        fig_fc=go.Figure()
        fig_fc.add_trace(go.Scatter(x=monthly["Period"],y=monthly["Revenue"],name="Actual",
            mode="lines+markers",line=dict(color="#8ab4f8",width=2.5),
            marker=dict(size=6,color="#8ab4f8",line=dict(width=2,color="#0d0d0d"))))
        tp=monthly["Period"].iloc[int(len(monthly)*.78):].tolist()
        if tp: fig_fc.add_trace(go.Scatter(x=tp,y=fc_r["ypred"],name="Model (Test)",
            mode="lines+markers",line=dict(color="#81c995",width=2,dash="dot")))
        fig_fc.add_trace(go.Scatter(x=fc_r["future_months"],y=fc_r["future_rev"],name="Forecast",
            mode="lines+markers",line=dict(color="#fdd663",width=2.5,dash="dash"),
            marker=dict(size=10,symbol="star",color="#fdd663")))
        fr=fc_r["future_rev"]
        fig_fc.add_trace(go.Scatter(
            x=fc_r["future_months"]+fc_r["future_months"][::-1],
            y=list(fr*1.15)+list(fr*.85)[::-1],fill="toself",
            fillcolor="rgba(253,214,99,.08)",line=dict(color="rgba(0,0,0,0)"),name="±15% Band"))
        fig_fc.update_layout(title="Revenue Forecast — Next 3 Months (±15% CI)",**THEME)
        st.plotly_chart(fig_fc,use_container_width=True)
        st.dataframe(pd.DataFrame({
            "Period":fc_r["future_months"],
            "Forecast":[fc(v) for v in fc_r["future_rev"]],
            "Lower (−15%)":[fc(v*.85) for v in fc_r["future_rev"]],
            "Upper (+15%)":[fc(v*1.15) for v in fc_r["future_rev"]],
        }),use_container_width=True,hide_index=True)
    st.divider()

    # ── MODEL 3 ───────────────────────────────────────────────────────────────
    st.markdown(f"#### {badge('Model 3','amber')} Customer Segmentation — K-Means RFM", unsafe_allow_html=True)
    if not cid_col or "_date" not in df.columns:
        st.markdown(ins_html("ℹ️ Needs CustomerID + date. Detected: "
                             + (f"<b>customer_id={cid_col}</b>" if cid_col else "no customer_id") + ".", "amber"), unsafe_allow_html=True)
    else:
        n_seg=st.slider("Segments",2,6,4,key="seg_k")
        with st.spinner("K-Means…"):
            rfm_df,sil=ml_rfm_kmeans(df,col_map,n_seg)
        if rfm_df is None:
            st.warning("Insufficient customer data to cluster.")
        else:
            st.markdown('<div class="g-card"><div class="pill-row">'
                        + mpill("SILHOUETTE",str(sil)) + mpill("CUSTOMERS",fn(len(rfm_df)))
                        + mpill("SEGMENTS",str(n_seg)) + mpill("QUALITY","Good" if sil>.5 else "Fair")
                        + '</div></div>', unsafe_allow_html=True)
            cs1,cs2=st.columns([2,1])
            with cs1:
                f3d=px.scatter_3d(rfm_df,x="Recency",y="Frequency",z="Monetary",
                                  color="Segment",size="Monetary",opacity=.7,size_max=18,
                                  title="RFM 3-D Customer Segments",
                                  color_discrete_sequence=["#8ab4f8","#81c995","#fdd663","#c58af9","#f28b82"])
                f3d.update_layout(paper_bgcolor="rgba(0,0,0,0)",font=dict(family="Inter",color="#9aa0a6"))
                st.plotly_chart(f3d,use_container_width=True)
            with cs2:
                sc=rfm_df["Segment"].value_counts().reset_index(); sc.columns=["Segment","Count"]
                fps=px.pie(sc,names="Segment",values="Count",title="Segment Split",
                           color_discrete_sequence=["#8ab4f8","#81c995","#fdd663","#c58af9"])
                fps.update_traces(textinfo="percent+label"); th(fps); st.plotly_chart(fps,use_container_width=True)
            st.dataframe(rfm_df.groupby("Segment").agg(
                Customers=("CustomerID","count"),Avg_Recency=("Recency","mean"),
                Avg_Frequency=("Frequency","mean"),Avg_Monetary=("Monetary","mean"),
            ).reset_index().round(1),use_container_width=True,hide_index=True)
    st.divider()

    # ── MODEL 4 ───────────────────────────────────────────────────────────────
    st.markdown(f"#### {badge('Model 4','purple')} Churn Prediction — Random Forest", unsafe_allow_html=True)
    if not cid_col or "_date" not in df.columns:
        st.markdown(ins_html("ℹ️ Needs CustomerID + date + Revenue.","amber"), unsafe_allow_html=True)
    else:
        with st.spinner("Training churn model…"):
            ch=ml_churn(df,col_map)
        if ch is None:
            st.warning("Need ≥ 60 customers with sufficient churn variance.")
        else:
            st.markdown('<div class="g-card"><div class="pill-row">'
                        + mpill("ACCURACY",f"{ch['acc']:.1%}") + mpill("F1",f"{ch['f1']:.3f}")
                        + mpill("PRECISION",f"{ch['prec']:.1%}") + mpill("RECALL",f"{ch['rec']:.1%}")
                        + '</div></div>', unsafe_allow_html=True)
            ch1,ch2=st.columns(2)
            with ch1:
                ffi2=px.bar(ch["fi"],x="Importance",y="Feature",orientation="h",
                            color="Importance",color_continuous_scale=PURPLE_CS,title="Feature Importance")
                ffi2.update_layout(**THEME); ffi2.update_yaxes(autorange="reversed")
                st.plotly_chart(ffi2,use_container_width=True)
            with ch2:
                rc=ch["rfm"]["Risk"].value_counts().reset_index(); rc.columns=["Risk","Count"]
                frk=px.bar(rc,x="Risk",y="Count",color="Risk",title="Churn Risk Distribution",
                           color_discrete_map={"Low":"#81c995","Medium":"#fdd663","High":"#f28b82"})
                th(frk); st.plotly_chart(frk,use_container_width=True)
            ar=(ch["rfm"][ch["rfm"]["Risk"]=="High"].sort_values("Churn_Prob",ascending=False).head(20)
                [["CustomerID","Recency","Frequency","Monetary","Churn_Prob"]])
            ar["Churn_Prob"]=ar["Churn_Prob"].map(lambda x:f"{x:.1%}")
            ar["Monetary"]=ar["Monetary"].map(lambda x:fc(x))
            st.markdown("**⚠️ Top 20 High-Risk Customers**")
            st.dataframe(ar.reset_index(drop=True),use_container_width=True,hide_index=True)
    st.divider()

    # ── MODEL 5 ───────────────────────────────────────────────────────────────
    st.markdown(f"#### {badge('Model 5','red')} Discount Impact Analyser", unsafe_allow_html=True)
    disc_col=col_map.get("discount")
    if not disc_col or disc_col not in df.columns or not has_profit:
        st.markdown(ins_html(f"ℹ️ Needs Discount + Profit columns. Detected discount: <b>{'✓ ' + disc_col if disc_col else '✗ none'}</b>, profit: <b>{'✓ ' + pft_col if pft_col else '✗ none'}</b>.","amber"), unsafe_allow_html=True)
    else:
        ddf=df[df[disc_col]>=0].copy()
        ddf["_pm"]=(ddf[pft_col]/ddf[rev_col]).clip(-3,3).fillna(0)
        fd2=px.density_heatmap(ddf,x=disc_col,y="_pm",nbinsx=30,nbinsy=30,
                               color_continuous_scale=DIVG_CS,title="Discount Rate vs Profit Margin Density",
                               labels={disc_col:"Discount Rate","_pm":"Profit Margin"})
        th(fd2); st.plotly_chart(fd2,use_container_width=True)
        sub_col2=col_map.get("sub_cat") or col_map.get("category") or col_map.get("product")
        if sub_col2 and sub_col2 in ddf.columns:
            sub_cats=sorted(ddf[sub_col2].dropna().unique())
            sel_sub=st.selectbox(f"Analyse by {sub_col2}",sub_cats,key="disc_sub")
            sub_data=ddf[ddf[sub_col2]==sel_sub]
            if len(sub_data)>15:
                fsd=px.scatter(sub_data,x=disc_col,y="_pm",trendline="lowess",
                               color_discrete_sequence=["#8ab4f8"],
                               title=f"{sel_sub} — Discount vs Profit Margin")
                fsd.add_hline(y=0,line_dash="dash",line_color="#f28b82",opacity=.5)
                th(fsd); st.plotly_chart(fsd,use_container_width=True)
                opt_idx=sub_data["_pm"].idxmax(); opt_disc=sub_data.loc[opt_idx,disc_col]
                nearby=sub_data[sub_data[disc_col].between(opt_disc-.05,opt_disc+.05)]["_pm"].mean()
                st.markdown(ins_html(f"📊 Optimal discount for <b>{sel_sub}</b>: <b>{opt_disc:.0%}</b> → avg margin <b>{nearby:.1%}</b>","green"), unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — Insights
# ══════════════════════════════════════════════════════════════════════════════
with tab_insights:
    st.markdown('<div class="sec-title">Business Insights &amp; Recommendations</div>', unsafe_allow_html=True)
    obs,recs=[],[]

    if "_month" in df.columns and rev_col and rev_col in df.columns:
        mr=df.groupby("_month")[rev_col].sum()
        bm,wm=mr.idxmax(),mr.idxmin()
        obs.append(ins_html(f"📅 <b>Best period:</b> {bm} — {fc(mr[bm])}. <b>Worst:</b> {wm} — {fc(mr[wm])}.", "blue"))
        if len(mr)>1:
            g=(mr.iloc[-1]-mr.iloc[0])/mr.iloc[0]*100
            obs.append(ins_html(f"📈 Revenue has <b>{'grown' if g>=0 else 'declined'} {abs(g):.1f}%</b> over the recorded period.", "green" if g>=0 else "red"))

    if geo_col and geo_col in df.columns and rev_col:
        gr=df.groupby(geo_col)[rev_col].sum().sort_values(ascending=False)
        pct=gr.iloc[0]/gr.sum()*100
        obs.append(ins_html(f"🌍 <b>{gr.index[0]}</b> drives <b>{pct:.1f}%</b> of revenue ({fc(gr.iloc[0])}).", "blue"))
        if pct>75: recs.append(ins_html(f"⚠️ Over 75% revenue from one market. Consider diversifying into <b>{gr.index[1] if len(gr)>1 else 'other markets'}</b>.","amber"))

    prod_col_x=col_map.get("product") or col_map.get("sub_cat")
    if prod_col_x and prod_col_x in df.columns and rev_col:
        tp=df.groupby(prod_col_x)[rev_col].sum().sort_values(ascending=False)
        s5=tp.head(5).sum()/tp.sum()*100
        obs.append(ins_html(f"🏆 Top 5 products account for <b>{s5:.1f}%</b> of revenue — led by <i>{tp.index[0]}</i>.","blue"))
        if s5>60: recs.append(ins_html("📦 High product concentration. Expand bestsellers, bundle slow-movers.","amber"))

    if cid_col and cid_col in df.columns and rev_col:
        cr=df.groupby(cid_col)[rev_col].sum()
        t10=cr.nlargest(10).sum()/cr.sum()*100
        obs.append(ins_html(f"👥 Top 10 customers generate <b>{t10:.1f}%</b> of revenue.","blue"))
        if t10>40: recs.append(ins_html("🤝 High customer concentration. Develop loyalty programme.","amber"))

    if has_profit and pft_col in df.columns:
        loss=df[df[pft_col]<0]
        if len(loss):
            obs.append(ins_html(f"⚠️ <b>{len(loss):,} loss-making orders</b> = {fc(abs(loss[pft_col].sum()))} total loss ({len(loss)/len(df)*100:.1f}% of orders).","red"))
            recs.append(ins_html("🔴 Enforce 20% maximum discount policy. Discounts above 20% consistently produce negative margins.","red"))

    fc_r2=ml_revenue_forecast(df,col_map)
    if fc_r2 and "future_rev" in fc_r2 and rev_col:
        avg_hist=df.groupby("_month")[rev_col].sum().mean()
        for period,rev in zip(fc_r2["future_months"],fc_r2["future_rev"]):
            diff=(rev-avg_hist)/avg_hist*100; c_="green" if diff>=0 else "amber"
            obs.append(ins_html(f"🔮 <b>Forecast {period}:</b> {fc(rev)} ({'▲' if diff>=0 else '▼'} {abs(diff):.1f}% vs avg).",c_))

    recs+=[
        ins_html("📣 Capitalise on peak months with targeted promotions.","green"),
        ins_html("📦 Quarterly ABC inventory review — keep top-10 SKUs in stock.","green"),
        ins_html("🔄 RFM-triggered email campaigns to win back 'At Risk' customers.","green"),
        ins_html("📍 Investigate underperforming regions: logistics, pricing, or demand generation.","green"),
    ]

    st.markdown("#### 🔍 Key Observations")
    for h in obs: st.markdown(h,unsafe_allow_html=True)
    st.markdown("#### 🚀 Actionable Recommendations")
    for h in recs: st.markdown(h,unsafe_allow_html=True)
    st.markdown("---")
    buf=io.StringIO(); df.to_csv(buf,index=False)
    st.download_button("⬇️ Download Cleaned Dataset",data=buf.getvalue(),
                       file_name="cleaned_sales.csv",mime="text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 7 — Raw Data
# ══════════════════════════════════════════════════════════════════════════════
with tab_data_tab:
    st.markdown('<div class="sec-title">Dataset Preview</div>', unsafe_allow_html=True)
    st.caption(f"{len(df):,} rows · {len(df.columns)} columns · {n_mapped} roles mapped")
    fc2=st.selectbox("Filter by column",["(none)"]+list(df.select_dtypes("object").columns),key="raw_f")
    if fc2!="(none)":
        sv=st.multiselect(f"Select {fc2} values",sorted(df[fc2].dropna().unique()),default=[])
        vdf=df[df[fc2].isin(sv)] if sv else df
    else:
        vdf=df
    st.dataframe(vdf.head(1000),use_container_width=True)
    st.caption(f"Showing {min(1000,len(vdf)):,} of {len(vdf):,} rows")