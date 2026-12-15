import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.sparse import load_npz

# ============================================================
# MARKETMOCHI — Smart Retail Intelligence
# Uses exported project results; does not refit models.
# ============================================================
st.set_page_config(
    page_title="MarketMochi | Retail Intelligence",
    page_icon="🍡",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
DATA_CANDIDATES = [ROOT / "MarketMochi_Export", ROOT / "data" / "MarketMochi_Export", ROOT / "data"]
DATA_DIR = next((p for p in DATA_CANDIDATES if (p / "cleaned_data.csv").exists()), DATA_CANDIDATES[0])

PALETTE = ["#F5B8C8", "#C8B6E2", "#FFD6B0", "#BDE5D2", "#A9C8E8", "#E8C6D8"]
CLUSTER_NAMES = {
    0: "Inactive / Low-Value",
    1: "High-Value / Active",
    2: "Moderate / Occasional",
}
CLUSTER_DESC = {
    0: "Pelanggan dengan recency relatif tinggi, frekuensi dan nilai belanja relatif rendah.",
    1: "Pelanggan paling aktif dengan frekuensi dan nilai belanja rata-rata tertinggi.",
    2: "Pelanggan dengan aktivitas dan nilai belanja menengah.",
}
CLUSTER_IDEAS = {
    0: "Pertimbangkan kampanye reaktivasi, pengingat produk, atau penawaran yang relevan. Ini merupakan ide berdasarkan profil RFM, bukan hasil eksperimen pemasaran.",
    1: "Pertimbangkan program loyalitas, early access, atau rekomendasi pelengkap untuk mempertahankan pelanggan bernilai tinggi.",
    2: "Pertimbangkan cross-selling dan rekomendasi produk terkait untuk mendorong pembelian berulang.",
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Nunito:wght@500;600;700;800;900&display=swap');
:root { --ink:#493D43; --pink:#F5B8C8; --lav:#C8B6E2; --cream:#FFF9F4; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
.stApp { background:linear-gradient(145deg,#FFF9F4 0%,#FFF5F7 55%,#F8F4FF 100%); }
.block-container { padding-top:1.6rem; padding-bottom:2.5rem; max-width:1500px; }
h1,h2,h3 { font-family:'Nunito',sans-serif!important; color:#493D43!important; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#FCE8EE,#F1EAFB 70%,#FFF4E9); border-right:1px solid #F1DDE4; }
[data-testid="stSidebar"] * { color:#493D43; }
div[data-testid="stMetric"] { background:#FFFFFF; border:1px solid #F2E4E7; padding:16px 18px; border-radius:18px; box-shadow:0 5px 18px #493d430c; }
div[data-testid="stMetricLabel"] { color:#887781; font-weight:700; }
div[data-testid="stMetricValue"] { color:#493D43; font-family:'Nunito',sans-serif; }
.stButton>button, .stDownloadButton>button { border:0; border-radius:13px; background:linear-gradient(100deg,#F5B8C8,#D7C5EB); color:#493D43; font-weight:800; padding:.55rem 1rem; }
.stButton>button:hover, .stDownloadButton>button:hover { border:0; filter:brightness(.98); box-shadow:0 5px 15px #c8b6e255; }
div[data-testid="stDataFrame"] { border:1px solid #F0E1E7; border-radius:14px; overflow:hidden; }
.mm-hero { background:linear-gradient(110deg,#FBE0E8,#E9E0F7 65%,#FFE9D8); padding:26px 30px; border-radius:24px; border:1px solid #F0DDE5; margin-bottom:18px; }
.mm-eyebrow { letter-spacing:.12em; text-transform:uppercase; font-size:11px; font-weight:900; color:#967A8A; }
.mm-title { font-family:'Nunito',sans-serif; font-size:34px; line-height:1.12; font-weight:900; margin:7px 0; color:#493D43; }
.mm-sub { color:#705F69; font-size:14px; }
.mm-card { background:white; border:1px solid #F1E3E8; border-radius:18px; padding:18px; box-shadow:0 5px 18px #493d4308; height:100%; }
.mm-card h4 { font-family:'Nunito',sans-serif; margin:0 0 7px 0; color:#493D43; }
.mm-muted { color:#8A7881; font-size:13px; }
.mm-pill { display:inline-block; padding:5px 10px; border-radius:30px; background:#FCE8EE; font-size:12px; font-weight:800; color:#805D6D; }
hr { border-color:#F0E2E8!important; }
</style>
""", unsafe_allow_html=True)

def file_path(name):
    return DATA_DIR / name

@st.cache_data(show_spinner=False)
def load_csv(name):
    p = file_path(name)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)

@st.cache_data(show_spinner=False)
def load_json(name):
    p = file_path(name)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))

@st.cache_resource(show_spinner="Memuat matriks kemiripan...")
def load_sparse(name):
    p = file_path(name)
    return load_npz(p) if p.exists() else None

def money(x):
    return f"{x:,.2f}"

def hero(kicker, title, subtitle):
    st.markdown(f"""<div class="mm-hero"><div class="mm-eyebrow">{kicker}</div>
    <div class="mm-title">{title}</div><div class="mm-sub">{subtitle}</div></div>""", unsafe_allow_html=True)

def section_title(title, note=None):
    st.markdown(f"### {title}")
    if note:
        st.caption(note)

def missing_notice(names):
    absent = [n for n in names if not file_path(n).exists()]
    if absent:
        st.warning("Beberapa file pendukung belum ditemukan: " + ", ".join(absent))
        return True
    return False

# Load exported sources
meta = load_json("metadata.json")
clean = load_csv("cleaned_data.csv")
segments = load_csv("customer_segments.csv")
profiles = load_csv("cluster_profile.csv")
rules_global = load_csv("association_rules_global_customer.csv")
rules_cluster = load_csv("association_rules_per_cluster.csv")
evaluation = load_csv("model_evaluation_testing.csv")
hybrid_eval = load_csv("hybrid_comparison.csv")
wilcoxon = load_csv("wilcoxon_results.csv")
alpha_results = load_csv("alpha_validation_results.csv")
train = load_csv("transactions_train.csv")
index_data = load_json("item_cf_index.json")

# Sidebar
with st.sidebar:
    st.markdown("<div style='font-family:Nunito;font-size:27px;font-weight:900'>🍡 MarketMochi</div>", unsafe_allow_html=True)
    st.caption("SMART RETAIL INTELLIGENCE")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["🏠 Overview Dashboard", "👥 Customer Segmentation", "🛍️ Product Association",
         "🎀 Product Recommendation", "📊 Model Evaluation", "📁 Data Explorer", "ℹ️ About Project"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Your retail, a little smarter.**")
    st.caption("Data-driven insights from the group's Colab analysis.")
    if meta:
        st.caption(f"Products in clean data: {meta.get('unique_products_clean', '—'):,}")

if clean.empty:
    st.error(f"Data belum ditemukan. Pastikan folder MarketMochi_Export berada di {ROOT} atau data/MarketMochi_Export.")
    st.stop()

# Normalize data types
for col in ["Date"]:
    if col in clean.columns:
        clean[col] = pd.to_datetime(clean[col], errors="coerce")
for col in ["CustomerID", "Quantity", "Price"]:
    if col in clean.columns:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
if "BillNo" in clean.columns:
    clean["BillNo"] = clean["BillNo"].astype(str)
clean["Revenue"] = clean["Quantity"] * clean["Price"] if {"Quantity","Price"}.issubset(clean.columns) else np.nan

if page == "🏠 Overview Dashboard":
    hero("MARKETMOCHI / OVERVIEW", "A little insight goes a long way ✨", "Ringkasan transaksi, pelanggan, produk, dan pola retail dari dataset hasil preprocessing.")
    total_tx = clean["BillNo"].nunique() if "BillNo" in clean else 0
    total_customers = clean["CustomerID"].nunique() if "CustomerID" in clean else 0
    total_products = clean["Itemname"].nunique() if "Itemname" in clean else 0
    revenue = clean["Revenue"].sum() if "Revenue" in clean else np.nan
    total_rules = len(rules_global) + len(rules_cluster)
    cols = st.columns(6)
    metrics = [
        ("Transactions", f"{total_tx:,}"), ("Customers", f"{total_customers:,}"),
        ("Products", f"{total_products:,}"), ("Revenue", f"{revenue:,.2f}"),
        ("Segments", str(segments["Cluster"].nunique() if not segments.empty else "—")),
        ("Association rules", f"{total_rules:,}"),
    ]
    for c,(label,value) in zip(cols,metrics):
        c.metric(label,value)
    st.markdown("")
    left,right=st.columns([1.5,1])
    with left:
        section_title("📈 Transaction & revenue trend")
        if clean["Date"].notna().any():
            trend=clean.dropna(subset=["Date"]).set_index("Date").resample("MS").agg(
                Transactions=("BillNo","nunique"), Revenue=("Revenue","sum")).reset_index()
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=trend["Date"],y=trend["Transactions"],name="Transactions",mode="lines+markers",line=dict(color=PALETTE[0],width=3),yaxis="y"))
            fig.add_trace(go.Scatter(x=trend["Date"],y=trend["Revenue"],name="Revenue",mode="lines",line=dict(color=PALETTE[1],width=3),yaxis="y2"))
            fig.update_layout(template="plotly_white",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="white",height=330,margin=dict(l=10,r=10,t=20,b=10),yaxis=dict(title="Transactions"),yaxis2=dict(title="Revenue",overlaying="y",side="right"),legend=dict(orientation="h",y=1.12))
            st.plotly_chart(fig,use_container_width=True)
        else:
            st.info("Kolom tanggal belum tersedia.")
    with right:
        section_title("👥 Customer segments")
        if not segments.empty:
            dist=segments["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Customers")
            dist["Segment"]=dist["Cluster"].map(lambda x: f"Cluster {x}")
            fig=px.pie(dist,names="Segment",values="Customers",hole=.62,color_discrete_sequence=PALETTE)
            fig.update_layout(template="plotly_white",height=330,margin=dict(l=5,r=5,t=15,b=5),legend_title="")
            st.plotly_chart(fig,use_container_width=True)
    section_title("🏆 Top 10 products by quantity")
    top=clean.groupby("Itemname",dropna=True)["Quantity"].sum().nlargest(10).sort_values()
    if not top.empty:
        fig=px.bar(x=top.values,y=top.index,orientation="h",labels={"x":"Quantity","y":"Product"},color=top.values,color_continuous_scale=["#F5B8C8","#C8B6E2"])
        fig.update_layout(template="plotly_white",height=390,showlegend=False,coloraxis_showscale=False,margin=dict(l=10,r=10,t=10,b=10))
        st.plotly_chart(fig,use_container_width=True)
    section_title("💡 Business insights")
    insight_cols=st.columns(3)
    if not profiles.empty:
        best=profiles.loc[profiles["Rata_Rata_Monetary"].idxmax()]
        insight_cols[0].markdown(f"""<div class="mm-card"><h4>💎 Highest-value segment</h4><div class="mm-title" style="font-size:23px">Cluster {int(best['Cluster'])}</div><div class="mm-muted">Average Monetary: {money(best['Rata_Rata_Monetary'])}</div></div>""",unsafe_allow_html=True)
    if not clean.empty:
        bestprod=clean.groupby("Itemname")["Quantity"].sum().idxmax()
        insight_cols[1].markdown(f"""<div class="mm-card"><h4>🎁 Most purchased product</h4><b>{bestprod}</b><div class="mm-muted">Based on total quantity in cleaned transactions.</div></div>""",unsafe_allow_html=True)
    if "Country" in clean:
        country=clean["Country"].value_counts().idxmax()
        insight_cols[2].markdown(f"""<div class="mm-card"><h4>🌍 Most active country</h4><b>{country}</b><div class="mm-muted">Based on transaction rows.</div></div>""",unsafe_allow_html=True)

elif page == "👥 Customer Segmentation":
    hero("CUSTOMER INTELLIGENCE", "Meet your customer groups 💗", "Segmentasi K-Means menggunakan fitur Recency, Frequency, dan Monetary.")
    if segments.empty:
        st.error("customer_segments.csv tidak ditemukan."); st.stop()
    st.caption(f"Jumlah cluster: {segments['Cluster'].nunique()} · Silhouette Score dari notebook: {meta.get('silhouette_score', 0.4155):.4f}")
    selected=st.multiselect("Filter cluster",sorted(segments["Cluster"].dropna().unique()),default=sorted(segments["Cluster"].dropna().unique()))
    view=segments[segments["Cluster"].isin(selected)].copy()
    c1,c2,c3=st.columns(3)
    c1.metric("Customers shown",f"{len(view):,}")
    c2.metric("Average frequency",f"{view['Frequency'].mean():.2f}")
    c3.metric("Average monetary",f"{view['Monetary'].mean():,.2f}")
    left,right=st.columns([1,1])
    with left:
        section_title("Cluster distribution")
        d=view["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Customers")
        d["Segment"]=d["Cluster"].map(lambda x:f"Cluster {x}")
        fig=px.pie(d,names="Segment",values="Customers",hole=.55,color_discrete_sequence=PALETTE)
        fig.update_layout(template="plotly_white",height=330)
        st.plotly_chart(fig,use_container_width=True)
    with right:
        section_title("RFM profile by cluster")
        if not profiles.empty:
            fig=go.Figure()
            for i,row in profiles.iterrows():
                fig.add_trace(go.Scatterpolar(r=[row["Rata_Rata_Recency"],row["Rata_Rata_Frequency"],row["Rata_Rata_Monetary"]],theta=["Recency","Frequency","Monetary"],fill="toself",name=f"Cluster {int(row['Cluster'])}",line=dict(color=PALETTE[int(row["Cluster"])%len(PALETTE)])))
            fig.update_layout(template="plotly_white",height=330,polar=dict(radialaxis=dict(visible=True)),margin=dict(l=35,r=35,t=20,b=20))
            st.plotly_chart(fig,use_container_width=True)
    section_title("Explore one customer")
    customer_options=sorted(view["CustomerID"].dropna().unique().tolist())
    cid=st.selectbox("Customer ID",customer_options,index=0 if customer_options else None)
    row=view[view["CustomerID"]==cid].iloc[0]
    a,b,c,d=st.columns(4)
    a.metric("Cluster",int(row["Cluster"]))
    b.metric("Recency",f"{row['Recency']} days")
    c.metric("Frequency",f"{row['Frequency']}")
    d.metric("Monetary",f"{row['Monetary']:,.2f}")
    cl=int(row["Cluster"])
    st.markdown(f"""<div class="mm-card"><h4>{CLUSTER_NAMES.get(cl,'Cluster')}</h4><p>{CLUSTER_DESC.get(cl,'')}</p><span class="mm-pill">Marketing idea</span><p class="mm-muted">{CLUSTER_IDEAS.get(cl,'')}</p></div>""",unsafe_allow_html=True)
    section_title("Customer list")
    st.dataframe(view.sort_values(["Cluster","Monetary"],ascending=[True,False]),use_container_width=True,height=350)

elif page == "🛍️ Product Association":
    hero("BASKET INTELLIGENCE", "Products that go together 🛍️", "Jelajahi aturan asosiasi Apriori berdasarkan transaksi global atau kelompok pelanggan.")
    source=st.radio("Rule scope",["Global","Cluster 0","Cluster 1","Cluster 2"],horizontal=True)
    if source=="Global":
        rules=rules_global.copy()
    else:
        cl=int(source.split()[-1])
        rules=rules_cluster[rules_cluster["Model"].astype(str)==f"Cluster {cl}"].copy() if not rules_cluster.empty else pd.DataFrame()
    if rules.empty:
        st.warning("Tidak ada aturan untuk pilihan ini pada file export."); st.stop()
    f1,f2,f3=st.columns(3)
    min_sup=f1.slider("Minimum support",0.0,float(max(rules["support"].max(),0.01)),0.0,0.001,format="%.3f")
    min_conf=f2.slider("Minimum confidence",0.0,1.0,0.0,0.01)
    min_lift=f3.slider("Minimum lift",0.0,float(max(rules["lift"].replace([np.inf,-np.inf],np.nan).max(),1)),0.0,0.5)
    query=st.text_input("Search product / rule")
    filtered=rules[(rules["support"]>=min_sup)&(rules["confidence"]>=min_conf)&(rules["lift"]>=min_lift)].copy()
    if query:
        filtered=filtered[filtered[["antecedents","consequents","Aturan"]].fillna("").astype(str).apply(lambda col:col.str.contains(query,case=False)).any(axis=1)]
    st.metric("Rules shown",f"{len(filtered):,}")
    section_title("Top association rules")
    st.dataframe(filtered.sort_values(["lift","confidence"],ascending=False),use_container_width=True,height=390)
    section_title("Rule strength overview")
    chart=filtered.replace([np.inf,-np.inf],np.nan).dropna(subset=["lift"]).nlargest(15,"lift")
    if not chart.empty:
        chart=chart.sort_values("lift")
        fig=px.bar(chart,x="lift",y="Aturan",orientation="h",color="confidence",color_continuous_scale=["#FFD6B0","#C8B6E2"],hover_data=["support","confidence"])
        fig.update_layout(template="plotly_white",height=max(350,22*len(chart)),margin=dict(l=10,r=10,t=10,b=10))
        st.plotly_chart(fig,use_container_width=True)
    section_title("Explore a product")
    products=sorted(set(rules["antecedents"].dropna().astype(str))|set(rules["consequents"].dropna().astype(str)))
    chosen=st.selectbox("Choose antecedent or consequent",products)
    related=rules[rules["antecedents"].astype(str).str.contains(chosen,regex=False)|rules["consequents"].astype(str).str.contains(chosen,regex=False)]
    st.dataframe(related.sort_values("lift",ascending=False),use_container_width=True)
    st.caption("Support = proporsi transaksi yang memuat kombinasi item; confidence = proporsi transaksi antecedent yang juga memuat consequent; lift > 1 menunjukkan asosiasi positif relatif terhadap independensi. Asosiasi bukan hubungan sebab-akibat.")

elif page == "🎀 Product Recommendation":
    hero("PERSONALIZED DISCOVERY", "A little something they may love 🎀", "Bandingkan rekomendasi General Hybrid dan Cluster-Based Hybrid untuk pelanggan yang dipilih.")
    required=["transactions_train.csv","item_cf_index.json","similarity_global.npz","similarity_cluster_0.npz","similarity_cluster_1.npz","similarity_cluster_2.npz"]
    if missing_notice(required):
        st.stop()
    customers= index_data.get("customers",[])
    products= index_data.get("products",[])
    customer_map={int(k):int(v) for k,v in index_data.get("customer_cluster_map",{}).items()}
    global_pos={int(c):i for i,c in enumerate(customers)}
    product_pos={p:i for i,p in enumerate(products)}
    cluster_pos={int(k):{int(c):int(v) for c,v in val.items()} for k,val in index_data.get("customer_index_per_cluster",{}).items()}
    sim_global=load_sparse("similarity_global.npz")
    sim_cluster={cl:load_sparse(f"similarity_cluster_{cl}.npz") for cl in [0,1,2]}
    train_local=train.copy()
    train_local["CustomerID"]=pd.to_numeric(train_local["CustomerID"],errors="coerce")
    train_local=train_local.dropna(subset=["CustomerID"])
    cid=st.selectbox("Choose Customer ID",customers,index=0,format_func=lambda x:f"{int(x)}")
    cid=int(cid)
    cluster=customer_map.get(cid)
    history=set(train_local.loc[train_local["CustomerID"]==cid,"Itemname"].dropna().astype(str))
    rfmrow=segments[segments["CustomerID"]==cid] if not segments.empty else pd.DataFrame()
    if not rfmrow.empty:
        rr=rfmrow.iloc[0]
        k1,k2,k3,k4=st.columns(4)
        k1.metric("Customer cluster",f"Cluster {int(rr['Cluster'])}")
        k2.metric("Recency",f"{rr['Recency']} days")
        k3.metric("Frequency",f"{rr['Frequency']}")
        k4.metric("Monetary",f"{rr['Monetary']:,.2f}")
    with st.expander("Previously purchased products",expanded=False):
        st.write(", ".join(sorted(history)) if history else "No training history available.")
    def cf_scores(customer, use_cluster):
        if customer not in global_pos: return {}
        if use_cluster:
            cl=customer_map.get(customer)
            if cl not in cluster_pos or customer not in cluster_pos[cl] or sim_cluster.get(cl) is None: return {}
            row_idx=cluster_pos[cl][customer]
            sim=sim_cluster[cl]
        else:
            row_idx=global_pos[customer]
            sim=sim_global
        row_matrix=load_sparse("customer_item_matrix_cluster_%s.npz"%cl) if use_cluster else load_sparse("customer_item_matrix.npz")
        if row_matrix is None: return {}
        score=np.asarray(row_matrix.getrow(row_idx).dot(sim).toarray()).ravel()
        return {products[i]:float(s) for i,s in enumerate(score) if s>0 and products[i] not in history}
    def parse_items(s):
        return set(str(s).split(" + ")) if pd.notna(s) and str(s).strip() else set()
    def apriori_scores(customer,use_cluster):
        rules=rules_cluster[rules_cluster["Model"]==f"Cluster {cluster}"].copy() if use_cluster else rules_global.copy()
        def extract(rule_df):
            cand={}
            for _,r in rule_df.iterrows():
                ant=parse_items(r["antecedents"]); cons=parse_items(r["consequents"])
                if ant.issubset(history):
                    for prod in cons-history:
                        cand[prod]=max(cand.get(prod,0),float(r["confidence"]))
            return cand
        cand=extract(rules)
        used_fallback=False
        if use_cluster and not cand:
            cand=extract(rules_global)
            used_fallback=bool(cand)
        return cand,used_fallback
    def norm(d):
        mx=max(d.values()) if d else 0
        return {k:v/mx for k,v in d.items()} if mx>0 else {}
    def hybrid(customer,use_cluster,alpha):
        cf=norm(cf_scores(customer,use_cluster))
        ap,fallback=apriori_scores(customer,use_cluster)
        ap=norm(ap)
        keys=set(cf)|set(ap)
        rows=[]
        for product in keys:
            score=alpha*cf.get(product,0)+(1-alpha)*ap.get(product,0)
            rows.append({"Product":product,"Hybrid Score":score,"CF Score":cf.get(product,0),"Apriori Score":ap.get(product,0),"Source":"CF + Apriori" if product in cf and product in ap else ("Item-CF" if product in cf else "Apriori")})
        out=pd.DataFrame(rows)
        if not out.empty: out=out.sort_values(["Hybrid Score","Product"],ascending=[False,True]).head(10).reset_index(drop=True)
        return out,fallback
    if st.button("✨ Generate recommendations",use_container_width=True):
        general,fb_g=hybrid(cid,False,0.3)
        cluster_rec,fb_c=hybrid(cid,True,0.5)
        st.session_state["mm_rec"]=(cid,general,cluster_rec,fb_c)
    if "mm_rec" in st.session_state and st.session_state["mm_rec"][0]==cid:
        _,general,cluster_rec,fb_c=st.session_state["mm_rec"]
        col1,col2=st.columns(2)
        with col1:
            st.markdown("#### 🌷 General Hybrid")
            st.caption("α = 0.3 · CF 30% + Apriori 70%")
            if general.empty: st.info("Tidak ada kandidat rekomendasi untuk pelanggan ini berdasarkan katalog training.")
            else:
                st.dataframe(general.style.format({"Hybrid Score":"{:.4f}","CF Score":"{:.4f}","Apriori Score":"{:.4f}"}),use_container_width=True,height=390)
                st.download_button("Download General CSV",general.to_csv(index=False).encode(),f"general_recommendation_{cid}.csv","text/csv")
        with col2:
            st.markdown("#### 💜 Cluster-Based Hybrid")
            st.caption("α = 0.5 · CF 50% + Apriori 50%")
            if fb_c: st.info("Aturan cluster tidak menghasilkan kandidat; sistem menggunakan aturan global sebagai fallback.")
            if cluster_rec.empty: st.info("Tidak ada kandidat rekomendasi untuk pelanggan ini berdasarkan katalog training.")
            else:
                st.dataframe(cluster_rec.style.format({"Hybrid Score":"{:.4f}","CF Score":"{:.4f}","Apriori Score":"{:.4f}"}),use_container_width=True,height=390)
                st.download_button("Download Cluster CSV",cluster_rec.to_csv(index=False).encode(),f"cluster_recommendation_{cid}.csv","text/csv")
        if not general.empty and not cluster_rec.empty:
            gset=set(general["Product"]); cset=set(cluster_rec["Product"])
            a,b,c=st.columns(3)
            a.metric("Shared products",len(gset&cset))
            b.metric("General only",len(gset-cset))
            c.metric("Cluster only",len(cset-gset))
            st.caption("Rekomendasi dihitung ulang menggunakan matriks interaksi, similarity, rules, dan bobot optimal dari hasil export. Produk yang pernah dibeli pada data training dikecualikan.")
    else:
        st.info("Pilih Customer ID lalu klik Generate recommendations untuk melihat Top 10 dari kedua pendekatan.")

elif page == "📊 Model Evaluation":
    hero("MODEL PERFORMANCE", "Which model brings the best mix? 📊", "Evaluasi testing untuk membandingkan pendekatan global dan berbasis cluster.")
    if evaluation.empty:
        st.error("model_evaluation_testing.csv tidak ditemukan."); st.stop()
    st.caption("Hasil berikut dibaca dari file evaluasi testing hasil notebook.")
    display=evaluation.copy()
    metric_cols=["Precision@K","Recall@K","F1@K","NDCG@K","Catalog_Coverage"]
    hybrids=display[display["Model"].isin(["General - Hybrid","Cluster-Based - Hybrid"])]
    c1,c2=st.columns(2)
    for col,model in [(c1,"General - Hybrid"),(c2,"Cluster-Based - Hybrid")]:
        row=hybrids[hybrids["Model"]==model]
        if not row.empty:
            r=row.iloc[0]
            col.markdown(f"""<div class="mm-card"><h4>{'🌷' if model.startswith('General') else '💜'} {model}</h4><div class="mm-muted">NDCG@10</div><div class="mm-title">{r['NDCG@K']:.4f}</div><div class="mm-muted">Catalog Coverage: {r['Catalog_Coverage']:.4f}</div></div>""",unsafe_allow_html=True)
    section_title("All model results")
    st.dataframe(display,use_container_width=True)
    metric=st.selectbox("Choose metric",metric_cols,index=3)
    fig=px.bar(display,x="Model",y=metric,color="Model",color_discrete_sequence=PALETTE,text_auto=".4f")
    fig.update_layout(template="plotly_white",height=390,showlegend=False,xaxis_tickangle=-20)
    st.plotly_chart(fig,use_container_width=True)
    section_title("Validation: alpha tuning")
    if not alpha_results.empty:
        scen=st.radio("Scenario",sorted(alpha_results["Skenario"].unique()),horizontal=True)
        av=alpha_results[alpha_results["Skenario"]==scen]
        fig=px.line(av,x="Alpha_CF",y="NDCG@K",markers=True,color_discrete_sequence=[PALETTE[1]])
        fig.update_layout(template="plotly_white",height=300,xaxis_title="Alpha (Item-CF weight)",yaxis_title="Validation NDCG@10")
        st.plotly_chart(fig,use_container_width=True)
    section_title("Wilcoxon signed-rank test")
    if not wilcoxon.empty:
        st.dataframe(wilcoxon,use_container_width=True)
        st.info("Pada α = 0,05, p-value NDCG@10 dan F1@10 lebih besar dari 0,05. Belum terdapat bukti yang cukup untuk menyatakan perbedaan performa yang signifikan; ini bukan bukti bahwa kedua model sepenuhnya setara.")
    st.markdown("""<div class="mm-card"><h4>💡 What does this mean?</h4><p>General Hybrid memiliki nilai Precision@10, Recall@10, F1@10, dan NDCG@10 yang lebih tinggi pada hasil testing. Cluster-Based Hybrid memiliki Catalog Coverage lebih tinggi, yang menunjukkan cakupan katalog rekomendasi lebih luas. Uji Wilcoxon belum menemukan bukti perbedaan signifikan pada NDCG@10 dan F1@10.</p></div>""",unsafe_allow_html=True)

elif page == "📁 Data Explorer":
    hero("DATA STUDIO", "Explore your retail data 📁", "Telusuri dataset bersih dengan filter, ringkasan, dan unduhan.")
    df=clean.copy()
    f1,f2,f3=st.columns(3)
    if "Country" in df:
        countries=sorted(df["Country"].dropna().unique())
        country=f1.selectbox("Country",["All"]+countries)
        if country!="All": df=df[df["Country"]==country]
    if "Itemname" in df:
        search=f2.text_input("Product contains")
        if search: df=df[df["Itemname"].astype(str).str.contains(search,case=False,na=False)]
    if "CustomerID" in df:
        cust=f3.text_input("Customer ID (optional)")
        if cust.strip():
            try: df=df[df["CustomerID"]==float(cust)]
            except ValueError: st.warning("Customer ID harus berupa angka.")
    if "Date" in df and df["Date"].notna().any():
        min_d,max_d=df["Date"].min().date(),df["Date"].max().date()
        dates=st.date_input("Transaction date range",(min_d,max_d),min_value=min_d,max_value=max_d)
        if isinstance(dates,tuple) and len(dates)==2:
            df=df[df["Date"].dt.date.between(dates[0],dates[1])]
    a,b,c=st.columns(3)
    a.metric("Rows shown",f"{len(df):,}")
    b.metric("Distinct invoices",f"{df['BillNo'].nunique():,}" if "BillNo" in df else "—")
    c.metric("Distinct products",f"{df['Itemname'].nunique():,}" if "Itemname" in df else "—")
    st.dataframe(df.head(2000),use_container_width=True,height=430)
    st.caption("Preview dibatasi 2.000 baris agar aplikasi tetap responsif. Unduhan mencakup seluruh baris hasil filter.")
    st.download_button("⬇️ Download filtered CSV",df.to_csv(index=False).encode("utf-8-sig"),"marketmochi_filtered_data.csv","text/csv")

else:
    hero("ABOUT MARKETMOCHI", "Retail intelligence, made lovely 🍡", "Understand Your Customers, Discover Their Preferences, Recommend Smarter.")
    st.markdown("""<div class="mm-card"><h4>Research title</h4><p>Integrasi Customer Segmentation dan Hybrid Recommendation System Menggunakan K-Means, Apriori, dan Item-Based Collaborative Filtering pada Data Transaksi Retail.</p><h4>Project objective</h4><p>Mengidentifikasi segmen pelanggan, menemukan asosiasi antarproduk, serta membandingkan rekomendasi global dan berbasis cluster.</p><h4>Methods</h4><p>1. K-Means menggunakan fitur RFM.<br>2. Apriori untuk association rule mining.<br>3. Item-Based Collaborative Filtering menggunakan cosine similarity.<br>4. Hybrid recommendation dengan bobot alpha hasil tuning validation.</p><h4>Main finding</h4><p>Cluster-Based Hybrid memiliki catalog coverage lebih tinggi, sedangkan General Hybrid unggul pada beberapa metrik kualitas rekomendasi. Uji Wilcoxon belum menunjukkan bukti perbedaan signifikan untuk NDCG@10 dan F1@10.</p></div>""",unsafe_allow_html=True)
    st.markdown("### Research pipeline")
    stages=["Clean transactions","RFM feature extraction","K-Means segmentation","Apriori association rules","Item-based collaborative filtering","Hybrid recommendation","Testing & Wilcoxon evaluation"]
    for i,s in enumerate(stages,1):
        st.markdown(f"<div class='mm-card' style='margin-bottom:8px'><b>{i:02d}</b>　{s}</div>",unsafe_allow_html=True)
    st.caption("Dashboard membaca hasil analisis dari folder MarketMochi_Export. Angka evaluasi dan parameter tidak dihitung ulang di aplikasi.")

st.markdown("---")
st.markdown("<div style='text-align:center;color:#9A8791;font-size:12px'>Made with 🍡 MarketMochi · Data-driven retail insights</div>",unsafe_allow_html=True)
