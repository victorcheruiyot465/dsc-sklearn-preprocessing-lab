from pathlib import Path
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Preprocessing Lab",page_icon="◇",layout="wide")
st.markdown("<style>.stApp{background:#10151d;color:#f2eee2}[data-testid=stSidebar]{background:#171d27}div[data-testid=stMetric]{background:#1b222d;padding:14px;border:1px solid #363c47;border-radius:10px}</style>",unsafe_allow_html=True)
st.title("Scikit-learn Preprocessing Lab")
st.caption("Explore missingness, numeric ranges, and category balance in the Ames housing data.")
path=Path("data/ames.csv")
if not path.exists(): st.error("Run from the repository root; expected data/ames.csv."); st.stop()
df=pd.read_csv(path)
a,b,c=st.columns(3)
a.metric("Homes",f"{len(df):,}");b.metric("Features",len(df.columns));c.metric("Missing values",f"{int(df.isna().sum().sum()):,}")
numeric=df.select_dtypes(include="number").columns.tolist()
target=st.sidebar.selectbox("Target column",df.columns,index=df.columns.get_loc("SalePrice") if "SalePrice" in df else len(df.columns)-1)
left,right=st.columns(2)
with left:
    st.subheader("Missingness by feature")
    st.bar_chart(df.isna().mean().sort_values(ascending=False).head(15))
with right:
    st.subheader("Numeric feature ranges")
    features=[x for x in numeric if x!=target]
    feature=st.selectbox("Feature",features,index=features.index("OverallQual") if "OverallQual" in features else 0)
    st.line_chart(df[feature].dropna().reset_index(drop=True).iloc[:5000])
categorical=df.select_dtypes(exclude="number").columns.tolist()
if categorical:
    col=st.selectbox("Category",categorical)
    st.subheader(f"Most common values: {col}")
    st.bar_chart(df[col].fillna("Missing").value_counts().head(15))
with st.expander("Preview records"):
    st.dataframe(df.head(100),use_container_width=True)
st.caption("Use the original lab notebook to apply encoders, imputers, and scaling. The dashboard is an exploratory companion.")
