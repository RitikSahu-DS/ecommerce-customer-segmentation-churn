from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="E-Commerce Customer Segmentation & Churn Radar",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "customer_predictions.csv"
KMEANS_PATH = BASE_DIR / "models" / "kmeans_pipeline.joblib"
CHURN_MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"

RISK_COLORS = {
    "Low Risk": "#16a34a",
    "Medium Risk": "#f59e0b",
    "High Risk": "#dc2626",
}

PERSONA_COLORS = {
    "Champions": "#2563eb",
    "Loyal Regulars": "#0891b2",
    "Recent / Promising": "#f59e0b",
    "Hibernating / At-Risk": "#ef4444",
}


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Expected_Revenue_At_Risk"] = (df["Monetary"] * df["Churn_Probability"]).round(2)
    return df


@st.cache_resource
def load_models(kmeans_path: Path, churn_path: Path):
    kmeans_pipe = joblib.load(kmeans_path)
    churn_pipe = joblib.load(churn_path)
    return kmeans_pipe, churn_pipe


def assign_action(persona: str, churn_prob: float) -> tuple[str, str]:
    if churn_prob >= 0.65:
        tier = "High Risk"
    elif churn_prob >= 0.40:
        tier = "Medium Risk"
    else:
        tier = "Low Risk"

    if persona == "Champions" and churn_prob >= 0.50:
        action = "VIP Rescue: Personal account outreach + exclusive early access"
    elif churn_prob >= 0.65:
        action = "High Risk: Send 15-20% win-back voucher + reminder email"
    elif churn_prob >= 0.40:
        action = "Medium Risk: Recommend frequently bundled SKUs + free shipping"
    else:
        action = "Low Risk / Active: Upsell new arrivals & loyalty rewards"
    return tier, action


# Guard check for files
missing = [p.name for p in [DATA_PATH, KMEANS_PATH, CHURN_MODEL_PATH] if not p.exists()]
if missing:
    st.error(f"Missing required files: {', '.join(missing)}. Check your project folder structure.")
    st.stop()

df = load_data(DATA_PATH)
kmeans_pipe, churn_pipe = load_models(KMEANS_PATH, CHURN_MODEL_PATH)
cluster_to_persona = df.drop_duplicates("Cluster").set_index("Cluster")["Persona"].to_dict()

# Header
st.title("E-Commerce Customer Segmentation & Churn Radar")
st.caption(
    "End-to-end RFM K-Means Segmentation (K=4, Silhouette=0.3774) & Leak-Free Tuned XGBoost Churn Prediction (ROC-AUC=0.7223)"
)

tab1, tab2, tab3 = st.tabs([
    "📈 Executive Overview",
    "🎯 CRM Retention Action List",
    "🔮 Live Customer Predictor",
])

# ==================== TAB 1: EXECUTIVE OVERVIEW ====================
with tab1:
    total_customers = len(df)
    total_revenue = df["Monetary"].sum()
    weighted_risk_rev = df["Expected_Revenue_At_Risk"].sum()
    high_risk_count = (df["Risk_Tier"] == "High Risk").sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Scored Customers", f"{total_customers:,}")
    c2.metric("Historical Revenue (Obs)", f"£{total_revenue:,.0f}")
    c3.metric("Weighted Revenue at Risk", f"£{weighted_risk_rev:,.0f}", f"{weighted_risk_rev / total_revenue:.1%} of rev")
    c4.metric("High-Risk Accounts", f"{high_risk_count:,}", f"{high_risk_count / total_customers:.1%} of base")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Customer Segments (2D PCA Projection)")
        fig_pca = px.scatter(
            df,
            x="PCA1",
            y="PCA2",
            color="Persona",
            color_discrete_map=PERSONA_COLORS,
            hover_data=["CustomerID", "Recency", "Frequency", "Monetary", "Churn_Probability", "Risk_Tier"],
            opacity=0.72,
            height=430,
        )
        fig_pca.update_layout(legend_title_text="Persona", margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_pca, use_container_width=True)

    with col_right:
        st.subheader("Expected Revenue at Risk by Persona & Risk Tier")
        rev_summary = (
            df.groupby(["Persona", "Risk_Tier"], as_index=False)["Expected_Revenue_At_Risk"]
            .sum()
            .sort_values("Expected_Revenue_At_Risk", ascending=False)
        )
        fig_bar = px.bar(
            rev_summary,
            x="Persona",
            y="Expected_Revenue_At_Risk",
            color="Risk_Tier",
            color_discrete_map=RISK_COLORS,
            barmode="stack",
            labels={"Expected_Revenue_At_Risk": "Expected Revenue at Risk (£)"},
            height=430,
        )
        fig_bar.update_layout(legend_title_text="Risk Tier", margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Segment Performance Summary")
    seg_table = (
        df.groupby("Persona", as_index=False)
        .agg(
            Customers=("CustomerID", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Spend=("Monetary", "mean"),
            Total_Revenue=("Monetary", "sum"),
            Avg_Churn_Prob=("Churn_Probability", "mean"),
            Revenue_At_Risk=("Expected_Revenue_At_Risk", "sum"),
        )
        .sort_values("Total_Revenue", ascending=False)
    )
    st.dataframe(
        seg_table.style.format({
            "Avg_Recency": "{:.1f} d",
            "Avg_Frequency": "{:.2f}",
            "Avg_Spend": "£{:,.2f}",
            "Total_Revenue": "£{:,.2f}",
            "Avg_Churn_Prob": "{:.1%}",
            "Revenue_At_Risk": "£{:,.2f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

# ==================== TAB 2: CRM ACTION LIST ====================
with tab2:
    st.subheader("Filterable Retention Target List")

    vip_preset = st.checkbox(
        "Quick Filter: Priority VIP Rescue (High-Risk Loyal Regulars + Medium-Risk Champions — 30 High-ROI Accounts)",
        value=False,
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        selected_personas = st.multiselect(
            "Persona",
            options=sorted(df["Persona"].unique()),
            default=sorted(df["Persona"].unique()),
            disabled=vip_preset,
        )
    with f2:
        selected_tiers = st.multiselect(
            "Risk Tier",
            options=["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk", "Medium Risk"],
            disabled=vip_preset,
        )
    with f3:
        min_spend = st.slider(
            "Minimum Historical Spend (£)",
            min_value=0,
            max_value=int(df["Monetary"].quantile(0.95)),
            value=0,
            step=100,
            disabled=vip_preset,
        )

    if vip_preset:
        filtered = df[
            ((df["Persona"] == "Loyal Regulars") & (df["Risk_Tier"] == "High Risk"))
            | ((df["Persona"] == "Champions") & (df["Risk_Tier"] == "Medium Risk"))
        ].copy()
    else:
        filtered = df[
            (df["Persona"].isin(selected_personas))
            & (df["Risk_Tier"].isin(selected_tiers))
            & (df["Monetary"] >= min_spend)
        ].copy()

    filtered = filtered.sort_values("Expected_Revenue_At_Risk", ascending=False)

    m1, m2, m3 = st.columns(3)
    m1.metric("Filtered Customers", f"{len(filtered):,}")
    m2.metric("Filtered Historical Spend", f"£{filtered['Monetary'].sum():,.2f}")
    m3.metric("Filtered Expected Revenue at Risk", f"£{filtered['Expected_Revenue_At_Risk'].sum():,.2f}")

    display_cols = [
        "CustomerID", "Persona", "Risk_Tier", "Churn_Probability",
        "Monetary", "Expected_Revenue_At_Risk", "Recency", "Frequency",
        "CancelCount", "Recommended_Action"
    ]
    st.dataframe(
        filtered[display_cols].style.format({
            "Churn_Probability": "{:.1%}",
            "Monetary": "£{:,.2f}",
            "Expected_Revenue_At_Risk": "£{:,.2f}",
        }),
        use_container_width=True,
        hide_index=True,
        height=420,
    )

    st.download_button(
        label="⬇️ Download Filtered CRM List (CSV)",
        data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
        file_name="retention_target_list.csv",
        mime="text/csv",
    )

# ==================== TAB 3: LIVE PREDICTOR ====================
with tab3:
    st.subheader("Predict Segment & 90-Day Churn Risk for Any Customer")
    st.write("Adjust customer RFM and purchasing metrics below to run both trained pipelines live.")

    with st.form("live_predict_form"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            recency = st.number_input("Recency (days since last order)", min_value=0, max_value=365, value=45)
            frequency = st.number_input("Frequency (total orders)", min_value=1, max_value=200, value=3)
            monetary = st.number_input("Monetary (total spend £)", min_value=1.0, max_value=100000.0, value=950.0, step=50.0)
        with col_b:
            total_items = st.number_input("Total Items Purchased", min_value=1, max_value=50000, value=450)
            unique_products = st.number_input("Unique Products (SKUs)", min_value=1, max_value=2000, value=35)
        with col_c:
            cancel_count = st.number_input("Cancelled Orders", min_value=0, max_value=50, value=0)
            is_uk = st.selectbox("Primary Region", options=[1, 0], format_func=lambda x: "United Kingdom (1)" if x == 1 else "International (0)")

        submitted = st.form_submit_button("Run Live Prediction", type="primary")

    if submitted:
        rfm_input = pd.DataFrame([{
            "Recency": recency,
            "Frequency": frequency,
            "Monetary": monetary,
        }])
        cluster_id = int(kmeans_pipe.predict(rfm_input)[0])
        persona = cluster_to_persona.get(cluster_id, f"Cluster {cluster_id}")

        avg_order_value = monetary / frequency
        churn_input = pd.DataFrame([{
            "Recency": recency,
            "Frequency": frequency,
            "Monetary": monetary,
            "TotalItems": total_items,
            "UniqueProducts": unique_products,
            "AvgOrderValue": avg_order_value,
            "CancelCount": cancel_count,
            "Is_UK": is_uk,
            "Cluster": cluster_id,
        }])

        churn_prob = float(churn_pipe.predict_proba(churn_input)[0, 1])
        risk_tier, rec_action = assign_action(persona, churn_prob)

        st.divider()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Assigned Persona", persona)
        r2.metric("90-Day Churn Probability", f"{churn_prob:.1%}")
        r3.metric("Risk Tier", risk_tier)
        r4.metric("Avg Order Value", f"£{avg_order_value:,.2f}")

        st.progress(min(max(churn_prob, 0.0), 1.0))

        if risk_tier == "High Risk":
            st.error(f"**Recommended Action:** {rec_action}")
        elif risk_tier == "Medium Risk":
            st.warning(f"**Recommended Action:** {rec_action}")
        else:
            st.success(f"**Recommended Action:** {rec_action}")
