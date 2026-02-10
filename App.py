# app.py
# app.py
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="🚢 Titanic Explorer",
                   page_icon="🌊",
                   layout="wide")

# ---------- Data loading ----------
@st.cache_data
def load_data():
    return sns.load_dataset("titanic")

df = load_data()

# ---------- Sidebar (left) ----------
st.sidebar.markdown(
    "<h1 style='color:#0b6b6b; margin-bottom:0.2rem;'>🚢 Titanic Explorer</h1>"
    "<p style='color:gray; margin-top:0;'>Interactive visual analysis of the Titanic dataset</p>"
    "<hr/>",
    unsafe_allow_html=True
)

st.sidebar.markdown("### 🔎 Controls")
show_raw = st.sidebar.checkbox("Show raw data", value=False)

# Filters
st.sidebar.markdown("### 🧭 Filters")
sex_filter = st.sidebar.multiselect("Sex", options=sorted(df['sex'].dropna().unique()), default=sorted(df['sex'].dropna().unique()))
pclass_filter = st.sidebar.multiselect("Passenger Class", options=sorted(df['pclass'].dropna().unique()), default=sorted(df['pclass'].dropna().unique()))
survived_filter = st.sidebar.selectbox("Show survivors:", options=["All", "Survived only", "Did not survive"], index=0)
age_min, age_max = int(df['age'].dropna().min()), int(df['age'].dropna().max())
age_range = st.sidebar.slider("Age range", min_value=age_min, max_value=age_max, value=(age_min, age_max))

# Small footer in sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("<small style='color:gray;'>Made with ❤️ • Streamlit • seaborn</small>", unsafe_allow_html=True)

# ---------- Apply filters ----------
df_filtered = df.copy()
df_filtered = df_filtered[df_filtered['sex'].isin(sex_filter)]
df_filtered = df_filtered[df_filtered['pclass'].isin(pclass_filter)]
df_filtered = df_filtered[df_filtered['age'].between(age_range[0], age_range[1], inclusive="both")]
if survived_filter == "Survived only":
    df_filtered = df_filtered[df_filtered['survived'] == 1]
elif survived_filter == "Did not survive":
    df_filtered = df_filtered[df_filtered['survived'] == 0]

# ---------- Top heading (center) ----------
st.markdown("<h2 style='color:darkblue;'>Titanic — Interactive Dashboard</h2>", unsafe_allow_html=True)
st.markdown("<p style='color:gray;'>Use the left panel to adjust filters. Center shows charts & table. Right side shows dataset summary.</p>", unsafe_allow_html=True)
st.markdown("---")

# ---------- Page layout: left spacer, center content, right info ----------
col_left, col_center, col_right = st.columns([1, 3, 1])

# Left column: decorative headings or quick links (kept minimal since we use the sidebar)
with col_left:
    st.markdown("<h3 style='color:#2a9d8f; margin-bottom:0.2rem;'>Explore</h3>", unsafe_allow_html=True)
    st.markdown("- Gender distribution\n- Survival by gender\n- Class breakdown\n- Age distribution", unsafe_allow_html=True)
    st.write("")  # spacing

# Center column: charts + raw data
with col_center:
    # Gender distribution
    st.markdown("<h3 style='color:teal;'>🧑‍🤝‍🧑 Gender Distribution</h3>", unsafe_allow_html=True)
    fig1, ax1 = plt.subplots(figsize=(6, 3))
    sns.countplot(data=df_filtered, x="sex", palette="pastel", ax=ax1)
    ax1.set_title("")
    st.pyplot(fig1, clear_figure=True)

    # Survival by gender
    st.markdown("<h3 style='color:tomato;'>💀 Survival by Gender</h3>", unsafe_allow_html=True)
    fig2, ax2 = plt.subplots(figsize=(6, 3))
    sns.countplot(data=df_filtered, x="sex", hue="survived", palette="Set2", ax=ax2)
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0)
    ax2.legend(title="Survived", labels=["No", "Yes"])
    st.pyplot(fig2, clear_figure=True)

    # Class distribution
    st.markdown("<h3 style='color:green;'>🎟 Passenger Class Distribution</h3>", unsafe_allow_html=True)
    fig3, ax3 = plt.subplots(figsize=(6, 3))
    sns.countplot(data=df_filtered, x="pclass", palette="cool", ax=ax3)
    ax3.set_xlabel("Passenger Class")
    st.pyplot(fig3, clear_figure=True)

    # Age distribution
    st.markdown("<h3 style='color:purple;'>📊 Age Distribution</h3>", unsafe_allow_html=True)
    fig4, ax4 = plt.subplots(figsize=(6, 3))
    sns.histplot(data=df_filtered, x="age", kde=True, ax=ax4)
    st.pyplot(fig4, clear_figure=True)

    # Correlation heatmap
    st.markdown("<h3 style='color:orange;'>📈 Correlation Heatmap</h3>", unsafe_allow_html=True)
    fig5, ax5 = plt.subplots(figsize=(6, 4))
    corr = df_filtered.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, cmap="YlGnBu", ax=ax5)
    st.pyplot(fig5, clear_figure=True)

    st.markdown("---")

    if show_raw:
        st.subheader("🔍 Raw (filtered) data")
        st.dataframe(df_filtered.reset_index(drop=True))

# Right column: dataset info / metrics
with col_right:
    st.markdown("<h3 style='color:#264653;'>📋 Dataset Summary</h3>", unsafe_allow_html=True)

    total = len(df_filtered)
    survivors = int(df_filtered['survived'].sum()) if 'survived' in df_filtered else 0
    survival_rate = (survivors / total * 100) if total > 0 else 0
    avg_age = df_filtered['age'].mean()
    male_count = int((df_filtered['sex'] == 'male').sum())
    female_count = int((df_filtered['sex'] == 'female').sum())

    st.metric("Total passengers (filtered)", total)
    st.metric("Survivors (filtered)", survivors, delta=f"{survival_rate:.1f}% survival")
    if pd.notna(avg_age):
        st.metric("Average age", f"{avg_age:.1f} years")
    else:
        st.info("Average age: N/A (missing values)")

    st.markdown("### Gender counts")
    st.write(f"- Male: **{male_count}**\n- Female: **{female_count}**")

    st.markdown("### Class counts")
    class_counts = df_filtered['pclass'].value_counts().sort_index()
    for cls, cnt in class_counts.items():
        st.write(f"- Class {int(cls)}: **{int(cnt)}** passengers")

    st.markdown("---")
    st.markdown("<small style='color:gray;'>Tip: use the left panel to quickly filter the dataset.</small>", unsafe_allow_html=True)

