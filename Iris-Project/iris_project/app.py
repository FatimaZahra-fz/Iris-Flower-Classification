"""Interactive Streamlit dashboard for Iris flower classification."""

import base64
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

from data import load_iris_data, split_dataset
from model import train_model


BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets"
FEATURE_LABELS = {
    "sepal length (cm)": "Sepal length",
    "sepal width (cm)": "Sepal width",
    "petal length (cm)": "Petal length",
    "petal width (cm)": "Petal width",
}
COLORS = {
    "setosa": "#5B8FF9",
    "versicolor": "#9B59D0",
    "virginica": "#34B779",
}
INPUTS = [
    ("sepal length (cm)", 5.1),
    ("sepal width (cm)", 3.5),
    ("petal length (cm)", 1.4),
    ("petal width (cm)", 0.2),
]

st.set_page_config(
    page_title="Iris Studio | Flower Classification",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_dataset():
    return load_iris_data()


@st.cache_resource
def get_model_bundle():
    frame, feature_names, target_names = get_dataset()
    x_train, x_test, y_train, y_test = split_dataset(frame, feature_names)
    evaluation = train_model(
        x_train, x_test, y_train, y_test, target_names
    )
    evaluation.update(
        {
            "x_train": x_train,
            "x_test": x_test,
            "y_train": y_train,
            "y_test": y_test,
            "feature_names": feature_names,
            "target_names": target_names,
        }
    )
    return evaluation


def iris_photo_data_uri() -> str:
    """Return the bundled iris photograph as an embeddable image."""
    content = (ASSET_DIR / "iris_banner.jpg").read_bytes()
    encoded = base64.b64encode(content).decode("ascii")
    return "data:image/jpeg;base64," + encoded


def sync_measurement(key: str, source: str) -> None:
    value = st.session_state[f"{key}_{source}"]
    st.session_state[f"{key}_{'number' if source == 'slider' else 'slider'}"] = value


def clear_prediction() -> None:
    for key, default in INPUTS:
        st.session_state[f"measurement_{key}_slider"] = default
        st.session_state[f"measurement_{key}_number"] = default
    st.session_state.pop("prediction_result", None)
    st.session_state.pop("prediction_inputs", None)


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
        :root { --ink:#191a38; --muted:#777b9a; --purple:#6746dc; --line:#e9e8f4; }
        html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
        .stApp { background:linear-gradient(135deg,#f8f9ff 0%,#fbfaff 55%,#f5f8ff 100%); }
        [data-testid="stHeader"] { background:rgba(248,249,255,.82); }
        [data-testid="stSidebar"] { background:linear-gradient(180deg,#21194e,#332078 72%,#40278d); }
        [data-testid="stSidebar"] * { color:#fff; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { padding:9px 12px; border-radius:12px; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#ffffff18; }
        [data-testid="stSidebar"] hr { border-color:#ffffff30; }
        h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:var(--ink); }
        .eyebrow { color:#7357dd; font-size:.75rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
        .hero { border:1px solid #e8e4fa; border-radius:22px; background:linear-gradient(112deg,#fff 0%,#f5f1ff 58%,#e9f4ff 100%); padding:25px 30px; box-shadow:0 12px 32px #3823800d; }
        .hero-title { font:800 clamp(1.7rem,3vw,2.55rem)/1.13 'Manrope',sans-serif; letter-spacing:-.04em; margin:5px 0 8px; color:#171735; }
        .hero-sub { color:#656987; font-size:1rem; margin:0; max-width:650px; line-height:1.55; }
        .hero-status { display:inline-flex; align-items:center; gap:7px; color:#16834d; background:#e9f8ef; border-radius:30px; padding:6px 12px; font-size:.78rem; font-weight:700; }
        .metric-card { display:flex; align-items:center; gap:13px; background:#fff; border:1px solid var(--line); border-radius:12px; padding:10px 13px; min-height:76px; box-shadow:0 5px 16px #26204f08; }
        .metric-copy { min-width:0; }
        .metric-label { color:var(--muted); font-size:.78rem; margin-top:1px; white-space:nowrap; }
        .metric-value { font:800 1.65rem 'Manrope',sans-serif; color:var(--ink); letter-spacing:-.03em; }
        .metric-icon { display:grid;place-items:center;flex:none;width:48px;height:48px;font-size:1.35rem;background:#f0edff;border-radius:13px; }
        .panel { background:#fff; border:1px solid var(--line); border-radius:18px; padding:20px; box-shadow:0 8px 24px #26204f08; }
        .panel-title { font:700 1rem 'Manrope',sans-serif; margin-bottom:2px; }
        .panel-caption { color:var(--muted); font-size:.82rem; margin:0 0 13px; }
        .result-card { border:1px solid #ddd6ff; border-radius:20px; background:linear-gradient(130deg,#f4f0ff,#eef7ff); padding:22px; }
        .result-label { color:#6f7290; font-size:.85rem; }
        .result-name { font:800 1.65rem 'Manrope',sans-serif; color:#32216e; margin:3px 0 4px; }
        .small-note { color:#777b9a; font-size:.8rem; }
        div.stButton > button { border-radius:12px; font-weight:700; padding:.58rem 1rem; }
        div.stButton > button[kind="primary"] { background:linear-gradient(100deg,#6746dc,#835be9); border:0; }
        div[data-testid="stPlotlyChart"] { border-radius:12px; }
        .section-heading { margin:2px 0 3px; }
        .stProgress > div > div { background:linear-gradient(90deg,#6544dc,#43a5ee); }
        .target-hero {position:relative;overflow:hidden;min-height:164px;border:1px solid #e7e2fb;border-radius:12px;background-size:cover;background-position:center right;padding:18px 24px;box-shadow:0 8px 22px #3823800d;}
        .target-hero-copy {max-width:61%;position:relative;z-index:1}.target-hero .hero-title {font-size:clamp(1.55rem,2.6vw,2.25rem);margin:3px 0 6px}
        .target-hero .hero-sub {font-size:.88rem;line-height:1.4}
        .target-ready {position:absolute;right:10px;top:8px;background:#e9f8ef;color:#16834d;padding:5px 11px;border-radius:24px;font-weight:700;font-size:.72rem}
        .purple-panel {background:white;border:1px solid #ded8f9;border-radius:11px;overflow:hidden;box-shadow:0 5px 20px #26204f09;height:100%;}
        .purple-panel-head {background:linear-gradient(100deg,#442b91,#362475);color:white;padding:8px 12px;font-weight:700;font-size:.86rem;border-radius:8px}
        .panel-inner {padding:9px 10px}.clean-note {background:#eee7ff;border:1px solid #ddd0ff;border-radius:10px;padding:9px;color:#403087;font-size:.77rem;font-weight:600}
        .quick-result {display:flex;align-items:center;gap:8px;background:linear-gradient(135deg,#f2eaff,#eef7ff);border:1px solid #e0d5ff;border-radius:13px;padding:9px;text-align:left;min-height:176px}
        .quick-result img {width:48%;height:155px;object-fit:cover;object-position:83% center;border-radius:9px}
        .quick-result-copy {min-width:0;flex:1}
        .quick-result h2 {color:#2e6b35;font-size:1.12rem;margin:0 0 5px}
        [data-testid="stSidebar"] {width:184px !important;min-width:184px !important}
        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding:1rem .55rem}
        .sidebar-flower {width:100%;height:205px;object-fit:cover;object-position:84% center;border-radius:12px}
        .block-container {max-width:100%;padding-top:1rem;padding-bottom:.8rem;padding-left:1rem;padding-right:1rem}
        @media (max-width: 700px) { .hero { padding:20px; } .metric-card { min-height:68px; padding:9px; }.metric-icon{width:40px;height:40px}.target-hero-copy{max-width:100%}.target-hero{background-position:center;}.quick-result img{height:130px}}

        </style>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title: str, subtitle: str) -> None:
    st.markdown(f'<h2 class="section-heading">{title}</h2>', unsafe_allow_html=True)
    st.markdown(f'<p class="panel-caption">{subtitle}</p>', unsafe_allow_html=True)


def metric_card(icon: str, value: str, label: str) -> None:
    st.markdown(
        f'<div class="metric-card"><span class="metric-icon">{icon}</span>'
        f'<div class="metric-copy"><div class="metric-value">{value}</div>'
        f'<div class="metric-label">{label}</div></div></div>',
        unsafe_allow_html=True,
    )


def chart_layout(fig, height: int = 320):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=30, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#595d7a", size=12),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    fig.update_xaxes(showgrid=False, linecolor="#e8e8f1")
    fig.update_yaxes(gridcolor="#efeff6", zeroline=False)
    return fig


def render_dashboard(frame: pd.DataFrame, bundle: Dict) -> None:
    photo_uri = iris_photo_data_uri()
    hero = f'<div class="target-hero" style="background-image:url({photo_uri})"><div class="target-hero-copy"><div class="hero-title">Iris Flower Classification<br><span style="color:#6041ca">using Random Forest</span></div><p class="hero-sub">An intelligent Machine Learning application to classify Iris flowers based on sepal and petal measurements.</p></div><div class="target-ready">● Ready</div></div>'
    st.markdown(hero, unsafe_allow_html=True)
    st.write("")
    cards = st.columns(4, gap="small")
    metrics = [("▤", f"{len(frame):,}", "Total Samples"), ("✿", str(frame["species"].nunique()), "Species"), ("▥", str(len(bundle["feature_names"])), "Features"), ("◎", f'{bundle["accuracy"]:.2%}', "Model Accuracy")]
    for column, metric in zip(cards, metrics):
        with column: metric_card(*metric)
    st.write("")
    left, middle, right = st.columns([1.02, 1.05, 1.55], gap="small")
    with left:
        st.markdown('<div class="purple-panel"><div class="purple-panel-head">▤ &nbsp; Dataset Overview</div><div class="panel-inner">', unsafe_allow_html=True)
        overview = pd.DataFrame({"Field": ["Dataset Shape", "Features", "Target Classes", "Missing Values"], "Value": [str(frame.shape), "Sepal Length, Sepal Width, Petal Length, Petal Width", "Iris Setosa, Iris Versicolor, Iris Virginica", str(int(frame.isna().sum().sum()))]})
        st.dataframe(overview, hide_index=True, width="stretch", height=190)
        st.markdown('<div class="clean-note">✓ &nbsp; Dataset is clean and ready for analysis!</div></div></div>', unsafe_allow_html=True)
    with middle:
        st.markdown('<div class="purple-panel"><div class="purple-panel-head">▮ &nbsp; Species Distribution</div><div class="panel-inner">', unsafe_allow_html=True)
        counts = frame["species"].value_counts().rename_axis("species").reset_index(name="samples")
        fig = px.pie(counts, names="species", values="samples", hole=.48, color="species", color_discrete_map=COLORS)
        fig.update_traces(textinfo="percent", textfont_size=13, marker=dict(line=dict(color="white", width=3)))
        fig.update_layout(height=250, margin=dict(l=0,r=0,t=8,b=0), paper_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="v",x=1,y=.5))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar":False})
        st.markdown('</div></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="purple-panel"><div class="purple-panel-head">▱ &nbsp; Flower Measurements</div><div class="panel-inner">', unsafe_allow_html=True)
        long_frame=frame.melt(id_vars="species",value_vars=bundle["feature_names"],var_name="measurement",value_name="cm")
        long_frame["measurement"]=long_frame["measurement"].map(FEATURE_LABELS)
        fig=px.box(long_frame,x="measurement",y="cm",color="species",color_discrete_map=COLORS,points=False)
        fig.update_layout(boxmode="group",xaxis_title="",yaxis_title="Value (cm)",legend_title="",height=260)
        st.plotly_chart(chart_layout(fig,260),width="stretch",config={"displayModeBar":False})
        st.markdown('</div></div>',unsafe_allow_html=True)
    st.write("")
    prediction_col, about_col = st.columns([1.8, 1], gap="small")
    with prediction_col:
        st.markdown('<div class="purple-panel"><div class="purple-panel-head">✿ &nbsp; Quick Prediction</div><div class="panel-inner">',unsafe_allow_html=True)
        controls, result_col=st.columns([1.05,1.25])
        defaults={"sepal length (cm)":5.8,"sepal width (cm)":3.0,"petal length (cm)":4.2,"petal width (cm)":1.3}
        with controls:
            quick_values={}
            for feature,default in defaults.items():
                quick_values[feature]=st.slider(FEATURE_LABELS[feature]+" (cm)",0.1,10.0,default,0.1,key="quick_"+feature)
            pc,cc=st.columns([1,1])
            with pc: quick_predict=st.button("✦ Predict Species",type="primary",width="stretch",key="quick_predict")
            with cc: quick_clear=st.button("↻ Clear",width="stretch",key="quick_clear")
        if quick_clear:
            for f,d in defaults.items(): st.session_state["quick_"+f]=d
            st.session_state.pop("quick_result",None)
            st.rerun()
        if quick_predict:
            row=pd.DataFrame([quick_values],columns=bundle["feature_names"])
            idx=int(bundle["model"].predict(row)[0])
            st.session_state["quick_result"]={"species":bundle["target_names"][idx],"values":quick_values}
        with result_col:
            qr=st.session_state.get("quick_result")
            if qr:
                name=qr["species"]
                st.markdown(f'<div class="quick-result"><img src="{photo_uri}" alt="Purple Iris flower"><div class="quick-result-copy"><div class="eyebrow">Predicted Species</div><h2>Iris {name.title()}</h2></div></div>',unsafe_allow_html=True)
                st.markdown("**Entered Measurements:**")
                for f,v in qr["values"].items(): st.write(f"{FEATURE_LABELS[f]}: **{v:.1f} cm**")
            else:
                st.markdown(f'<div class="quick-result"><img src="{photo_uri}" alt="Purple Iris flower"><div class="quick-result-copy"><div class="small-note">Adjust measurements and click Predict Species.</div></div></div>',unsafe_allow_html=True)
        st.markdown('</div></div>',unsafe_allow_html=True)
    with about_col:
        st.markdown('<div class="purple-panel"><div class="purple-panel-head">ⓘ &nbsp; About This Project</div><div class="panel-inner">',unsafe_allow_html=True)
        st.write("This project uses a Random Forest Classifier to predict the species of Iris flowers from four measurements.")
        st.markdown("✓ Python & Scikit-learn  \n✓ Random Forest Algorithm  \n✓ Interactive Visualization")
        st.markdown(f'<img src="{photo_uri}" alt="Purple Iris flower" style="width:100%;height:115px;object-fit:cover;object-position:84% center;border-radius:10px">',unsafe_allow_html=True)
        st.markdown('</div></div>',unsafe_allow_html=True)

def render_prediction(bundle: Dict) -> None:
    section_heading("Flower prediction", "Set four measurements to see the model's best match and confidence.")
    if "prediction_result" not in st.session_state:
        for key, default in INPUTS:
            st.session_state.setdefault(f"measurement_{key}_slider", default)
            st.session_state.setdefault(f"measurement_{key}_number", default)

    controls, result_column = st.columns([1.05, 0.95], gap="large")
    with controls:
        st.markdown('<div class="panel"><div class="panel-title">Flower measurements</div><p class="panel-caption">Values are in centimeters. Use either control for each feature.</p>', unsafe_allow_html=True)
        values: Dict[str, float] = {}
        for key, _ in INPUTS:
            label = FEATURE_LABELS[key]
            slider_key = f"measurement_{key}_slider"
            number_key = f"measurement_{key}_number"
            slider_column, number_column = st.columns([1.8, 1])
            with slider_column:
                st.slider(
                    label,
                    min_value=0.1,
                    max_value=10.0,
                    step=0.1,
                    key=slider_key,
                    on_change=sync_measurement,
                    args=(f"measurement_{key}", "slider"),
                )
            with number_column:
                st.number_input(
                    "cm",
                    min_value=0.1,
                    max_value=10.0,
                    step=0.1,
                    format="%.1f",
                    key=number_key,
                    on_change=sync_measurement,
                    args=(f"measurement_{key}", "number"),
                    label_visibility="collapsed",
                )
            values[key] = float(st.session_state[number_key])
        predict_col, clear_col = st.columns([1, 1])
        with predict_col:
            predict_clicked = st.button("✦  Predict species", type="primary", width="stretch")
        with clear_col:
            st.button("↻  Reset values", on_click=clear_prediction, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    if predict_clicked:
        row = pd.DataFrame([values], columns=bundle["feature_names"])
        predicted_index = int(bundle["model"].predict(row)[0])
        probabilities = bundle["model"].predict_proba(row)[0]
        st.session_state["prediction_result"] = {
            "name": bundle["target_names"][predicted_index],
            "probabilities": probabilities.tolist(),
        }
        st.session_state["prediction_inputs"] = values.copy()

    with result_column:
        result = st.session_state.get("prediction_result")
        prediction_values = st.session_state.get("prediction_inputs", values)
        if result:
            species = result["name"]
            st.markdown(
                f"""
                <div class="result-card">
                  <div class="eyebrow">Prediction result</div>
                  <div class="result-name">Iris {species.title()}</div>
                  <div class="result-label">Most likely species from the Random Forest model</div>
                  <img src="{iris_photo_data_uri()}" alt="Purple Iris flower" style="width:100%;max-height:210px;object-fit:cover;object-position:84% center;margin:8px 0;border-radius:12px">
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**Model probability by species**")
            for name, probability in zip(bundle["target_names"], result["probabilities"]):
                st.markdown(f"{name.title()} <span class='small-note' style='float:right'>{probability:.1%}</span>", unsafe_allow_html=True)
                st.progress(float(probability))
            st.markdown("**Measurements used**")
            for key, value in prediction_values.items():
                st.write(f"{FEATURE_LABELS[key]}: **{value:.1f} cm**")
        else:
            st.markdown(
                f'<div class="result-card"><div class="eyebrow">Ready when you are</div>'
                f'<div class="result-name">Meet your Iris</div><div class="result-label">Adjust the measurements, then predict the species.</div>'
                f'<img src="{iris_photo_data_uri()}" alt="Purple Iris flower" style="width:100%;max-height:220px;object-fit:cover;object-position:84% center;margin-top:8px;border-radius:12px"></div>',
                unsafe_allow_html=True,
            )
            st.info("Measurements must be between 0.1 and 10.0 cm.")


def render_explorer(frame: pd.DataFrame, feature_names: List[str]) -> None:
    section_heading("Dataset explorer", "Inspect the original Iris dataset with filters and interactive visualizations.")
    filters = st.columns([1, 1.35, 1])
    species_options = sorted(frame["species"].unique().tolist())
    with filters[0]:
        selected_species = st.multiselect("Species", species_options, default=species_options)
    with filters[1]:
        selected_feature = st.selectbox("Measurement to inspect", feature_names, format_func=lambda value: FEATURE_LABELS[value])
    range_min, range_max = float(frame[selected_feature].min()), float(frame[selected_feature].max())
    with filters[2]:
        selected_range = st.slider("Measurement range (cm)", range_min, range_max, (range_min, range_max), step=0.1)
    filtered = frame[
        frame["species"].isin(selected_species)
        & frame[selected_feature].between(selected_range[0], selected_range[1])
    ]

    kpi_columns = st.columns(4)
    for column, metric in zip(
        kpi_columns,
        [
            ("▤", f"{filtered.shape[0]}", "Filtered samples"),
            ("▥", f"{filtered.shape[1] - 2}", "Features"),
            ("✿", f"{filtered['species'].nunique()}", "Visible species"),
            ("✓", f"{int(filtered.isna().sum().sum())}", "Missing values"),
        ],
    ):
        with column:
            metric_card(*metric)
    st.write("")

    table_col, stats_col = st.columns([1.15, 1])
    with table_col:
        st.markdown('<div class="panel"><div class="panel-title">Filtered dataset</div><p class="panel-caption">First five rows shown. Use the download button to export all filtered rows.</p>', unsafe_allow_html=True)
        st.dataframe(filtered.head(), hide_index=True, width="stretch")
        st.download_button("Download filtered CSV", filtered.to_csv(index=False).encode("utf-8"), "iris_filtered.csv", "text/csv")
        st.markdown("</div>", unsafe_allow_html=True)
    with stats_col:
        st.markdown('<div class="panel"><div class="panel-title">Descriptive statistics</div><p class="panel-caption">Summary across currently filtered samples.</p>', unsafe_allow_html=True)
        st.dataframe(filtered[feature_names].describe().T.round(2), width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    scatter_col, hist_col = st.columns(2, gap="medium")
    with scatter_col:
        st.markdown('<div class="panel"><div class="panel-title">Sepal and petal relationships</div><p class="panel-caption">Color identifies species; hover for each sample.</p>', unsafe_allow_html=True)
        fig = px.scatter(filtered, x="sepal length (cm)", y="petal length (cm)", color="species", color_discrete_map=COLORS, hover_data=feature_names, opacity=.82)
        fig.update_layout(xaxis_title="Sepal length (cm)", yaxis_title="Petal length (cm)", legend_title="")
        st.plotly_chart(chart_layout(fig, 330), width="stretch", config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)
    with hist_col:
        st.markdown('<div class="panel"><div class="panel-title">Measurement distribution</div><p class="panel-caption">Compare the selected feature across species.</p>', unsafe_allow_html=True)
        fig = px.histogram(filtered, x=selected_feature, color="species", color_discrete_map=COLORS, barmode="overlay", opacity=.72, nbins=18)
        fig.update_layout(xaxis_title=f"{FEATURE_LABELS[selected_feature]} (cm)", yaxis_title="Sample count", legend_title="")
        st.plotly_chart(chart_layout(fig, 330), width="stretch", config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)


def render_performance(frame: pd.DataFrame, bundle: Dict) -> None:
    section_heading("Model performance", "Evaluation on a held-out, stratified test set; training and test samples are kept separate.")
    columns = st.columns(4)
    summary = [
        ("◎", f'{bundle["accuracy"]:.2%}', "Test accuracy"),
        ("◫", str(len(bundle["x_train"])), "Training samples · 80%"),
        ("◩", str(len(bundle["x_test"])), "Test samples · 20%"),
        ("🌳", "100", "Random Forest trees"),
    ]
    for column, metric in zip(columns, summary):
        with column:
            metric_card(*metric)
    st.write("")

    matrix_col, report_col = st.columns([1, 1.15], gap="medium")
    with matrix_col:
        st.markdown('<div class="panel"><div class="panel-title">Confusion matrix</div><p class="panel-caption">Actual classes by predicted classes.</p>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4.2))
        fig.patch.set_facecolor("white")
        sns.heatmap(
            bundle["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap=sns.light_palette("#6746dc", as_cmap=True),
            linewidths=1,
            linecolor="white",
            xticklabels=[name.title() for name in bundle["target_names"]],
            yticklabels=[name.title() for name in bundle["target_names"]],
            cbar=False,
            ax=ax,
        )
        ax.set_xlabel("Predicted species", color="#5e607b")
        ax.set_ylabel("Actual species", color="#5e607b")
        ax.tick_params(axis="both", labelrotation=0, colors="#5e607b")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.markdown("</div>", unsafe_allow_html=True)
    with report_col:
        st.markdown('<div class="panel"><div class="panel-title">Classification report</div><p class="panel-caption">Precision, recall, and F1-score for each species.</p>', unsafe_allow_html=True)
        report = bundle["classification_report"]
        report_frame = pd.DataFrame(
            {
                "Species": [name.title() for name in bundle["target_names"]],
                "Precision": [report[name]["precision"] for name in bundle["target_names"]],
                "Recall": [report[name]["recall"] for name in bundle["target_names"]],
                "F1-score": [report[name]["f1-score"] for name in bundle["target_names"]],
                "Support": [int(report[name]["support"]) for name in bundle["target_names"]],
            }
        )
        st.dataframe(
            report_frame.style.format(
                {"Precision": "{:.2%}", "Recall": "{:.2%}", "F1-score": "{:.2%}"}
            ),
            hide_index=True,
            width="stretch",
        )
        st.markdown(
            f'<div class="small-note">Macro average F1: {report["macro avg"]["f1-score"]:.2%} &nbsp;·&nbsp; '
            f'Weighted average F1: {report["weighted avg"]["f1-score"]:.2%}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    importance_col, split_col = st.columns([1.1, .9], gap="medium")
    with importance_col:
        st.markdown('<div class="panel"><div class="panel-title">Feature importance</div><p class="panel-caption">Relative contribution to the Random Forest decisions.</p>', unsafe_allow_html=True)
        importance = pd.DataFrame(
            {"Feature": [FEATURE_LABELS[name] for name in bundle["feature_names"]], "Importance": bundle["model"].feature_importances_}
        ).sort_values("Importance", ascending=True)
        fig = px.bar(importance, x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale=["#c9bbff", "#6746dc"], text=importance["Importance"].map(lambda value: f"{value:.1%}"))
        fig.update_layout(coloraxis_showscale=False, xaxis_title="Relative importance", yaxis_title="")
        fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(chart_layout(fig, 290), width="stretch", config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)
    with split_col:
        st.markdown('<div class="panel"><div class="panel-title">Experiment details</div><p class="panel-caption">Reproducible model configuration.</p>', unsafe_allow_html=True)
        st.write("**Dataset** · Scikit-learn Iris (150 samples)")
        st.write("**Split** · 80% training / 20% testing, stratified")
        st.write("**Estimator** · RandomForestClassifier")
        st.write("**Trees** · 100 estimators")
        st.write("**Random state** · 42")
        st.write("**Features** · Sepal and petal length/width")
        st.markdown("</div>", unsafe_allow_html=True)


def render_about() -> None:
    section_heading("About this project", "A compact, explainable machine-learning demonstration built for exploration.")
    left, right = st.columns([1.15, .85], gap="large")
    with left:
        st.markdown(
            """
            <div class="panel">
              <div class="panel-title">From measurements to species</div>
              <p class="panel-caption">The Iris dataset is a classic introductory classification problem.</p>
              <p>Each of its 150 flower samples has four measurements: sepal length, sepal width, petal length, and petal width. A Random Forest learns patterns in those measurements and assigns each flower to Setosa, Versicolor, or Virginica.</p>
              <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:18px">
                <div style="background:#f5f2ff;border-radius:14px;padding:14px"><b>01 · Prepare</b><br><span class="small-note">Load, label, and stratify data</span></div>
                <div style="background:#f1f7ff;border-radius:14px;padding:14px"><b>02 · Learn</b><br><span class="small-note">Fit 100 Random Forest trees</span></div>
                <div style="background:#eef9f4;border-radius:14px;padding:14px"><b>03 · Evaluate</b><br><span class="small-note">Measure held-out performance</span></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown('<div class="panel"><div class="panel-title">Technology</div><p class="panel-caption">Tools used throughout the project.</p>', unsafe_allow_html=True)
        st.write("Python · Scikit-learn · Pandas · NumPy · Streamlit · Plotly · Matplotlib · Seaborn")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown(
            f"""
            <div class="panel">
              <div class="panel-title">Three species, one elegant dataset</div>
              <p class="panel-caption">Each species is balanced in the original sample.</p>
              <img src="{iris_photo_data_uri()}" alt="Purple Iris flower" style="width:100%;max-height:245px;object-fit:cover;object-position:84% center;border-radius:16px">
              <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
                <span style="background:#edf3ff;color:#315ea9;padding:7px 11px;border-radius:20px;font-size:.8rem">Setosa</span>
                <span style="background:#f6eeff;color:#7a3da8;padding:7px 11px;border-radius:20px;font-size:.8rem">Versicolor</span>
                <span style="background:#eaf8f0;color:#24794e;padding:7px 11px;border-radius:20px;font-size:.8rem">Virginica</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.caption("Built as an educational demonstration. Model accuracy can vary with data splits and should not be interpreted as a guarantee for real-world botanical identification.")


def main() -> None:
    apply_styles()
    frame, feature_names, _ = get_dataset()
    bundle = get_model_bundle()

    with st.sidebar:
        st.markdown(
            f'<div style="text-align:center;padding:0 0 14px"><img src="{iris_photo_data_uri()}" alt="Purple Iris flower" style="width:112px;height:92px;object-fit:cover;object-position:84% center;border-radius:12px">'
            '<div style="font:800 .95rem Manrope,sans-serif;margin-top:6px;line-height:1.2">Iris Flower Classification</div>'
            '<div style="font-size:.68rem;opacity:.76;margin-top:4px">using Random Forest</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("---")
        page = st.radio(
            "Navigation",
            ["Dashboard", "Flower Prediction", "Dataset Explorer", "Model Performance", "About Project"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown(f'<img class="sidebar-flower" src="{iris_photo_data_uri()}" alt="Purple Iris flower">',unsafe_allow_html=True)
        st.markdown("---")
        st.caption("Machine Learning Project")
        st.caption("© 2025")

    if page == "Dashboard":
        render_dashboard(frame, bundle)
    elif page == "Flower Prediction":
        render_prediction(bundle)
    elif page == "Dataset Explorer":
        render_explorer(frame, feature_names)
    elif page == "Model Performance":
        render_performance(frame, bundle)
    else:
        render_about()


if __name__ == "__main__":
    main()
