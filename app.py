from io import BytesIO
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import seaborn as sns
import joblib
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    go = None
    make_subplots = None

from database import (
    delete_extra_from_db_by_index,
    init_db,
    load_extra_from_db,
    save_extra_to_db,
    verify_user,
)

from ui_components import (
    render_custom_css,
    render_header,
    render_kpi_card,
)


# ============================================================
# KONFIGURASAUN
# ============================================================

nota_cols = [
    "Asiduidade",
    "Pontualidade",
    "Produtividade",
    "Kualidade_Servisu",
    "Kooperasaun",
    "Inisiativa",
    "Disiplina",
    "Responsabilidade",
]

target_col = "Rezultadu_Avaliasaun"

MODEL_PATH = "modelu_cfp.pkl"

CLASSES = [
    "Bom",
    "Insuficiente",
    "Muito Bom",
    "Suficiente",
]


# ============================================================
# LOAD MODEL
# ============================================================

def carregar_modelo_colab():
    model = joblib.load(MODEL_PATH)

    le = LabelEncoder()
    le.fit(CLASSES)

    return model, le


# ============================================================
# STREAMLIT CONFIG
# ============================================================

st.set_page_config(
    page_title="Sistema Avaliasaun CFP",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS
# ============================================================

try:
    render_custom_css()
except Exception:
    st.markdown(
        """
        <style>
        .main {
            padding-top: 1rem;
        }

        .kpi-card {
            padding: 20px;
            border-radius: 12px;
            border: 1px solid #ddd;
            text-align: center;
            margin-bottom: 10px;
        }

        .kpi-value {
            font-size: 28px;
            font-weight: bold;
        }

        .kpi-label {
            font-size: 14px;
            color: #666;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# DATABASE
# ============================================================

init_db()


# ============================================================
# LOGIN
# ============================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False


if not st.session_state.logged_in:

    st.title("🔐 Login Sistema")

    st.write(
        "Favor autentika an ho username no password atu asesu sistema."
    )

    with st.form("login_form"):

        username = st.text_input(
            "Username",
            placeholder="Hatama username",
        )

        password = st.text_input(
            "Password",
            type="password",
            placeholder="Hatama password",
        )

        submit_login = st.form_submit_button(
            "Login",
            use_container_width=True,
        )

        if submit_login:

            if verify_user(username, password):

                st.session_state.logged_in = True
                st.session_state.username = username

                st.success("Login susesu.")
                st.rerun()

            else:

                st.error(
                    "Username ka password sala. Favor koko fali."
                )

    st.stop()


# ============================================================
# HEADER
# ============================================================

try:
    render_header(
        "Sistema Avaliasaun no Klasifikasaun Desempenhu Funsionariu"
    )
except Exception:
    st.title(
        "📊 Sistema Avaliasaun no Klasifikasaun Desempenhu Funsionariu"
    )

    st.caption(
        "Komisaun Funsaun Publika - Metode Decision Tree"
    )


# ============================================================
# LOGOUT
# ============================================================

with st.sidebar:

    st.markdown("### 👤 Utilizadór")

    st.write(
        st.session_state.get(
            "username",
            "admin",
        )
    )

    if st.button(
        "🚪 Logout",
        use_container_width=True,
    ):

        st.session_state.logged_in = False

        if "username" in st.session_state:
            del st.session_state.username

        st.rerun()


# ============================================================
# LOAD DATASET
# ============================================================

@st.cache_data
def load_data(file):

    df = pd.read_excel(file)

    return df


# ============================================================
# SIDEBAR DATASET UPLOAD
# ============================================================

with st.sidebar:

    st.markdown("---")

    st.subheader("📁 Dataset")

    uploaded_file = st.file_uploader(
        "Upload Dataset Excel",
        type=["xlsx", "xls"],
    )


# ============================================================
# DEFAULT DATASET
# ============================================================

if uploaded_file is None:

    try:

        df_original = pd.read_excel(
            "Dadus comissão da função pública.xlsx"
        )

    except Exception:

        try:

            df_original = pd.read_excel(
                "Dadus CFP.xlsx"
            )

        except Exception:

            st.warning(
                "Favor upload dataset Excel atu kontinua."
            )

            st.stop()

else:

    df_original = load_data(uploaded_file)


# ============================================================
# RENAME COLUMNS
# ============================================================

rename_map = {
    "Column1": "ID",
    "Column2": "Naran",
    "Column3": "Departamentu",
    "Column4": "Kargu",
    "Column5": "Asiduidade",
    "Column6": "Pontualidade",
    "Column7": "Produtividade",
    "Column8": "Kualidade_Servisu",
    "Column9": "Kooperasaun",
    "Column10": "Inisiativa",
    "Column11": "Disiplina",
    "Column12": "Responsabilidade",
    "Column13": "Media",
    "Column14": "Rezultadu_Avaliasaun",
    "Column15": "ID_SIGAP",
    "Column16": "ID_GRP",
    "Column17": "Sexo",
    "Column18": "Local_Trabalho",
    "Column19": "Cargo",
    "Column20": "Data_Avaliasaun",
    "Column21": "Observasaun",
    "Column22": "Status",
    "Column23": "Extra",
}


df_original = df_original.rename(
    columns=rename_map
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

missing_cols = [
    col
    for col in nota_cols + [target_col]
    if col not in df_original.columns
]

if missing_cols:

    st.error(
        "Dataset la kompletu. Koluna hirak ne'e falta: "
        + ", ".join(missing_cols)
    )

    st.stop()


# ============================================================
# CLEAN ORIGINAL DATASET
# ============================================================

df_base = df_original.copy()


# Convert features to numeric
for col in nota_cols:

    df_base[col] = pd.to_numeric(
        df_base[col],
        errors="coerce",
    )


# Remove rows with missing ML data
df_base = df_base.dropna(
    subset=nota_cols + [target_col]
).copy()


# Keep only valid target classes
df_base = df_base[
    df_base[target_col].astype(str).isin(CLASSES)
].copy()


df_base[target_col] = (
    df_base[target_col]
    .astype(str)
    .str.strip()
)


# Reset index
df_base = df_base.reset_index(drop=True)


# ============================================================
# LOAD EXTRA RECORDS FROM DATABASE
# ============================================================

extra_records = load_extra_from_db()


if extra_records:

    df_extra = pd.DataFrame(extra_records)

    for col in nota_cols:

        if col in df_extra.columns:

            df_extra[col] = pd.to_numeric(
                df_extra[col],
                errors="coerce",
            )

    if target_col in df_extra.columns:

        df_extra[target_col] = (
            df_extra[target_col]
            .astype(str)
            .str.strip()
        )

    df_extra = df_extra.dropna(
        subset=nota_cols + [target_col]
    )

    df_extra = df_extra[
        df_extra[target_col].isin(CLASSES)
    ]

    # Combine database records with original dataset
    df_filtered = pd.concat(
        [
            df_base,
            df_extra,
        ],
        ignore_index=True,
    )

else:

    df_filtered = df_base.copy()


# ============================================================
# REMOVE DUPLICATE ID SIGAP
# ============================================================

if "ID_SIGAP" in df_filtered.columns:

    df_filtered = df_filtered.drop_duplicates(
        subset=["ID_SIGAP"],
        keep="last",
    )


elif "id_sigap" in df_filtered.columns:

    df_filtered = df_filtered.drop_duplicates(
        subset=["id_sigap"],
        keep="last",
    )


df_filtered = df_filtered.reset_index(
    drop=True
)


# ============================================================
# SIDEBAR FILTER
# ============================================================

with st.sidebar:

    st.markdown("---")

    st.subheader("🔎 Filtro")

    if "Cargo" in df_filtered.columns:

        cargos = sorted(
            [
                str(x)
                for x in df_filtered["Cargo"]
                .dropna()
                .unique()
            ]
        )

        selected_cargo = st.selectbox(
            "Kargu",
            ["Hotu"] + cargos,
        )

    elif "cargo" in df_filtered.columns:

        cargos = sorted(
            [
                str(x)
                for x in df_filtered["cargo"]
                .dropna()
                .unique()
            ]
        )

        selected_cargo = st.selectbox(
            "Kargu",
            ["Hotu"] + cargos,
        )

    else:

        selected_cargo = "Hotu"


# Apply filter for dashboard/prediction
if selected_cargo != "Hotu":

    if "Cargo" in df_filtered.columns:

        df_display = df_filtered[
            df_filtered["Cargo"].astype(str)
            == selected_cargo
        ].copy()

    elif "cargo" in df_filtered.columns:

        df_display = df_filtered[
            df_filtered["cargo"].astype(str)
            == selected_cargo
        ].copy()

    else:

        df_display = df_filtered.copy()

else:

    df_display = df_filtered.copy()


# ============================================================
# LOAD MODEL
# ============================================================

try:

    model, le = carregar_modelo_colab()

except Exception as e:

    st.error(
        f"Modelu la bele karga: {e}"
    )

    st.stop()


# ============================================================
# PREDICTION FOR ALL DISPLAY DATA
# ============================================================

try:

    X_all = df_display[nota_cols].copy()

    predictions_encoded = model.predict(
        X_all
    )

    predictions = le.inverse_transform(
        predictions_encoded.astype(int)
    )

    df_display["Prediction"] = predictions

except Exception as e:

    st.error(
        f"Erro iha prosesu prediction: {e}"
    )

    st.stop()


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3 = st.tabs(
    [
        "📊 Dashboard Analítiku",
        "🤖 Modelu & Performance",
        "🔮 Prediksaun & Gestaun Dadus",
    ]
)


# ============================================================
# TAB 1 - DASHBOARD
# ============================================================

with tab1:

    st.header(
        "📊 Dashboard Analítiku"
    )

    st.write(
        "Dashboard ne'e hatudu informasaun geral kona-ba "
        "dataset no rezultadu klasifikasaun."
    )

    total_data = len(df_display)

    total_bom = int(
        (df_display["Prediction"] == "Bom").sum()
    )

    total_insuficiente = int(
        (
            df_display["Prediction"]
            == "Insuficiente"
        ).sum()
    )

    total_muito_bom = int(
        (
            df_display["Prediction"]
            == "Muito Bom"
        ).sum()
    )

    total_suficiente = int(
        (
            df_display["Prediction"]
            == "Suficiente"
        ).sum()
    )


    # --------------------------------------------------------
    # KPI
    # --------------------------------------------------------

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:

        try:
            render_kpi_card(
                "Total Funsionariu",
                total_data,
            )
        except Exception:
            st.metric(
                "Total Funsionariu",
                total_data,
            )

    with col2:

        try:
            render_kpi_card(
                "Bom",
                total_bom,
            )
        except Exception:
            st.metric(
                "Bom",
                total_bom,
            )

    with col3:

        try:
            render_kpi_card(
                "Insuficiente",
                total_insuficiente,
            )
        except Exception:
            st.metric(
                "Insuficiente",
                total_insuficiente,
            )

    with col4:

        try:
            render_kpi_card(
                "Muito Bom",
                total_muito_bom,
            )
        except Exception:
            st.metric(
                "Muito Bom",
                total_muito_bom,
            )

    with col5:

        try:
            render_kpi_card(
                "Suficiente",
                total_suficiente,
            )
        except Exception:
            st.metric(
                "Suficiente",
                total_suficiente,
            )


    st.markdown("---")


    # --------------------------------------------------------
    # DATA TABLE
    # --------------------------------------------------------

    st.subheader(
        "📋 Tabela Rezultadu Klasifikasaun"
    )

    display_cols = []

    for col in [
        "ID",
        "Naran",
        "Departamentu",
        "Kargu",
        "Cargo",
        "ID_SIGAP",
        "id_sigap",
    ]:

        if col in df_display.columns:

            display_cols.append(col)


    display_cols += nota_cols

    if target_col in df_display.columns:

        display_cols.append(target_col)

    display_cols.append(
        "Prediction"
    )


    display_cols = list(
        dict.fromkeys(
            [
                col
                for col in display_cols
                if col in df_display.columns
            ]
        )
    )


    st.dataframe(
        df_display[display_cols],
        use_container_width=True,
        hide_index=True,
    )


    # --------------------------------------------------------
    # CATEGORY SUMMARY
    # --------------------------------------------------------

    st.subheader(
        "📈 Rezumu Klasifikasaun"
    )

    summary = (
        df_display["Prediction"]
        .value_counts()
        .reindex(
            CLASSES,
            fill_value=0,
        )
        .reset_index()
    )

    summary.columns = [
        "Kategoria",
        "Total",
    ]

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
    )


    # --------------------------------------------------------
    # CHARTS
    # --------------------------------------------------------

    col_chart1, col_chart2 = st.columns(2)


    with col_chart1:

        st.subheader(
            "📊 Distribuisaun Kategoria"
        )

        if go is not None:

            fig_bar = go.Figure()

            fig_bar.add_trace(
                go.Bar(
                    x=summary["Kategoria"],
                    y=summary["Total"],
                    text=summary["Total"],
                    textposition="auto",
                )
            )

            fig_bar.update_layout(
                xaxis_title="Kategoria",
                yaxis_title="Total Funsionariu",
                height=400,
            )

            st.plotly_chart(
                fig_bar,
                use_container_width=True,
            )

        else:

            st.bar_chart(
                summary.set_index(
                    "Kategoria"
                )
            )


    with col_chart2:

        st.subheader(
            "🍩 Persentajen Kategoria"
        )

        if go is not None:

            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=summary[
                            "Kategoria"
                        ],
                        values=summary[
                            "Total"
                        ],
                        hole=0.5,
                    )
                ]
            )

            fig_donut.update_layout(
                height=400,
            )

            st.plotly_chart(
                fig_donut,
                use_container_width=True,
            )

        else:

            st.write(summary)


    # --------------------------------------------------------
    # CSV DOWNLOAD
    # --------------------------------------------------------

    st.subheader(
        "⬇️ Exporta Dadus"
    )

    csv_data = df_display.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download CSV",
        data=csv_data,
        file_name="rezultadu_klasifikasaun_cfp.csv",
        mime="text/csv",
    )


    # --------------------------------------------------------
    # PDF
    # --------------------------------------------------------

    def generate_pdf(dataframe):

        buffer = BytesIO()

        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
        )

        styles = getSampleStyleSheet()

        story = []

        title_style = ParagraphStyle(
            "TitleCustom",
            parent=styles["Title"],
            fontSize=16,
            spaceAfter=15,
        )

        story.append(
            Paragraph(
                "Relatóriu Klasifikasaun Funsionariu",
                title_style,
            )
        )

        story.append(
            Spacer(1, 10)
        )

        story.append(
            Paragraph(
                f"Total dadus: {len(dataframe)}",
                styles["Normal"],
            )
        )

        story.append(
            Spacer(1, 10)
        )

        pdf_cols = [
            col
            for col in [
                "Naran",
                "ID_SIGAP",
                "Prediction",
            ]
            if col in dataframe.columns
        ]

        if not pdf_cols:

            pdf_cols = [
                "Prediction"
            ]

        pdf_df = dataframe[
            pdf_cols
        ].copy()

        table_data = [
            pdf_cols
        ]

        for _, row in pdf_df.iterrows():

            table_data.append(
                [
                    str(row[col])
                    for col in pdf_cols
                ]
            )

        table = Table(
            table_data,
            repeatRows=1,
        )

        table.setStyle(
            TableStyle(
                [
                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        colors.grey,
                    ),
                    (
                        "TEXTCOLOR",
                        (0, 0),
                        (-1, 0),
                        colors.white,
                    ),
                    (
                        "GRID",
                        (0, 0),
                        (-1, -1),
                        0.5,
                        colors.black,
                    ),
                    (
                        "FONTNAME",
                        (0, 0),
                        (-1, 0),
                        "Helvetica-Bold",
                    ),
                    (
                        "FONTSIZE",
                        (0, 0),
                        (-1, -1),
                        7,
                    ),
                ]
            )
        )

        story.append(table)

        doc.build(story)

        buffer.seek(0)

        return buffer


    pdf_file = generate_pdf(
        df_display
    )


    st.download_button(
        label="📄 Download PDF",
        data=pdf_file,
        file_name="relatoriu_klasifikasaun_cfp.pdf",
        mime="application/pdf",
    )


# ============================================================
# TAB 2 - MODEL & PERFORMANCE
# ============================================================

with tab2:

    st.header(
        "🤖 Modelu & Performance"
    )

    st.write(
        "Parte ida ne'e hatudu informasaun dataset, "
        "divizaun training/testing, performance modelu "
        "no rezultadu 5-Fold Cross-Validation."
    )


    # ========================================================
    # 4. INFORMASAUN DATASET
    # ========================================================

    st.subheader(
        "📋 Informasaun Dataset"
    )

    st.write(
        "Informasaun dataset bazeia ba dataset original "
        "depois husi prosesu limpeza no validasaun."
    )


    # IMPORTANT:
    # df_base = original cleaned dataset.
    # This is used so database extra records do not
    # change the documented 215 dataset.
    total_dataset = len(df_base)

    jumlah_features = len(nota_cols)

    jumlah_target = 1


    # --------------------------------------------------------
    # Dataset KPI
    # --------------------------------------------------------

    dcol1, dcol2, dcol3, dcol4, dcol5 = st.columns(5)


    with dcol1:

        try:

            render_kpi_card(
                "Total Dataset",
                total_dataset,
            )

        except Exception:

            st.metric(
                "Total Dataset",
                total_dataset,
            )


    with dcol2:

        try:

            render_kpi_card(
                "Training",
                int(
                    round(
                        total_dataset * 0.80
                    )
                ),
            )

        except Exception:

            st.metric(
                "Training",
                int(
                    round(
                        total_dataset * 0.80
                    )
                ),
            )


    with dcol3:

        try:

            render_kpi_card(
                "Testing",
                total_dataset
                - int(
                    round(
                        total_dataset * 0.80
                    )
                ),
            )

        except Exception:

            st.metric(
                "Testing",
                total_dataset
                - int(
                    round(
                        total_dataset * 0.80
                    )
                ),
            )


    with dcol4:

        try:

            render_kpi_card(
                "Input Attributes",
                jumlah_features,
            )

        except Exception:

            st.metric(
                "Input Attributes",
                jumlah_features,
            )


    with dcol5:

        try:

            render_kpi_card(
                "Target",
                jumlah_target,
            )

        except Exception:

            st.metric(
                "Target",
                jumlah_target,
            )


    # --------------------------------------------------------
    # Dataset Details
    # --------------------------------------------------------

    st.markdown("---")

    info_col1, info_col2 = st.columns(2)


    with info_col1:

        st.markdown(
            "### 📌 Atribut Input"
        )

        feature_df = pd.DataFrame(
            {
                "No": range(
                    1,
                    len(nota_cols) + 1,
                ),
                "Atribut": nota_cols,
            }
        )

        st.dataframe(
            feature_df,
            use_container_width=True,
            hide_index=True,
        )


    with info_col2:

        st.markdown(
            "### 🎯 Target / Classe"
        )

        target_counts = (
            df_base[target_col]
            .value_counts()
            .reindex(
                CLASSES,
                fill_value=0,
            )
            .reset_index()
        )

        target_counts.columns = [
            "Kategoria",
            "Total",
        ]

        st.dataframe(
            target_counts,
            use_container_width=True,
            hide_index=True,
        )


    # --------------------------------------------------------
    # Dataset Preview
    # --------------------------------------------------------

    st.markdown("---")

    st.markdown(
        "### 👀 Preview Dataset"
    )

    preview_cols = (
        nota_cols
        + [target_col]
    )

    st.dataframe(
        df_base[preview_cols].head(10),
        use_container_width=True,
        hide_index=True,
    )


    # ========================================================
    # 5. DIVISAUN DATASET
    # ========================================================

    st.subheader(
        "✂️ Divizaun Dataset Training no Testing"
    )

    X_dataset = df_base[
        nota_cols
    ].copy()

    le_dataset = LabelEncoder()

    le_dataset.fit(CLASSES)

    y_dataset = le_dataset.transform(
        df_base[target_col]
    )


    # Same split used in model development
    X_train, X_test, y_train, y_test = train_test_split(
        X_dataset,
        y_dataset,
        test_size=0.20,
        random_state=42,
        stratify=y_dataset,
    )


    split_col1, split_col2, split_col3 = st.columns(3)


    with split_col1:

        st.metric(
            "Total Dataset",
            len(X_dataset),
        )


    with split_col2:

        st.metric(
            "Training 80%",
            len(X_train),
        )


    with split_col3:

        st.metric(
            "Testing 20%",
            len(X_test),
        )


    st.info(
        f"Dataset fahe ba {len(X_train)} dadus ba "
        f"training no {len(X_test)} dadus ba testing, "
        "ho test_size=0.20, random_state=42 no stratify=y."
    )


    # ========================================================
    # 6. TESTING PERFORMANCE
    # ========================================================

    st.markdown("---")

    st.subheader(
        "📊 Performance iha Testing Dataset"
    )


    preds_test = model.predict(
        X_test
    )


    acc_test = accuracy_score(
        y_test,
        preds_test,
    )


    metric_col1, metric_col2 = st.columns(2)


    with metric_col1:

        st.metric(
            "Accuracy Testing",
            f"{acc_test * 100:.2f}%",
        )


    with metric_col2:

        st.metric(
            "Total Testing Data",
            len(y_test),
        )


    # --------------------------------------------------------
    # Classification Report
    # --------------------------------------------------------

    report_dict = classification_report(
        y_test,
        preds_test,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )


    df_report = (
        pd.DataFrame(report_dict)
        .transpose()
    )


    st.markdown(
        "### 📑 Classification Report"
    )


    st.dataframe(
        df_report,
        use_container_width=True,
    )


    # ========================================================
    # 7. CONFUSION MATRIX
    # ========================================================

    st.subheader(
        "🔲 Confusion Matrix"
    )


    cm = confusion_matrix(
        y_test,
        preds_test,
        labels=list(range(len(CLASSES))),
    )


    fig_cm, ax_cm = plt.subplots(
        figsize=(8, 6)
    )


    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ax=ax_cm,
        cmap="Blues",
    )


    ax_cm.set_xlabel(
        "Prediction"
    )

    ax_cm.set_ylabel(
        "Actual"
    )

    ax_cm.set_title(
        "Confusion Matrix - Decision Tree"
    )


    st.pyplot(
        fig_cm,
        use_container_width=True,
    )


    plt.close(
        fig_cm
    )


    # ========================================================
    # 8. 5-FOLD CROSS-VALIDATION
    # ========================================================

    st.markdown("---")

    st.subheader(
        "🔄 5-Fold Cross-Validation"
    )

    st.write(
        "5-Fold Cross-Validation utiliza dadus training "
        "de 172 records atu avalia estabilidade modelu "
        "iha 5 partes (folds) diferente."
    )


    st.info(
        "Cross-Validation halo validation iha training dataset "
        "depois de dataset fahe 80% training no 20% testing. "
        "Dadus testing 43 la uza iha prosesu Cross-Validation."
    )


    # --------------------------------------------------------
    # Model configuration for CV
    # --------------------------------------------------------

    model_cv = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=1,
        random_state=42,
    )


    # --------------------------------------------------------
    # Calculate 5-Fold CV
    # --------------------------------------------------------

    try:

        cv_scores = cross_val_score(
            model_cv,
            X_train,
            y_train,
            cv=5,
            scoring="accuracy",
        )


        mean_cv = np.mean(
            cv_scores
        )


        std_cv = np.std(
            cv_scores
        )


        # ----------------------------------------------------
        # CV KPI
        # ----------------------------------------------------

        cv_col1, cv_col2, cv_col3 = st.columns(3)


        with cv_col1:

            st.metric(
                "Mean Accuracy",
                f"{mean_cv * 100:.2f}%",
            )


        with cv_col2:

            st.metric(
                "Standard Deviation",
                f"{std_cv * 100:.2f}%",
            )


        with cv_col3:

            st.metric(
                "Number of Folds",
                5,
            )


        # ----------------------------------------------------
        # Fold Results
        # ----------------------------------------------------

        st.markdown(
            "### 📋 Rezultadu Kada Fold"
        )


        fold_df = pd.DataFrame(
            {
                "Fold": [
                    "Fold 1",
                    "Fold 2",
                    "Fold 3",
                    "Fold 4",
                    "Fold 5",
                ],
                "Accuracy": cv_scores,
            }
        )


        fold_df["Accuracy (%)"] = (
            fold_df["Accuracy"] * 100
        ).round(2)


        st.dataframe(
            fold_df[
                [
                    "Fold",
                    "Accuracy (%)",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )


        # ----------------------------------------------------
        # CV Chart
        # ----------------------------------------------------

        st.markdown(
            "### 📊 Gráfiku 5-Fold Cross-Validation"
        )


        if go is not None:

            fig_cv = go.Figure()


            fig_cv.add_trace(
                go.Bar(
                    x=fold_df["Fold"],
                    y=fold_df["Accuracy (%)"],
                    text=fold_df["Accuracy (%)"],
                    texttemplate="%{text:.2f}%",
                    textposition="auto",
                )
            )


            fig_cv.add_hline(
                y=mean_cv * 100,
                line_dash="dash",
                annotation_text=(
                    f"Mean = {mean_cv * 100:.2f}%"
                ),
            )


            fig_cv.update_layout(
                title="Accuracy kada Fold",
                xaxis_title="Fold",
                yaxis_title="Accuracy (%)",
                yaxis=dict(
                    range=[
                        max(
                            0,
                            float(
                                fold_df[
                                    "Accuracy (%)"
                                ].min()
                            )
                            - 10,
                        ),
                        100,
                    ]
                ),
                height=450,
            )


            st.plotly_chart(
                fig_cv,
                use_container_width=True,
            )


        else:

            chart_df = fold_df.set_index(
                "Fold"
            )[
                ["Accuracy (%)"]
            ]

            st.bar_chart(
                chart_df
            )


        # ----------------------------------------------------
        # Interpretation
        # ----------------------------------------------------

        st.markdown(
            "### 📝 Interpretasaun"
        )


        st.write(
            f"Rezultadu 5-Fold Cross-Validation hatudu "
            f"katak modelu hetan mean accuracy "
            f"{mean_cv * 100:.2f}% no standard deviation "
            f"{std_cv * 100:.2f}%. "
            f"Mean accuracy ne'e reprezenta performance "
            f"modelu iha lima fold, enquanto standard deviation "
            f"hatudu nivel variassaun entre fold sira."
        )


        if std_cv < 0.05:

            st.success(
                "Standard deviation ki'ik liu 5%, "
                "ne'ebé hatudu katak performance modelu "
                "relativamente estável entre fold sira."
            )

        elif std_cv < 0.10:

            st.warning(
                "Standard deviation entre 5% no 10%, "
                "ne'ebé hatudu katak iha variassaun moderadu "
                "entre fold sira."
            )

        else:

            st.warning(
                "Standard deviation boot liu 10%, "
                "ne'ebé hatudu variassaun boot entre fold sira."
            )


        # ----------------------------------------------------
        # Testing vs CV
        # ----------------------------------------------------

        st.markdown(
            "### ⚖️ Komparasaun Testing no Cross-Validation"
        )


        comparison_df = pd.DataFrame(
            {
                "Métrica": [
                    "Testing Accuracy",
                    "5-Fold Mean Accuracy",
                    "5-Fold Std. Deviation",
                ],
                "Valor": [
                    f"{acc_test * 100:.2f}%",
                    f"{mean_cv * 100:.2f}%",
                    f"{std_cv * 100:.2f}%",
                ],
            }
        )


        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True,
        )


    except Exception as e:

        st.error(
            f"Erro durante 5-Fold Cross-Validation: {e}"
        )


    # ========================================================
    # 9. PERFORMANCE METRICS
    # ========================================================

    st.markdown("---")

    st.subheader(
        "📐 Métrika Performance"
    )


    precision_macro = report_dict[
        "macro avg"
    ]["precision"]


    recall_macro = report_dict[
        "macro avg"
    ]["recall"]


    f1_macro = report_dict[
        "macro avg"
    ]["f1-score"]


    m1, m2, m3, m4 = st.columns(4)


    with m1:

        st.metric(
            "Accuracy",
            f"{acc_test * 100:.2f}%",
        )


    with m2:

        st.metric(
            "Precision",
            f"{precision_macro * 100:.2f}%",
        )


    with m3:

        st.metric(
            "Recall",
            f"{recall_macro * 100:.2f}%",
        )


    with m4:

        st.metric(
            "F1-Score",
            f"{f1_macro * 100:.2f}%",
        )


    # ========================================================
    # 10. FEATURE IMPORTANCE
    # ========================================================

    st.markdown("---")

    st.subheader(
        "⭐ Feature Importance"
    )


    try:

        importance_values = model.feature_importances_


        feature_importance_df = pd.DataFrame(
            {
                "Atribut": nota_cols,
                "Importance": importance_values,
            }
        ).sort_values(
            "Importance",
            ascending=False,
        )


        feature_importance_df[
            "Importance (%)"
        ] = (
            feature_importance_df[
                "Importance"
            ]
            * 100
        ).round(2)


        st.dataframe(
            feature_importance_df[
                [
                    "Atribut",
                    "Importance (%)",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )


        if go is not None:

            fig_importance = go.Figure()


            fig_importance.add_trace(
                go.Bar(
                    x=feature_importance_df[
                        "Importance (%)"
                    ],
                    y=feature_importance_df[
                        "Atribut"
                    ],
                    orientation="h",
                    text=feature_importance_df[
                        "Importance (%)"
                    ],
                    texttemplate="%{text:.2f}%",
                    textposition="auto",
                )
            )


            fig_importance.update_layout(
                title="Feature Importance",
                xaxis_title="Importance (%)",
                yaxis_title="Atribut",
                height=500,
            )


            st.plotly_chart(
                fig_importance,
                use_container_width=True,
            )

        else:

            st.bar_chart(
                feature_importance_df.set_index(
                    "Atribut"
                )[
                    "Importance (%)"
                ]
            )


    except Exception as e:

        st.warning(
            f"Feature importance la disponivel: {e}"
        )


    # ========================================================
    # 11. DECISION TREE VISUALIZATION
    # ========================================================

    st.markdown("---")

    st.subheader(
        "🌳 Vizualizasaun Decision Tree"
    )


    try:

        fig_tree, ax_tree = plt.subplots(
            figsize=(24, 12)
        )


        plot_tree(
            model,
            feature_names=nota_cols,
            class_names=CLASSES,
            filled=True,
            rounded=True,
            fontsize=8,
            ax=ax_tree,
        )


        ax_tree.set_title(
            "Decision Tree - Modelu Final"
        )


        st.pyplot(
            fig_tree,
            use_container_width=True,
        )


        plt.close(
            fig_tree
        )


    except Exception as e:

        st.warning(
            f"Decision Tree la bele vizualiza: {e}"
        )


# ============================================================
# TAB 3 - PREDICTION & DATA MANAGEMENT
# ============================================================

with tab3:

    st.header(
        "🔮 Prediksaun & Gestaun Dadus"
    )


    # ========================================================
    # EXISTING DATABASE RECORDS
    # ========================================================

    st.subheader(
        "💾 Dadus Rai iha Database"
    )


    current_extra_records = (
        load_extra_from_db()
    )


    if current_extra_records:

        df_db = pd.DataFrame(
            current_extra_records
        )


        st.dataframe(
            df_db,
            use_container_width=True,
            hide_index=True,
        )


        st.markdown(
            "### 🗑️ Hamoos Dadus"
        )


        delete_index = st.number_input(
            "Index dadus atu hamoos",
            min_value=0,
            max_value=max(
                0,
                len(current_extra_records) - 1,
            ),
            value=0,
            step=1,
        )


        if st.button(
            "🗑️ Delete Dadus",
            use_container_width=True,
        ):

            delete_extra_from_db_by_index(
                int(delete_index)
            )

            st.success(
                "Dadus hamoos ho susesu."
            )

            st.rerun()

    else:

        st.info(
            "Seidauk iha dadus extra iha database."
        )


    # ========================================================
    # NEW PREDICTION
    # ========================================================

    st.markdown("---")

    st.subheader(
        "🔮 Halo Prediksaun Foun"
    )


    with st.form(
        "prediction_form"
    ):

        pcol1, pcol2 = st.columns(2)


        with pcol1:

            nome_pessoal = st.text_input(
                "Naran Pessoal"
            )

            id_sigap = st.text_input(
                "ID SIGAP"
            )

            id_grp = st.text_input(
                "ID GRP"
            )

            sexo = st.selectbox(
                "Sexo",
                [
                    "Mane",
                    "Feto",
                ],
            )


        with pcol2:

            local_trabalho = st.text_input(
                "Local Trabalho"
            )

            cargo = st.text_input(
                "Kargu"
            )


        st.markdown(
            "### 📝 Atributu Avaliasaun"
        )


        input_values = {}


        score_cols = st.columns(4)


        for i, col in enumerate(nota_cols):

            with score_cols[i % 4]:

                input_values[col] = st.number_input(
                    col,
                    min_value=0.0,
                    max_value=100.0,
                    value=0.0,
                    step=1.0,
                )


        submit_prediction = st.form_submit_button(
            "🔮 Halo Prediksaun",
            use_container_width=True,
        )


   if submit_prediction:

    try:

        # Kria DataFrame ho 1 linha no 8 atributu
        input_df = pd.DataFrame(
            [[
                input_values["Asiduidade"],
                input_values["Pontualidade"],
                input_values["Produtividade"],
                input_values["Kualidade_Servisu"],
                input_values["Kooperasaun"],
                input_values["Inisiativa"],
                input_values["Disiplina"],
                input_values["Responsabilidade"],
            ]],
            columns=nota_cols
        )

        # Konverte hotu ba numeric
        input_df = input_df.apply(
            pd.to_numeric,
            errors="coerce"
        )

        # Verifika se iha valor mamuk
        if input_df.isnull().any().any():

            st.error(
                "Favor prienxe hotu valor 8 atributu avaliasaun."
            )

        else:

            # Halo prediction
            prediction_encoded = model.predict(
                input_df
            )

            prediction_label = le.inverse_transform(
                prediction_encoded.astype(int)
            )[0]

            st.success(
                f"Rezultadu Klasifikasaun: **{prediction_label}**"
            )

            # ---------------------------------------------
            # Rai dadus ba database
            # ---------------------------------------------

            record = {
                "nome_pessoal": nome_pessoal,
                "id_sigap": id_sigap,
                "id_grp": id_grp,
                "sexo": sexo,
                "local_trabalho": local_trabalho,
                "cargo": cargo,
                **input_values,
                "Rezultadu_Avaliasaun": prediction_label,
            }

            if id_sigap.strip() == "":

                st.warning(
                    "ID SIGAP tenke prienxe molok rai dadus."
                )

            else:

                try:

                    save_extra_to_db(record)

                    st.success(
                        "Dadus no rezultadu prediction "
                        "rai ona iha database."
                    )

                except Exception as e:

                    st.error(
                        f"Erro rai dadus iha database: {e}"
                    )

    except Exception as e:

        st.error(
            f"Erro iha prediction: {e}"
        )


            st.success(
                f"Rezultadu Klasifikasaun: **{prediction_label}**"
            )


            # ------------------------------------------------
            # Save to database
            # ------------------------------------------------

            record = {
                "nome_pessoal": nome_pessoal,
                "id_sigap": id_sigap,
                "id_grp": id_grp,
                "sexo": sexo,
                "local_trabalho": local_trabalho,
                "cargo": cargo,
                **input_values,
                "Rezultadu_Avaliasaun": prediction_label,
            }


            if id_sigap.strip() == "":

                st.warning(
                    "ID SIGAP tenke prienxe molok rai dadus."
                )

            else:

                try:

                    save_extra_to_db(
                        record
                    )

                    st.success(
                        "Dadus no rezultadu prediction "
                        "rai ona iha database."
                    )

                except Exception as e:

                    st.error(
                        f"Erro rai dadus iha database: {e}"
                    )


        except Exception as e:

            st.error(
                f"Erro iha prediction: {e}"
            )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Sistema Avaliasaun no Klasifikasaun Desempenhu "
    "Funsionariu iha Komisaun Funsaun Publika "
    "utiliza metode Decision Tree."
)

st.caption(
    "Dataset original: 215 records | "
    "Training: 172 records | "
    "Testing: 43 records | "
    "Input attributes: 8 | "
    "5-Fold Cross-Validation"
)
