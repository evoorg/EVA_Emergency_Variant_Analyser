# Copyright (C) 2026  Simone Paesano
#
# This file is part of E.V.A. (Emergency Variant Analyser),
# software companion to the paper (in preparation, to be submitted to PLOS ONE):
#   "A Decision Support System based on Process Mining and Bag-of-Activities for Emergency Department Overcrowding"
#   Simone Paesano, Andrea Burattin, Maria Gabriella Grassia (2026)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import streamlit as st
import os
import matplotlib.pyplot as plt
import pm4py
from back_end_eva import get_filtered_data, calculate_update_threshold, train_variant_model, process_mine, classify_text_variant_ml, apply_filters
import graphviz
st.set_page_config(page_title="E.V.A. Dashboard", layout="wide")

# --- CUSTOM CSS: DARK THEME WITH #573C68 BORDERS ---
st.markdown(f"""
    <style>
    /* General deep space blue background */
    .stApp {{ background-color: #223244; }}
    
    /* General vanilla cream text */
    h1, h2, h3, h4, p, span, label, div {{ color: #F4ECD6 !important; }}

    /* 1. TOP BAR (HEADER) */
    header[data-testid="stHeader"] {{
        background-color: #573C68 !important; 
    }}

    /* 2. FORM BOX - Purple border #573C68 */
    div[data-testid="stForm"] {{
        background-color: #223244 !important;
        border: 4px solid #573C68 !important; /* New purple: #573C68 */
        border-radius: 15px;
        padding: 30px;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.3);
    }}
    
    /* 3. INPUT FIELDS - Purple border */
    .stTextArea textarea {{
        background-color: #223244 !important;
        color: #F4ECD6 !important;
        border: 2px solid #573C68 !important; /* New purple */
    }}
    
    div[data-baseweb="select"] > div {{
        background-color: #223244 !important;
        color: #F4ECD6 !important;
        border: 2px solid #573C68 !important; /* New purple */
    }}
    
    /* Open dropdown menu */
    ul[data-baseweb="menu"] {{
        background-color: #223244 !important;
        border: 2px solid #573C68 !important;
    }}
    li[role="option"] {{
        color: #F4ECD6 !important;
    }}
    li[role="option"]:hover {{
        background-color: #573C68 !important; /* Hover in new purple */
    }}

    /* Placeholder text */
    ::placeholder {{
        color: #F4ECD6 !important;
        opacity: 0.5 !important;
    }}

    /* --- BUTTON: purple background, cream text --- */
    .stButton>button, div[data-testid="stFormSubmitButton"]>button {{
        background-color: #573C68 !important;
        color: #F4ECD6 !important;
        border-radius: 8px !important;
        font-weight: bold !important;
        border: 2px solid #573C68 !important;
        transition: 0.3s;
    }}
    .stButton>button p, div[data-testid="stFormSubmitButton"]>button p {{
        color: #F4ECD6 !important;
    }}
    .stButton>button:hover, div[data-testid="stFormSubmitButton"]>button:hover {{
        background-color: #1EAE9E !important; /* Teal on hover */
        border-color: #1EAE9E !important;
        color: #223244 !important;
    }}
    .stButton>button:hover p, div[data-testid="stFormSubmitButton"]>button:hover p {{
        color: #223244 !important;
    }}

    /* --- ALERT BOXES (e.g. filtering level): dark background, readable text --- */
    div[data-testid="stAlert"], div[data-testid="stAlertContainer"] {{
        background-color: #1d4a4f !important;
        border-radius: 8px !important;
    }}
    div[data-testid="stAlertContainer"] {{
        border: 1px solid #1EAE9E !important;
    }}
    div[data-testid="stAlert"] p {{
        color: #F4ECD6 !important;
    }}

    /* DARK TABLE STYLE */
    div[data-testid="stTable"] {{
        background-color: #223244 !important;
        border-radius: 10px !important;
        overflow: hidden !important; 
        border: 2px solid #573C68 !important; /* Purple border */
    }}
    div[data-testid="stTable"] th {{
        color: #F4ECD6 !important; 
        background-color: #573C68 !important; /* Purple header */
        font-weight: bold !important;
        border-bottom: none !important;
    }}
    div[data-testid="stTable"] td {{
        color: #F4ECD6 !important; 
        background-color: #223244 !important;
        border-bottom: 1px solid rgba(244, 236, 214, 0.1) !important;
    }}
    </style>
""", unsafe_allow_html=True)

# --- DATA LOAD ---

@st.cache_data
def load_app_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, "log_example.csv")
    return get_filtered_data(path)

df = load_app_data()
update_threshold = 50 #calculate_update_threshold(df)

# --- HEADER DASHBOARD ---
st.markdown("<h1 style='text-align: center;'>E.V.A.</h1>", unsafe_allow_html=True)
st.markdown(f"<p style='text-align: center; color: #F4ECD6 !important; opacity: 0.8;'>Emergency Variant Analyser | Threshold: <b style='color: #1EAE9E;'>{update_threshold}</b></p>", unsafe_allow_html=True)

# --- INPUT SECTION ---
with st.form("clinical_parameters"):
    st.markdown("<h4 style='margin-top:0;'>Clinical Data Entry</h4>", unsafe_allow_html=True)
    case_description = st.text_area("Patient Anamnesis", placeholder="Enter patient clinical description...")
    
    col_sev, col_gen, col_age = st.columns(3)
    with col_sev:
        severity = st.selectbox("Triage Code", options=df['triage_entry_severity'].dropna().unique())
    with col_gen:
        gender = st.selectbox("Gender", options=df['gender'].dropna().unique())
    with col_age:
        age_group = st.selectbox("Age Group", options=sorted(df['age_group'].dropna().unique()))
    
    submit = st.form_submit_button("Run Path Analysis")

# --- RESULTS ---
if submit:
    if st.session_state.get('model_ready') is None:
        with st.spinner("Initializing Model..."):
            st.session_state.model_ready = train_variant_model(df)

    if st.session_state.model_ready:
        probas = st.session_state.model_ready.predict_proba([case_description])[0]
        top_k_indices = probas.argsort()[-3:][::-1]
        classes = st.session_state.model_ready.classes_
        top_3_sum = sum(probas[top_k_indices])
        
        base_cases = classify_text_variant_ml(case_description, st.session_state.model_ready, df)
        final_cases, filter_level = apply_filters(df, base_cases, severity, gender, age_group)
        st.success(f"✅ Filtering Level: **{filter_level}** (Sample: {len(final_cases)} cases)")
        
        if len(final_cases) > 0:
            stats_df, img_f, img_p = process_mine(df, "Case ID", final_cases)

            # 1. Path Analysis
            st.markdown("<h2 style='text-align: center; margin-top: 40px;'>Path Analysis & Forecasting</h2>", unsafe_allow_html=True)
            t_f, t_p = st.tabs(["Frequency Map", "Performance Map"])
            
            with t_f: st.graphviz_chart(img_f, width='stretch')
            with t_p: st.graphviz_chart(img_p, width='stretch')

            # 2. Table
            st.markdown("<h4 style='margin-top: 30px;'>Throughput Time Reference</h4>", unsafe_allow_html=True)
            st.table(stats_df)
            
            st.markdown("<br>", unsafe_allow_html=True)

            # 3. Predictor Details
            st.markdown("<h4>Predictive Model Details</h4>", unsafe_allow_html=True)
            ctot, c1, c2, c3 = st.columns([1.2, 2, 2, 2])
                      
            # Slightly compress the columns to keep them more compact
            ctot, c1, c2, c3 = st.columns([1, 1.5, 1.5, 1.5])
            
            with ctot:
                # Smaller, centered total confidence box
                st.markdown(f"""<div style="background-color: #573C68; padding: 10px; border-radius: 8px; text-align: center; color: #F4ECD6; border: 1px solid #573C68;">
                    <span style="font-size: 10px; opacity: 0.9; letter-spacing: 0.5px; display: block; margin-bottom: 2px;">CONFIDENCE</span>
                    <span style="font-size: 20px; font-weight: bold; line-height: 1;">{top_3_sum:.1%}</span>
                    </div>""", unsafe_allow_html=True)
            
            vcols = [c1, c2, c3]
            for i, idx in enumerate(top_k_indices):
                with vcols[i]:
                    # Variant box: flex layout to place the text on the left and the score on the right
                    st.markdown(f"""<div style="background-color: #223244; padding: 10px 12px; border-radius: 8px; border: 1px solid #573C68; border-left: 4px solid #573C68; display: flex; justify-content: space-between; align-items: center; box-shadow: 1px 1px 4px rgba(0,0,0,0.15);">
                        <div style="line-height: 1.2;">
                            <span style="color: #F4ECD6; font-size: 11px; font-weight: bold;">RANK #{i+1}</span><br>
                            <span style="color: #F4ECD6; font-size: 10px; opacity: 0.6;">VARIANT ID: {classes[idx]}</span>
                        </div>
                        <div style="color: #F4ECD6; font-size: 18px; font-weight: bold;">
                            {probas[idx]:.1%}
                        </div>
                        </div>""", unsafe_allow_html=True)