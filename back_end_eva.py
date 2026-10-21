# Copyright (C) 2026  Simone Paesano
#
# This file is part of E.V.A. (Emergency Variant Analyzer & Forecaster),
# software companion to the paper:
#   "A Decision Support System based on Process Mining and Bag-of-Activities for Emergency Department Overcrowding"
#   Simone Paesano, Andrea Burattin, Maria Gabriella Grassia (2026)
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
#
# ---------------------------------------------------------------------------
# COMMERCIAL USE
# If you wish to use this software in a proprietary or closed-source product,
# or deploy it as a service without complying with the AGPL v3.0 copyleft
# obligations, a separate commercial license is available.
# Contact: Simone Paesano
#          simone.paesano@unina.it  |  simone.paesano20@gmail.com
# ---------------------------------------------------------------------------

import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler
from statsmodels.stats.proportion import proportion_confint
import pm4py
import graphviz
import matplotlib.pyplot as plt
import math
import matplotlib.ticker as ticker
from sklearn.model_selection import StratifiedKFold
from pm4py.algo.filtering.dfg import dfg_filtering
from streamlit import dataframe



# Initialize tools only once
stemmer = SnowballStemmer("italian")
it_stop_words = set(stopwords.words("italian"))


def get_filtered_data(path):
    df = pd.read_csv(path)
    df_unique_cases = df[['Case ID', 'variant_boa_index']].drop_duplicates()
    freq = df_unique_cases['variant_boa_index'].value_counts(normalize=True).sort_values(ascending=False)
    cum_sum = freq.cumsum()
    top_variants = cum_sum[cum_sum.shift(1, fill_value=0) < 0.85].index.tolist()  # shift(-1) is used to include the variant that pushes the cumulative sum above 0.85
    df_filtered = df[df['variant_boa_index'].isin(top_variants)].copy()
    df_filtered["Case ID"] = df_filtered["Case ID"].astype(str)
    return df_filtered.rename(columns={
        'case:sex': 'gender',
        'case:age_group': 'age_group',
        'triage:diagnosis_text': 'diag_text'
    })


def get_filtered_data_no_pareto(path):
    df = pd.read_csv(path)
    df = df[df["variant_boa_index"] < 23]
    df["Case ID"] = df["Case ID"].astype(str)
    return df.rename(columns={
        'case:sex': 'gender',
        'case:age_group': 'age_group',
        'triage:diagnosis_text': 'diag_text'
    })


# ---------------------------------------------------------------------------
# NLP
# ---------------------------------------------------------------------------
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

stemmer = SnowballStemmer("italian")
italian_stopwords = set(stopwords.words("italian"))
CUSTOM_STOPWORDS = {
    "paziente", "pz", "paz", "si", "che","ha", "ho", "il", "lo", "la", "i", "gli", "le",
    "un", "uno", "una", "del", "della", "dei", "al", "alla", "ai", "dal", "dalla", "dai",
    "con", "su", "per", "tra", "fra", "in", "di", "a", "da", "e", "ed",
    "dire", "fare", "vedere", "sentire", "rispondere", "chiamare", "ritornare", "tornare",
    "andare", "riferire", "lamentare", "giungere", "inviare", "accompagnare", "effettuare",
    "eseguire", "presentare", "avere", "essere", "stare", "recare", "rifiutare",
    "visione", "medica", "valutazione", "richiesta", "inviante", "mmg", "medico",
    "curante", "verosimile", "presenza", "riferita", "riferito", "accesso", "ps",
    "pronto", "soccorso", "ore", "ora", "minuti", "gg", "giorno", "giorni", "mese", "mesi",
    "consulenza", "visita", "controllo", "x", "xx", "xxx", "xxxxx", "nn", "ndd", "vedi", "v.s"
}
italian_stopwords.update(CUSTOM_STOPWORDS)
stemmed_stopwords = set([stemmer.stem(w) for w in italian_stopwords])


def italian_stem_tokenizer(text):
    if not text:
        return []
    text = str(text).lower()
    tokens = re.findall(r"\b\w+\b", text)
    return [stemmer.stem(token) for token in tokens]


def calculate_update_threshold(df_1):
    t_col = 'time:timestamp'
    if t_col not in df_1.columns:
        found = [c for c in df_1.columns if 'time' in c.lower() or 'timestamp' in c.lower()]
        if not found:
            return 30
        t_col = found[0]
    temp_df = df_1.copy()
    temp_df[t_col] = pd.to_datetime(temp_df[t_col])
    df_unique_patients = temp_df.sort_values(by=t_col).groupby('Case ID').first().reset_index()
    df_unique_patients['Hour'] = df_unique_patients[t_col].dt.hour
    df_unique_patients['Date_Only'] = df_unique_patients[t_col].dt.normalize()
    table = df_unique_patients.groupby(['Date_Only', 'Hour']).size().reset_index(name='visits_per_hour')
    table_2 = table.groupby('Date_Only')['visits_per_hour'].sum().reset_index(name='people_present')
    if table_2.empty:
        return 1
    return math.floor(table_2['people_present'].mean())


calcola_soglia_aggiornamento = calculate_update_threshold


# ---------------------------------------------------------------------------
# ML
# ---------------------------------------------------------------------------

def train_variant_model(df_log):
    df_subset = df_log.copy()
    n_cases = df_subset['Case ID'].nunique()
    print(f"Patients found for this profile: {n_cases}")
    if n_cases < 30:
        print("TOO FEW DATA: cannot create a reliable model.")
        return None
    df_cases = df_subset.groupby('Case ID')['diag_text'].first().reset_index()
    df_cases.rename(columns={'diag_text': 'text_mining'}, inplace=True)
    case_variant_map = df_subset[['Case ID', 'variant_boa_index']].drop_duplicates()
    print(case_variant_map.info())
    df_train = pd.merge(df_cases, case_variant_map, on='Case ID').dropna()
    X = df_train['text_mining'].values
    y = df_train['variant_boa_index'].values
    if len(np.unique(y)) > 1:
        try:
            ros = RandomOverSampler(random_state=42)
            X_res, y_res = ros.fit_resample(X.reshape(-1, 1), y)
            X = X_res.ravel()
            y = y_res
        except:
            print("Resampling saltato, uso dati originali.")
    print("Training in progress...")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = Pipeline([
        ('tfidf', TfidfVectorizer(tokenizer=italian_stem_tokenizer, token_pattern=None,
                                  stop_words=list(stemmed_stopwords), ngram_range=(1, 2), min_df=2)),
                                  
        ('clf', CalibratedClassifierCV(LinearSVC(class_weight='balanced'), cv=skf))
    ])
    model.fit(X, y)
    print("Specialist model ready!")
    return model


# ---------------------------------------------------------------------------
# GRAPH HELPERS – palette consistent with test_grafo_binomiale
# ---------------------------------------------------------------------------

_BG      = '#FFFFFF'
_C_START = '#1A7A4A'   # verde smeraldo  – nodi iniziali
_C_END   = '#A93226'   # rosso granato   – nodi finali
_C_BODY  = '#2C3E50'   # blu ardesia     – nodi intermedi
_C_LOOP  = '#6C3483'   # viola profondo  – self-loop


def _lerp(a, b, t):
    return min(255, max(0, int(a + (b - a) * t)))


def _prob_to_color(prob):
    """Grigio-azzurro (bassa prob) → ambra → rosso vivido (alta prob)."""
    if prob < 0.5:
        t = prob * 2
        r, g, b = _lerp(143, 240, t), _lerp(168, 165, t), _lerp(191, 0, t)
    else:
        t = (prob - 0.5) * 2
        r, g, b = _lerp(240, 214, t), _lerp(165, 50, t), _lerp(0, 47, t)
    return f"#{r:02X}{g:02X}{b:02X}"


def _duration_to_color(dur, dur_max):
    """Verde (veloce) → rosso (lento)."""
    t = (dur / dur_max) ** 0.5 if dur_max > 0 else 0
    r, g, b = _lerp(39, 192, t), _lerp(174, 57, t), _lerp(96, 43, t)
    return f"#{r:02X}{g:02X}{b:02X}"


def _freq_to_fillcolor(n, n_max):
    """Azzurro chiarissimo (raro) → blu navy (frequente), con correzione gamma."""
    t = (n / n_max) ** 0.6 if n_max > 0 else 0
    r, g, b = _lerp(235, 21, t), _lerp(245, 67, t), _lerp(251, 96, t)
    return f"#{r:02X}{g:02X}{b:02X}"


def _font_color(fill_hex):
    r, g, b = int(fill_hex[1:3], 16), int(fill_hex[3:5], 16), int(fill_hex[5:7], 16)
    lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    return '#1C1C1E' if lum > 0.45 else '#FFFFFF'


def _fmt_duration(seconds):
    """Secondi → stringa leggibile (es. 2h 15m, 45m, 30s)."""
    if seconds < 60:
        return f"{int(seconds)}s"
    elif seconds < 3600:
        return f"{int(seconds // 60)}m"
    else:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        return f"{h}h {m}m" if m > 0 else f"{h}h"




# ---------------------------------------------------------------------------
# GRAPHVIZ GRAPH BUILDER
# ---------------------------------------------------------------------------

def _build_dfg_graph(title, archi, act_count, start_activities, end_activities, n_casi):
    """
    Builds a graphviz.Digraph from a filtered pm4py DFG.

    archi: list of dicts with keys:
        'from', 'to', 'label', 'color', 'penwidth', 'fontcolor', 'style'
    """
    nodi_from  = {a['from'] for a in archi}
    nodi_to    = {a['to']   for a in archi}
    tutti_nodi = nodi_from | nodi_to
    nodi_start = set(start_activities.keys()) & tutti_nodi
    nodi_end   = set(end_activities.keys())   & tutti_nodi
    n_max      = max((act_count.get(n, 0) for n in tutti_nodi), default=1)

    dot = graphviz.Digraph(
        graph_attr={
            'rankdir':   'LR',
            'bgcolor':   _BG,
            'fontname':  'Helvetica',
            'fontsize':  '20',
            'label':     f'{title}\n{n_casi} casi',
            'labelloc':  't',
            'labeljust': 'c',
            'pad':       '1.0',
            'nodesep':   '1.1',
            'ranksep':   '2.2',
            'splines':   'spline',
        }
    )

    for nodo in sorted(tutti_nodi):
        n    = act_count.get(nodo, 0)
        fill = _freq_to_fillcolor(n, n_max)
        fc   = _font_color(fill)
        label = f"{nodo}\n{n}"

        base = dict(
            shape='box', style='filled,rounded',
            fillcolor=fill, fontcolor=fc,
            fontname='Helvetica', fontsize='20',
            margin='0.32,0.16', height='0.55',
        )
        if nodo in nodi_start:
            dot.node(nodo, label=label, color=_C_START, penwidth='3.5', **base)
        elif nodo in nodi_end:
            dot.node(nodo, label=label, color=_C_END,   penwidth='3.5', **base)
        else:
            dot.node(nodo, label=label, color=_C_BODY,  penwidth='1.6', **base)

    for a in archi:
        is_loop = a['from'] == a['to']
        edge_kw = dict(
            label     = a['label'],
            color     = a['color'],
            fontcolor = a.get('fontcolor', '#2C3E50'),
            penwidth  = a['penwidth'],
            fontname  = 'Helvetica',
            fontsize  = '20',
            arrowsize = '0.8',
            arrowhead = 'vee',
            style     = a.get('style', 'solid'),
        )
        if is_loop:
            edge_kw['constraint'] = 'false'
        dot.edge(a['from'], a['to'], **edge_kw)

    return dot

# --- COLOR PALETTE AND HELPERS ---
_BG      = '#FFFFFF'
_C_START = '#1A7A4A'   # emerald green
_C_END   = '#A93226'   # deep red
_C_BODY  = '#2C3E50'   # slate blue

def _lerp(a, b, t):
    return min(255, max(0, int(a + (b - a) * t)))

def _prob_to_color(prob):
    """Grigio-azzurro (bassa) -> ambra -> rosso (alta)."""
    if prob < 0.5:
        t = prob * 2
        r, g, b = _lerp(143, 240, t), _lerp(168, 165, t), _lerp(191, 0, t)
    else:
        t = (prob - 0.5) * 2
        r, g, b = _lerp(240, 214, t), _lerp(165, 50, t), _lerp(0, 47, t)
    return f"#{r:02X}{g:02X}{b:02X}"

def _duration_to_color(dur, dur_max):
    """Verde (veloce) -> rosso (lento)."""
    t = (dur / dur_max) ** 0.5 if dur_max > 0 else 0
    r, g, b = _lerp(39, 192, t), _lerp(174, 57, t), _lerp(96, 43, t)
    return f"#{r:02X}{g:02X}{b:02X}"

def _freq_to_fillcolor(n, n_max):
    """Azzurro chiarissimo -> blu navy."""
    t = (n / n_max) ** 0.6 if n_max > 0 else 0
    r, g, b = _lerp(235, 21, t), _lerp(245, 67, t), _lerp(251, 96, t)
    return f"#{r:02X}{g:02X}{b:02X}"

def _font_color(fill_hex):
    r, g, b = int(fill_hex[1:3], 16), int(fill_hex[3:5], 16), int(fill_hex[5:7], 16)
    lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    return '#1C1C1E' if lum > 0.45 else '#FFFFFF'

def _fmt_duration(seconds):
    if seconds < 60: return f"{int(seconds)}s"
    elif seconds < 3600: return f"{int(seconds // 60)}m"
    else:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        return f"{h}h {m}m" if m > 0 else f"{h}h"

def _filtra_dfg_mincount(dfg, n_casi, min_pct=0.05):
    soglia = max(1, int(n_casi * min_pct))
    return {k: v for k, v in dfg.items() if v >= soglia}

def _build_dfg_graph(title, archi, act_count, start_activities, end_activities, n_casi):
    dot = graphviz.Digraph(graph_attr={'rankdir': 'LR', 'bgcolor': _BG, 'fontname': 'Helvetica'})
    nodi = set()
    for a in archi:
        nodi.add(a['from']); nodi.add(a['to'])
    
    n_max = max((act_count.get(n, 0) for n in nodi), default=1)
    
    for nodo in sorted(nodi):
        n = act_count.get(nodo, 0)
        fill = _freq_to_fillcolor(n, n_max)
        color = _C_START if nodo in start_activities else (_C_END if nodo in end_activities else _C_BODY)
        dot.node(nodo, label=f"{nodo}\n{n}", shape='box', style='filled,rounded', 
                 fillcolor=fill, fontcolor=_font_color(fill), color=color, penwidth='2')
                 
    for a in archi:
        dot.edge(a['from'], a['to'], label=a['label'], color=a['color'], 
                 penwidth=a['penwidth'], style=a['style'], fontcolor=a['fontcolor'])
    return dot

# ---------------------------------------------------------------------------
# PROCESS MINING – frequency DFG (with probability + CI) and performance
# ---------------------------------------------------------------------------


def process_mine(df_input, variant_column_name, variants):
    # 1. DataFrame preparation
    dataframe = df_input.copy()
    mask_outcome = dataframe['Activity'].str.contains("OUTCOME|DISCHARGE", case=False, na=False)
    dataframe = dataframe[~mask_outcome]
    dataframe = pm4py.format_dataframe(dataframe, case_id='Case ID', activity_key='Activity', timestamp_key='Start Timestamp')
    
    # 2. Select predicted/filtered cases
    dataframe = dataframe[dataframe[variant_column_name].isin(variants)].copy()
    event_log = pm4py.convert_to_event_log(dataframe)

    # 3. Lead time statistics
    all_case_durations = pm4py.get_all_case_durations(event_log)
    if len(all_case_durations) > 0:
        s = pd.Series(all_case_durations)
        p90 = s.quantile(0.9)
        s_p90 = s[s <= p90]
        stats_df = pd.DataFrame({
            "Reference Metric": ["Average Lead Time", "Median Lead Time (50%)", "Limit Time (90th Percentile)"],
            "Duration (Hours)": [f"{round(s_p90.mean() / 3600, 1)} h", f"{round(s_p90.median() / 3600, 1)} h", f"{round(p90 / 3600, 1)} h"]
        })
    else:
        stats_df = pd.DataFrame({"Reference Metric": ["No data"], "Duration (Hours)": ["-"]})

    # 4. UNIQUE TOPOLOGY EXTRACTION (base DFG)
    topology_dfg_raw, start_activities, end_activities = pm4py.discover_dfg(event_log)
    act_count = pm4py.get_event_attribute_values(event_log, "Activity")
    n_cases = sum(start_activities.values())
    
    # Custom filter (min_pct=0.05 to avoid cutting traces)
    dfg_structure = _filtra_dfg_mincount(topology_dfg_raw, n_cases, min_pct=0.05)
    dfg_structure = {k: v for k, v in dfg_structure.items() if k[0] != k[1]}  # remove self-loops

    # 5. CASE-BASED MATHEMATICS (binomial)
    df_sorted = dataframe.sort_values(by=['Case ID', 'Start Timestamp'])
    debug_file_name = "debug_tracce_finali.xlsx"
    
    try:
        # Create a copy only for export so we do not alter the original dates
        df_export = df_sorted.copy()
        
        # Excel does not support timezone-aware datetimes, so convert them to strings
        for col in df_export.select_dtypes(include=['datetimetz', 'datetime']).columns:
            df_export[col] = df_export[col].astype(str)
            
        df_export.to_excel(debug_file_name, index=False)
        print(f"💾 Excel debug file saved successfully: {debug_file_name}")
    except Exception as e:
        print(f"⚠️ ERROR while saving Excel: {e}")
    df_sorted['Next Activity'] = df_sorted.groupby('Case ID')['Activity'].shift(-1)
    df_transitions = df_sorted.dropna(subset=['Next Activity'])
    unique_trans = df_transitions.drop_duplicates(subset=['Case ID', 'Activity', 'Next Activity'])
    unique_sources = unique_trans.drop_duplicates(subset=['Case ID', 'Activity'])
    denominators = unique_sources.groupby('Activity')['Case ID'].nunique().to_dict()
    numerators = unique_trans.groupby(['Activity', 'Next Activity'])['Case ID'].nunique().to_dict()
    # =====================================================================
    # --- DEBUG CHECK: REAL CLINICAL PATHS IN ANALYSIS ---
    # =====================================================================

    print(f"\n{'='*60}")
    print("🔍 DEBUG CHECK: REAL CLINICAL PATHS IN ANALYSIS")
    print(f"{'='*60}")
    
    # Group activities into chronologically ordered lists for each patient
    debug_paths = df_sorted.groupby('Case ID')['Activity'].apply(list)
    
    # Print each trace with its step count
    for case_id, path in debug_paths.items():
        path_string = ' ➔ '.join(path)
        print(f"Patient [{case_id}] (Steps: {len(path)}):\n   {path_string}\n")
        
    print(f"Total unique patients in this subset: {len(debug_paths)}")
    print(f"{'='*60}\n")

    # 6. FREQUENCY GRAPH BUILD
    archi_freq = []
    for (src, tgt) in dfg_structure.keys():
        k = numerators.get((src, tgt), 0)
        n = denominators.get(src, 1)
        prob = k / n if n > 0 else 0
        if n > 0:
            lower, upper = proportion_confint(count=k, nobs=n, alpha=0.05, method='wilson')
            ci_h = (upper - lower) / 2
        else: ci_h = 0.0
        
        archi_freq.append({
            'from': src, 'to': tgt, 'label': f"{prob:.1%} ±{ci_h:.1%}",
            'color': _prob_to_color(prob), 'fontcolor': '#2C3E50',
            'penwidth': str(round(1.0 + prob * 4.5, 2)), 'style': 'dashed' if ci_h > 0.15 else 'solid',
        })
    g_freq = _build_dfg_graph('Frequency Map', archi_freq, act_count, start_activities, end_activities, n_cases)

    # 7. PERFORMANCE GRAPH BUILD (aligned with the structure above)
    perf_dfg, sa_p, ea_p = pm4py.discover_performance_dfg(event_log, perf_aggregation_key="median")
    dfg_perf_aligned = {k: perf_dfg.get(k, 0) for k in dfg_structure.keys()}
    
    # max() computed only on present values to avoid division by zero if all edges have zero duration
    dur_max = max(dfg_perf_aligned.values()) if any(dfg_perf_aligned.values()) else 1
    
    archi_perf = []
    for (src, tgt), dur in dfg_perf_aligned.items():
        # If dur is 0 or missing, assign a minimum value for correct gradient visualization
        display_dur = dur if dur > 0 else 0.1
        archi_perf.append({
            'from': src, 'to': tgt, 'label': _fmt_duration(dur),
            'color': _duration_to_color(display_dur, dur_max), 'fontcolor': '#2C3E50',
            'penwidth': str(round(1.0 + (display_dur / dur_max) * 4.5, 2)), 'style': 'solid',
        })
        
    # Use start_activities and end_activities from step 4 to keep the same green/red nodes as in the frequency graph
    g_perf = _build_dfg_graph('Performance Map', archi_perf, act_count, start_activities, end_activities, n_cases)
    return stats_df, g_freq, g_perf

# ---------------------------------------------------------------------------
# ML CLASSIFICATION
# ---------------------------------------------------------------------------

def classify_text_variant_ml(text_input, model, df_log):
    print(f"\n--- ML CLASSIFICATION INPUT: '{text_input}' ---")
    try:
        probas = model.predict_proba([text_input])[0]
    except Exception as e:
        print(f"Prediction error: {e}")
        return []
    top_k_indices = probas.argsort()[-3:][::-1]
    classes = model.classes_
    selected_variants = []
    print("Predicted variants (Top 3):")
    for rank, idx in enumerate(top_k_indices):
        variant_id = classes[idx]
        score = probas[idx]
        example_str = df_log[df_log['variant_boa_index'] == variant_id]['variant_boa'].iloc[0]
        print(f"   #{rank+1} Variant {variant_id} (Confidence: {score:.1%})")
        print(f"       Seq: {example_str[:60]}...")
        selected_variants.append(variant_id)
    mask = df_log['variant_boa_index'].isin(selected_variants)
    result_cases = df_log[mask]['Case ID'].unique()
    final_list = result_cases.tolist()
    print(f"-> Selected {len(final_list)} cases for analysis.")
    return final_list


def apply_filters(df, case_ids, sev, gen, age):
    def filter_internal(df_in, cases, s, g, a):
        mask = df_in['Case ID'].isin(cases)
        if s: mask = mask & (df_in['triage_entry_severity'] == s)
        if g: mask = mask & (df_in['gender'] == g)
        if a: mask = mask & (df_in['age_group'] == a)
        return df_in[mask]['Case ID'].unique().tolist()

    # Attempt 1: Full Match
    final_cases = filter_internal(df, case_ids, sev, gen, age)
    if len(final_cases) > 0:
        return final_cases, "FULL MATCH (All filters applied)"

    # Attempt 2: Relax age
    final_cases = filter_internal(df, case_ids, sev, gen, None)
    if len(final_cases) > 0:
        return final_cases, "PARTIAL MATCH (Age ignored due to limited cases)"

    # Attempt 3: Relax gender
    final_cases = filter_internal(df, case_ids, sev, None, None)
    if len(final_cases) > 0:
        return final_cases, "PARTIAL MATCH (Age and gender ignored)"

    # Attempt 4: Text-only ML
    case_list = case_ids.tolist() if hasattr(case_ids, 'tolist') else list(case_ids)
    return case_list, "TEXT ONLY (Showing only cases similar to the text to avoid errors)"


applica_filtri = apply_filters