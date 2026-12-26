import itertools
import time

import folium
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from streamlit_folium import st_folium

from src.pipeline import build_system
from src.preprocessing import build_preprocessor, split_grouped, NUMERIC_FEATURES, TARGET
from src.route_network import CO2_PER_KG_FUEL, AERO_EXPONENT

st.set_page_config(
    page_title="Flight Fuel, Weather & Route Optimizer",
    page_icon="✈️", layout="wide", initial_sidebar_state="expanded",
)

st.markdown("""
<style>
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: #0f0f1a; }

section[data-testid="stSidebar"] {
    background-color: #0f0f1a !important;
    border-right: 1px solid #1e1e2e;
    padding-top: 1.5rem;
}
section[data-testid="stSidebar"] .block-container { padding: 0 1rem; }
.sidebar-title {
    font-size: 1.1rem; font-weight: 700; color: #ffffff;
    margin-bottom: 1.2rem; padding-bottom: 0.6rem;
    border-bottom: 1px solid #2d2d3d;
}
.sidebar-label {
    font-size: 0.68rem; font-weight: 700;
    letter-spacing: 0.1em; color: #6b7280;
    text-transform: uppercase; margin: 0 0 0.3rem 0;
}
.input-group {
    background-color: #13131f;
    border: 1px solid #2d2d3d;
    border-radius: 10px;
    padding: 0.7rem 0.9rem 0.5rem 0.9rem;
    margin-bottom: 0.7rem;
}
div[data-baseweb="select"] > div {
    background-color: #13131f !important;
    border: 1px solid #3b3b5c !important;
    border-radius: 8px !important;
    color: #ffffff !important;
}
div[data-baseweb="select"] svg { fill: #9ca3af !important; }
div[data-testid="stSlider"] div[role="slider"] {
    background-color: #ef4444 !important;
    border: 2px solid #ffffff !important;
}
.slider-row {
    display: flex; justify-content: space-between;
    font-size: 0.72rem; color: #6b7280; margin-top: -0.3rem;
}
.main-title {
    font-size: 2.6rem; font-weight: 900; color: #ffffff;
    margin-bottom: 0.2rem; line-height: 1.15; letter-spacing: -0.02em;
}
.main-sub { font-size: 0.82rem; color: #6b7280; margin-bottom: 1rem; }
.speed-banner {
    background: linear-gradient(135deg, #166534 0%, #15803d 100%);
    border-radius: 8px; padding: 0.9rem 1.4rem; margin-bottom: 1.2rem;
    border: 1px solid #16a34a;
}
.speed-banner span { font-size: 1.35rem; font-weight: 700; color: #ffffff; }
.metric-row { display: flex; gap: 0.8rem; margin-bottom: 1.4rem; }
.metric-card {
    flex: 1; background-color: #13131f;
    border: 1px solid #1e1e2e; border-radius: 8px; padding: 0.9rem 1.1rem;
}
.metric-label {
    font-size: 0.65rem; font-weight: 700;
    letter-spacing: 0.1em; color: #6b7280;
    text-transform: uppercase; margin-bottom: 0.5rem;
}
.metric-value { font-size: 1.45rem; font-weight: 700; color: #4ade80; line-height: 1.1; }
.section-heading {
    font-size: 1.0rem; font-weight: 700;
    color: #ffffff; margin: 1.4rem 0 0.7rem 0;
}
.route-table { width: 100%; border-collapse: collapse; margin-bottom: 1rem; }
.route-table th {
    background-color: #13131f; color: #6b7280;
    font-size: 0.65rem; font-weight: 700;
    letter-spacing: 0.08em; text-transform: uppercase;
    padding: 0.6rem 0.8rem; border-bottom: 1px solid #1e1e2e; text-align: left;
}
.route-table td {
    color: #e2e8f0; font-size: 0.82rem;
    padding: 0.55rem 0.8rem; border-bottom: 1px solid #1a1a2a;
}
.route-table tr:hover td { background-color: #1a1a2e; }
button[data-baseweb="tab"] {
    font-size: 0.82rem !important; color: #9ca3af !important;
    padding: 0.5rem 0.8rem !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #ffffff !important; border-bottom: 2px solid #ef4444 !important;
}
.big-metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; }
.big-metric-card {
    flex: 1; background-color: #13131f;
    border: 1px solid #1e1e2e; border-radius: 8px; padding: 0.9rem 1.1rem;
}
.big-label {
    font-size: 0.65rem; font-weight: 700;
    letter-spacing: 0.1em; color: #6b7280;
    text-transform: uppercase; margin-bottom: 0.4rem;
}
.big-value { font-size: 1.9rem; font-weight: 700; color: #ffffff; }
.grad-block {
    background-color: #111827; border-left: 4px solid #3b82f6;
    border-radius: 6px; padding: 1rem 1.3rem;
    font-family: 'Courier New', monospace;
    font-size: 0.82rem; color: #e2e8f0; line-height: 1.8;
    margin: 0.8rem 0 1.2rem 0;
}
.encode-box {
    background-color: #13131f; border: 1px solid #1e1e2e;
    border-radius: 8px; padding: 1rem 1.2rem; margin-bottom: 0.8rem;
}
.encode-title {
    font-size: 0.75rem; font-weight: 700; color: #60a5fa;
    text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.6rem;
}
p, li, span, label { color: #e2e8f0; }
h1,h2,h3,h4 { color: #ffffff; }
hr { border-color: #1e1e2e; }
code {
    background-color: #1e1e2e; color: #a5f3fc;
    padding: 0.1rem 0.4rem; border-radius: 4px; font-size: 0.82rem;
}
</style>
""", unsafe_allow_html=True)

PLOT_THEME = dict(
    plot_bgcolor='#0f0f1a', paper_bgcolor='#0f0f1a',
    font=dict(color='#e2e8f0', size=11),
    xaxis=dict(gridcolor='#1e1e2e', linecolor='#1e1e2e'),
    yaxis=dict(gridcolor='#1e1e2e', linecolor='#1e1e2e'),
    margin=dict(l=40, r=20, t=40, b=40),
)


def path_metrics(network, path, aircraft):
    ref  = network.aircraft_ref[aircraft]
    legs = list(zip(path[:-1], path[1:]))
    dist = sum(network.graph[u][v]['distance_km'] for u, v in legs)
    fuel = sum(network.graph[u][v]['efficiency'] * ref *
               network.graph[u][v]['distance_km'] for u, v in legs)
    return dist, fuel


@st.cache_resource(show_spinner="Loading data and training models (first run only)...")
def load_everything():
    system = build_system()
    df = system['df']
    X_train, X_test, y_train, y_test, _ = split_grouped(df)

    baselines = []
    for name, est in [
        ("Linear Regression (baseline)", LinearRegression()),
        ("Random Forest, 50 trees (baseline)",
         RandomForestRegressor(n_estimators=50, min_samples_leaf=5,
                               n_jobs=-1, random_state=42)),
    ]:
        pipe = Pipeline([('pre', build_preprocessor()), ('reg', est)])
        t0   = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        pred  = pipe.predict(X_test)
        baselines.append({
            'model': name,
            'r2':   r2_score(y_test, pred),
            'mae':  mean_absolute_error(y_test, pred),
            'rmse': float(np.sqrt(mean_squared_error(y_test, pred))),
            'mse':  float(mean_squared_error(y_test, pred)),
            'fit_s': fit_s,
        })

    y_pred_test = system['model'].best_model.predict(X_test)
    return system, y_test, y_pred_test, baselines


system, y_test, y_pred_test, baselines = load_everything()
df       = system['df']
metrics  = system['metrics']
network  = system['network']
airports = network.airports
codes    = sorted(airports, key=lambda c: airports[c]['name'])
ac_list  = sorted(network.aircraft_ref)


def label(c):
    return f"{c} - {airports[c]['name']}"


# ── SIDEBAR ──────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-title">Flight inputs</div>',
                unsafe_allow_html=True)

    st.markdown('<div class="input-group"><div class="sidebar-label">ORIGIN</div>',
                unsafe_allow_html=True)
    origin = st.selectbox("_o", codes, index=0, format_func=label,
                          key="origin", label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="input-group"><div class="sidebar-label">DESTINATION</div>',
                unsafe_allow_html=True)
    destination = st.selectbox("_d", codes, index=min(1, len(codes)-1),
                               format_func=label, key="dest",
                               label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="input-group"><div class="sidebar-label">AIRCRAFT</div>',
                unsafe_allow_html=True)
    aircraft = st.selectbox("_a", ac_list, index=0, key="ac",
                            label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="input-group"><div class="sidebar-label">FUEL PRIORITY (% FUEL)</div>',
                unsafe_allow_html=True)
    fuel_priority = st.slider("_fp", 0, 100, 70, 5, key="fp",
                              label_visibility="collapsed")
    st.markdown('<div class="slider-row"><span>0</span><span>100</span></div></div>',
                unsafe_allow_html=True)

# ── GUARD ────────────────────────────────────────────────
if origin == destination:
    st.error("Departure and arrival airports must be different.")
    st.stop()

# ── ROUTING & SPEED PROFILE ──────────────────────────────
try:
    fuel_route = network.route(origin, destination, criterion='fuel', aircraft=aircraft)
except ValueError as e:
    st.error(str(e))
    st.stop()

profile      = network.speed_profile(fuel_route, fuel_priority_percent=fuel_priority)
nominal_fuel = fuel_route['fuel_kg']
opt_fuel     = profile['optimized_fuel_kg']
fuel_saved   = nominal_fuel - opt_fuel
time_saved   = fuel_route['time_min'] - profile['optimized_time_min']
total_co2    = opt_fuel * CO2_PER_KG_FUEL
co2_saved    = fuel_saved * CO2_PER_KG_FUEL

candidates = [("A* Optimal Fuel & CO\u2082 Path", fuel_route['path'])]
try:
    for p in itertools.islice(
            nx.shortest_simple_paths(network.graph, origin, destination,
                                     weight='distance_km'), 4):
        if p != fuel_route['path'] and len(candidates) < 3:
            candidates.append((
                "Direct Great-Circle Shortest Path"
                if len(candidates) == 1 else "Balanced Airway Bypass Route", p))
except nx.NetworkXNoPath:
    pass

# ── HEADER ───────────────────────────────────────────────
st.markdown('<p class="main-title">Flight Fuel, CO\u2082 Weather &amp; Route Optimizer</p>',
            unsafe_allow_html=True)
st.markdown(
    '<p class="main-sub">End-to-End AI &amp; Machine Learning Pipeline: '
    'Speed Profile Optimization &amp; Route Pathfinding.</p>',
    unsafe_allow_html=True)

st.markdown(
    f'<div class="speed-banner"><span>'
    f'Recommended speed: {profile["speed_kmh"]:.0f} km/h'
    f'</span></div>', unsafe_allow_html=True)

# ── METRIC CARDS ─────────────────────────────────────────
st.markdown(f"""
<div class="metric-row">
  <div class="metric-card">
    <div class="metric-label">FUEL SAVED</div>
    <div class="metric-value">{fuel_saved:,.1f} kg</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">CO\u2082 REDUCTION</div>
    <div class="metric-value">{co2_saved:,.1f} kg CO\u2082</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">TIME SAVED</div>
    <div class="metric-value">{time_saved:,.1f} min</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">TOTAL EMISSION</div>
    <div class="metric-value">{total_co2:,.1f} kg CO\u2082</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── ROUTE TABLE ──────────────────────────────────────────
st.markdown(
    '<p class="section-heading">Top 3 Optimal Route Options Breakdown \U0001f517</p>',
    unsafe_allow_html=True)

a_dist, a_fuel = path_metrics(network, candidates[0][1], aircraft)
a_co2 = a_fuel * CO2_PER_KG_FUEL

rows_html = ""
for n, (rtype, path) in enumerate(candidates, 1):
    dist, fuel = path_metrics(network, path, aircraft)
    co2  = fuel * CO2_PER_KG_FUEL
    t_h  = dist / network.cruise_kmh
    saving = a_co2 - co2
    rows_html += f"""
    <tr>
      <td>{n}</td><td>{rtype}</td><td>{' \u2192 '.join(path)}</td>
      <td>{dist:,.0f}</td><td>{network.cruise_kmh:.0f}</td><td>{t_h:.2f}</td>
      <td>{fuel:,.0f} kg</td><td>{co2:,.0f} kg CO\u2082</td>
      <td>{saving:+,.0f} kg CO\u2082</td>
    </tr>"""

st.markdown(f"""
<table class="route-table">
  <thead><tr>
    <th>#</th><th>ROUTE TYPE</th><th>ROUTE PATH</th>
    <th>DISTANCE KM</th><th>SPEED KM/H</th><th>TIME H</th>
    <th>FUEL CONSUMPTION</th><th>CO\u2082 EMISSIONS</th><th>CO\u2082 SAVINGS</th>
  </tr></thead>
  <tbody>{rows_html}</tbody>
</table>
""", unsafe_allow_html=True)

# ── TABS ─────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "\U0001f5fa\ufe0f Interactive Map (Leaflet)",
    "\U0001f33f CO\u2082 & Speed Sensitivity Analysis",
    "\U0001f9f9 Data Cleaning & Encoding Examples (EDA)",
    "\U0001f3af Model Performance & Gradient Descent",
])

with tab1:
    fmap = folium.Map(location=[50.0, 10.0], zoom_start=3, tiles="OpenStreetMap")
    colours = ["green", "orange", "blue"]
    all_lats, all_lons = [], []
    for idx, (name, path) in enumerate(candidates):
        coords = [(airports[c]['lat'], airports[c]['lon'])
                  for c in path if c in airports]
        all_lats += [c[0] for c in coords]
        all_lons += [c[1] for c in coords]
        folium.PolyLine(coords, color=colours[idx % len(colours)],
                        weight=5 if idx == 0 else 3,
                        opacity=0.9, tooltip=name).add_to(fmap)
    for code in candidates[0][1]:
        if code in airports:
            folium.Marker(
                (airports[code]['lat'], airports[code]['lon']),
                popup=label(code),
                icon=folium.Icon(color="green", icon="plane", prefix="fa"),
            ).add_to(fmap)
    if len(all_lats) >= 2:
        fmap.fit_bounds([[min(all_lats), min(all_lons)],
                         [max(all_lats), max(all_lons)]])
    st_folium(fmap, width=1300, height=450)

with tab2:
    table  = profile['table']
    speeds = table['speed_kmh']
    fuels  = table['fuel_kg']
    co2s   = fuels * CO2_PER_KG_FUEL
    col1, col2 = st.columns(2)
    with col1:
        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(x=speeds, y=fuels, mode='lines+markers',
                                   line=dict(color='#00bcd4', width=2.5),
                                   marker=dict(color='#00bcd4', size=5), name='Fuel'))
        fig_f.add_vline(x=profile['speed_kmh'], line_dash='dash', line_color='#ef4444',
                        annotation_text=f"Recommended {profile['speed_kmh']:.0f} km/h",
                        annotation_font_color='#ef4444')
        fig_f.update_layout(title="Speed vs. Fuel Consumption Curve",
                            xaxis_title="Flight Speed (km/h)",
                            yaxis_title="Segment Fuel (kg)", **PLOT_THEME)
        st.plotly_chart(fig_f, use_container_width=True)
    with col2:
        fig_c = go.Figure()
        fig_c.add_trace(go.Scatter(x=speeds, y=co2s, mode='lines+markers',
                                   line=dict(color='#4ade80', width=2.5),
                                   marker=dict(color='#4ade80', size=5), name='CO\u2082'))
        fig_c.add_vline(x=profile['speed_kmh'], line_dash='dash', line_color='#ef4444')
        fig_c.update_layout(title="Speed vs. CO\u2082 Carbon Emissions Curve",
                            xaxis_title="Flight Speed (km/h)",
                            yaxis_title="CO\u2082 Emissions (kg)", **PLOT_THEME)
        st.plotly_chart(fig_c, use_container_width=True)

with tab3:
    st.markdown("### Data Cleaning Summary")
    st.markdown(f"""
- Raw rows: **{system['n_raw']:,}** | After removing outside-window rows: **{system['n_rows']:,}** | Flights: **{system['n_flights']:,}**
- Route network: **{network.stats['airports']}** airports, **{network.stats['pairs_used']}** pairs (min 3 flights each)
- Encoding: `aircraft_type` \u2192 one-hot; numeric features \u2192 median-imputed + StandardScaler
""")
    st.markdown("---")
    st.markdown("#### One-Hot Encoding Example")
    st.markdown("The `aircraft_type` column contains categorical labels. "
                "Each category is converted to a binary column so the model can use it numerically.")
    ac_types = sorted(df['aircraft_type'].unique())
    ohe_before = pd.DataFrame({'aircraft_type': ac_types})
    ohe_dict = {f"aircraft_type_{a}": [1 if a2 == a else 0 for a2 in ac_types]
                for a in ac_types}
    ohe_after = pd.DataFrame(ohe_dict)
    col_ohe1, col_ohe2 = st.columns([1, 2])
    with col_ohe1:
        st.markdown('<div class="encode-box"><div class="encode-title">Before (raw)</div>',
                    unsafe_allow_html=True)
        st.dataframe(ohe_before, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with col_ohe2:
        st.markdown('<div class="encode-box"><div class="encode-title">After one-hot encoding</div>',
                    unsafe_allow_html=True)
        st.dataframe(ohe_after, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("#### StandardScaler Normalisation Example")
    st.markdown("Numeric features are scaled to zero mean and unit variance: "
                "`z = (x \u2212 \u03bc) / \u03c3`. Prevents large features dominating small ones.")
    sample_cols = ['flight_duration_min', 'route_distance_km',
                   'origin_elevation_m', 'segment_duration_s']
    sample_raw    = df[sample_cols].head(5).copy()
    sample_scaled = (sample_raw - sample_raw.mean()) / sample_raw.std()
    col_sc1, col_sc2 = st.columns(2)
    with col_sc1:
        st.markdown('<div class="encode-box"><div class="encode-title">Before scaling (raw values)</div>',
                    unsafe_allow_html=True)
        st.dataframe(sample_raw.round(2), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with col_sc2:
        st.markdown('<div class="encode-box"><div class="encode-title">After StandardScaler (z-scores)</div>',
                    unsafe_allow_html=True)
        st.dataframe(sample_scaled.round(4), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("#### Feature Summary Statistics")
    desc = df.describe().T.rename(columns={
        'count': 'Count', 'mean': 'Mean', 'std': 'Std Dev', 'min': 'Min',
        '25%': 'Q1', '50%': 'Median', '75%': 'Q3', 'max': 'Max',
    })
    st.dataframe(desc.style.format("{:.2f}"), use_container_width=True)
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        fig_hist = px.histogram(df, x=TARGET, nbins=40,
                                title="Target Distribution: Fuel Burn Rate (kg/s)",
                                color_discrete_sequence=['#2563EB'])
        fig_hist.update_layout(**PLOT_THEME)
        st.plotly_chart(fig_hist, use_container_width=True)
    with col_e2:
        fig_sc = px.scatter(
            df.sample(min(2000, len(df)), random_state=42),
            x="route_distance_km", y=TARGET, color="aircraft_type", opacity=0.7,
            title="Route Distance (km) vs Fuel Rate (kg/s) by Aircraft Type")
        fig_sc.update_layout(**PLOT_THEME)
        st.plotly_chart(fig_sc, use_container_width=True)
    with st.expander("Raw telemetry preview (top 100 rows)"):
        st.dataframe(df.head(100), use_container_width=True)

with tab4:
    r2   = metrics['R2 Score']
    mae  = metrics['MAE']
    rmse = metrics['RMSE']
    mse  = rmse ** 2
    st.markdown("### \U0001f4ca Model Accuracy & Gradient Descent Optimization")
    st.markdown(f"""
<div class="big-metric-row">
  <div class="big-metric-card">
    <div class="big-label">Model Accuracy (%)</div>
    <div class="big-value">{r2*100:.2f}%</div>
  </div>
  <div class="big-metric-card">
    <div class="big-label">R\u00b2 Score</div>
    <div class="big-value">{r2:.4f}</div>
  </div>
  <div class="big-metric-card">
    <div class="big-label">MAE Error</div>
    <div class="big-value">{mae:.4f} kg/s</div>
  </div>
  <div class="big-metric-card">
    <div class="big-label">RMSE Error</div>
    <div class="big-value">{rmse:.4f} kg/s</div>
  </div>
  <div class="big-metric-card">
    <div class="big-label">MSE Error</div>
    <div class="big-value">{mse:.4f}</div>
  </div>
</div>
""", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("#### Gradient Descent Loss Minimization Mechanism")
    st.markdown("""
<div class="grad-block">
<b>Gradient Descent in HistGradientBoostingRegressor:</b><br>
The regression model fits decision trees iteratively along the negative gradient
of the Mean Squared Error (MSE) loss function:<br><br>
1.&nbsp;&nbsp;<b>Residual Loss Calculation:</b>&nbsp;&nbsp; r_i = -[ \u2202L(y_i, f(x_i)) / \u2202f(x_i) ]<br>
2.&nbsp;&nbsp;<b>Steepest Descent Update:</b>&nbsp;&nbsp;&nbsp;&nbsp; f_m(x) = f_{m-1}(x) + (learning_rate \u00d7 Tree_m(x))<br>
3.&nbsp;&nbsp;<b>Convergence:</b>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
Minimizes prediction error until MAE &amp; MSE reach global minimum.
</div>
""", unsafe_allow_html=True)
    st.markdown("---")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.markdown("#### Pearson Correlation Matrix Heatmap")
        corr_cols = [TARGET, 'flight_duration_min', 'route_distance_km',
                     'seconds_since_takeoff', 'fraction_of_flight',
                     'segment_duration_s', 'origin_elevation_m', 'destination_elevation_m']
        corr = df[corr_cols].corr()
        fig_corr = px.imshow(corr, text_auto='.2f', zmin=-1, zmax=1,
                             color_continuous_scale='Viridis', aspect='auto')
        fig_corr.update_layout(
            coloraxis_colorbar=dict(title='Pearson r'), **PLOT_THEME)
        st.plotly_chart(fig_corr, use_container_width=True)
    with col_p2:
        st.markdown("#### Actual vs. Predicted Fuel Rate (Regression Fit)")
        rng = np.random.default_rng(42)
        idx = rng.choice(len(y_test), size=min(2000, len(y_test)), replace=False)
        ys  = np.asarray(y_test)[idx]
        ps  = np.asarray(y_pred_test)[idx]
        lim = [0, float(max(ys.max(), ps.max()))]
        fig_fit = go.Figure()
        fig_fit.add_trace(go.Scatter(x=ys, y=ps, mode='markers', name='Predictions',
                                     marker=dict(color='#4ade80', size=4, opacity=0.6)))
        fig_fit.add_trace(go.Scatter(x=lim, y=lim, mode='lines', name='Ideal Fitting Line',
                                     line=dict(dash='dash', color='red', width=2)))
        fig_fit.update_layout(
            xaxis_title="Actual Fuel Rate (kg/s)",
            yaxis_title="Predicted Fuel Rate (kg/s)",
            legend=dict(bgcolor='#13131f', bordercolor='#1e1e2e'), **PLOT_THEME)
        st.plotly_chart(fig_fit, use_container_width=True)
    st.markdown("---")
    st.markdown("#### Baseline Model Comparison (same grouped train/test split)")
    brows = [{
        "Model": b['model'], "R\u00b2": f"{b['r2']:.4f}",
        "MAE (kg/s)": f"{b['mae']:.5f}", "RMSE (kg/s)": f"{b['rmse']:.5f}",
        "MSE": f"{b['mse']:.6f}", "Fit time (s)": f"{b['fit_s']:.1f}",
    } for b in baselines]
    brows.append({
        "Model": "HistGradientBoostingRegressor (ours, tuned)",
        "R\u00b2": f"{r2:.4f}", "MAE (kg/s)": f"{mae:.5f}",
        "RMSE (kg/s)": f"{rmse:.5f}", "MSE": f"{mse:.6f}",
        "Fit time (s)": "pre-trained",
    })
    st.table(pd.DataFrame(brows))