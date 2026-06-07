import streamlit as st
import numpy as np
import plotly.graph_objects as go
from scipy import signal

st.set_page_config(page_title="Simulasi UAV Propulsi", layout="wide")

st.title("🚁 Simulator Motor DC Propulsi UAV (Kendali PID)")
st.markdown("Analisis respons motor propulsi pesawat *fixed-wing* terhadap berbagai jenis sinyal input.")

# --- Sidebar Parameter ---
st.sidebar.header("⚙️ Parameter Fisik Motor")
R = st.sidebar.slider("Resistansi (R) [Ohm]", 1.0, 10.0, 4.0, 0.1)
L = st.sidebar.slider("Induktansi (L) [H]", 0.000001, 0.0001, 0.00000275, format="%e")
J = st.sidebar.slider("Inersia (J)", 1e-6, 10e-6, 3.2284e-6, format="%e")
b = st.sidebar.number_input("Friksi (b)", value=3.5077e-6, format="%e")
K = st.sidebar.number_input("Konstanta Motor (K)", value=0.0274)

st.sidebar.header("🎛️ Tuning PID Controller")
Kp = st.sidebar.slider("Proportional (Kp)", 0.0, 50.0, 10.0, 0.1)
Ki = st.sidebar.slider("Integral (Ki)", 0.0, 50.0, 20.0, 0.1)
Kd = st.sidebar.slider("Derivative (Kd)", 0.0, 10.0, 0.5, 0.01)

st.sidebar.header("📈 Sinyal Input (Target)")
jenis_input = st.sidebar.selectbox("Pilih Sinyal dari Flight Controller:", ["Step (Target Konstan)", "Sinusoidal (Gelombang Dinamis)"])

# --- Perhitungan Transformasi Laplace ---
num_P = [K]
den_P = [J*L, (J*R + L*b), (R*b + K**2)]

num_C = [Kd, Kp, Ki]
den_C = [1, 0]

num_CP = np.polymul(num_C, num_P)
den_CP = np.polymul(den_C, den_P)

max_len = max(len(den_CP), len(num_CP))
den_CP_padded = np.pad(den_CP, (max_len - len(den_CP), 0), 'constant')
num_CP_padded = np.pad(num_CP, (max_len - len(num_CP), 0), 'constant')

num_H = num_CP
den_H = np.polyadd(den_CP_padded, num_CP_padded)
H = signal.TransferFunction(num_H, den_H)

# --- Hitung Respons Sistem ---
t = np.linspace(0, 1.0, 1000)

if jenis_input == "Step (Target Konstan)":
    u = np.ones_like(t)
    t, y, x = signal.lsim(H, U=u, T=t)
    
    nilai_akhir = y[-1]
    if 0.9 <= nilai_akhir <= 1.1:
        anim_speed = 0.1
    else:
        anim_speed = max(0.2, 5.0 - abs(nilai_akhir))
        
else:
    u = np.sin(2 * np.pi * 2.0 * t) + 1.2
    t, y, x = signal.lsim(H, U=u, T=t)
    
    error = np.mean(np.abs(u - y))
    anim_speed = 0.1 if error < 0.3 else 1.0

# --- Layout Visualisasi ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader(f"📊 Grafik {jenis_input}")
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=u, mode='lines', name='Target Sinyal', line=dict(color='#ff4b4b', dash='dash', width=2)))
    fig.add_trace(go.Scatter(x=t, y=y, mode='lines', name='RPM Aktual Motor', line=dict(color='#00a2ed', width=3)))
    
    fig.update_layout(
        title="Perbandingan Target Setpoint vs Kecepatan Motor Sebenarnya",
        xaxis_title="Waktu (detik)",
        yaxis_title="Kecepatan Sudut (rad/s)",
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
        margin=dict(l=0, r=0, t=40, b=0),
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("✈️ UAV Propulsi Visual")
    st.markdown("Baling-baling (hidung pesawat) berputar sesuai stabilitas hasil PID.")
    
    html_code = f"""<div style="display: flex; justify-content: center; align-items: center; height: 350px; background-color: #1e1e2e; border-radius: 10px; border: 1px solid #444;">
<svg xmlns="http://www.w3.org/2000/svg" width="250" height="250" viewBox="0 0 200 200">
<rect x="95" y="45" width="20" height="130" rx="10" fill="#000000" opacity="0.3"/>
<rect x="90" y="40" width="20" height="130" rx="10" fill="#a6adc8" stroke="#11111b" stroke-width="2"/>
<path d="M 90 70 L 20 90 L 20 100 L 90 95 Z" fill="#cdd6f4" stroke="#11111b" stroke-width="2"/>
<path d="M 110 70 L 180 90 L 180 100 L 110 95 Z" fill="#cdd6f4" stroke="#11111b" stroke-width="2"/>
<path d="M 90 150 L 50 160 L 50 165 L 90 160 Z" fill="#89b4fa" stroke="#11111b" stroke-width="2"/>
<path d="M 110 150 L 150 160 L 150 165 L 110 160 Z" fill="#89b4fa" stroke="#11111b" stroke-width="2"/>
<circle cx="100" cy="40" r="12" fill="#313244" stroke="#11111b" stroke-width="2"/>
<g style="transform-origin: 100px 40px; animation: spin {anim_speed}s linear infinite;">
<circle cx="100" cy="40" r="4" fill="#f38ba8" />
<path d="M 98 40 C 90 10, 80 10, 100 38 C 120 10, 110 10, 102 40 Z" fill="#f9e2af" opacity="0.9"/>
<path d="M 98 40 C 90 70, 80 70, 100 42 C 120 70, 110 70, 102 40 Z" fill="#f9e2af" opacity="0.9"/>
</g>
<style>
@keyframes spin {{ 0% {{ transform: rotate(0deg); }} 100% {{ transform: rotate(360deg); }} }}
</style>
</svg>
</div>"""
    
    st.markdown(html_code, unsafe_allow_html=True)
# --- Footer Credit ---
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #888888; font-size: 14px;'>Made with ⚡ by Muhammad Adrisyah</p>", 
    unsafe_allow_html=True
)