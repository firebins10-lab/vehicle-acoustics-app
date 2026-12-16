import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="3D 자동차 음향 시뮬레이터", layout="wide")
st.title("🚗 3D 자동차 실내 음향학 시뮬레이터")
st.caption("바이브 코딩 해커톤 프로젝트 | 스피커 위치 및 주파수에 따른 실내 음압 간섭 시각화")

# --- 1. 사이드바 컨트롤 패널 ---
st.sidebar.header("🎛️ 음향 & 스피커 설정")

freq = st.sidebar.slider("주파수 (Hz) - 저음 vs 고음", 50, 2000, 300, step=10)
listener_seat = st.sidebar.selectbox(
    "청취자 위치 (Listener)", ["운전석 (앞좌석 좌측)", "조수석 (앞좌석 우측)", "뒷좌석 중앙"]
)
auto_align = st.sidebar.checkbox("✨ 타임 얼라인먼트 (자동 거리 보정) 적용", value=False)
reflection = st.sidebar.slider("차량 유리창 반사 강도 (%)", 0, 100, 30, step=10) / 100.0

st.sidebar.subheader("스피커 활성화")
use_fl = st.sidebar.checkbox("앞좌석 좌측 (Front Left)", value=True)
use_fr = st.sidebar.checkbox("앞좌석 우측 (Front Right)", value=True)
use_rl = st.sidebar.checkbox("뒷좌석 좌측 (Rear Left)", value=True)
use_rr = st.sidebar.checkbox("뒷좌석 우측 (Rear Right)", value=True)
use_sub = st.sidebar.checkbox("트렁크 서브우퍼 (Subwoofer)", value=True)

# --- 2. 3D 공간 및 좌표 정의 (단위: 미터) ---
speakers = {}
if use_fl:
    speakers["Front Left"] = np.array([-0.7, 1.1, 0.5])
if use_fr:
    speakers["Front Right"] = np.array([0.7, 1.1, 0.5])
if use_rl:
    speakers["Rear Left"] = np.array([-0.7, -0.4, 0.5])
if use_rr:
    speakers["Rear Right"] = np.array([0.7, -0.4, 0.5])
if use_sub:
    speakers["Subwoofer"] = np.array([0.0, -1.4, 0.3])

listener_coords = {
    "운전석 (앞좌석 좌측)": np.array([-0.4, 0.3, 0.85]),
    "조수석 (앞좌석 우측)": np.array([0.4, 0.3, 0.85]),
    "뒷좌석 중앙": np.array([0.0, -0.6, 0.85]),
}
target_pos = listener_coords[listener_seat]

# --- 3. 음향 물리 계산 (직접음 + 좌우 유리창 1차 반사음) ---
speed_of_sound = 343.0
wavelength = speed_of_sound / freq
k = 2 * np.pi / wavelength

x = np.linspace(-0.8, 0.8, 55)
y = np.linspace(-1.6, 1.6, 90)
X, Y = np.meshgrid(x, y)
Z = np.full_like(X, target_pos[2])

total_wave = np.zeros_like(X, dtype=np.complex128)
max_dist = (
    max([np.linalg.norm(pos - target_pos) for pos in speakers.values()])
    if speakers
    else 0
)

for name, pos in speakers.items():
    delay_dist = (max_dist - np.linalg.norm(pos - target_pos)) if auto_align else 0.0

    # 1) 직접음 (Direct Sound)
    dist = np.sqrt((X - pos[0]) ** 2 + (Y - pos[1]) ** 2 + (Z - pos[2]) ** 2) + 1e-6
    total_wave += (1.0 / (dist + 0.5)) * np.exp(-1j * k * (dist + delay_dist))

    # 2) 좌우 유리창(X = -0.8, +0.8) 1차 반사음 (Image Source Method)
    if reflection > 0:
        mirror_left = np.array([-1.6 - pos[0], pos[1], pos[2]])
        mirror_right = np.array([1.6 - pos[0], pos[1], pos[2]])
        for m_pos in [mirror_left, mirror_right]:
            r_dist = (
                np.sqrt(
                    (X - m_pos[0]) ** 2 + (Y - m_pos[1]) ** 2 + (Z - m_pos[2]) ** 2
                )
                + 1e-6
            )
            total_wave += (reflection / (r_dist + 0.5)) * np.exp(
                -1j * k * (r_dist + delay_dist)
            )

spl = np.abs(total_wave)

# --- 4. Plotly 3D 시각화 구성 ---
fig = go.Figure()

fig.add_trace(
    go.Surface(
        x=X,
        y=Y,
        z=Z,
        surfacecolor=spl,
        colorscale="Inferno",
        opacity=0.85,
        colorbar=dict(title="음압 (SPL)"),
        name="음압 분포",
    )
)

if speakers:
    fig.add_trace(
        go.Scatter3d(
            x=[p[0] for p in speakers.values()],
            y=[p[1] for p in speakers.values()],
            z=[p[2] for p in speakers.values()],
            mode="markers+text",
            marker=dict(size=8, color="cyan", symbol="diamond"),
            text=list(speakers.keys()),
            textposition="top center",
            name="스피커",
        )
    )

fig.add_trace(
    go.Scatter3d(
        x=[target_pos[0]],
        y=[target_pos[1]],
        z=[target_pos[2]],
        mode="markers+text",
        marker=dict(size=10, color="#00FF00"),
        text=["🎧 청취자"],
        textposition="top center",
        name="청취자",
    )
)

for name, pos in speakers.items():
    fig.add_trace(
        go.Scatter3d(
            x=[pos[0], target_pos[0]],
            y=[pos[1], target_pos[1]],
            z=[pos[2], target_pos[2]],
            mode="lines",
            line=dict(
                color="#00FF00" if auto_align else "rgba(255,255,255,0.4)",
                width=4 if auto_align else 2,
                dash="solid" if auto_align else "dash",
            ),
            showlegend=False,
        )
    )

car_x = [-0.8, 0.8, 0.8, -0.8, -0.8, None, -0.8, 0.8, 0.8, -0.8, -0.8]
car_y = [-1.6, -1.6, 1.6, 1.6, -1.6, None, -1.6, -1.6, 1.6, 1.6, -1.6]
car_z = [0, 0, 0, 0, 0, None, 1.2, 1.2, 1.2, 1.2, 1.2]
fig.add_trace(
    go.Scatter3d(
        x=car_x,
        y=car_y,
        z=car_z,
        mode="lines",
        line=dict(color="gray", width=3),
        name="차량 실내 프레임",
    )
)

fig.update_layout(
    scene=dict(
        xaxis=dict(title="폭 (m)", range=[-1, 1]),
        yaxis=dict(title="길이 (m)", range=[-1.8, 1.8]),
        zaxis=dict(title="높이 (m)", range=[0, 1.5]),
        aspectmode="data",
        bgcolor="rgb(15, 15, 25)",
    ),
    margin=dict(l=0, r=0, b=0, t=0),
    height=650,
)

col1, col2 = st.columns([3, 1])
with col1:
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("📊 실시간 음향 분석")
    st.metric("음파 파장 (Wavelength)", f"{wavelength:.2f} m")
    if auto_align:
        st.success(
            "✅ **보강 간섭 달성!** 모든 스피커의 위상이 청취자 위치에서 일치합니다."
        )
    else:
        st.warning(
            "⚠️ **시간차 발생:** 가까운 스피커의 소리가 먼저 도달해 위상 간섭이 생깁니다."
        )

    if speakers:
        st.markdown("**스피커별 거리 및 지연 보정값:**")
        for name, pos in speakers.items():
            d = np.linalg.norm(pos - target_pos)
            delay_ms = ((max_dist - d) / speed_of_sound) * 1000 if auto_align else 0.0
            st.write(f"- **{name}**: `{d:.2f}m` (딜레이 `{delay_ms:.1f}ms`)")
