import io
import wave
import numpy as np
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st
from scipy import signal

# 페이지 기본 설정
st.set_page_config(page_title="3D 자동차 음향 시뮬레이터", page_icon="🚗", layout="wide")

st.title("🚗 3D 자동차 실내 음향학 시뮬레이터")
st.caption("바이브 코딩 해커톤 프로젝트 | 3D 캐빈 모델링 + 음파 간섭 시각화 + 실제 스테레오 청취 체험")

# --- 0. 초보자용 사용 가이드 ---
with st.expander("📖 처음 오셨나요? 1분 만에 이해하는 사용법 & 음향학 핵심 원리 (클릭하여 열기)", expanded=True):
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown("""
        **1️⃣ 왜 차 안에서는 소리가 뭉개질까요?**
        - 운전석은 **왼쪽에 치우쳐** 있어 왼쪽 스피커 소리가 오른쪽보다 먼저 귀에 도착합니다.
        - 이 **시간차(위상 간섭)**와 유리창 반사음 때문에 소리가 한쪽으로 쏠리거나 특정 주파수가 웅웅거립니다.
        """)
    with g2:
        st.markdown("""
        **2️⃣ 타임 얼라인먼트(Time Alignment)란?**
        - 귀와 **가까운 스피커의 소리를 0.001초(ms) 단위로 지연(Delay)**시켜 모든 스피커의 소리가 청취자 귀에 동시에 도착하게 맞추는 카오디오 DSP 기술입니다.
        """)
    with g3:
        st.markdown("""
        **3️⃣ 이렇게 체험해 보세요! (🎧 이어폰 권장)**
        1. 오른쪽 패널에서 **순수 주파수 테스트음** 또는 **내 음악 파일 업로드**를 선택합니다.
        2. **타임 얼라인먼트 OFF**일 때 소리가 한쪽으로 치우치는 현상을 들어봅니다.
        3. **타임 얼라인먼트 ON**을 켜고 정중앙으로 모이는 선명한 소리를 비교해 보세요!
        """)

# --- 1. 사이드바 컨트롤 패널 ---
st.sidebar.header("🎛️ 음향 & 스피커 설정")

freq = st.sidebar.slider(
    "주파수 (Hz) - 저음 vs 고음", 60, 1200, 250, step=10,
    help="3D 히트맵의 파동 간격과 '순수 주파수 테스트음'의 음높이를 결정합니다."
)
listener_seat = st.sidebar.selectbox(
    "청취자 위치 (Listener)",
    ["운전석 (앞좌석 좌측)", "조수석 (앞좌석 우측)", "뒷좌석 중앙"]
)
auto_align = st.sidebar.toggle("✨ 타임 얼라인먼트 (자동 거리 보정)", value=False)
reflection = st.sidebar.slider("유리창 반사 강도 (%)", 0, 100, 35, step=5) / 100.0

st.sidebar.subheader("🔊 스피커 활성화")
use_fl = st.sidebar.checkbox("앞좌석 좌측 (Front L)", value=True)
use_fr = st.sidebar.checkbox("앞좌석 우측 (Front R)", value=True)
use_rl = st.sidebar.checkbox("뒷좌석 좌측 (Rear L)", value=True)
use_rr = st.sidebar.checkbox("뒷좌석 우측 (Rear R)", value=True)
use_sub = st.sidebar.checkbox("트렁크 서브우퍼 (Sub)", value=True)

# --- 2. 3D 공간, 스피커, 청취자 좌표 정의 (단위: 미터) ---
speakers = {}
if use_fl: speakers["Front L"] = np.array([-0.75, 0.95, 0.55])
if use_fr: speakers["Front R"] = np.array([0.75, 0.95, 0.55])
if use_rl: speakers["Rear L"]  = np.array([-0.75, -0.35, 0.55])
if use_rr: speakers["Rear R"]  = np.array([0.75, -0.35, 0.55])
if use_sub: speakers["Subwoofer"] = np.array([0.0, -1.45, 0.35])

listener_coords = {
    "운전석 (앞좌석 좌측)": np.array([-0.42, 0.25, 0.88]),
    "조수석 (앞좌석 우측)": np.array([0.42, 0.25, 0.88]),
    "뒷좌석 중앙": np.array([0.0, -0.65, 0.88]),
}
target_pos = listener_coords[listener_seat]

# --- 3. 오디오 신호 처리 엔진 (순수 주파수 사인파 & 사용자 음악 파일 지원) ---
def load_uploaded_audio(uploaded_file, target_sr=44100, max_sec=10.0):
    data, orig_sr = sf.read(uploaded_file, dtype="float32")
    # 스테레오인 경우 좌/우 채널 분리, 모노인 경우 동일하게 할당
    if data.ndim == 2:
        left_src = data[:, 0]
        right_src = data[:, 1]
    else:
        left_src = data
        right_src = data

    # 처리 속도를 위해 최대 10초까지만 자르기
    max_samples = int(orig_sr * max_sec)
    left_src = left_src[:max_samples]
    right_src = right_src[:max_samples]

    # 샘플레이트 통일 (44100Hz)
    if orig_sr != target_sr:
        num_samples = int(len(left_src) * target_sr / orig_sr)
        left_src = signal.resample(left_src, num_samples)
        right_src = signal.resample(right_src, num_samples)

    return left_src, right_src, target_sr

def simulate_cabin_audio(speakers_dict, listener_center, base_freq, align_on, refl_ratio, custom_audio=None):
    sample_rate = 44100

    if custom_audio is not None:
        src_l, src_r, sample_rate = custom_audio
        t = np.arange(len(src_l)) / sample_rate
    else:
        # 해당 주파수(Hz)의 순수 사인파(Pure Tone) 생성 (2.5초)
        duration = 2.5
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        # 클릭 노이즈 방지를 위한 페이드 인/아웃 엔벨로프
        fade = np.ones_like(t)
        fade_len = int(sample_rate * 0.05)
        fade[:fade_len] = np.linspace(0, 1, fade_len)
        fade[-fade_len:] = np.linspace(1, 0, fade_len)
        pure_tone = np.sin(2 * np.pi * base_freq * t) * fade
        src_l = pure_tone
        src_r = pure_tone

    left_ear = listener_center + np.array([-0.09, 0.0, 0.0])
    right_ear = listener_center + np.array([0.09, 0.0, 0.0])

    left_channel = np.zeros_like(t, dtype=np.float64)
    right_channel = np.zeros_like(t, dtype=np.float64)

    if speakers_dict:
        max_dist = max([np.linalg.norm(pos - listener_center) for pos in speakers_dict.values()])
        c = 343.0

        for name, pos in speakers_dict.items():
            # 좌측 스피커는 왼쪽 음악 신호, 우측 스피커는 오른쪽 음악 신호, 서브우퍼는 모노 합산 신호 출력
            if pos[0] < -0.1:
                spk_sig = src_l
            elif pos[0] > 0.1:
                spk_sig = src_r
            else:
                spk_sig = 0.5 * (src_l + src_r)

            align_delay_sec = ((max_dist - np.linalg.norm(pos - listener_center)) / c) if align_on else 0.0

            for ear_pos, ch_buf in [(left_ear, left_channel), (right_ear, right_channel)]:
                dist = np.linalg.norm(pos - ear_pos)
                total_delay = (dist / c) + align_delay_sec
                gain = 1.0 / (dist + 0.4)
                delayed_sig = np.interp(t - total_delay, t, spk_sig, left=0.0, right=0.0)
                ch_buf += gain * delayed_sig

                # 유리창 1차 반사음
                if refl_ratio > 0:
                    for mirror_x in [-1.7 - pos[0], 1.7 - pos[0]]:
                        m_pos = np.array([mirror_x, pos[1], pos[2]])
                        r_dist = np.linalg.norm(m_pos - ear_pos)
                        r_delay = (r_dist / c) + align_delay_sec
                        r_gain = (refl_ratio * 0.55) / (r_dist + 0.4)
                        r_sig = np.interp(t - r_delay, t, spk_sig, left=0.0, right=0.0)
                        ch_buf += r_gain * r_sig

        max_val = max(np.max(np.abs(left_channel)), np.max(np.abs(right_channel)), 1e-6)
        left_channel = (left_channel / max_val) * 0.85
        right_channel = (right_channel / max_val) * 0.85

    stereo = np.column_stack((left_channel, right_channel))
    pcm_data = (stereo * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data.tobytes())
    return buf.getvalue()

# --- 4. 음향 물리 계산 (귀 높이 수평 단면 히트맵) ---
speed_of_sound = 343.0
wavelength = speed_of_sound / freq
k = 2 * np.pi / wavelength

x = np.linspace(-0.82, 0.82, 55)
y = np.linspace(-1.55, 1.35, 90)
X, Y = np.meshgrid(x, y)
Z = np.full_like(X, target_pos[2])

total_wave = np.zeros_like(X, dtype=np.complex128)
max_dist = max([np.linalg.norm(pos - target_pos) for pos in speakers.values()]) if speakers else 0

for name, pos in speakers.items():
    delay_dist = (max_dist - np.linalg.norm(pos - target_pos)) if auto_align else 0.0
    dist = np.sqrt((X - pos[0])**2 + (Y - pos[1])**2 + (Z - pos[2])**2) + 1e-6
    total_wave += (1.0 / (dist + 0.5)) * np.exp(-1j * k * (dist + delay_dist))

    if reflection > 0:
        for m_pos in [np.array([-1.7 - pos[0], pos[1], pos[2]]), np.array([1.7 - pos[0], pos[1], pos[2]])]:
            r_dist = np.sqrt((X - m_pos[0])**2 + (Y - m_pos[1])**2 + (Z - m_pos[2])**2) + 1e-6
            total_wave += (reflection / (r_dist + 0.5)) * np.exp(-1j * k * (r_dist + delay_dist))

spl = np.abs(total_wave)

# --- 5. 입체 자동차 3D 모델링 함수 ---
def add_car_3d_model(fig):
    side_y = [-1.85, -1.85, -1.55, -1.05, 0.65, 1.25, 2.05, 2.05, -1.85]
    side_z = [0.22,  0.68,  0.72,  1.22,  1.22, 0.72, 0.65, 0.22,  0.22]

    for side_x in [-0.88, 0.88]:
        fig.add_trace(go.Scatter3d(
            x=[side_x]*len(side_y), y=side_y, z=side_z,
            mode="lines", line=dict(color="#38bdf8", width=4),
            showlegend=False, hoverinfo="skip"
        ))

    cross_sections = [
        (-1.85, 0.22), (-1.85, 0.68), (-1.55, 0.72),
        (-1.05, 1.22), (0.65, 1.22), (1.25, 0.72),
        (2.05, 0.65), (2.05, 0.22)
    ]
    for cy, cz in cross_sections:
        fig.add_trace(go.Scatter3d(
            x=[-0.88, 0.88], y=[cy, cy], z=[cz, cz],
            mode="lines", line=dict(color="rgba(56, 189, 248, 0.5)", width=3),
            showlegend=False, hoverinfo="skip"
        ))

    theta = np.linspace(0, 2*np.pi, 24)
    wheel_r = 0.30
    for wx in [-0.90, 0.90]:
        for wy in [-1.25, 1.35]:
            wz = 0.30 + wheel_r * np.sin(theta)
            wy_pts = wy + wheel_r * np.cos(theta)
            fig.add_trace(go.Scatter3d(
                x=[wx]*len(theta), y=wy_pts, z=wz,
                mode="lines", line=dict(color="#94a3b8", width=5),
                showlegend=False, hoverinfo="skip"
            ))

    seats = [
        ("운전석 시트", -0.42, 0.25),
        ("조수석 시트",  0.42, 0.25),
        ("뒷좌석 좌",   -0.42, -0.65),
        ("뒷좌석 우",    0.42, -0.65)
    ]
    for s_name, sx, sy in seats:
        fig.add_trace(go.Mesh3d(
            x=[sx-0.22, sx+0.22, sx+0.22, sx-0.22, sx-0.22, sx+0.22, sx+0.22, sx-0.22],
            y=[sy-0.22, sy-0.22, sy+0.22, sy+0.22, sy-0.22, sy-0.22, sy+0.22, sy+0.22],
            z=[0.25, 0.25, 0.25, 0.25, 0.72, 0.72, 0.42, 0.42],
            i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
            j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
            k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
            color="#334155", opacity=0.45, name=s_name, showlegend=False, hoverinfo="skip"
        ))

# --- 6. Plotly 3D 시각화 구성 ---
fig = go.Figure()
add_car_3d_model(fig)

fig.add_trace(go.Surface(
    x=X, y=Y, z=Z, surfacecolor=spl,
    colorscale="Inferno", opacity=0.82,
    colorbar=dict(title="음압 (SPL)", len=0.6),
    name="음압 분포"
))

if speakers:
    fig.add_trace(go.Scatter3d(
        x=[p[0] for p in speakers.values()],
        y=[p[1] for p in speakers.values()],
        z=[p[2] for p in speakers.values()],
        mode="markers+text",
        marker=dict(size=8, color="#00ffff", symbol="diamond"),
        text=list(speakers.keys()), textposition="top center",
        name="스피커"
    ))

fig.add_trace(go.Scatter3d(
    x=[target_pos[0]], y=[target_pos[1]], z=[target_pos[2]],
    mode="markers+text",
    marker=dict(size=11, color="#10b981"),
    text=["🎧 청취자"], textposition="top center",
    name="청취자"
))

for name, pos in speakers.items():
    fig.add_trace(go.Scatter3d(
        x=[pos[0], target_pos[0]], y=[pos[1], target_pos[1]], z=[pos[2], target_pos[2]],
        mode="lines",
        line=dict(color="#10b981" if auto_align else "rgba(255,255,255,0.35)", width=4 if auto_align else 2),
        showlegend=False
    ))

fig.update_layout(
    scene=dict(
        xaxis=dict(title="좌우 폭 (m)", range=[-1.2, 1.2], showbackground=False),
        yaxis=dict(title="앞뒤 길이 (m)", range=[-2.1, 2.2], showbackground=False),
        zaxis=dict(title="높이 (m)", range=[0, 1.6], showbackground=False),
        aspectmode="data",
        bgcolor="rgb(11, 15, 25)",
        camera=dict(eye=dict(x=1.6, y=1.5, z=1.1))
    ),
    margin=dict(l=0, r=0, b=0, t=0),
    height=650
)

# --- 7. 화면 레이아웃 출력 ---
col1, col2 = st.columns([2.5, 1.2])

with col1:
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🎧 실제 소리 청취 체험")
    audio_mode = st.radio(
        "테스트 음원 선택",
        [f"🎵 현재 설정 주파수 순수음 ({freq} Hz)", "📁 내 음악 파일 업로드 (.wav / .mp3)"],
        horizontal=False
    )

    custom_audio_data = None
    if "업로드" in audio_mode:
        uploaded = st.file_uploader("음악 파일을 올려주세요 (앞부분 10초 시뮬레이션)", type=["wav", "mp3", "ogg", "flac"])
        if uploaded is not None:
            try:
                custom_audio_data = load_uploaded_audio(uploaded)
                st.info("✅ 업로드된 음악에 차량 음향 공간 효과가 적용되었습니다.")
            except Exception as e:
                st.error(f"오디오 파일을 읽는 중 오류가 발생했습니다: {e}")
        else:
            st.caption("파일을 업로드하기 전까지는 기본 주파수 사인파가 재생됩니다.")

    audio_bytes = simulate_cabin_audio(speakers, target_pos, freq, auto_align, reflection, custom_audio_data)
    st.audio(audio_bytes, format="audio/wav")

    if auto_align:
        st.success("✅ **타임 얼라인먼트 ON:** 좌우 귀에 소리가 동시에 도달해 정중앙에서 또렷하게 들립니다.")
    else:
        st.warning("⚠️ **타임 얼라인먼트 OFF:** 가까운 쪽 귀로 소리가 먼저 쏠리고 반사음이 섞여 들립니다.")

    st.divider()
    st.subheader("📊 실시간 음향 데이터")
    st.metric("현재 주파수 / 음파 파장", f"{freq} Hz  |  {wavelength:.2f} m")

    if speakers:
        st.markdown("**스피커별 청취자 거리 및 지연(Delay) 설정:**")
        for name, pos in speakers.items():
            d = np.linalg.norm(pos - target_pos)
            delay_ms = ((max_dist - d) / speed_of_sound) * 1000 if auto_align else 0.0
            st.write(f"- **{name}**: `{d:.2f}m` → 딜레이 **`{delay_ms:.2f} ms`**")
