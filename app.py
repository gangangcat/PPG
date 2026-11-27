
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d


# ==================================================
# 1. 웹 페이지 기본 설정
# ==================================================

st.set_page_config(
    page_title="PPG Signal Validation",
    page_icon="📈",
    layout="wide"
)

st.title("PPG Signal Validation")
st.caption("생체신호 처리 및 심박수 측정 정확도 평가 시스템")

st.divider()


# ==================================================
# 2. 실험 조건 설정
# ==================================================

st.sidebar.header("실험 조건 설정")

reference_bpm = st.sidebar.slider(
    "기준 심박수 (BPM)",
    min_value=60,
    max_value=120,
    value=75,
    step=5
)

noise_amplitude = st.sidebar.slider(
    "잡음 진폭 (V)",
    min_value=0.0,
    max_value=0.8,
    value=0.35,
    step=0.05
)

filter_size = st.sidebar.selectbox(
    "이동평균 필터",
    options=[1, 5, 11],
    index=2,
    format_func=lambda x: "미적용" if x == 1 else f"{x}점"
)

FS_ANALOG = 10000
FS = 100
DURATION = 10
ADC_BITS = 12
ADC_MIN = 0.0
ADC_MAX = 3.3
NOISE_FREQ = 17

st.sidebar.divider()

st.sidebar.subheader("고정 실험 조건")
st.sidebar.write(f"샘플링 주파수: {FS} Hz")
st.sidebar.write(f"측정 시간: {DURATION}초")
st.sidebar.write(f"ADC 분해능: {ADC_BITS} bit")
st.sidebar.write(f"잡음 주파수: {NOISE_FREQ} Hz")


# ==================================================
# 3. 아날로그 PPG 신호 모사
# ==================================================

t_analog = np.arange(
    FS_ANALOG * DURATION
) / FS_ANALOG

heart_frequency = reference_bpm / 60

phase = (t_analog * heart_frequency) % 1

# 주요 맥파 및 작은 보조 맥파 생성
main_pulse = np.exp(
    -((phase - 0.25) / 0.12) ** 2
)

secondary_pulse = 0.18 * np.exp(
    -((phase - 0.62) / 0.12) ** 2
)

# ADC 입력 범위를 고려한 DC 오프셋
clean_analog = 1.0 + main_pulse + secondary_pulse


# ==================================================
# 4. 잡음 추가
# ==================================================

noise = noise_amplitude * np.sin(
    2 * np.pi * NOISE_FREQ * t_analog
)

noisy_analog = clean_analog + noise


# ==================================================
# 5. ADC 변환 모사
# ==================================================

def adc_conversion(signal):

    # 샘플링
    sampling_interval = FS_ANALOG // FS
    sampled = signal[::sampling_interval]

    # ADC 입력 범위 제한
    clipped = np.clip(
        sampled,
        ADC_MIN,
        ADC_MAX
    )

    # 양자화
    levels = 2 ** ADC_BITS
    resolution = (ADC_MAX - ADC_MIN) / (levels - 1)

    digital_code = np.round(
        (clipped - ADC_MIN) / resolution
    )

    # 디지털 코드를 전압으로 환산
    quantized = digital_code * resolution + ADC_MIN

    return quantized


clean_signal = adc_conversion(clean_analog)
noisy_signal = adc_conversion(noisy_analog)

t = np.arange(len(noisy_signal)) / FS


# ==================================================
# 6. 이동평균 필터
# ==================================================

def moving_average(signal, size):

    if size == 1:
        return signal.copy()

    return uniform_filter1d(
        signal,
        size=size,
        mode="nearest"
    )


filtered_signal = moving_average(
    noisy_signal,
    filter_size
)


# ==================================================
# 7. 피크 검출 및 심박수 계산 (수정 버전)
# ==================================================

# 최소 피크 간격 설정
MIN_PEAK_INTERVAL = 0.4

# 시간 간격을 샘플 개수로 변환
MIN_PEAK_DISTANCE = int(
    np.ceil(MIN_PEAK_INTERVAL * FS)
)


def calculate_bpm(signal):

    # 피크 검출
    peaks, _ = find_peaks(
        signal,
        height=1.4,
        distance=MIN_PEAK_DISTANCE,
        prominence=0.1
    )

    # 피크가 2개 미만이면 심박수 계산 불가
    if len(peaks) < 2:
        return np.nan, peaks

    # 피크 사이의 시간 간격 계산
    peak_intervals = np.diff(peaks) / FS

    # 평균 심장박동 주기 계산
    average_interval = np.mean(peak_intervals)

    # 심박수 계산
    measured_bpm = 60 / average_interval

    return measured_bpm, peaks


# 정상 신호의 심박수 계산
clean_bpm, clean_peaks = calculate_bpm(clean_signal)

# 필터 적용 전 심박수 계산
before_bpm, before_peaks = calculate_bpm(noisy_signal)

# 필터 적용 후 심박수 계산
after_bpm, after_peaks = calculate_bpm(filtered_signal)

st.sidebar.write(
    f"최소 피크 간격: {MIN_PEAK_INTERVAL}초"
)

st.sidebar.write(
    f"최소 피크 샘플 간격: {MIN_PEAK_DISTANCE}개"
)

# ==================================================
# 8. 측정 정확도 평가
# ==================================================

def absolute_error(measured):

    return abs(measured - reference_bpm)


def relative_error(measured):

    return absolute_error(measured) / reference_bpm * 100


error_before = absolute_error(before_bpm)
error_after = absolute_error(after_bpm)

relative_before = relative_error(before_bpm)
relative_after = relative_error(after_bpm)

error_reduction = error_before - error_after

if (
    np.isfinite(error_before)
    and np.isfinite(error_after)
    and error_before > 1e-9
):
    improvement_rate = (
        error_reduction / error_before * 100
    )
else:
    improvement_rate = np.nan


def format_value(value, unit=""):

    if not np.isfinite(value):
        return "계산 불가"

    return f"{value:.2f} {unit}".strip()


# ==================================================
# 9. 심박수 결과 표시
# ==================================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "기준 심박수",
    f"{reference_bpm} BPM"
)

col2.metric(
    "필터 적용 전",
    format_value(before_bpm, "BPM")
)

col3.metric(
    "필터 적용 후",
    format_value(after_bpm, "BPM")
)

st.divider()


# ==================================================
# 10. 시간 영역 신호 그래프
# ==================================================

def draw_signal(signal, peaks, title, color):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=t,
            y=signal,
            mode="lines",
            name="PPG 신호",
            line=dict(
                color=color,
                width=2
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=t[peaks],
            y=signal[peaks],
            mode="markers",
            name="검출된 피크",
            marker=dict(
                color="red",
                size=7
            )
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Amplitude (V)",
        template="plotly_white",
        height=360,
        hovermode="x unified",
        xaxis=dict(range=[0, DURATION]),
        yaxis=dict(range=[ADC_MIN, ADC_MAX])
    )

    return fig


st.subheader("01. 필터 적용 전")

st.plotly_chart(
    draw_signal(
        noisy_signal,
        before_peaks,
        "잡음이 포함된 PPG 신호",
        "#E67E22"
    ),
    use_container_width=True
)

st.caption(
    f"검출된 피크: {len(before_peaks)}개"
)


st.subheader("02. 필터 적용 후")

st.plotly_chart(
    draw_signal(
        filtered_signal,
        after_peaks,
        "필터링된 PPG 신호",
        "#16A085"
    ),
    use_container_width=True
)

st.caption(
    f"검출된 피크: {len(after_peaks)}개"
)

st.divider()


# ==================================================
# 11. FFT 주파수 영역 분석
# ==================================================

def calculate_fft(signal):

    # DC 성분 제거
    signal = signal - np.mean(signal)

    n = len(signal)

    frequencies = np.fft.rfftfreq(
        n,
        d=1 / FS
    )

    amplitude = np.abs(
        np.fft.rfft(signal)
    ) / n

    # 단측 진폭 스펙트럼
    if n % 2 == 0:
        amplitude[1:-1] *= 2
    else:
        amplitude[1:] *= 2

    return frequencies, amplitude


freq_before, fft_before = calculate_fft(noisy_signal)
freq_after, fft_after = calculate_fft(filtered_signal)

with st.expander("FFT 주파수 영역 분석"):

    fig_fft = go.Figure()

    fig_fft.add_trace(
        go.Scatter(
            x=freq_before,
            y=fft_before,
            name="필터 적용 전",
            line=dict(color="#E67E22")
        )
    )

    fig_fft.add_trace(
        go.Scatter(
            x=freq_after,
            y=fft_after,
            name="필터 적용 후",
            line=dict(color="#16A085")
        )
    )

    fig_fft.add_vline(
        x=heart_frequency,
        line_dash="dash",
        annotation_text="기준 심박 주파수"
    )

    fig_fft.add_vline(
        x=NOISE_FREQ,
        line_dash="dot",
        annotation_text="잡음 주파수"
    )

    fig_fft.update_layout(
        title="필터 적용 전후 주파수 성분 비교",
        xaxis_title="Frequency (Hz)",
        yaxis_title="Amplitude (V)",
        template="plotly_white",
        height=400
    )

    st.plotly_chart(
        fig_fft,
        use_container_width=True
    )


# ==================================================
# 12. 측정 정확도 평가 화면
# ==================================================

st.subheader("03. 측정 정확도 평가")

result = pd.DataFrame({
    "평가 항목": [
        "기준 심박수 (BPM)",
        "측정 심박수 (BPM)",
        "절대오차 (BPM)",
        "상대오차 (%)",
        "검출 피크 수"
    ],
    "필터 적용 전": [
        reference_bpm,
        before_bpm,
        error_before,
        relative_before,
        len(before_peaks)
    ],
    "필터 적용 후": [
        reference_bpm,
        after_bpm,
        error_after,
        relative_after,
        len(after_peaks)
    ]
})

st.dataframe(
    result.round(2),
    use_container_width=True,
    hide_index=True
)

col4, col5 = st.columns(2)

col4.metric(
    "절대오차 감소량",
    format_value(error_reduction, "BPM")
)

col5.metric(
    "측정 오차 개선율",
    format_value(improvement_rate, "%")
)


# ==================================================
# 13. 자동 결과 분석
# ==================================================

st.subheader("자동 분석 결과")

if not (
    np.isfinite(before_bpm)
    and np.isfinite(after_bpm)
):

    st.warning(
        "검출된 피크가 부족하여 심박수를 "
        "계산할 수 없습니다."
    )

elif error_reduction > 0.01:

    st.success(
        f"필터 적용 후 절대오차가 "
        f"{error_reduction:.2f} BPM 감소했습니다. "
        "현재 실험 조건에서 측정 정확도가 개선되었습니다."
    )

elif error_reduction < -0.01:

    st.warning(
        f"필터 적용 후 절대오차가 "
        f"{abs(error_reduction):.2f} BPM 증가했습니다. "
        "필터링 조건을 재검토할 필요가 있습니다."
    )

else:

    st.info(
        "필터 적용 전후 측정 오차에 "
        "뚜렷한 수치 변화가 없습니다."
    )


# ==================================================
# 14. 실험 조건별 성능 비교
# ==================================================

st.divider()

st.subheader("04. 실험 조건별 성능 비교")

conditions = [
    ("정상 신호", clean_signal),
    ("잡음 + 필터 미적용", noisy_signal),
    ("잡음 + 5점 이동평균",
     moving_average(noisy_signal, 5)),
    ("잡음 + 11점 이동평균",
     moving_average(noisy_signal, 11))
]

experiment_results = []

for name, signal in conditions:

    measured, peaks = calculate_bpm(signal)

    experiment_results.append({
        "실험 조건": name,
        "기준 심박수 (BPM)": reference_bpm,
        "측정 심박수 (BPM)": measured,
        "절대오차 (BPM)": absolute_error(measured),
        "상대오차 (%)": relative_error(measured),
        "피크 수": len(peaks)
    })

experiment_df = pd.DataFrame(experiment_results)

st.dataframe(
    experiment_df.round(2),
    use_container_width=True,
    hide_index=True
)

fig_error = go.Figure(
    go.Bar(
        x=experiment_df["실험 조건"],
        y=experiment_df["절대오차 (BPM)"],
        marker_color=[
            "#3498DB",
            "#E67E22",
            "#2ECC71",
            "#16A085"
        ]
    )
)

fig_error.update_layout(
    title="실험 조건별 심박수 절대오차 비교",
    yaxis_title="Absolute Error (BPM)",
    template="plotly_white",
    height=400
)

st.plotly_chart(
    fig_error,
    use_container_width=True
)


# ==================================================
# 15. 실험 결과 CSV 저장
# ==================================================

csv_df = experiment_df.assign(
    잡음진폭_V=noise_amplitude,
    잡음주파수_Hz=NOISE_FREQ,
    샘플링주파수_Hz=FS,
    ADC비트=ADC_BITS,
    측정시간_s=DURATION
)

csv = csv_df.to_csv(
    index=False
).encode("utf-8-sig")

st.download_button(
    label="실험 결과 CSV 다운로드",
    data=csv,
    file_name="ppg_validation_results.csv",
    mime="text/csv"
)

st.divider()

st.caption(
    "본 시스템은 합성 PPG 신호를 이용한 "
    "신호처리 알고리즘 성능 평가 시뮬레이션이며, "
    "실제 의료기기의 임상적 측정 정확도를 보장하지 않습니다."
)
