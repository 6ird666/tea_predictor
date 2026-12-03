"""Feature 2: daily caffeine limit and sleep cutoff diagnosis."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


MODEL_COLUMNS = [
    "tea_type",
    "temp_c",
    "steep_sec",
    "water_ml",
    "leaf_g",
    "infusion_num",
]
DAILY_LIMITS = {
    "일반 성인 (400mg)": 400.0,
    "임산부 권장 (300mg)": 300.0,
    "카페인 민감군·청소년 (200mg)": 200.0,
}


def _minutes_between(start_time, end_time) -> float:
    start = start_time.hour * 60 + start_time.minute
    end = end_time.hour * 60 + end_time.minute
    if end < start:
        end += 24 * 60
    return float(end - start)


def _deadline_time(drink_time, bedtime, clear_hours: float) -> datetime:
    base = datetime.combine(datetime.today().date(), drink_time)
    bedtime_dt = datetime.combine(base.date(), bedtime)
    if bedtime_dt <= base:
        bedtime_dt += timedelta(days=1)
    return bedtime_dt - timedelta(hours=clear_hours)


def _time_at_minutes_since_midnight(minutes: float):
    minutes %= 24 * 60
    hour, minute = divmod(int(round(minutes)), 60)
    return f"{hour:02d}:{minute:02d}"


def render_caffeine_sleep(model, input_df: pd.DataFrame) -> None:
    """Render daily caffeine allowance and a caffeine half-life sleep cutoff."""
    if list(input_df.columns) != MODEL_COLUMNS:
        missing = [column for column in MODEL_COLUMNS if column not in input_df.columns]
        if missing:
            raise ValueError(f"input_df에 필요한 피처가 없습니다: {missing}")
        input_df = input_df[MODEL_COLUMNS]

    prediction = np.asarray(model.predict(input_df[MODEL_COLUMNS]), dtype=float)
    current_caffeine = max(float(prediction[0, 0]), 0.0)

    st.subheader("일일 카페인 한도 및 숙면 마지노선 계산")

    health_col, prior_col, time_col = st.columns(3)
    with health_col:
        limit_label = st.selectbox(
            "일일 카페인 권고 기준 선택",
            list(DAILY_LIMITS.keys()),
        )
    with prior_col:
        prior_caffeine = st.number_input(
            "오늘 기섭취 카페인 (mg)",
            min_value=0,
            max_value=500,
            value=0,
            step=10,
        )
    with time_col:
        drink_time = st.time_input("음용 예정 시각", value=datetime.strptime("15:00", "%H:%M").time())
        bedtime = st.time_input("목표 취침 시각", value=datetime.strptime("23:30", "%H:%M").time())

    daily_limit = DAILY_LIMITS[limit_label]
    cumulative_caffeine = float(prior_caffeine) + current_caffeine
    remaining_caffeine = daily_limit - cumulative_caffeine
    occupancy = cumulative_caffeine / daily_limit * 100.0

    additional_cups = 0 if current_caffeine <= 0.1 else int(max(remaining_caffeine, 0.0) // current_caffeine)

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric(
        "누적 카페인 섭취량 (mg)",
        f"{cumulative_caffeine:.1f} mg",
        delta=f"일일 권고 한도 대비 {occupancy:.1f}%",
    )

    if remaining_caffeine < 0:
        metric_col2.metric(
            "잔여 허용 카페인 (mg)",
            "0.0 mg",
            delta=f"{abs(remaining_caffeine):.1f} mg 초과",
            delta_color="inverse",
        )
    else:
        metric_col2.metric(
            "잔여 허용 카페인 (mg)",
            f"{remaining_caffeine:.1f} mg",
        )

    metric_col3.metric(
        "동일 레시피 추가 가능 잔 수 (잔)",
        f"{additional_cups} 잔",
    )

    st.markdown("#### 일일 권고 한도 점유 구성")
    limit_fig = go.Figure()
    limit_fig.add_trace(go.Bar(
        y=["카페인 섭취량"],
        x=[float(prior_caffeine)],
        name="기섭취량",
        orientation="h",
        marker_color="#9C9C9C",
    ))
    limit_fig.add_trace(go.Bar(
        y=["카페인 섭취량"],
        x=[current_caffeine],
        name="현재 차",
        orientation="h",
        marker_color="#B45F06",
    ))
    limit_fig.add_vline(
        x=daily_limit,
        line_width=2,
        line_dash="dash",
        line_color="#555555",
        annotation_text=f"권고 한도 {daily_limit:.0f}mg",
        annotation_position="top",
    )
    limit_fig.update_layout(
        barmode="stack",
        height=220,
        margin=dict(l=40, r=25, t=45, b=35),
        xaxis=dict(title="카페인 (mg)", range=[0, max(daily_limit * 1.15, cumulative_caffeine * 1.15)]),
        yaxis=dict(showticklabels=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(limit_fig, use_container_width=True)

    threshold_mg = 50.0
    half_life_hours = 5.0

    if cumulative_caffeine > threshold_mg:
        clear_hours = half_life_hours * np.log2(cumulative_caffeine / threshold_mg)
        deadline = _deadline_time(drink_time, bedtime, clear_hours)
        deadline_text = deadline.strftime("%H:%M")

        drink_dt = datetime.combine(datetime.today().date(), drink_time)
        bedtime_dt = datetime.combine(drink_dt.date(), bedtime)
        if bedtime_dt <= drink_dt:
            bedtime_dt += timedelta(days=1)

        minutes_until_bed = (bedtime_dt - drink_dt).total_seconds() / 3600.0
        residual_at_bed = cumulative_caffeine * (0.5 ** (minutes_until_bed / half_life_hours))

        if drink_dt <= deadline:
            st.success(
                f"숙면 안전 — 숙면 마지노선은 **{deadline_text}**입니다. "
                f"선택한 음용 시각은 마지노선 이전입니다."
            )
        elif drink_dt <= bedtime_dt:
            st.warning(
                f"숙면 마지노선은 **{deadline_text}**입니다. 선택한 음용 시각이 마지노선을 넘었습니다. "
                f"목표 취침 시각 예상 체내 잔존 카페인은 약 **{residual_at_bed:.1f} mg**입니다. 수면 방해에 주의하세요."
            )
        else:
            st.error(
                f"선택한 음용 시각은 목표 취침 시각을 지나 있습니다. "
                f"목표 취침 시각 기준 예상 체내 잔존 카페인은 약 **{residual_at_bed:.1f} mg**입니다. 수면 방해 가능성이 큽니다."
            )
    else:
        deadline = None
        deadline_text = None
        st.success("숙면 안전 — 누적 카페인이 수면 방해 임계치 50mg 이하입니다.")

    st.markdown("#### 음용 시각 이후 체내 카페인 잔존량")

    base_dt = datetime.combine(datetime.today().date(), drink_time)
    elapsed_hours = np.arange(0, 16.0 + 0.25, 0.25)
    residual_mg = cumulative_caffeine * (0.5 ** (elapsed_hours / half_life_hours))
    timestamps = [base_dt + timedelta(hours=float(hour)) for hour in elapsed_hours]

    decay_fig = go.Figure()
    decay_fig.add_trace(go.Scatter(
        x=timestamps,
        y=residual_mg,
        mode="lines",
        name="체내 잔존 카페인",
        line=dict(color="#7B5EA7", width=3),
    ))

    decay_fig.add_hline(
        y=threshold_mg,
        line_width=2,
        line_dash="dash",
        line_color="#D62728",
        annotation_text="50mg 수면 방해 임계선",
        annotation_position="right",
    )

    bedtime_dt = datetime.combine(base_dt.date(), bedtime)
    if bedtime_dt <= base_dt:
        bedtime_dt += timedelta(days=1)
    if bedtime_dt <= base_dt + timedelta(hours=16):
        decay_fig.add_vline(
            x=bedtime_dt,
            line_width=2,
            line_dash="dot",
            line_color="#1F77B4",
            annotation_text=f"목표 취침 {bedtime.strftime('%H:%M')}",
            annotation_position="top",
        )

    if deadline is not None:
        deadline_in_curve = deadline
        if base_dt <= deadline_in_curve <= base_dt + timedelta(hours=16):
            decay_fig.add_vline(
                x=deadline_in_curve,
                line_width=2,
                line_dash="dash",
                line_color="#2CA02C",
                annotation_text=f"마지노선 {deadline_text}",
                annotation_position="bottom",
            )

    decay_fig.update_layout(
        height=430,
        margin=dict(l=45, r=25, t=35, b=45),
        xaxis=dict(title="시각", tickformat="%H:%M", hoverformat="%H:%M"),
        yaxis=dict(title="체내 잔존 카페인 (mg)", rangemode="tozero"),
        hovermode="x unified",
    )
    st.plotly_chart(decay_fig, use_container_width=True)
