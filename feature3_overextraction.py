"""Feature 3: over-extraction risk and re-steeping recipe optimization."""

from __future__ import annotations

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


def _predict_components(model, frame: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(frame[MODEL_COLUMNS]), dtype=float)


def _risk_level(
    tea_type: str,
    temp_c: float,
    tannin_per_100ml: float,
    tc_ratio: float,
) -> tuple[str, float]:
    """Combine tea sensitivity, tannin concentration, and T/C balance."""
    if tea_type in ("Green", "White"):
        if temp_c >= 95:
            temp_pressure = 18.0
        elif temp_c >= 85:
            temp_pressure = 12.0
        elif temp_c >= 75:
            temp_pressure = 5.0
        else:
            temp_pressure = 0.0
        tannin_threshold = 12.0
    elif tea_type == "Matcha":
        temp_pressure = 8.0 if temp_c >= 85 else 3.0
        tannin_threshold = 16.0
    else:
        temp_pressure = 8.0 if temp_c >= 95 else (4.0 if temp_c >= 85 else 0.0)
        tannin_threshold = 14.0

    concentration_pressure = max(tannin_per_100ml - tannin_threshold, 0.0) * 1.8
    ratio_pressure = max(tc_ratio - 1.2, 0.0) * 45.0
    ratio_bonus = abs(tc_ratio - 1.0) * 8.0
    risk_score = temp_pressure + concentration_pressure + ratio_pressure + ratio_bonus

    if risk_score < 18.0:
        return "안전", risk_score
    if risk_score < 42.0:
        return "주의", risk_score
    return "위험", risk_score


def _taste_score(caffeine_mg: float, tannin_mg: float, tc_ratio: float) -> float:
    caffeine_quality = np.clip(caffeine_mg / 50.0, 0.0, 1.0)
    ratio_quality = np.clip(1.0 - abs(tc_ratio - 1.0) / 1.0, 0.0, 1.0)
    tannin_penalty = np.clip(tannin_mg / 100.0, 0.0, 1.0)
    return float(np.clip(100.0 * (0.35 * caffeine_quality + 0.50 * ratio_quality + 0.15 * (1.0 - tannin_penalty)), 0.0, 100.0))


def render_overextraction_guide(model, input_df: pd.DataFrame) -> None:
    """Diagnose over-extraction and optimize the next infusion recipe."""
    if list(input_df.columns) != MODEL_COLUMNS:
        missing = [column for column in MODEL_COLUMNS if column not in input_df.columns]
        if missing:
            raise ValueError(f"input_df에 필요한 피처가 없습니다: {missing}")
        input_df = input_df[MODEL_COLUMNS]

    current = input_df.iloc[0]
    prediction = _predict_components(model, input_df)
    caffeine_mg = max(float(prediction[0, 0]), 0.0)
    tannin_mg = max(float(prediction[0, 1]), 0.0)
    tc_ratio = tannin_mg / max(caffeine_mg, 0.1)
    water_ml = float(current["water_ml"])
    tannin_per_100ml = tannin_mg / max(water_ml, 0.1) * 100.0

    tea_type = str(current["tea_type"])
    temp_c = float(current["temp_c"])
    steep_sec = float(current["steep_sec"])
    current_infusion = int(current["infusion_num"])

    risk_level, risk_score = _risk_level(tea_type, temp_c, tannin_per_100ml, tc_ratio)
    astringency_index = float(np.clip(100.0 * (0.55 * np.clip(tannin_per_100ml / 30.0, 0.0, 1.0) + 0.45 * np.clip(tc_ratio / 2.0, 0.0, 1.0)), 0.0, 100.0))

    st.subheader("과추출 위험도 진단 및 재탕 레시피 보정")

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("과추출 위험 등급", risk_level)
    metric2.metric("예상 떫은맛 지수 (0~100점)", f"{astringency_index:.1f}점")
    metric3.metric("100ml당 타닌 농도", f"{tannin_per_100ml:.1f} mg")

    if risk_level == "안전":
        st.success(
            f"현재 추출은 비교적 균형적입니다. 떫은맛과 쓴맛의 자극이 낮고, 공복 시에도 상대적으로 부담이 작은 편입니다. "
            f"다만 개인 위장 상태에 따라 달라질 수 있습니다."
        )
    elif risk_level == "주의":
        st.warning(
            f"떫은맛과 쓴맛이 점차 두드러질 수 있는 구간입니다. 공복 음용 시 위장 자극이나 속쓰림에 주의하고, "
            f"재탕에서는 온도 또는 우림 시간을 낮추는 것을 권장합니다."
        )
    else:
        st.error(
            f"과추출 위험이 높습니다. 강한 떫은맛·쓴맛과 함께 공복 위장 자극이 발생할 수 있습니다. "
            f"즉시 온도를 낮추거나 우림 시간을 줄이고 재탕 전 찻잎 상태를 확인하세요."
        )

    next_infusion = min(current_infusion + 1, 3)

    temperatures = np.arange(65, 101, 5)
    steep_times = np.arange(30, 301, 15)

    grid_rows = []
    for temperature in temperatures:
        for seconds in steep_times:
            grid_rows.append({
                "tea_type": tea_type,
                "temp_c": int(temperature),
                "steep_sec": int(seconds),
                "water_ml": water_ml,
                "leaf_g": float(current["leaf_g"]),
                "infusion_num": next_infusion,
            })
    grid = pd.DataFrame(grid_rows)
    grid_predictions = _predict_components(model, grid)
    grid["caffeine_mg"] = np.clip(grid_predictions[:, 0], 0.0, None)
    grid["tannin_mg"] = np.clip(grid_predictions[:, 1], 0.0, None)
    grid["tc_ratio"] = grid["tannin_mg"] / np.maximum(grid["caffeine_mg"], 0.1)
    grid["taste_score"] = grid.apply(
        lambda row: _taste_score(row["caffeine_mg"], row["tannin_mg"], row["tc_ratio"]),
        axis=1,
    )

    valid = grid[(grid["tc_ratio"] >= 0.75) & (grid["tc_ratio"] <= 1.35)].copy()
    if valid.empty:
        valid = grid.copy()

    # Favor the highest balance while preserving useful caffeine/tannin extraction.
    valid["effective_component"] = (
        np.clip(valid["caffeine_mg"] / 30.0, 0.0, 1.0) * 0.45
        + np.clip(valid["tannin_mg"] / 60.0, 0.0, 1.0) * 0.55
    )
    valid["selection_score"] = valid["taste_score"] * 0.72 + valid["effective_component"] * 28.0

    best = valid.sort_values(
        ["selection_score", "caffeine_mg", "taste_score"],
        ascending=[False, False, False],
    ).iloc[0]

    st.markdown("#### 재탕 레시피 보정")

    if current_infusion == 3:
        st.info(
            "3탕 이후에는 유효 성분이 대부분 소진되었을 가능성이 큽니다. 찻잎 교체를 권장하며, "
            "남은 잎을 활용한다면 낮은 온도에서 6~8시간 냉침을 시도해 부드럽게 우릴 수 있습니다."
        )
        st.caption("아래 시뮬레이션은 비교 참고용으로 3탕 기준 예상 성분을 보여줍니다.")
    else:
        opt_col1, opt_col2, opt_col3 = st.columns(3)
        opt_col1.metric("추천 재탕 횟수", f"{next_infusion}탕")
        opt_col2.metric(
            "보정 물 온도",
            f"{int(best['temp_c'])}°C",
            delta=f"{int(best['temp_c']) - int(temp_c):+d}°C",
        )
        opt_col3.metric(
            "보정 우림 시간",
            f"{int(best['steep_sec'])}초",
            delta=f"{int(best['steep_sec']) - int(steep_sec):+d}초",
        )
        st.info(
            f"보정 레시피 적용 시 예상 카페인은 **{best['caffeine_mg']:.1f} mg**, "
            f"타닌은 **{best['tannin_mg']:.1f} mg**이며 "
            f"T/C Ratio는 **{best['tc_ratio']:.2f}**입니다."
        )

    st.markdown("#### 재탕 온도×시간 맛 밸런스 시뮬레이션")

    heatmap = grid.pivot(index="temp_c", columns="steep_sec", values="taste_score").sort_index()
    z_values = heatmap.to_numpy()

    heatmap_fig = go.Figure()
    heatmap_fig.add_trace(go.Heatmap(
        z=z_values,
        x=[int(value) for value in heatmap.columns],
        y=[int(value) for value in heatmap.index],
        colorscale="RdYlGn",
        zmin=0,
        zmax=100,
        colorbar=dict(title="밸런스 점수"),
        hovertemplate="온도=%{y}°C<br>시간=%{x}초<br>밸런스=%{z:.1f}<extra></extra>",
    ))
    heatmap_fig.add_trace(go.Scatter(
        x=[int(best["steep_sec"])],
        y=[int(best["temp_c"])],
        mode="markers",
        marker=dict(symbol="star", size=16, color="#FFFFFF", line=dict(color="#222222", width=2)),
        name="추천 최적 지점",
    ))
    heatmap_fig.update_layout(
        height=480,
        margin=dict(l=55, r=25, t=35, b=55),
        xaxis=dict(title="우림 시간 (초)", dtick=30),
        yaxis=dict(title="물 온도 (°C)", dtick=5),
    )
    st.plotly_chart(heatmap_fig, use_container_width=True)
