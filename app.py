import importlib
import os
import tempfile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import analyzer

# 公開環境では更新後も古い analyzer が残ることがあるので、必ず読み直す
importlib.reload(analyzer)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "pose_landmarker_lite.task")

st.set_page_config(page_title="縄跳び解析ツール", page_icon="🏃")
st.title("縄跳び解析ツール")
st.write("縄跳びの動画を選択すると、回数・時間・ペースを解析します。")


def clock(seconds):
    """51.09 → 51"09 、 105.18 → 1'45"18"""
    if seconds is None:
        return "—"
    hundredths = int(round(seconds * 100))
    minutes, rest = divmod(hundredths, 6000)
    sec, frac = divmod(rest, 100)
    return f"{minutes}'{sec:02d}\"{frac:02d}" if minutes else f'{sec}"{frac:02d}'


def read_pose(uploaded):
    suffix = os.path.splitext(uploaded.name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        path = tmp.name
    bar = st.progress(0.0, text="解析中...")
    try:
        return analyzer.extract_pose(
            path, MODEL_PATH,
            lambda x: bar.progress(x, text=f"解析中... {x:.0%}"))
    finally:
        bar.empty()
        os.remove(path)


uploaded_video = st.file_uploader("解析する動画を選択", type=["mp4", "mov"])

with st.expander("精度を上げる撮り方"):
    st.markdown(
        "- カメラを固定し、頭から足先まで全身を入れる\n"
        "- 映る人は1人だけにする\n"
        "- 明るい場所で撮る（暗いと体の輪郭がぶれます）"
    )

if uploaded_video is None:
    st.stop()

video_id = (uploaded_video.name, uploaded_video.size,
            getattr(uploaded_video, "file_id", None))

if st.button("解析する", type="primary"):
    st.session_state.pop("pose", None)
    st.session_state["pose"] = read_pose(uploaded_video)
    st.session_state["pose_id"] = video_id

if "pose" not in st.session_state or st.session_state.get("pose_id") != video_id:
    st.stop()

times, body, torso, foot = st.session_state["pose"]
if len(times) < 2 or not np.isfinite(body).any():
    st.error("動画から姿勢を十分に検出できませんでした。")
    st.stop()

length = float(np.ceil(times[-1] * 10) / 10)
start, end = st.slider(
    "解析する範囲（秒）", 0.0, length, (0.0, length), 0.1,
    help="準備の動きや練習跳びが数えられたときは、本番の部分だけに絞ってください。")

result = analyzer.analyze(times, body, torso, foot, start, end)
if result.excluded:
    st.info("本番の前後の短い動きを除きました："
            + "、".join(f"{a:.0f}〜{b:.0f}秒の{n}回" for a, b, n in result.excluded))
    if st.checkbox("除いた動きも数える"):
        result = analyzer.analyze(times, body, torso, foot, start, end,
                                  include_short=True)

if result.count == 0:
    st.error("縄跳びを十分に検出できませんでした。")
    st.stop()

pace = result.count / result.jumping_time * 60
col1, col2, col3 = st.columns(3)
col1.metric("ジャンプ回数", f"{result.count} 回")
col2.metric("跳んでいた時間", clock(result.jumping_time))
col3.metric("ペース", f"{pace:.1f} 回/分")

# ---- 達成タイム ----
st.subheader("達成タイム")
if result.count >= 100:
    rows = []
    for n in range(100, result.count + 1, 100):
        previous = result.time_at(n - 100) if n > 100 else 0
        rows.append({"回数": f"{n}回目", "タイム": clock(result.time_at(n)),
                     "100回ごとのLAP": clock(result.time_at(n) - previous)})
    st.table(pd.DataFrame(rows).set_index("回数"))
else:
    st.write("100回に届いていません。")
st.write(f"最後（{result.count}回目）：{clock(result.time_at(result.count))}")

if result.count >= 50:
    st.subheader("50回ごとのラップ")
    rows = []
    for n in range(50, result.count + 1, 50):
        previous = result.time_at(n - 50) if n > 50 else 0
        rows.append({"区間": f"{n - 49}〜{n}回目",
                     "ラップ": clock(result.time_at(n) - previous)})
    st.table(pd.DataFrame(rows).set_index("区間"))

st.caption("縄を跳び、両足が床から離れて再び着いたら1回と数えます。"
           "0秒は最初に足が床から離れた瞬間、N回目はN回目の着地の瞬間です。"
           "引っかかって止まった時間も達成タイムに含みます。")

# ---- 信頼度 ----
notes = []
if not result.feet_used:
    notes.append("足元がはっきり映っていないため、体の上下動から着地を推定しました。"
                 "足先まで入れて撮ると確実です。")
if result.pose_rate < 0.9:
    notes.append(f"跳んでいる間に体を検出できたのは{result.pose_rate:.0%}でした。")
if result.filled.any():
    notes.append(f"体が見えなかった区間の{int(result.filled.sum())}回は、"
                 "前後のリズムから補いました。")
if result.irregular:
    notes.append(f"リズムが大きく乱れた箇所が{result.irregular}か所あります。"
                 "数え漏れや余分なカウントの可能性があります。")
if len(result.sets) > 1:
    notes.append(f"途中で{len(result.sets) - 1}回、1.5秒を超える中断がありました。")
if notes:
    st.warning("\n".join(f"- {n}" for n in notes))

# ---- 確認用グラフ ----
st.subheader("検出の確認")
st.caption("線は体の上下動、点は数えた着地です。山1つに点1つなら正しく数えています。")
first = float(result.takeoffs[0])
last = float(result.landings[-1])
if last - first > 10:
    view = st.slider("グラフの表示位置（秒）", 0.0, float(max(0.1, last - 9)),
                     float(max(0.0, first - 1)), 0.5)
else:
    view = max(0.0, first - 1)
window = (result.grid >= view) & (result.grid <= view + 10)
wave = pd.DataFrame({"秒": result.grid[window][::3],
                     "高さ": result.height[window][::3]})
marks = pd.DataFrame({
    "秒": result.landings,
    "高さ": np.interp(result.landings, result.grid,
                    np.nan_to_num(result.height)),
    "回数": np.arange(1, result.count + 1)})
marks = marks[(marks["秒"] >= view) & (marks["秒"] <= view + 10)]
x = alt.X("秒:Q", scale=alt.Scale(domain=[view, view + 10]), title="動画の時間（秒）")
y = alt.Y("高さ:Q", title="体の高さ", axis=alt.Axis(labels=False, ticks=False))
points = alt.Chart(marks).encode(x=x, y=y)
st.altair_chart(
    alt.Chart(wave).mark_line(color="#7a8aa0").encode(x=x, y=y)
    + points.mark_circle(size=70, color="#e4572e").encode(tooltip=["回数", "秒"])
    + points.mark_text(dy=14, fontSize=11, color="#e4572e").encode(text="回数:Q"))
