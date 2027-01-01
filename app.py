import importlib
import os
import tempfile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import analyzer
import form
import mechanics

# 公開環境では更新後も古い analyzer が残ることがあるので、必ず読み直す
importlib.reload(analyzer)
importlib.reload(mechanics)
importlib.reload(form)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "pose_landmarker_lite.task")

st.set_page_config(page_title="縄跳び解析ツール", page_icon="🏃")
st.title("縄跳び解析ツール")
st.write("縄跳びの動画から、回数・時間・ペース・デュラビリティを解析し、"
         "フォームの改善ポイントを出します。")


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
        "- 手の位置と左右差は正面から、上体の前後の傾きは真横から撮ると分かる\n"
        "- 明るい場所で撮る（暗いと体の輪郭がぶれます）"
    )

if uploaded_video is None:
    st.stop()

video_id = (uploaded_video.name, uploaded_video.size,
            getattr(uploaded_video, "file_id", None))

left, right = st.columns(2)
kind = left.radio("跳び方", [form.DOUBLE, "前跳び・その他"], horizontal=True)
stature = right.number_input(
    "跳ぶ選手の身長（cm）", min_value=80.0, max_value=230.0, value=None,
    step=0.5, format="%.1f", placeholder="例：170",
    help="入れると、足が床から上がった高さもcmで出します。"
         "空欄のままでも解析できます。")

if st.button("解析する", type="primary"):
    st.session_state.pop("pose", None)
    st.session_state["pose"] = read_pose(uploaded_video)
    st.session_state["pose_id"] = video_id

if (len(st.session_state.get("pose", ())) != 5
        or st.session_state.get("pose_id") != video_id):
    st.stop()

times, body, torso, foot, joints = st.session_state["pose"]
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

rounds = result.count > 1 and st.radio(
    "数え方", ["跳んだ回数", "縄の周回"], horizontal=True,
    captions=["最初に床を離れた瞬間が0秒", "1回目の着地が0秒（回数は1つ少ない）"],
    help="手で計ったときの始め方に合わせて選んでください。「縄の周回」は、"
         "着地から次の着地までを1周と数えます。") == "縄の周回"
count = result.count - 1 if rounds else result.count
zero = float(result.landings[0] if rounds else result.takeoffs[0])
duration = result.jumping_time - (zero - float(result.takeoffs[0]))


def time_at(n):
    """選んだ数え方で、n回目までにかかった秒数。"""
    return float(result.landings[n if rounds else n - 1]) - zero


pace = count / duration * 60
col1, col2, col3 = st.columns(3)
col1.metric("縄の周回" if rounds else "ジャンプ回数", f"{count} 回")
col2.metric("跳んでいた時間", clock(duration))
col3.metric("ペース", f"{pace:.1f} 回/分")

# ---- 達成タイム ----
st.subheader("達成タイム")
if count >= 100:
    rows = []
    for n in range(100, count + 1, 100):
        previous = time_at(n - 100) if n > 100 else 0
        rows.append({"回数": f"{n}回目", "タイム": clock(time_at(n)),
                     "100回ごとのLAP": clock(time_at(n) - previous)})
    st.table(pd.DataFrame(rows).set_index("回数"))
else:
    st.write("100回に届いていません。")
st.write(f"最後（{count}回目）：{clock(time_at(count))}")

if count >= 50:
    st.subheader("50回ごとのラップ")
    rows = []
    for n in range(50, count + 1, 50):
        previous = time_at(n - 50) if n > 50 else 0
        rows.append({"区間": f"{n - 49}〜{n}回目",
                     "ラップ": clock(time_at(n) - previous)})
    st.table(pd.DataFrame(rows).set_index("区間"))

st.caption(("着地から次の着地までを、縄の1周と数えます。0秒は1回目の着地です。"
            f"跳んだ回数は{result.count}回です。このあとのデュラビリティと"
            "改善ポイントは、跳んだ回数で区切っています。" if rounds else
            "縄を跳び、両足が床から離れて再び着いたら1回と数えます。0秒は最初に"
            "足が床から離れた瞬間、N回目はN回目の着地の瞬間です。")
           + "引っかかって止まった時間も達成タイムに含みます。")

# ---- 跳んだ高さ ----
report = form.diagnose(result, times, joints, kind, stature)
st.subheader("跳んだ高さ")
c1, c2 = st.columns(2)
c1.metric("体が浮いた高さ（推定）",
          f"約{report.jump_cm:.0f}cm" if np.isfinite(report.jump_cm) else "—")
if np.isfinite(report.foot_cm):
    c2.metric("足の高さ（推定）", f"約{report.foot_cm:.0f}cm")
elif stature:
    st.write("足元がはっきり映っていないため、足の高さは出していません。")
else:
    st.write("選手の身長を入れると、足が床から上がった高さも出します。")
st.caption("体が浮いた高さは、足が床を離れた瞬間から頂点までの重心の"
           "上がりで、滞空時間から計算します。膝を曲げて着地すると、滞空時間が"
           "延びて高めに出ます。足の高さは、床から足の"
           "一番低いところまでで、膝や足首を曲げた分も含みます。"
           "どちらも、跳びながら前後に動いた分の影響を除いています。")
if np.isfinite(report.body_cm):
    gap = report.body_cm / report.jump_cm - 1
    text = (f"身長をものさしにして映像から測ると、体が浮いた高さは"
            f"約{report.body_cm:.0f}cmです。")
    if abs(gap) > form.HEIGHT_GAP:
        st.warning(text + "滞空時間からの値と差が大きいため、身長の入力と、"
                   "全身が映っているかを確認してください。")
    else:
        st.write(text + "滞空時間からの値とおおむね合っています。")

# ---- デュラビリティ ----
st.subheader("デュラビリティ")
if report.quarters:
    c1, c2 = st.columns(2)
    c1.metric("有効性指数の維持率", f"{report.effect:.1f}%")
    c2.metric(f"ペース維持率（{report.grade}）", f"{report.retention:.1f}%")
    work_up = (report.last["work"] / report.first["work"] - 1) * 100
    pace_down = report.retention - 100
    if work_up > 3 and pace_down < -1:
        st.write(f"1回の仕事は**{work_up:.0f}%増えた**のに、ペースは"
                 f"**{-pace_down:.0f}%落ちています**。体は大きく使っている"
                 "のに、速さにつながっていません。")
    elif report.effect >= 97:
        st.write("出した仕事を、最後まで同じようにペースへつなげられています。")
    st.write(report.summary)
    if report.drop_at and report.retention < 97:
        st.write(f"**{report.drop_at}回目あたり**から、入りのペースより"
                 "3%以上遅い状態が続いています。")
    curve = pd.DataFrame(report.pace_curve, columns=["回数", "ペース"]).dropna()
    st.altair_chart(
        alt.Chart(curve).mark_line(color="#e4572e").encode(
            x=alt.X("回数:Q", title="回数（回目）"),
            y=alt.Y("ペース:Q", title="ペース（回/分）",
                    scale=alt.Scale(zero=False)),
            tooltip=["回数", alt.Tooltip("ペース:Q", format=".1f")])
        .properties(height=220))
    st.table(pd.DataFrame([{
        "区間（回目）": q["range"].replace("回目", ""),
        "回/分": f"{q['pace']:.1f}", "有効性": f"{q['effect']:.0f}", "滞空 秒": f"{q['air']:.3f}",
        "接地 秒": f"{q['contact']:.3f}", "体の高さ cm": f"{q['jump']:.0f}",
        **({"足の高さ cm": f"{q['foot']:.0f}"}
           if np.isfinite(report.foot_cm) else {})}
        for q in report.quarters]).set_index("区間（回目）"))
    st.caption("有効性指数は「ペース÷1回の仕事」で、出した力がどれだけ速さに"
               "つながったかを表します。最初の1/4を100としています。仕事は重心を"
               "持ち上げる分だけで、腕と縄の分は含みません。同じ選手の変化を"
               "見るための値です。ペース維持率は、最後の1/4のペース÷最初の1/4のペースです。"
               "97%以上「とても良い」、94%以上「良い」、90%以上「もう一歩」と"
               "しています（このアプリの目安）。体の高さは滞空時間からの推定です。")
else:
    st.write(f"デュラビリティは、{form.MIN_JUMPS}回以上跳んだ動画で出します。")

# ---- 力学の変化 ----
if report.first:
    st.subheader("力学で見た変化")
    a, b = report.first, report.last

    def change(key):
        return f"{(b[key] / a[key] - 1) * 100:+.0f}%"
    st.table(pd.DataFrame([
        ("離地の速さ", f"{a['speed']:.2f}m/秒", f"{b['speed']:.2f}m/秒",
         change("speed")),
        ("1回の仕事（体重1kgあたり）", f"{a['work']:.2f}J", f"{b['work']:.2f}J",
         change("work")),
        ("床を蹴るパワー（体重1kgあたり）", f"{a['power']:.0f}W",
         f"{b['power']:.0f}W", change("power")),
        ("床を押す平均の力", f"体重の{a['force']:.1f}倍",
         f"体重の{b['force']:.1f}倍", change("force")),
        ("脚のばねの硬さ", "100", f"{b['spring'] / a['spring'] * 100:.0f}",
         change("spring")),
    ], columns=["項目", "最初の1/4", "最後の1/4", "変化"]).set_index("項目"))
    st.write(f"この動画で、重心を合計**約{report.lifted:.0f}m**"
             f"持ち上げています（1回あたり、沈み込みから頂点まで"
             f"約{report.swing_cm:.0f}cm）。")
    if b["power"] > a["power"] * 1.03 and report.retention < 99:
        st.write("床を蹴るパワーは後半も落ちていません。ペースが落ちた理由は、"
                 "脚の力不足より、縄の回転や力の使い方にある可能性があります。")
    st.caption("滞空時間と接地時間から計算した推定です。仕事は、沈み込みから"
               "頂点まで重心を持ち上げる分です。腱の弾みで戻る分も含みます。"
               "力・パワー・ばねの硬さは"
               "接地時間のわずかな差で大きく変わるので、値そのものより"
               "変化を見てください。床を押す力は接地中の平均で、瞬間的にはもっと"
               "大きくなります。ばねの硬さは最初の1/4を100としています。")

# ---- 改善ポイント ----
st.subheader("改善ポイント")
shown = report.findings
if not shown:
    st.success("目安を超える大きな課題は見つかりませんでした。")
    shown = report.candidates[:1]
    if shown:
        st.write("さらに伸ばすなら、次の項目です。")
for i, f in enumerate(shown, 1):
    # 目安に届いていない項目は「課題」ではなく、確認する点として見せる
    title = f.title if f.score >= 1 else f"確認する点：{f.title}（目安の範囲内）"
    with st.container(border=True):
        st.markdown(f"#### {i}. {title}")
        st.markdown(f"**測った結果**　{f.evidence}。")
        if f.score >= 1:
            st.markdown(f"**力学で見ると**　{f.physics}。")
            st.markdown(f"**動きの意味**　{f.meaning}")
        st.markdown(f"**強化するポイント（体づくり）**　{f.strengthen}")
        st.markdown(f"**意識するポイント（動き）**　{f.focus}")

with st.expander("フォームの数値と、出していない項目"):
    def show(value, text):
        return text if np.isfinite(value) else "—"
    st.table(pd.DataFrame([
        ("撮影の向き（自動判定）", report.view),
        ("滞空時間", show(report.air, f"{report.air:.3f}秒")),
        ("接地時間", show(report.contact, f"{report.contact:.3f}秒")),
        ("ジャンプの高さ（推定）", show(report.jump_cm, f"約{report.jump_cm:.0f}cm")),
        ("リズムのばらつき", show(report.rhythm, f"{report.rhythm * 100:.1f}%")),
    ], columns=["項目", "値"]).set_index("項目"))
    for text in report.skipped:
        st.write(f"- {text}")
    st.caption("二重跳びの参考値は、世界王者・ジュニア王者を測った研究"
               "（Life 2026, 16(7), 1078）によるものです。課題とみなす境目は"
               "このアプリの目安で、縄の動きと筋力は直接測っていません。"
               "身体重心は、日本人選手の身体部分係数（阿江ほか 1992、"
               "男子の値）で計算しています。女子や高齢者の係数に替えても、"
               "高さの差は0.1cm未満でした。ばねの硬さは"
               " Dalleau ほか（2004）の方法です。動きの考え方は、"
               "阿江通良・藤井範久『スポーツバイオメカニクス20講』（朝倉書店）"
               "を参考に、縄跳びへ当てはめたものです。"
               "痛みがあるときは、強化メニューを行わないでください。")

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
    "回数": np.arange(result.count) + (0 if rounds else 1)})
marks = marks[(marks["秒"] >= view) & (marks["秒"] <= view + 10)]
x = alt.X("秒:Q", scale=alt.Scale(domain=[view, view + 10]), title="動画の時間（秒）")
y = alt.Y("高さ:Q", title="体の高さ", axis=alt.Axis(labels=False, ticks=False))
points = alt.Chart(marks).encode(x=x, y=y)
st.altair_chart(
    alt.Chart(wave).mark_line(color="#7a8aa0").encode(x=x, y=y)
    + points.mark_circle(size=70, color="#e4572e").encode(tooltip=["回数", "秒"])
    + points.mark_text(dy=14, fontSize=11, color="#e4572e").encode(text="回数:Q"))
