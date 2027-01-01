"""デュラビリティとフォームの診断（画面表示は app.py）。

しきい値はこのアプリの目安で、医学的・競技的な基準値ではない。
現場の感覚に合わせて、下の定数を変えてよい。

二重跳びの参考値
  世界王者・ジュニア王者の二重跳び（120回/分）では接地が約0.18秒、
  1回の周期は0.5秒。差し引きの滞空は約0.32秒で、周期の約63%。
  Life 2026, 16(7), 1078. doi:10.3390/life16071078
  熟練者は未熟練者より滞空が短く、重心の上下動が小さい。
  Korean J Sport Biomech 2017, 27(3), 171-179.
"""
from dataclasses import dataclass, field

import numpy as np

import mechanics as mech

DOUBLE = "二重跳び"
MIN_JUMPS = 40            # デュラビリティを出すのに必要な回数
GRADES = [(97, "とても良い"), (94, "良い"), (90, "もう一歩"), (0, "課題あり")]

# トップ選手との比較で判断する項目。最適な条件は選手ごとに違うので後回しにする
ELITE_BASED = ("air_share", "contact_long")
ELITE_AIR_SHARE = 0.63    # 二重跳びの、滞空が1周期に占める割合の参考値
AIR_SHARE_MARGIN = 0.04   # 参考値をこれだけ超えたら課題とする
CONTACT_LIMIT = 0.21      # 二重跳びで、接地が長いとみなす時間（秒）
AIR_GROWTH = 0.04         # 後半に滞空が伸びたとみなす割合
CONTACT_GROWTH = 0.08     # 後半に接地が伸びたとみなす割合
RHYTHM_LIMIT = 0.025      # リズムのばらつき（1周期に対する比）
DEPTH_LIMIT = 1.25        # 体の大きさの変化（前後の移動）。最大÷最小
SIDE_LIMIT = 1.0          # 左右の移動（体幹の長さに対する比）
HAND_LEVEL_LIMIT = 0.12   # 左右の手の高さの差（体幹の長さに対する比）
HAND_SPREAD_GROWTH = 0.12  # 後半に手の幅が変わったとみなす割合
TILT_LIMIT = 6.0          # 正面から見た体の傾き（度）
BODY_SHARE = 0.78         # 肩から足首までの長さが身長に占める割合（標準的な体型）
HEIGHT_GAP = 0.25         # 2つの方法の高さがこれ以上違えば知らせる
TUCK_GROWTH = 4.0         # 後半に脚の引き上げが増えたとみなす量（cm）
LEAN_LIMIT = 15.0         # 横から見た体の前後の傾き（度）


@dataclass
class Finding:
    key: str
    own: bool       # 本人の動画の中だけで判断した項目か
    score: float    # 1以上で「課題」。大きいほど優先
    title: str
    evidence: str   # 測った数字
    physics: str    # 力学で見ると
    meaning: str    # 動きの意味
    strengthen: str
    focus: str
    goal: str = ""  # 次の動画での目標
    onset: int = 0  # 変化が始まった回数（0は特定できない）
    event: str = ""  # 流れの説明に使う短い言い方


@dataclass
class Report:
    view: str = "不明"                 # 正面 / 横 / 斜め / 不明
    air: float = np.nan                # 秒
    contact: float = np.nan
    rhythm: float = np.nan             # 割合
    jump_cm: float = np.nan
    body_cm: float = np.nan            # 身長をものさしにした、体が浮いた高さ
    foot_cm: float = np.nan            # 身長をものさしにした、足の高さ
    depth: float = np.nan
    side: float = np.nan
    swing_cm: float = np.nan           # 沈み込みから頂点までの重心の上下動
    lifted: float = np.nan             # 重心を持ち上げた合計（m）
    first: dict = field(default_factory=dict)   # 最初の1/4の力学量
    last: dict = field(default_factory=dict)    # 最後の1/4の力学量
    quarters: list = field(default_factory=list)
    retention: float = np.nan          # %
    grade: str = ""
    effect: float = np.nan             # 有効性指数の維持率（%）
    drop_at: int = 0                   # ペースが落ち始めた回数（0は落ちていない）
    summary: str = ""
    pace_curve: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    flow: str = ""                     # 崩れた順番と、ペースが落ちた区間
    kept: str = ""                     # 最後まで保てたところ
    findings: list = field(default_factory=list)
    candidates: list = field(default_factory=list)
    skipped: list = field(default_factory=list)


def _per_jump(result):
    """1回ごとの周期・滞空・接地。中断をまたぐもの、補ったものは NaN。"""
    n = result.count
    air = result.landings - result.takeoffs
    period, contact = np.full(n, np.nan), np.full(n, np.nan)
    for a, b in result.sets:
        period[a + 1:b + 1] = np.diff(result.landings[a:b + 1])
        contact[a + 1:b + 1] = (result.takeoffs[a + 1:b + 1]
                                - result.landings[a:b])
    bad = result.filled.copy()
    bad[1:] |= result.filled[:-1]
    for x in (air, period, contact):
        x[bad] = np.nan
    return period, air, contact


def _smooth(x, width):
    """NaN を無視した移動中央値。"""
    half = width // 2
    return np.array([np.nanmedian(x[max(0, i - half):i + half + 1])
                     if np.isfinite(x[max(0, i - half):i + half + 1]).any()
                     else np.nan for i in range(len(x))])


def _quarter(x, i):
    n = len(x)
    part = x[i * n // 4:(i + 1) * n // 4]
    return float(np.nanmedian(part)) if np.isfinite(part).any() else np.nan


def _growth(x):
    first, last = _quarter(x, 0), _quarter(x, 3)
    return last / first - 1 if first > 0 else np.nan


def _posture(result, times, joints):
    """1回ごとの姿勢の値。体の大きさで割り、撮影距離の影響を減らす。"""
    n = result.count
    keys = ("size", "x", "spread", "level", "lean", "width")
    out = {k: np.full(n, np.nan) for k in keys}
    arms = joints[:, [13, 14, 15, 16], 2].min(axis=1) > 0.5
    left, right = joints[:, 11, :2], joints[:, 12, :2]
    shoulder = (left + right) / 2
    hip = (joints[:, 23, :2] + joints[:, 24, :2]) / 2
    ankle = (joints[:, 27, :2] + joints[:, 28, :2]) / 2
    torso = np.hypot(*(shoulder - hip).T)
    torso = np.where(torso > 1, torso, np.nan)
    values = {
        "size": ankle[:, 1] - shoulder[:, 1],
        "x": hip[:, 0],
        "spread": np.abs(joints[:, 15, 0] - joints[:, 16, 0]) / torso,
        "level": (joints[:, 15, 1] - joints[:, 16, 1]) / torso,
        "lean": np.degrees(np.arctan2(shoulder[:, 0] - hip[:, 0],
                                      hip[:, 1] - shoulder[:, 1])),
        "width": np.abs(left[:, 0] - right[:, 0]) / torso,
    }
    for i in range(n):
        m = (times >= result.takeoffs[i]) & (times <= result.landings[i])
        for k, v in values.items():
            w = v[m & arms] if k in ("spread", "level") else v[m]
            if np.isfinite(w).any():
                out[k][i] = np.nanmedian(w)
    m = (times >= result.takeoffs[0]) & (times <= result.landings[-1])
    out["torso"] = float(np.nanmedian(torso[m]))
    return out


def _measured_heights(result, times, joints, stature, physique):
    """身長をものさしにして、1回ごとの体の上がりと足の高さ（cm）を測る。

    ものさしは跳ぶたびに、その時の体の大きさから作り直す。
    跳びながら遠ざかっても近づいても、高さの値は変わらない。
    """
    n = result.count
    body_cm, foot_cm = np.full(n, np.nan), np.full(n, np.nan)
    p = joints[:, :, :2].astype(float)
    shoulder = (p[:, 11] + p[:, 12]) / 2
    hip = (p[:, 23] + p[:, 24]) / 2
    knee = (p[:, 25] + p[:, 26]) / 2
    ankle = (p[:, 27] + p[:, 28]) / 2
    # 膝を曲げても変わらないよう、各部の長さを足し合わせる
    length = sum(np.hypot(*(a - b).T) for a, b in
                 ((shoulder, hip), (hip, knee), (knee, ankle)))
    body = mech.center_of_mass(joints, physique)[:, 1]
    # かかととつま先のうち一番低い点。左右では低いほうの足を使う
    sole = joints[:, [29, 30, 31, 32], 1].astype(float).max(axis=1)
    seen = joints[:, [29, 30, 31, 32], 2].min(axis=1) > 0.5
    sole = np.where(seen, sole, np.nan)

    def floor(a, b):
        m = (times >= a) & (times <= b) & np.isfinite(sole)
        return np.median(sole[m]) if m.any() else np.nan

    for i in range(n):
        a, b = result.takeoffs[i], result.landings[i]
        m = (times >= a) & (times <= b) & np.isfinite(length)
        if result.filled[i] or m.sum() < 5:
            continue
        cm = BODY_SHARE * stature / np.median(length[m])
        mid, half = (a + b) / 2, (b - a) / 2
        curve = np.polyfit(times[m] - mid, -body[m], 2)
        if curve[0] < 0:
            ends = (np.polyval(curve, -half) + np.polyval(curve, half)) / 2
            top = curve[2] - curve[1] ** 2 / (4 * curve[0])
            body_cm[i] = (top - ends) * cm
        # 床の位置は、跳ぶ直前と直後の接地中の足から決める
        levels = [floor(a - 0.12, a - 0.03), floor(b + 0.03, b + 0.12)]
        if np.isfinite(levels).any() and np.isfinite(sole[m]).sum() >= 5:
            foot_cm[i] = (np.nanmean(levels) - np.nanmin(sole[m])) * cm
    return body_cm, foot_cm


def _view(width):
    """肩幅の見え方から、正面か横かを判断する。"""
    w = np.nanmedian(width) if np.isfinite(width).any() else np.nan
    if not np.isfinite(w):
        return "不明"
    return "正面" if w > 0.55 else "横" if w < 0.35 else "斜め"


def _onset(x, limit, n):
    """limit を超えたまま最後まで戻らなかった最初の回。なければ 0。"""
    x = _smooth(x, 9)
    over = x > limit
    for i in np.where(over)[0]:
        if i >= 0.95 * n:
            break
        rest = x[i:]
        if over[i:][np.isfinite(rest)].mean() > 0.8:
            return int(i) + 1
    return 0


def _shape(values):
    """4区間の値から、変わり方を言葉にする。"""
    total = values[3] - values[0]
    if not np.isfinite(values).all() or total == 0:
        return "後半に"
    if (values[2] - values[0]) / total < 0.35:
        return "最後の1/4で急に"
    if (values[1] - values[0]) / total > 0.6:
        return "早い段階から"
    return "少しずつ"


def _sets(score):
    """補強のセット数。目安を大きく超えるほど多くする。"""
    return 2 if score < 1.5 else 3 if score < 2.5 else 4


def _ms(x):
    return f"{x:.2f}秒"


def diagnose(result, times, joints, kind=DOUBLE, stature=None,
             physique=mech.MALE):
    rep = Report()
    n = result.count
    if n < 5:
        return rep
    period, air, contact = _per_jump(result)
    rep.air, rep.contact = float(np.nanmedian(air)), float(np.nanmedian(contact))
    rep.jump_cm = mech.rise(rep.air) * 100
    rep.swing_cm = (mech.rise(rep.air)
                    + mech.sink(rep.air, rep.contact)) * 100
    rep.lifted = rep.swing_cm / 100 * n
    foot_each = None
    if stature:
        body_each, foot_each = _measured_heights(result, times, joints,
                                                 stature, physique)
        if np.isfinite(body_each).sum() >= 0.5 * n:
            rep.body_cm = float(np.nanmedian(body_each))
        if np.isfinite(foot_each).sum() >= 0.5 * n:
            rep.foot_cm = float(np.nanmedian(foot_each))
    base = _smooth(period, 11)
    rep.rhythm = float(1.4826 * np.nanmedian(np.abs(period - base))
                       / np.nanmedian(period))
    # 中央値だけでは時々の大きな乱れを見落とすので、標準偏差も見る
    rep.rhythm = max(rep.rhythm, 0.7 * float(np.nanstd(period - base)
                                            / np.nanmedian(period)))
    share = rep.air / (rep.air + rep.contact)

    pose = _posture(result, times, joints)
    rep.view = _view(pose["width"])
    size = _smooth(pose["size"], 9)
    size = size[np.isfinite(size) & (size > 0)]
    if len(size):
        rep.depth = float(size.max() / size.min())
    side = _smooth(pose["x"], 9) / pose["torso"]
    if np.isfinite(side).any():
        rep.side = float(np.nanmax(side) - np.nanmin(side))

    found = []

    def add(key, score, title, evidence, physics, meaning, strengthen, focus,
            goal="", onset=0, event=""):
        if np.isfinite(score):
            found.append(Finding(key, key not in ELITE_BASED, float(score),
                                 title, evidence, physics, meaning, strengthen,
                                 focus, goal, onset, event))

    def drill(onset):
        """崩れ始める手前の回数で区切った練習（回数、セット数、休息）。"""
        reps = int(np.clip(round((onset or n // 2) * 0.07) * 10, 20, 80))
        return reps, (5 if reps < 40 else 4 if reps < 60 else 3), (
            60 if reps < 60 else 90)

    def cue(onset):
        """意識し始める時点。崩れ始める少し手前を、回数と秒で示す。"""
        if onset == 0:
            onset = n // 2 + 1
        if onset <= 10:
            return "跳び始めから"
        at = (onset - 1) // 10 * 10
        return f"{at}回目（{result.time_at(at):.0f}秒ごろ）から"

    def since(onset):
        return f"{onset}回目あたりから" if onset > 1 else ""

    entry = 60 / _quarter(period, 0)          # 入りのペース（回/分）

    # ---- デュラビリティ ----
    long_enough = n >= MIN_JUMPS
    if long_enough:
        for i in range(4):
            a, b = i * n // 4, (i + 1) * n // 4
            f = _quarter(air, i)
            rep.quarters.append({
                "range": f"{a + 1}〜{b}回目", "pace": 60 / _quarter(period, i),
                "air": f, "contact": _quarter(contact, i),
                "jump": mech.rise(f) * 100,
                "foot": (_quarter(foot_each, i) if np.isfinite(rep.foot_cm)
                         else np.nan)})
        # 画面に出す桁にそろえ、表示と評価が食い違わないようにする
        rep.retention = round(rep.quarters[3]["pace"]
                              / rep.quarters[0]["pace"] * 100, 1)
        for i, store in ((0, rep.first), (3, rep.last)):
            f, c = rep.quarters[i]["air"], rep.quarters[i]["contact"]
            store.update(speed=mech.takeoff_speed(f), work=mech.work(f, c),
                         power=mech.power(f, c),
                         force=mech.mean_force(f, c),
                         spring=mech.stiffness(f, c))
        for q in rep.quarters:
            q["effect"] = (mech.effectiveness(q["pace"], q["air"],
                                                q["contact"])
                           / mech.effectiveness(rep.quarters[0]["pace"],
                                                rep.quarters[0]["air"],
                                                rep.quarters[0]["contact"]) * 100)
        rep.effect = round(rep.quarters[3]["effect"], 1)
        rep.grade = next(g for limit, g in GRADES if rep.retention >= limit)
        curve = 60 / _smooth(period, 15)
        rep.pace_curve = np.column_stack([np.arange(1, n + 1), curve])
        below = curve < 0.97 * rep.quarters[0]["pace"]
        # 落ちたまま最後まで戻らなかった最初の回
        stays = np.array([below[i:].mean() > 0.9 for i in range(n)])
        hit = np.where(below & stays)[0]
        rep.drop_at = int(hit[0]) + 1 if len(hit) and hit[0] < 0.95 * n else 0

        d_air = rep.quarters[3]["air"] - rep.quarters[0]["air"]
        d_contact = rep.quarters[3]["contact"] - rep.quarters[0]["contact"]
        d_all = d_air + d_contact
        if rep.retention >= 97:
            rep.summary = "最後までペースをほぼ保てています。"
        elif d_all > 0:
            if d_air >= 0.65 * d_all:
                why = "滞空時間が伸びたこと（高く跳ぶようになったこと）"
            elif d_contact >= 0.65 * d_all:
                why = "接地時間が伸びたこと"
            else:
                why = "滞空と接地の両方が伸びたこと"
            rep.summary = (f"1回あたり{d_all * 1000:.0f}ミリ秒遅くなりました。"
                           f"主な理由は、{why}です。")

        q = rep.quarters
        air_up, contact_up = _growth(air), _growth(contact)
        spin = [2 * x["pace"] / 60 for x in q]      # 縄の回転（回転/秒）

        # ---- 滞空の伸び ----
        g, score = air_up, air_up / AIR_GROWTH
        on = _onset(air, q[0]["air"] * (1 + AIR_GROWTH), n)
        how = _shape([x["air"] for x in q])
        lost = float(np.nansum(air - q[0]["air"]))
        reps, sets, rest = drill(on)
        rope = (f"縄の回転は平均で毎秒{spin[0]:.2f}回転から{spin[3]:.2f}回転に"
                "なりました。" if kind == DOUBLE else "")
        if rep.retention >= 97:
            meaning = (f"ペースは{rep.retention:.1f}%保てていますが、同じ速さを"
                       "出すのに、前より高く跳んでいます。余裕が高さに"
                       "使われている可能性があります。" + rope)
        elif contact_up >= CONTACT_GROWTH:
            meaning = (f"接地も{contact_up * 100:.0f}%伸びています。縄の回転の"
                       "遅れと、脚の弾みの低下が重なっている可能性があります。"
                       + rope)
        else:
            meaning = (f"接地の変化は{contact_up * 100:+.0f}%で、滞空の変化より"
                       "小さいので、脚の弾みより縄の回転の側に主な原因がある"
                       "可能性があります。回転が遅れた分を、高さで補う形です。"
                       + rope)
        half = (q[0]["air"] + q[3]["air"]) / 2
        add("air_growth", score,
            f"{since(on)}ジャンプが高くなる" if on else "後半にジャンプが高くなる",
            f"滞空時間が{how}伸び、最初の1/4の{q[0]['air']:.3f}秒から"
            f"最後の1/4は{q[3]['air']:.3f}秒へ{g * 100:+.0f}%"
            f"（高さ 約{q[0]['jump']:.1f}→{q[3]['jump']:.1f}cm）",
            f"離地の速さは{rep.first['speed']:.2f}から"
            f"{rep.last['speed']:.2f}m/秒、1回の仕事は"
            f"{(rep.last['work'] / rep.first['work'] - 1) * 100:+.0f}%です。"
            f"入りの滞空のまま跳べた場合と比べ、全体で約{lost:.1f}秒"
            "多く空中にいました",
            meaning,
            f"縄を回す持久力：二重跳び{reps}回×{sets}を、1セット"
            f"{reps / entry * 60:.1f}秒（入りの{entry:.0f}回/分）で。"
            f"休息{rest}秒。{sets}セットとも守れたら{reps + 10}回に延ばす。"
            f"補強は片手ずつの縄回し 左右各30秒×{_sets(score)}"
            + (f"、プランク 30秒×{_sets(score)}" if score >= 1.5 else ""),
            f"{cue(on)}「高く」ではなく「速く回す」。"
            + ("一気に崩れるので、苦しくなる前に切り替える" if "急に" in how else
               "少しずつ高くなるので、10回ごとに頭の高さを確かめる"
               if "少しずつ" in how else "入りの高さを最初に決めて、変えない"),
            f"最後の1/4の滞空を{half:.3f}秒以下（高さ 約"
            f"{mech.rise(half) * 100:.1f}cm以下）にする",
            on, "滞空が伸びる")

        # ---- 接地の伸び ----
        g, score = contact_up, contact_up / CONTACT_GROWTH
        on = _onset(contact, q[0]["contact"] * (1 + CONTACT_GROWTH), n)
        how = _shape([x["contact"] for x in q])
        lost = float(np.nansum(contact - q[0]["contact"]))
        sink = [mech.sink(x["air"], x["contact"]) * 100 for x in (q[0], q[3])]
        half = (q[0]["contact"] + q[3]["contact"]) / 2
        pogo = 15 if score < 1.5 else 20
        add("contact_growth", score,
            f"{since(on)}接地が長くなる" if on else "後半に接地が長くなる",
            f"接地時間が{how}伸び、最初の1/4の{q[0]['contact']:.3f}秒から"
            f"最後の1/4は{q[3]['contact']:.3f}秒へ{g * 100:+.0f}%",
            f"脚を1本のばねとみなすと、硬さは最初の"
            f"{rep.last['spring'] / rep.first['spring'] * 100:.0f}%、着地後の"
            f"沈み込みは約{sink[0]:.1f}→{sink[1]:.1f}cmです（推定）。"
            f"接地の伸びで失った時間は全体で約{lost:.1f}秒です",
            ("滞空も同時に伸びています。高く跳んだ分だけ着地の衝撃が増え、"
             "深く沈んで受けている可能性があります。" if air_up >= AIR_GROWTH
             else "滞空はほとんど変わっていないので、高さではなく、足首の弾みが"
             "疲れで間延びしている可能性があります。")
            + "衝撃をやわらげる面もあるので、悪いことばかりではありません。",
            f"足首の弾む持久力：両足の連続ポゴジャンプ {pogo}回×"
            f"{_sets(score) + 1}（接地{q[0]['contact']:.2f}秒の弾み方で）、"
            f"カーフレイズ 15回×{_sets(score)}",
            f"{cue(on)}「沈んだら、すぐ弾む」。膝を深く曲げず、足首で受ける",
            f"最後の1/4の接地を{half:.3f}秒以下にする", on, "接地が長くなる")

        # ---- 脚の引き上げ ----
        if np.isfinite(rep.foot_cm):
            tuck = [x["foot"] - x["jump"] for x in q]
            score = (tuck[3] - tuck[0]) / TUCK_GROWTH
            on = _onset(foot_each - mech.rise(air) * 100,
                        tuck[0] + TUCK_GROWTH, n)
            foot_up, rise_up = q[3]["foot"] - q[0]["foot"], q[3]["jump"] - q[0]["jump"]
            by_leg = tuck[3] - tuck[0]
            reps = 15 if score < 1.5 else 20
            add("tuck", score,
                f"{since(on)}脚を引き上げて縄を通している" if on
                else "後半に脚を引き上げて縄を通している",
                f"足の高さが約{q[0]['foot']:.0f}cmから約{q[3]['foot']:.0f}cmへ"
                f"{foot_up:+.1f}cm変わりました。このうち体が高く浮いた分は"
                f"{rise_up:+.1f}cm、膝や足首を曲げた分は{by_leg:+.1f}cmです",
                "空中で脚を引き上げても、重心の動きは変わりません。曲げた"
                f"約{max(by_leg, 0):.1f}cm分は、足と床のすき間を広げただけです",
                (f"足が高くなった分の{by_leg / foot_up * 100:.0f}%は脚の曲げに"
                 "よるもので、" if 0 < by_leg <= foot_up else
                 f"体の浮きは{rise_up:+.1f}cmなのに脚の曲げが増えており、")
                + "縄の通過の遅れを補っている可能性があります。着地の準備が"
                "遅れやすくなります。",
                f"低い跳躍で縄を通す練習：二重跳び {reps}回×{_sets(score) + 1}。"
                f"足の高さは入りの約{q[0]['foot']:.0f}cmを目安に、膝を曲げずに"
                "通せる速さで",
                f"{cue(on)}「脚は伸ばしたまま、縄を先に通す」",
                f"最後の1/4の足の高さを約{(q[0]['foot'] + q[3]['foot']) / 2:.0f}cm"
                "以下にする", on, "脚の引き上げが増える")

        # ---- 手の幅 ----
        if min(np.nanmedian(pose["width"][:n // 4]),
               np.nanmedian(pose["width"][-(n // 4):])) > 0.55:
            # 肩幅を基準にすると、カメラとの距離や角度の影響が小さい
            spread = pose["spread"] / pose["width"]
            g = _growth(spread)
            score = abs(g) / HAND_SPREAD_GROWTH
            wider = g > 0
            parts = [_quarter(spread, k) for k in range(4)]
            on = _onset(spread * (1 if wider else -1), parts[0]
                        * (1 + HAND_SPREAD_GROWTH * (1 if wider else -1))
                        * (1 if wider else -1), n)
            word = "広がる" if wider else "狭まる"
            add("spread", score,
                (since(on) or "後半に") + f"手の幅が{word}",
                f"両手の幅が{_shape(parts)}{word}動きになり、肩幅の"
                f"{parts[0]:.1f}倍から{parts[3]:.1f}倍へ{g * 100:+.0f}%",
                ("手が体から離れると、縄の輪は浅くなります。同じ高さの跳躍でも、"
                 "足の下のすき間が減ります" if wider else
                 "手が体に近づくと、縄の輪は深くなります。縄の端が体から遠くなる"
                 "分、速く回すのに大きな力が必要です"),
                ("縄が足に当たりやすくなります。腕の力で振り回している可能性が"
                 "あります。" if wider else
                 "縄が床をこすりやすくなり、回転が遅れる原因になります。肩や腕の"
                 "疲れで、手の位置が保てなくなっている可能性があります。"),
                "肩甲骨まわりと前腕の持久力：手の幅を肩幅の"
                f"{parts[0]:.1f}倍に固定した、縄なしの手首回し 30秒×"
                f"{_sets(score) + 1}",
                f"{cue(on)}「手は最初の位置のまま、"
                + ("脇を軽く締める」" if wider else "体に寄せない」"),
                f"最後の1/4も、手の幅を肩幅の{(parts[0] + parts[3]) / 2:.1f}倍"
                + ("以下" if wider else "以上") + "に保つ", on, f"手の幅が{word}")
    else:
        rep.skipped.append(f"デュラビリティは{MIN_JUMPS}回以上跳んだ動画で出します。")

    # ---- 全体のフォーム ----
    pace = 60 / float(np.nanmedian(period))
    if kind == DOUBLE:
        score = (share - ELITE_AIR_SHARE) / AIR_SHARE_MARGIN
        aim = ELITE_AIR_SHARE * (rep.air + rep.contact)
        aim_cm = mech.rise(aim) * 100
        add("air_share", score, "空中にいる時間が長い",
            f"1回のうち滞空が{share * 100:.0f}%（{_ms(rep.air)}、"
            f"高さの推定 約{rep.jump_cm:.0f}cm）。トップ選手の参考値は約63%です",
            f"沈み込みから頂点まで、重心を1回に約{rep.swing_cm:.0f}cm、{n}回で"
            f"合計約{rep.lifted:.0f}m持ち上げています",
            f"今のペース（{pace:.0f}回/分）のまま63%に近づけると、滞空は"
            f"約{aim:.2f}秒、高さは約{aim_cm:.0f}cmになり、1回あたり約"
            f"{max(rep.jump_cm - aim_cm, 0):.1f}cm低く済む計算です。ただし、"
            "合う高さは選手ごとに違うので、参考として見てください。",
            f"縄の回転速度：二重跳び10回を{10 / (pace * 1.05) * 60:.1f}秒以内"
            f"（今より5%速く）×{_sets(score) + 3}、休息60秒",
            f"「手の中で縄を回す」。頭の上下を、今の約{rep.jump_cm:.0f}cmより"
            "小さくする",
            f"滞空の割合を{(share + ELITE_AIR_SHARE) / 2 * 100:.0f}%に近づける")
        score = rep.contact / CONTACT_LIMIT
        add("contact_long", score, "接地が長い",
            f"接地時間は{_ms(rep.contact)}。"
            "トップ選手の参考値は約0.18秒（120回/分のとき）です",
            f"接地中は、体重の平均{mech.mean_force(rep.air, rep.contact):.1f}倍の"
            "力で床を押しています。短い接地で同じ高さを跳ぶには、もっと強く"
            "押す必要があります",
            "衝撃をやわらげられる一方、弾む力を逃がし、ペースが落ちやすく"
            "なります。",
            f"足首の反発：ポゴジャンプ 20回×{_sets(score) + 1}",
            "「沈んだら、すぐ弾む」。かかとを床につけず、足の前側で受ける",
            f"接地を{rep.contact - 0.01:.2f}秒に近づける")

    # 乱れが一番大きい区間
    wobble = np.abs(period - base) / np.nanmedian(period)
    parts = [float(np.nanmean(wobble[k * n // 4:(k + 1) * n // 4]))
             if np.isfinite(wobble[k * n // 4:(k + 1) * n // 4]).any() else 0.0
             for k in range(4)]
    k = int(np.argmax(parts))
    place = f"{k * n // 4 + 1}〜{(k + 1) * n // 4}回目"
    score = rep.rhythm / RHYTHM_LIMIT
    add("rhythm", score, f"リズムが一定でない（特に{place}）",
        f"1回ごとの間隔のばらつきは{rep.rhythm * 100:.1f}%で、"
        f"一番大きいのは{place}です",
        f"間隔に直すと、1回あたり約{rep.rhythm * 60 / pace * 1000:.0f}ミリ秒の"
        "ずれです。離地の速さが毎回違うと、滞空時間も毎回変わります",
        "跳ぶタイミングと縄の回転がずれ、余分な力を使っている可能性が"
        "あります。",
        f"リズムの安定：メトロノームを{pace * 0.95:.0f}回/分（今より5%遅く）に"
        f"合わせて30秒×{_sets(score) + 2}。そろったら{pace:.0f}回/分へ",
        f"「音に合わせて着地する」。{place}で特に意識する",
        f"ばらつきを{rep.rhythm * 75:.1f}%以下にする")

    # 移動は大きく出やすいので上限を設け、ペースに直結する項目を優先する
    far = 1 / _smooth(pose["size"], 9)
    far = far / np.nanmin(far) if np.isfinite(far).any() else far
    parts = [_quarter(far, k) for k in range(4)]
    score = np.minimum(2.0, (rep.depth - 1) / (DEPTH_LIMIT - 1))
    if np.isfinite(score) and np.isfinite(parts).all():
        # 最後に一気に動くこともあるので、区間の中央値ではなく両端で比べる
        edge = far[np.isfinite(far)]
        trend = float(np.median(edge[-8:]) - np.median(edge[:8]))
        one_way = abs(trend) > 0.6 * (rep.depth - 1)
        m = (times >= result.takeoffs[0]) & (times <= result.landings[-1])
        facing = np.nanmedian(joints[m, 11, 0] - joints[m, 12, 0]) > 0
        back = trend > 0
        if not one_way:
            move = "前後に行き来している"
        elif rep.view == "正面":
            move = "後ろへ下がっている" if back == facing else "前へ出ている"
        else:
            move = "カメラから離れている" if back else "カメラに近づいている"
        ends = [edge[0]] + [far[min((j + 1) * n // 4, n) - 1]
                            for j in range(4)]
        steps = np.nan_to_num(np.diff(ends) * np.sign(trend))
        k = int(np.argmax(steps))
        on = _onset(far, DEPTH_LIMIT, n) if one_way and back else 0
        when = f"{(k * n) // 4 + 1}〜{(k + 1) * n // 4}回目"
        reps = min(drill(on)[0], 50)
        add("depth", score, (since(on) or "跳びながら") + move,
            f"カメラとの距離は、いちばん近いときを1とすると、区間ごとに"
            f"{'→'.join(f'{x:.2f}' for x in parts)}倍（最大{rep.depth:.1f}倍、"
            "体の大きさからの推定）",
            ((f"動きが一番大きいのは{when}です。" if one_way else "")
             + "離地したあとは、重心の水平の動きを変えられません。移動は、床を"
             "真下ではなく斜めに押していることを表します"),
            (f"移動は後半に集中し、{when}のペースは入りの"
             f"{rep.quarters[k]['pace'] / rep.quarters[0]['pace'] * 100:.0f}%"
             "でした。疲れで、床を押す向きがずれている可能性があります。"
             if one_way and long_enough and k >= 2
             else "早い段階から一定の向きに流れており、疲れよりも、ふだんの踏み切りの"
             "くせが出ている可能性があります。" if one_way else
             "着地の位置が定まらず、そのたびに体を支え直している可能性が"
             "あります。")
            + "カメラを動かしていた場合は、この項目は当てはまりません。",
            (f"疲れた時の着地の安定：二重跳び{reps}回のあと休まず、床の印の上で"
             f"20回×{_sets((rep.depth - 1) / (DEPTH_LIMIT - 1))}。"
             if one_way and long_enough and k >= 2 else
             f"着地の安定：床に印をつけ、その上だけで{reps}回×3。")
            + f"片足バランス 左右各30秒×{_sets(float(score))}",
            (f"{when}で特に" if one_way else "最初から最後まで")
            + "「同じ点に着地する」。"
            + ("目線を上げすぎず、正面の1点に固定" if "後ろ" in move else
               "目線は正面の1点に固定"),
            f"距離の変化を最大{1 + (rep.depth - 1) / 2:.1f}倍以内におさえる",
            on, "移動が大きくなる")

    score = np.minimum(2.0, rep.side / SIDE_LIMIT)
    xs = [_quarter(pose["x"], k) / pose["torso"] for k in range(4)]
    drift = xs[3] - xs[0]
    one_way = abs(drift) > 0.6 * rep.side
    add("side", score,
        "跳びながら" + (f"画面の{'右' if drift > 0 else '左'}へ流れている"
                       if one_way else "左右に動いている"),
        f"左右の移動は、胴の長さの約{rep.side:.1f}倍でした",
        "離地したあとは、重心の水平の動きを変えられません。左右へのずれは、"
        "床を押す向きの左右差を表します",
        ("同じ向きに流れ続けているので、左右の踏み切りの強さに差がある"
         "可能性があります。" if one_way else
         "左右に行き来しているので、着地の位置が定まっていない可能性が"
         "あります。"),
        f"左右差の改善：片足ポゴジャンプ 左右各15回×{_sets(score)}、"
        "床のラインの上で50回×3",
        "「左右の足裏を同時に、同じ強さで」",
        f"左右の移動を胴の長さの{rep.side / 2:.1f}倍以内におさえる")
    if rep.view == "正面":
        level = float(np.nanmedian(pose["level"])) if np.isfinite(
            pose["level"]).any() else np.nan
        # 関節点の左右は本人から見た左右。y は下ほど大きい
        high, low = ("右手", "左手") if level > 0 else ("左手", "右手")
        score = abs(level) / HAND_LEVEL_LIMIT
        add("level", score, f"{high}が高い",
            f"{high}が{low}より、胴の長さの{abs(level) * 100:.0f}%高い位置に"
            "あります",
            "両手の回転の中心がそろわないと、縄の回転する面が傾きます",
            f"縄の軌道が傾き、低い{low}の側で引っかかりやすくなります。",
            f"左右の手首の差をなくす：片手ずつの縄回し 左右各30秒×"
            f"{_sets(score)}（回しにくい側は1セット追加）",
            f"「{high}を下げ、両手を腰の高さでそろえる」",
            f"左右の差を胴の長さの{abs(level) * 50:.0f}%以下にする")
        tilt = float(np.nanmedian(pose["lean"]))
        lean, score = abs(tilt), abs(tilt) / TILT_LIMIT
        add("tilt", score, f"体が画面の{'右' if tilt > 0 else '左'}へ傾いている",
            f"正面から見た傾きは平均{lean:.0f}度です",
            "重心が両足の中央から片側へ寄ると、その側の脚が受ける力が"
            "大きくなります",
            "片脚に負担が寄っている可能性があります。カメラの傾きも"
            "確認してください。",
            f"体幹の側面：サイドプランク 左右各30秒×{_sets(score)}",
            "「頭のてっぺんを真上に引き上げる」",
            f"傾きを{lean / 2:.0f}度以内にする")
    elif rep.view == "横":
        lean = abs(float(np.nanmedian(pose["lean"])))
        score = lean / LEAN_LIMIT
        add("lean", score, "上体の傾きが大きい",
            f"横から見た上体の傾きは約{lean:.0f}度です",
            "床を押す力の向きが重心からずれると、体を回そうとする力"
            "（力のモーメント）が生まれます",
            "重心が足の真上から外れ、前後に流れやすくなります。",
            f"体幹の安定：プランク 30秒×{_sets(score)}、"
            f"姿勢を保ったポゴジャンプ 15回×{_sets(score)}",
            "「耳・肩・腰・くるぶしを縦にそろえる」",
            f"傾きを{(lean + LEAN_LIMIT) / 2:.0f}度以内にする")
    if rep.view != "正面":
        rep.skipped.append("左右の手の高さと手の幅は、正面から撮った動画で出します。")
    elif not np.isfinite(pose["level"]).any():
        rep.skipped.append("手がはっきり映っていないため、手の位置は出していません。")
    if rep.view != "横":
        rep.skipped.append("上体の前後の傾きは、真横から撮った動画で出します。")

    # 本人の動画の中での比較を優先し、トップ選手との比較は後に置く
    found.sort(key=lambda f: -f.score)
    rep.candidates = found
    rep.findings = sorted((f for f in found if f.score >= 1),
                          key=lambda f: not f.own)[:3]
    if long_enough:
        rep.flow, rep.kept = _story(rep, found)
    return rep


def _story(rep, found):
    """この動画で崩れた順番と、保てたところを文章にする。"""
    q = rep.quarters
    steps = [q[k + 1]["pace"] - q[k]["pace"] for k in range(3)]
    k = int(np.argmin(steps))
    text = []
    if steps[k] < -0.01 * q[0]["pace"]:
        text.append(f"ペースが一番落ちたのは{q[k + 1]['range']}で、"
                    f"{q[k]['pace']:.1f}から{q[k + 1]['pace']:.1f}回/分に"
                    "なりました。")
    else:
        text.append("ペースが大きく落ちた区間はありませんでした。")
    order = sorted((f for f in found if f.score >= 1 and f.onset > 1),
                   key=lambda f: f.onset)
    if len(order) > 1:
        text.append("変化が出た順番は " + " → ".join(
            f"{f.onset}回目 {f.event}" for f in order) + " でした。")
    elif order:
        text.append(f"はっきりした変化は、{order[0].onset}回目あたりから"
                    f"{order[0].event}ことでした。")
    small = {f.key: f.score for f in found}
    kept = []
    if rep.retention >= 97:
        kept.append(f"ペース（維持率{rep.retention:.1f}%）")
    if abs(small.get("air_growth", 9)) < 0.5:
        kept.append(f"滞空（{q[0]['air']:.3f}→{q[3]['air']:.3f}秒）")
    if abs(small.get("contact_growth", 9)) < 0.5:
        kept.append(f"接地（{q[0]['contact']:.3f}→{q[3]['contact']:.3f}秒）")
    if small.get("rhythm", 9) < 0.5:
        kept.append(f"リズム（ばらつき{rep.rhythm * 100:.1f}%）")
    if small.get("spread", 9) < 0.5:
        kept.append("手の幅")
    return "".join(text), "、".join(kept)
