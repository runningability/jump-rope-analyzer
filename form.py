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

    def add(key, score, title, evidence, physics, meaning, strengthen, focus):
        if np.isfinite(score):
            found.append(Finding(key, key not in ELITE_BASED, float(score), title, evidence, physics,
                                 meaning, strengthen, focus))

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

        g = _growth(air)
        add("air_growth", g / AIR_GROWTH,
            "後半にジャンプが高くなる",
            f"滞空時間が最初の1/4の{rep.quarters[0]['air']:.3f}秒から、"
            f"最後の1/4は{rep.quarters[3]['air']:.3f}秒へ{g * 100:.0f}%伸びました",
            f"着地の姿勢が同じなら、滞空時間は離地の瞬間の速さで決まります（投射体の運動）。"
            f"離地の速さは{rep.first['speed']:.2f}から"
            f"{rep.last['speed']:.2f}m/秒に上がり、1回ごとの仕事は"
            f"{(rep.last['work'] / rep.first['work'] - 1) * 100:.0f}%増えています",
            "疲れて縄の回転が遅くなり、その分を高く跳んで補っている可能性が"
            "あります。高く跳ぶほど脚を使い、ペースも落ちます。",
            "縄を回す持久力：片手ずつの縄回し 左右各30秒×3。"
            "力の土台になる体幹と肩：プランク 30秒×3、チューブの肩回旋 "
            "左右各15回×2。仕上げに二重跳び50回×4（休息60秒、同じタイムで）",
            "苦しくなったら「高く」ではなく「速く回す」。"
            "肩→肘→手首→縄の順に、力を先へ伝える")
        g = _growth(contact)
        add("contact_growth", g / CONTACT_GROWTH,
            "後半に接地が長くなる",
            f"接地時間が最初の1/4の{rep.quarters[0]['contact']:.3f}秒から、"
            f"最後の1/4は{rep.quarters[3]['contact']:.3f}秒へ{g * 100:.0f}%伸びました",
            f"脚を1本のばねとみなすと、硬さは最初の"
            f"{rep.last['spring'] / rep.first['spring'] * 100:.0f}%です。"
            "接地が長いほど衝撃は小さくなりますが、ペースは落ちます",
            "筋肉と腱を伸ばしてすぐ縮める動き（SSC）が、疲れで間延びしている"
            "可能性があります。衝撃をやわらげる動きでもあるので、悪いこと"
            "ばかりではありません。ただ、膝を深く曲げて受けると、膝の負担は"
            "増えます。",
            "足首の弾性の持久力：両足の連続ポゴジャンプ 20回×4、"
            "カーフレイズ 15回×3",
            "「沈んだら、すぐ弾む」。膝を深く曲げず、足首で受ける")
        if np.isfinite(rep.foot_cm):
            tuck = [q["foot"] - q["jump"] for q in rep.quarters]
            add("tuck", (tuck[3] - tuck[0]) / TUCK_GROWTH,
                "後半に脚を引き上げて縄を通している",
                f"足の高さと重心の上がりの差が、最初の1/4の約{tuck[0]:.0f}cmから、"
                f"最後の1/4は約{tuck[3]:.0f}cmに増えました",
                "空中で脚を引き上げても、重心の動きは変わりません。"
                "足と床のすき間だけが広がります",
                "縄の通過が遅れ、膝や足首を曲げてすき間を作っている可能性が"
                "あります。着地の準備が遅れやすくなります。",
                "縄の通過を速くする：低い跳躍での二重跳び 20回×4"
                "（膝を曲げずに通せる速さで）",
                "「脚は伸ばしたまま、縄を先に通す」")
        if min(np.nanmedian(pose["width"][:n // 4]),
               np.nanmedian(pose["width"][-(n // 4):])) > 0.55:
            # 肩幅を基準にすると、カメラとの距離や角度の影響が小さい
            spread = pose["spread"] / pose["width"]
            g = _growth(spread)
            wider = g > 0
            add("spread", abs(g) / HAND_SPREAD_GROWTH,
                "後半に手の位置が" + ("広がる" if wider else "狭まる"),
                f"両手の幅が、最初の1/4より{abs(g) * 100:.0f}%"
                + ("広く" if wider else "狭く") + "なりました",
                "縄を回す力は、手首のまわりの回転（力のモーメント）で"
                "生まれます。回転の半径が大きいほど、速く回すのに大きな力が"
                "必要です",
                "手の幅が変わると縄の有効な長さが変わり、引っかかりやすく"
                "なります。",
                "肩甲骨まわりと前腕の持久力：手の位置を固定した縄なしの"
                "手首回し 30秒×4",
                "「手は最初の位置のまま、肩は重く、手は軽く」。"
                "縄が長すぎないかも確認する")
    else:
        rep.skipped.append(f"デュラビリティは{MIN_JUMPS}回以上跳んだ動画で出します。")

    # ---- 全体のフォーム ----
    if kind == DOUBLE:
        add("air_share", (share - ELITE_AIR_SHARE) / AIR_SHARE_MARGIN,
            "空中にいる時間が長い",
            f"1回のうち滞空が{share * 100:.0f}%（{_ms(rep.air)}、"
            f"高さの推定 約{rep.jump_cm:.0f}cm）。トップ選手の参考値は約63%です",
            f"一番沈んだところから頂点まで、重心を1回に"
            f"約{rep.swing_cm:.0f}cm、{n}回の合計で"
            f"約{rep.lifted:.0f}m持ち上げる仕事をしています。"
            "低く跳べれば、同じ回数を少ない仕事で跳べます",
            "必要以上に高く跳んでいる可能性があります。縄を速く回せれば、"
            "低い跳躍でも2回転が間に合い、ペースを上げられます。"
            "ただし、合う高さは選手ごとに違うので、参考として見てください。",
            "縄の回転速度：二重跳び10回の全力ダッシュ×6（休息60秒）、"
            "低い跳躍での二重跳び 20回×4",
            "「手の中で縄を回す」。頭の高さを変えない")
        add("contact_long", rep.contact / CONTACT_LIMIT,
            "接地が長い",
            f"接地時間は{_ms(rep.contact)}。"
            "トップ選手の参考値は約0.18秒（120回/分のとき）です",
            "跳ぶための力積は「力×時間」です。短い接地で同じ力積を得るには、"
            "床を強く押す必要があります",
            "衝撃をやわらげられる一方、弾む力を逃がし、ペースが落ちやすく"
            "なります。衝撃と速さの兼ね合いで決まる項目です。",
            "足首の反発：ポゴジャンプ 20回×4、低い台からのドロップジャンプ "
            "5回×3（慣れてから）",
            "「沈んだら、すぐ弾む」。かかとを床につけず、足の前側で受ける")
    add("rhythm", rep.rhythm / RHYTHM_LIMIT,
        "リズムが一定でない",
        f"1回ごとの間隔のばらつきは{rep.rhythm * 100:.1f}%です",
        "1回ごとの離地の速さが違うと、滞空時間も毎回変わります",
        "跳ぶタイミングと縄の回転がずれ、余分な力を使っている可能性が"
        "あります。",
        "リズムの安定：メトロノームに合わせて30秒×5"
        "（今のペースより少し遅い設定から）",
        "「音に合わせて着地する」")
    # 移動は大きく出やすいので上限を設け、ペースに直結する項目を優先する
    add("depth", np.minimum(2.0, (rep.depth - 1) / (DEPTH_LIMIT - 1)),
        "跳びながら前後に動いている",
        f"カメラとの距離が、いちばん近いときの約{rep.depth:.1f}倍まで"
        "離れました（体の大きさからの推定）",
        "離地したあとは、重心の水平の動きを変えられません（投射体の運動）。"
        "前後へのずれは、床を真下ではなく斜めに押していることを表します。"
        "疲れると、力の向きはずれやすくなります",
        "着地の位置が前後にずれ、そのたびに体を支え直す力を使っています。"
        "カメラを動かしていた場合は、この項目は当てはまりません。",
        "体幹と着地の安定：床に印をつけ、その上だけで50回×3、"
        "片足バランス 30秒×左右3",
        "「同じ点に着地する」。目線は正面の1点に固定")
    add("side", np.minimum(2.0, rep.side / SIDE_LIMIT),
        "跳びながら左右に動いている",
        f"左右の移動は、胴の長さの約{rep.side:.1f}倍でした",
        "離地したあとは、重心の水平の動きを変えられません。左右へのずれは、"
        "床を押す向きの左右差を表します",
        "左右の踏み切りの強さや縄の回し方に差がある可能性があります。",
        "左右差の改善：片足ポゴジャンプ 左右各15回×3、"
        "床のラインの上で50回×3",
        "「左右の足裏を同時に、同じ強さで」")
    if rep.view == "正面":
        level = float(np.nanmedian(pose["level"])) if np.isfinite(
            pose["level"]).any() else np.nan
        # 関節点の左右は本人から見た左右。y は下ほど大きい
        high = "右手" if level > 0 else "左手"
        add("level", abs(level) / HAND_LEVEL_LIMIT,
            f"{high}が高い",
            f"左右の手の高さの差は、胴の長さの{abs(level) * 100:.0f}%です",
            "両手の回転の中心がそろわないと、縄の回転する面が傾きます",
            "縄の軌道が傾き、片側で引っかかりやすくなります。",
            "左右の手首の差をなくす：片手ずつの縄回し 左右各30秒×3"
            "（苦手な側は1セット追加）",
            "「両手を腰の高さでそろえる」")
        lean = abs(float(np.nanmedian(pose["lean"])))
        add("tilt", lean / TILT_LIMIT, "体が左右に傾いている",
            f"正面から見た傾きは平均{lean:.0f}度です",
            "重心が両足の中央から片側へ寄ると、その側の脚が受ける力が"
            "大きくなります",
            "片脚に負担が寄っている可能性があります。カメラの傾きも"
            "確認してください。",
            "体幹の側面：サイドプランク 左右各30秒×3",
            "「頭のてっぺんを真上に引き上げる」")
    elif rep.view == "横":
        lean = abs(float(np.nanmedian(pose["lean"])))
        add("lean", lean / LEAN_LIMIT, "上体の傾きが大きい",
            f"横から見た上体の傾きは約{lean:.0f}度です",
            "床を押す力の向きが重心からずれると、体を回そうとする力"
            "（力のモーメント）が生まれます",
            "重心が足の真上から外れ、前後に流れやすくなります。",
            "体幹の安定：プランク 30秒×3、姿勢を保ったポゴジャンプ 15回×3",
            "「耳・肩・腰・くるぶしを縦にそろえる」")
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
    return rep
