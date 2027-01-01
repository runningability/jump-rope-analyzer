"""縄跳びの力学計算。

考え方
  身体重心       全身を14の部分に分け、質量比と質量中心比から合成する
  投射体の運動   離地したあとの重心の動きは、離地の瞬間の速さだけで決まる
  運動量と力積   1周期で受ける重力の力積を、接地中の力だけで打ち消す
  仕事とパワー   1回ごとに重心を持ち上げる仕事をする
  有効性指数     成績を、そのために出した力学的な仕事で割る
  ばねモデル     脚を1本のばねとみなし、滞空と接地の時間から硬さを求める

出典
  考え方の枠組み：阿江通良・藤井範久(2002) スポーツバイオメカニクス20講 朝倉書店
  身体部分係数（選手）  ：阿江ほか(1992)  同書 表5.5
  身体部分係数（高齢者）：岡田ほか(1996)  同書 表5.6
  ばねの硬さ  ：Dalleau ほか(2004) Int J Sports Med 25, 170-176
"""
import numpy as np

G = 9.81

# 部位ごとの (質量比, 質量中心比)。左右のある部位は片側の値。
# 足だけは、つま先側からの比。
# 区分を替えても跳んだ高さの差は0.1cm未満なので、画面では男子選手の値を使う
MALE, FEMALE = "男子選手", "女子選手"
OLDER_MALE, OLDER_FEMALE = "高齢の男性（60代以上）", "高齢の女性（60代以上）"
BODY = {
    MALE: dict(head=0.069, trunk=(0.489, 0.493), upper_arm=(0.027, 0.529),
               forearm=(0.016, 0.415), hand=(0.006, 0.891),
               thigh=(0.110, 0.475), shank=(0.051, 0.406),
               foot=(0.011, 0.595)),
    FEMALE: dict(head=0.075, trunk=(0.457, 0.506), upper_arm=(0.026, 0.523),
                 forearm=(0.015, 0.423), hand=(0.006, 0.908),
                 thigh=(0.123, 0.458), shank=(0.053, 0.410),
                 foot=(0.011, 0.594)),
    OLDER_MALE: dict(head=0.091, trunk=(0.497, 0.498),
                     upper_arm=(0.025, 0.549), forearm=(0.017, 0.427),
                     hand=(0.008, 0.820), thigh=(0.092, 0.481),
                     shank=(0.047, 0.423), foot=(0.017, 0.581)),
    OLDER_FEMALE: dict(head=0.088, trunk=(0.493, 0.515),
                       upper_arm=(0.025, 0.569), forearm=(0.016, 0.423),
                       hand=(0.006, 0.763), thigh=(0.098, 0.474),
                       shank=(0.048, 0.424), foot=(0.015, 0.591)),
}
# 部位の両端の関節点（左, 右）。足はつま先→かかと
ENDS = {
    "upper_arm": ((11, 12), (13, 14)), "forearm": ((13, 14), (15, 16)),
    "hand": ((15, 16), (19, 20)), "thigh": ((23, 24), (25, 26)),
    "shank": ((25, 26), (27, 28)), "foot": ((31, 32), (29, 30)),
}


def center_of_mass(joints, body=MALE):
    """全関節点 (n, 33, 3) から全身の重心 (n, 2) を求める。"""
    table = BODY[body]
    p = joints[:, :, :2].astype(float)
    shoulder, hip = p[:, 11:13].mean(1), p[:, 23:25].mean(1)
    # 頭の質量中心は、耳の高さ付近にある
    total = table["head"] * p[:, 7:9].mean(1)
    mass, ratio = table["trunk"]
    total += mass * (shoulder + ratio * (hip - shoulder))
    weight = table["head"] + mass
    for part, (near, far) in ENDS.items():
        mass, ratio = table[part]
        for a, b in zip(near, far):
            total += mass * (p[:, a] + ratio * (p[:, b] - p[:, a]))
            weight += mass
    return total / weight


def takeoff_speed(air):
    """離地の速さ（m/秒）。滞空時間 = 2 × 速さ ÷ 重力加速度。"""
    return G * air / 2


def rise(air):
    """重心が上がる高さ（m）。"""
    return G * air ** 2 / 8


def sink(air, contact):
    """着地してから重心が沈み込む深さ（m）。脚をばねとみなして求める。"""
    peak = G * np.pi / 2 * (air + contact) / contact
    return peak * contact ** 2 / np.pi ** 2 - G * contact ** 2 / 8


def work(air, contact):
    """1回の跳躍で脚がする仕事（体重1kgあたりJ）。

    一番沈んだところから床を離れるまでに重心を持ち上げる分と、
    離地の速さ（＝床を離れたあとに上がる高さ）を生み出す分の合計。
    """
    return G * (sink(air, contact) + rise(air))


def power(air, contact):
    """床を蹴る間の平均パワー（体重1kgあたりW）。接地の後半で蹴るとみなす。"""
    return work(air, contact) / (contact / 2)


def mean_force(air, contact):
    """接地中に床を押す平均の力（体重の何倍か）。"""
    return (air + contact) / contact


def stiffness(air, contact):
    """脚のばねの硬さ（体重1kgあたり N/m）。"""
    cycle = air + contact
    return np.pi * cycle / (contact ** 2 * (cycle / np.pi - contact / 4))


def effectiveness(pace, air, contact):
    """有効性指数。ペース（回/分）を、1回の仕事（体重1kgあたりJ）で割る。"""
    return pace / work(air, contact)
