"""縄跳びの力学計算。

考え方
  身体重心       全身を14の部分に分け、質量比と質量中心比から合成する
  投射体の運動   離地したあとの重心の動きは、離地の瞬間の速さだけで決まる
  運動量と力積   1周期で受ける重力の力積を、接地中の力だけで打ち消す
  仕事とパワー   1回ごとに重心を持ち上げる仕事をする
  ばねモデル     脚を1本のばねとみなし、滞空と接地の時間から硬さを求める

出典
  身体部分係数：阿江・湯・横井(1992) バイオメカニズム 11, 23-33（男子選手の値）
  ばねの硬さ  ：Dalleau ほか(2004) Int J Sports Med 25, 170-176
"""
import numpy as np

G = 9.81

# (質量比, 近位の点, 遠位の点, 近位からの質量中心比)。左右のある部位は片側の値
TRUNK = (0.489, 0.493)
LIMBS = [
    (0.027, (11, 12), (13, 14), 0.529),  # 上腕
    (0.016, (13, 14), (15, 16), 0.415),  # 前腕
    (0.006, (15, 16), (19, 20), 0.891),  # 手
    (0.110, (23, 24), (25, 26), 0.475),  # 大腿
    (0.051, (25, 26), (27, 28), 0.406),  # 下腿
    (0.011, (29, 30), (31, 32), 0.405),  # 足（かかと側から）
]
HEAD = 0.069                             # 耳の高さ付近を頭の質量中心とする


def center_of_mass(joints):
    """全関節点 (n, 33, 3) から全身の重心 (n, 2) を求める。"""
    p = joints[:, :, :2].astype(float)
    shoulder, hip = p[:, 11:13].mean(1), p[:, 23:25].mean(1)
    mass, ratio = TRUNK
    total = HEAD * p[:, 7:9].mean(1)
    total += mass * (shoulder + ratio * (hip - shoulder))
    weight = HEAD + mass
    for mass, near, far, ratio in LIMBS:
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


def work(air):
    """1回で重心を持ち上げる仕事（体重1kgあたりJ）。"""
    return G * rise(air)


def mean_force(air, contact):
    """接地中に床を押す平均の力（体重の何倍か）。"""
    return (air + contact) / contact


def stiffness(air, contact):
    """脚のばねの硬さ（体重1kgあたり N/m）。"""
    cycle = air + contact
    return np.pi * cycle / (contact ** 2 * (cycle / np.pi - contact / 4))
