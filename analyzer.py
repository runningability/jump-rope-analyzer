"""縄跳び動画の解析ロジック（画面表示は app.py）。

数え方
  両足が床から離れ、再び床に着いたら1回

時間の定義
  0秒      : 最初に足が床から離れた瞬間
  N回目    : N回目のジャンプで着地した瞬間
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

GRID_HZ = 120          # 解析用の時間刻み
MAX_ANALYSIS_FPS = 32  # これを超える動画は間引く（処理時間対策）
SET_GAP = 1.5          # これより長い間隔は「中断」とみなす（秒）
MIN_SET_JUMPS = 5      # これより少ない単発の動きは縄跳びとみなさない
CONTACT_LEVEL = 0.35   # 体の最下点→最高点のうち、離地・着地とみなす高さ
SHORT_SET_JUMPS = 20   # 本番の前後にある、これ未満の短いまとまりは除外の候補
SHORT_SET_RATIO = 0.2  # かつ、一番長いまとまりに対してこの割合未満なら除外
MAX_FILLED = 0.3       # 補った回数がこの割合を超えるまとまりは信用しない
MIN_FOOT_LIFT = 0.04   # 足が浮いたとみなす高さの下限（体幹の長さに対する比）
FOOT_LIFT_RATIO = 0.3  # かつ、その動画でふだん足が浮く高さに対する比
MIN_EDGE_RISE = 0.3    # セットの最初と最後に必要な上下動（ふだんの跳躍に対する比）
MIN_AMPLITUDE = 0.10   # 体幹の長さに対する上下動の下限


@dataclass
class Result:
    landings: np.ndarray = field(default_factory=lambda: np.array([]))
    takeoffs: np.ndarray = field(default_factory=lambda: np.array([]))
    filled: np.ndarray = field(default_factory=lambda: np.array([], bool))
    sets: list = field(default_factory=list)  # [(開始番号, 終了番号)]
    grid: np.ndarray = field(default_factory=lambda: np.array([]))
    height: np.ndarray = field(default_factory=lambda: np.array([]))
    pose_rate: float = 0.0
    irregular: int = 0
    feet_used: bool = False  # 足の接地を直接確認できたか
    excluded: list = field(default_factory=list)  # [(開始秒, 終了秒, 回数)]

    @property
    def count(self):
        return len(self.landings)

    def time_at(self, n):
        """最初の離地から n 回目の着地までの秒数。届いていなければ None。"""
        if n < 1 or n > self.count:
            return None
        return float(self.landings[n - 1] - self.takeoffs[0])

    @property
    def jumping_time(self):
        return float(sum(self.landings[b] - self.takeoffs[a]
                         for a, b in self.sets))


def extract_pose(video_path, model_path, progress=None):
    """全フレームから (時刻, 体の高さ, 体幹の長さ, 足の高さ, 全関節点) を取り出す。

    単位はピクセル。全関節点は (フレーム数, 33, 3) で、中身は x, y, 見えやすさ。
    """
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
    )
    video = cv2.VideoCapture(video_path)
    fps = video.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, int(np.ceil(fps / MAX_ANALYSIS_FPS)))

    times, body, torso, foot, joints = [], [], [], [], []
    index, last_time, last_ms = 0, -1.0, -1
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while video.grab():
            # iPhone の可変フレームレートに対応するため、実際の時刻を使う
            now = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not np.isfinite(now) or now <= last_time:
                now = last_time + 1 / fps if index else 0.0
            last_time = now
            index += 1
            if (index - 1) % stride:
                continue
            ok, frame = video.retrieve()
            if not ok:
                continue
            h, w = frame.shape[:2]
            scale = 960 / max(h, w)
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            last_ms = max(last_ms + 1, int(round(now * 1000)))
            found = landmarker.detect_for_video(image, last_ms).pose_landmarks

            times.append(now)
            if found:
                p = np.array([[q.x * w, q.y * h] for q in found[0]])
                seen_each = np.array([[q.visibility] for q in found[0]])
                joints.append(np.hstack([p, seen_each]).astype(np.float32))
                shoulder, hip = p[11:13].mean(0), p[23:25].mean(0)
                body.append((shoulder[1] + hip[1]) / 2)
                torso.append(np.hypot(*(shoulder - hip)))
                # 足首・かかと・つま先の平均を左右で求め、低いほうの足を使う。
                # 片足でも床にあれば「浮いている」とはみなさない。
                sides = [[27, 29, 31], [28, 30, 32]]
                seen = np.mean([found[0][i].visibility
                                for side in sides for i in side])
                foot.append(max(p[side, 1].mean() for side in sides)
                            if seen > 0.5 else np.nan)
            else:
                body.append(np.nan)
                torso.append(np.nan)
                foot.append(np.nan)
                joints.append(np.full((33, 3), np.nan, np.float32))
            if progress and total and index % 15 == 0:
                progress(min(index / total, 1.0))
    video.release()
    return (np.array(times), np.array(body), np.array(torso),
            np.array(foot), np.array(joints))


def _rolling_median(x, width):
    half = width // 2
    padded = np.pad(x, half, mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    return np.median(view, axis=1)


def _height_signal(t, body, torso):
    """体の上下動を、体幹の長さを1とした高さに直す。撮影距離に左右されない。"""
    good = np.isfinite(body) & np.isfinite(torso) & (torso > 1)
    grid = np.arange(t[0], t[-1], 1 / GRID_HZ)
    y = np.interp(grid, t[good], body[good])

    # 体幹の長さと基準の高さは、間引いた系列の移動中央値でゆっくり追う
    step = GRID_HZ // 20
    coarse = grid[::step]
    size = _rolling_median(np.interp(coarse, t[good], torso[good]), 61)
    h = -y / np.interp(grid, coarse, size)
    # ゆっくりした移動（前後の移動、カメラの動き）だけを取り除く
    h = h - np.interp(grid, coarse, _rolling_median(h[::step], 41))
    sos = butter(3, 6.5, fs=GRID_HZ, output="sos")
    h = sosfiltfilt(sos, h) if len(h) > 30 else h

    # 姿勢が取れなかった区間（0.2秒を超える欠け）
    seen = t[good]
    k = np.clip(np.searchsorted(seen, grid), 1, len(seen) - 1)
    missing = (seen[k] - seen[k - 1]) > 0.2
    missing |= (grid < seen[0]) | (grid > seen[-1])
    return grid, h, missing


def _split(times, gap=SET_GAP):
    cuts = np.where(np.diff(times) > gap)[0] + 1
    return np.split(np.arange(len(times)), cuts)


def _find_jumps(h):
    """動画ごとの跳び方に合わせて、しきい値と間隔を自動で決める。"""
    peaks, info = find_peaks(h, prominence=MIN_AMPLITUDE,
                             distance=int(0.2 * GRID_HZ))
    if len(peaks) < MIN_SET_JUMPS:
        return np.array([], int), 0, 0
    prom = info["prominences"]
    # 小さなノイズに引っ張られないよう、大きい側の代表値を基準にする
    amplitude = np.median(prom[prom >= 0.4 * np.percentile(prom, 80)])
    strong = peaks[prom >= 0.45 * amplitude]
    gaps = np.diff(strong)
    gaps = gaps[gaps < SET_GAP * GRID_HZ]
    if len(gaps) < MIN_SET_JUMPS - 1:
        return np.array([], int), 0, 0
    period = float(np.median(gaps))
    peaks, _ = find_peaks(h, prominence=0.4 * amplitude,
                          distance=max(1, int(0.6 * period)))
    return peaks, amplitude, period


def _recover(peaks, h, missing, amplitude, period):
    """1回分抜けたような間隔を見直す。

    弱い山が実際にあれば検出として追加し、姿勢が取れていない区間だけは
    前後のリズムから補う。体が映っていて動きがない場合は何も足さない。
    """
    out, filled = [peaks[0]], [False]
    for a, b in zip(peaks[:-1], peaks[1:]):
        lo, hi = max(0, a - int(6 * period)), b + int(6 * period)
        near = np.diff(peaks[(peaks >= lo) & (peaks <= hi)])
        near = near[near < 1.4 * period]
        local = np.median(near) if len(near) >= 3 else period
        n = int(round((b - a) / local))
        if n >= 2 and (b - a) > 1.55 * local:
            s, e = a + int(0.5 * local), b - int(0.5 * local)
            weak, _ = find_peaks(h[s:e], prominence=0.15 * amplitude,
                                 distance=max(1, int(0.6 * local)))
            hidden = missing[a:b].mean() if b > a else 0
            if len(weak) == n - 1 and hidden < 0.2:
                out += list(weak + s)
                filled += [False] * len(weak)
            elif hidden >= 0.2 and (b - a) <= 3 * GRID_HZ:
                out += [int(a + (b - a) * i / n) for i in range(1, n)]
                filled += [True] * (n - 1)
        out.append(b)
        filled.append(False)
    return np.array(out, int), np.array(filled, bool)


def _trim_edges(h, group, peaks, amplitude, period):
    """跳ぶ直前の沈み込みや、跳び終えた後の揺れを1回と数えないようにする。

    沈み込みの直前にも小さな山ができるが、立った姿勢からほとんど上がらない。
    """
    reach = int(0.75 * period)
    need = MIN_EDGE_RISE * amplitude
    group = list(group)
    while group:
        p = peaks[group[0]]
        if h[p] - h[max(0, p - reach):p + 1].min() >= need:
            break
        group.pop(0)
    while group:
        p = peaks[group[-1]]
        if h[p] - h[p:p + reach + 1].min() >= need:
            break
        group.pop()
    return np.array(group, int)


def _landed(t, foot, torso, grid, peaks, period):
    """各ジャンプで、両足が床から離れて再び着いたかを調べる。

    足がほとんど映っていない動画では None を返す（体の動きだけで数える）。
    """
    good = np.isfinite(foot) & np.isfinite(torso) & (torso > 1)
    span = (t >= grid[peaks[0]]) & (t <= grid[peaks[-1]])
    if span.sum() < 10 or good[span].mean() < 0.7:
        return None
    y = np.interp(grid, t[good], foot[good])
    size = np.median(torso[good & span])
    # 前後1周期あまりで一番低い位置を、その時点の床とみなす
    lift = (maximum_filter1d(y, int(2.4 * period)) - y) / size
    reach = max(1, int(0.4 * period))
    top = np.array([lift[max(0, p - reach):p + reach + 1].max()
                    for p in peaks])
    usual = np.median(top[top >= 0.4 * np.percentile(top, 80)])
    up = top >= max(MIN_FOOT_LIFT, FOOT_LIFT_RATIO * usual)
    down = np.array([lift[p:p + int(0.8 * period) + 1].min()
                     for p in peaks]) <= 0.5 * top
    return up & down


def _main_sets(groups):
    """本番の前後にある短い動き（準備、片付け、歩き）を分ける。

    途中で引っかかった場合に備え、長いまとまりに挟まれたものは残す。
    """
    longest = max(len(g) for g in groups)

    def short(g):
        return len(g) < SHORT_SET_JUMPS and len(g) < SHORT_SET_RATIO * longest

    first, last = 0, len(groups)
    while short(groups[first]):
        first += 1
    while short(groups[last - 1]):
        last -= 1
    return groups[first:last], groups[:first] + groups[last:]


def _cross(h, start, stop, level):
    """start から stop へ進み、level を下回る位置を小数で返す。"""
    step = 1 if stop > start else -1
    for i in range(start, stop, step):
        if h[i] >= level > h[i + step]:
            return i + step * (h[i] - level) / (h[i] - h[i + step])
    return float(stop)


def _contacts(h, peaks, period):
    """各ジャンプの離地・着地の時刻（グリッド位置）を1コマより細かく求める。"""
    reach = int(0.75 * period)
    takeoffs, landings = [], []
    for i, p in enumerate(peaks):
        lo = max(0, p - reach, peaks[i - 1] if i else 0)
        hi = min(len(h) - 1, p + reach,
                 peaks[i + 1] if i + 1 < len(peaks) else len(h) - 1)
        before = lo + int(np.argmin(h[lo:p + 1]))
        after = p + int(np.argmin(h[p:hi + 1]))
        takeoffs.append(_cross(
            h, p, before, h[before] + CONTACT_LEVEL * (h[p] - h[before])))
        landings.append(_cross(
            h, p, after, h[after] + CONTACT_LEVEL * (h[p] - h[after])))
    return np.array(takeoffs), np.array(landings)


def analyze(t, body, torso, foot=None, start=None, end=None,
            include_short=False):
    """姿勢データからジャンプを数える。start / end は解析範囲（秒）。

    include_short=True なら、本番の前後の短い動きも数える。
    """
    result = Result()
    if len(t) == 0:
        return result
    use = np.ones(len(t), bool)
    if start is not None:
        use &= t >= start
    if end is not None:
        use &= t <= end
    t, body, torso = t[use], body[use], torso[use]
    foot = foot[use] if foot is not None else None
    good = np.isfinite(body) & np.isfinite(torso) & (torso > 1)
    result.pose_rate = float(good.mean()) if len(t) else 0.0
    if good.sum() < 20 or t[-1] - t[0] < 1:
        return result

    grid, h, missing = _height_signal(t, body, torso)
    result.grid, result.height = grid, np.where(missing, np.nan, h)
    peaks, amplitude, period = _find_jumps(h)
    if len(peaks) == 0:
        return result
    peaks = peaks[~missing[peaks]]
    if len(peaks) == 0:
        return result
    peaks, filled = _recover(peaks, h, missing, amplitude, period)

    # 足が床から離れて、再び着いたものだけを1回とする
    if foot is not None:
        landed = _landed(t, foot, torso, grid, peaks, period)
        if landed is not None:
            result.feet_used = True
            keep = landed | filled
            if not keep.any():
                return result
            peaks, filled = peaks[keep], filled[keep]

    # 準備や片付けの単発の動きを除く
    groups = [_trim_edges(h, g, peaks, amplitude, period)
              for g in _split(peaks / GRID_HZ)]
    groups = [g for g in groups
              if len(g) >= MIN_SET_JUMPS and filled[g].mean() <= MAX_FILLED]
    if not groups:
        return result
    if not include_short:
        groups, dropped = _main_sets(groups)
        result.excluded = [
            (float(grid[peaks[g[0]]]), float(grid[peaks[g[-1]]]), len(g))
            for g in dropped]
    keep = np.concatenate(groups)
    peaks, filled = peaks[keep], filled[keep]

    takeoffs, landings = _contacts(h, peaks, period)
    # 補ったジャンプは波形が無いので、頂点からの平均的なずれで置く
    if filled.any() and (~filled).any():
        up = np.median((peaks - takeoffs)[~filled])
        down = np.median((landings - peaks)[~filled])
        takeoffs[filled] = peaks[filled] - up
        landings[filled] = peaks[filled] + down
    result.takeoffs = grid[0] + takeoffs / GRID_HZ
    result.landings = grid[0] + landings / GRID_HZ
    result.filled = filled
    result.sets = [(int(g[0]), int(g[-1]))
                   for g in _split(peaks / GRID_HZ)]
    # 検出率は、跳び始めから跳び終わりまでで見る（画面外への出入りは無視）
    during = (t >= result.takeoffs[0]) & (t <= result.landings[-1])
    if during.any():
        result.pose_rate = float(good[during].mean())
    for a, b in result.sets:
        gaps = np.diff(result.landings[a:b + 1])
        if len(gaps):
            mid = np.median(gaps)
            result.irregular += int(((gaps > 1.5 * mid)
                                     | (gaps < 0.6 * mid)).sum())
    return result
