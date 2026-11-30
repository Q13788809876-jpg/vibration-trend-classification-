import json, math, os


def med(a):
    b = sorted(a)
    n = len(b)
    return b[n // 2] if n % 2 else 0.5 * (b[n // 2 - 1] + b[n // 2])


def pct(a, q):
    b = sorted(a)
    if not b:
        return 0.0
    i = min(len(b) - 1, max(0, int(q * len(b))))
    return b[i]


def rmed(ya, w):
    m = len(ya)
    h = w // 2
    return [med(ya[max(0, i - h):min(m, i + h + 1)]) for i in range(m)]


def active_mask(t, y):
    """Inactive = low floor readings. Two passes. (1) Value split: a large
    log gap with the low cluster's median under 5% of the high cluster's
    median, plus an absolute rule for values >50x below the 95th
    percentile. (2) Time-aware interior floor blocks: a time-contiguous
    block of readings far below the operating level, bounded by operating
    readings on BOTH sides (a big step's pre-period has none before it,
    so it is never flagged here)."""
    n = len(y)
    act = [True] * n
    if n < 8:
        return act
    lv = sorted(y)
    bg = 0.0
    bi = -1
    for i in range(n - 1):
        g = lv[i + 1] - lv[i]
        if g > bg:
            bg = g
            bi = i
    if bg > 0.8 and bi >= 1 and (n - 1 - bi) >= 3:
        lom = med(lv[:bi + 1])
        him = med(lv[bi + 1:])
        if lom < math.log10(0.05) + him:
            thr = 0.5 * (lv[bi] + lv[bi + 1])
            act = [yy > thr for yy in y]
    p95 = lv[min(n - 1, int(0.95 * n))]
    for i in range(n):
        if y[i] < p95 - math.log10(50):
            act[i] = False
    # pass 2: interior floor blocks
    vals = sorted(y[i] for i in range(n) if act[i])
    if len(vals) >= 8:
        L = vals[int(0.75 * (len(vals) - 1))]
        low_thr = L - 0.7
        high_thr = L - 0.2
        idx = [i for i in range(n) if act[i]]
        m = len(idx)
        # maximal blocks of low readings, tolerating <=2 high readings
        # inside a block; a block ends after 3 consecutive high readings
        b = 0
        while b < m:
            if y[idx[b]] >= low_thr:
                b += 1
                continue
            a = b
            highs_inside = 0
            last_low = b
            j = b
            while j < m:
                if y[idx[j]] < low_thr:
                    last_low = j
                    highs_inside = 0
                else:
                    highs_inside += 1
                    if highs_inside >= 3:
                        break
                j += 1
            blk = idx[a:last_low + 1]
            lows = [i for i in blk if y[i] < low_thr]
            if len(lows) >= 3 and blk and t[lows[-1]] - t[lows[0]] >= 2.0:
                n_before = sum(1 for i in idx[:a] if y[i] >= high_thr)
                n_after = sum(1 for i in idx[last_low + 1:] if y[i] >= high_thr)
                if n_before >= 2 and n_after >= 2:
                    for i in lows:
                        act[i] = False
            b = max(j, a + 1)
    return act


def glitch_mask(t, y, act):
    import bisect
    n = len(y)
    idx = [i for i in range(n) if act[i]]
    g = [False] * n
    m = len(idx)
    at = [t[i] for i in idx]
    for p in range(m):
        if p < 3 or p > m - 4:
            continue
        i = idx[p]
        pre = med([y[idx[p - 3]], y[idx[p - 2]], y[idx[p - 1]]])
        post = med([y[idx[p + 1]], y[idx[p + 2]], y[idx[p + 3]]])
        if abs(pre - post) < 0.15 and abs(y[i] - pre) > 0.6 and abs(y[i] - post) > 0.6:
            # a lone deviant reading is a glitch; a reading whose level
            # recurs at a nearby time is a real (recurring) operating level
            lo = bisect.bisect_left(at, t[i] - 2.0)
            hi = bisect.bisect_right(at, t[i] + 2.0)
            recur = False
            for q in range(lo, hi):
                if idx[q] != i and abs(y[idx[q]] - y[i]) <= 0.3:
                    recur = True
                    break
            if not recur:
                g[i] = True
    return g


def find_stretches(ya, base, sig):
    """Elevated stretches on raw values: >=2 readings above base+0.6*sig
    (gaps of <=2 merged), median of the elevated readings above base+0.8*sig."""
    m = len(ya)
    thr = base + 0.6 * sig
    el = [v > thr for v in ya]
    raw = []
    i = 0
    while i < m:
        if el[i]:
            a = i
            while i < m and el[i]:
                i += 1
            raw.append([a, i - 1])
        else:
            i += 1
    merged = []
    for r in raw:
        if merged and r[0] - merged[-1][1] <= 3:
            merged[-1][1] = r[1]
        else:
            merged.append(r[:])
    out = []
    for a, b in merged:
        ev = [ya[k] for k in range(a, b + 1) if el[k]]
        if len(ev) >= 2 and med(ev) > base + 0.8 * sig:
            out.append((a, b))
    return out


def solve3(M, r):
    """Solve a 3x3 system by Gaussian elimination with partial pivoting."""
    A = [row[:] + [r[i]] for i, row in enumerate(M)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda rr: abs(A[rr][col]))
        if abs(A[piv][col]) < 1e-12:
            return None
        A[col], A[piv] = A[piv], A[col]
        for rr in range(col + 1, 3):
            f = A[rr][col] / A[col][col]
            for cc in range(col, 4):
                A[rr][cc] -= f * A[col][cc]
    x = [0.0, 0.0, 0.0]
    for i in (2, 1, 0):
        s = A[i][3] - sum(A[i][j] * x[j] for j in range(i + 1, 3))
        x[i] = s / A[i][i]
    return x


def kink_onset_quad(ta, ya):
    """Best flat-then-quadratic kink (least squares, prefix sums, scaled time).
    Handles accelerating (convex) rises where a linear kink lands late."""
    m = len(ta)
    if m < 14:
        return None
    t0 = ta[0]
    span = ta[-1] - t0
    if span <= 0:
        return None
    ts = [(x - t0) / span for x in ta]
    pts = [0.0] * (m + 1)
    pts2 = [0.0] * (m + 1)
    pts3 = [0.0] * (m + 1)
    pts4 = [0.0] * (m + 1)
    py = [0.0] * (m + 1)
    ptsy = [0.0] * (m + 1)
    pts2y = [0.0] * (m + 1)
    py2 = [0.0] * (m + 1)
    for i in range(m):
        u = ts[i]
        yv = ya[i]
        u2 = u * u
        pts[i + 1] = pts[i] + u
        pts2[i + 1] = pts2[i] + u2
        pts3[i + 1] = pts3[i] + u2 * u
        pts4[i + 1] = pts4[i] + u2 * u2
        py[i + 1] = py[i] + yv
        ptsy[i + 1] = ptsy[i] + u * yv
        pts2y[i + 1] = pts2y[i] + u2 * yv
        py2[i + 1] = py2[i] + yv * yv
    tot_y2 = py2[m]
    best = None
    best_tb = None
    for k in range(6, m - 7):
        tb = ts[k]
        na = m - k
        st = pts[m] - pts[k]
        st2 = pts2[m] - pts2[k]
        st3 = pts3[m] - pts3[k]
        st4 = pts4[m] - pts4[k]
        sy = py[m] - py[k]
        sty = ptsy[m] - ptsy[k]
        st2y = pts2y[m] - pts2y[k]
        Su = st - na * tb
        Su2 = st2 - 2 * tb * st + na * tb * tb
        Su3 = st3 - 3 * tb * st2 + 3 * tb * tb * st - na * tb ** 3
        Su4 = st4 - 4 * tb * st3 + 6 * tb * tb * st2 - 4 * tb ** 3 * st + na * tb ** 4
        Suy = sty - tb * sy
        Su2y = st2y - 2 * tb * sty + tb * tb * sy
        n = float(m)
        Sy = py[m]
        sol = solve3([[n, Su, Su2], [Su, Su2, Su3], [Su2, Su3, Su4]],
                     [Sy, Suy, Su2y])
        if sol is None:
            continue
        c, a, b = sol
        umax = ts[-1] - tb
        if c + a * umax + b * umax * umax < c + 0.05:
            continue
        sse = tot_y2 - c * Sy - a * Suy - b * Su2y
        if best is None or sse < best:
            best = sse
            best_tb = ta[k]
    return best_tb


def kink_onset(ta, ya):
    """Best flat-then-linear kink (least squares, prefix sums). Returns the
    kink time, or None. Candidates need >=6 readings before, >=7 after."""
    m = len(ta)
    if m < 14:
        return None
    pt = [0.0] * (m + 1)
    py = [0.0] * (m + 1)
    pt2 = [0.0] * (m + 1)
    pty = [0.0] * (m + 1)
    py2 = [0.0] * (m + 1)
    for i in range(m):
        pt[i + 1] = pt[i] + ta[i]
        py[i + 1] = py[i] + ya[i]
        pt2[i + 1] = pt2[i] + ta[i] * ta[i]
        pty[i + 1] = pty[i] + ta[i] * ya[i]
        py2[i + 1] = py2[i] + ya[i] * ya[i]
    tot_y2 = py2[m]
    best = None
    best_tb = None
    for k in range(6, m - 7):
        tb = ta[k]
        na = m - k
        st = pt[m] - pt[k]
        st2 = pt2[m] - pt2[k]
        sy = py[m] - py[k]
        sty = pty[m] - pty[k]
        su = st - na * tb
        suu = st2 - 2 * tb * st + na * tb * tb
        suy = sty - tb * sy
        n = float(m)
        sy_tot = py[m]
        # solve [n, su; su, suu] [c; a] = [sy_tot; suy]
        det = n * suu - su * su
        if det <= 1e-12:
            continue
        c = (sy_tot * suu - su * suy) / det
        a = (n * suy - su * sy_tot) / det
        if a <= 0:
            continue
        sse = tot_y2 - c * sy_tot - a * suy
        if best is None or sse < best:
            best = sse
            best_tb = tb
    return best_tb


def estimate_base(ya, m):
    """Baseline = the operating level of the first quarter. When the first
    quarter is bimodal (a recurring low/off level interleaved with the
    operating level, low level present in the last quarter too), take the
    upper cluster's median; otherwise the median of the first readings."""
    q = max(6, m // 4)
    first = ya[:q]
    srt = sorted(first)
    bg = 0.0
    bi = -1
    for i in range(len(srt) - 1):
        g = srt[i + 1] - srt[i]
        if g > bg:
            bg = g
            bi = i
    if bg > 0.3 and bi >= 2 and (len(srt) - 1 - bi) >= 3:
        thr = 0.5 * (srt[bi] + srt[bi + 1])
        low_first = sum(1 for v in first if v <= thr)
        low_last = sum(1 for v in ya[m - q:] if v <= thr)
        if low_first >= 3 and low_last >= 3:
            return med(srt[bi + 1:])
    return med(ya[:6])


def confirmed(at, onset):
    """Brief's confirmed-change rule: >=6 readings strictly before onset
    spanning >=10 days, and >=7 at/after onset spanning >=14 days."""
    pre = [x for x in at if x < onset]
    post = [x for x in at if x >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 10.0 or post[-1] - post[0] < 14.0:
        return False
    return True


def slope_of(ta, ys, i0, i1):
    n = i1 - i0
    if n < 3:
        return 0.0
    mx = sum(ta[i] for i in range(i0, i1)) / n
    my = sum(ys[i] for i in range(i0, i1)) / n
    sxx = sum((ta[i] - mx) ** 2 for i in range(i0, i1))
    sxy = sum((ta[i] - mx) * (ys[i] - my) for i in range(i0, i1))
    return sxy / sxx if sxx > 0 else 0.0


def advance_past_flat(ta, roll5, on, overall_slope):
    """A kink that lands on a flat pre-rise plateau (values above base but
    not yet rising) is too early: while the next 10 days are flat and the
    10 days after that rise at a good fraction of the overall rise slope,
    jump past the flat window and re-test. The flatness test is ABSOLUTE
    (next-10-days slope under 15% of the overall rise slope), not merely
    relative to the following window: an accelerating rise is slower early
    on but still rising, and must not be advanced. At most two jumps."""
    m = len(ta)
    j = 0
    while j < m and ta[j] < on:
        j += 1
    if j >= m:
        return on
    jumps = 0
    while j + 1 < m and jumps < 2:
        t0 = ta[j]
        i1 = j
        while i1 < m and ta[i1] - t0 <= 10.0:
            i1 += 1
        i2 = i1
        while i2 < m and ta[i2] - t0 <= 20.0:
            i2 += 1
        if i1 - j < 3 or i2 - i1 < 3:
            break
        s1 = slope_of(ta, roll5, j, i1)
        s2 = slope_of(ta, roll5, i1, i2)
        if (s2 > 0.3 * overall_slope and s1 < 0.25 * s2 and
                s1 < 0.15 * overall_slope):
            j = i1
            jumps += 1
        else:
            break
    return ta[j] if j < m else on


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    y = [math.log10(x) if x > 0 else -9.0 for x in v]
    act = active_mask(t, y)
    at = [t[i] for i in range(n) if act[i]]
    if len(at) < 15 or at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    gl = glitch_mask(t, y, act)
    ta = [t[i] for i in range(n) if act[i] and not gl[i]]
    ya = [y[i] for i in range(n) if act[i] and not gl[i]]
    m = len(ta)
    if m < 12:
        return "insufficient_data", None
    roll5 = rmed(ya, 5)
    res = [ya[i] - roll5[i] for i in range(m)]
    mr = med(res)
    s = 1.4826 * med([abs(r - mr) for r in res])
    s = max(s, 0.02)
    sig = max(0.15, 2.5 * s)
    base = estimate_base(ya, m)
    kl = 3
    late = med(ya[-kl:])
    st = find_stretches(ya, base, sig)
    if not st:
        return "no_change", None
    # late_high uses a noise-scaled bar: a real small change (late level
    # ~2-3 sigma above base) still counts as a departure
    late_high = (late - base) >= max(0.065, 2.5 * s)
    # Spike = a clear core: >=3 readings well above base spanning >=2 days,
    # followed by a real decline from the peak (not just a return to a
    # "mostly recovered" level).
    spike = None
    for (a, b) in st:
        thr_core = base + max(0.25, sig)
        core_idx = [k for k in range(a, b + 1) if ya[k] > thr_core]
        if len(core_idx) < 3:
            continue
        c0, c1 = core_idx[0], core_idx[-1]
        if ta[c1] - ta[c0] < 2.0 or c1 >= m - 3:
            continue
        peak_s = max(roll5[c0:c1 + 1])
        after = roll5[c1 + 1:min(m, c1 + 8)]
        end_level = med(after) if after else roll5[-1]
        if (peak_s - end_level) > 0.35 * (peak_s - base):
            spike = (c0, c1)
            break
    # A spike dominates the tail logic when it is the biggest feature: the
    # "tail departure" in that case is only the spike's residual elevation.
    if spike is not None:
        spike_peak = max(roll5[spike[0]:spike[1] + 1])
        last_peak = max(roll5[st[-1][0]:st[-1][1] + 1])
        if last_peak <= spike_peak + 0.05:
            sa, sb = spike
            on = ta[sa] if sa == 0 else 0.5 * (ta[sa - 1] + ta[sa])
            if not confirmed(at, on):
                return "insufficient_data", None
            return "spike_recovery", on
    if late_high:
        # final run of elevated readings reaching the end, on the smoothed
        # series so a late level just above the bar still counts as a run;
        # the bar is the midpoint between base and the late level
        thr_run = 0.5 * (base + late)
        run = []
        j = m - 1
        while j >= 0 and roll5[j] > thr_run:
            run.append(j)
            j -= 1
        run = sorted(run)
        tail_n = len(run)
        if tail_n < 2:
            if spike is not None:
                sa, sb = spike
                on = ta[sa] if sa == 0 else 0.5 * (ta[sa - 1] + ta[sa])
                if not confirmed(at, on):
                    return "insufficient_data", None
                return "spike_recovery", on
            return "no_change", None
        a = run[0]
        t_first = ta[a]
        t_pre = ta[a - 1] if a > 0 else ta[0]
        tail_dur_c = ta[-1] - 0.5 * (t_pre + t_first)
        # peak of the actual tail departure (the final run), not of the last
        # stretch, which may be an unrelated earlier bump
        peak = max(roll5[a:run[-1] + 1])
        earlier_high = any(
            abs(max(roll5[a2:b2 + 1]) - peak) < 0.2
            for (a2, b2) in st if b2 < a)
        decaying = roll5[-1] < peak - 0.3 * (peak - base)
        if 2 <= tail_n <= 5 and tail_dur_c < 7.0:
            # rule C candidate: the transient / earlier-high exclusions apply
            if earlier_high or decaying:
                if spike is not None:
                    sa, sb = spike
                    on = ta[sa] if sa == 0 else 0.5 * (ta[sa - 1] + ta[sa])
                    if not confirmed(at, on):
                        return "insufficient_data", None
                    return "spike_recovery", on
                return "no_change", None
            if spike is not None:
                sa, sb = spike
                on = ta[sa] if sa == 0 else 0.5 * (ta[sa - 1] + ta[sa])
                if not confirmed(at, on):
                    return "insufficient_data", None
                return "spike_recovery", on
            return "insufficient_data", None
        return step_or_rise(ta, ya, roll5, base, late, s, sig, a, at)
    if spike is not None:
        sa, sb = spike
        on = ta[sa] if sa == 0 else 0.5 * (ta[sa - 1] + ta[sa])
        if not confirmed(at, on):
            return "insufficient_data", None
        return "spike_recovery", on
    return "no_change", None


def step_or_rise(ta, ya, roll5, base, late, s, sig, a, at):
    m = len(ta)
    rise = late - base
    # best split (means) around the departure; scored on the smoothed
    # series so a floor dip or a few low readings cannot drag the
    # pre-split mean down and pull the split far too early
    pre_y = [0.0] * (m + 1)
    for i in range(m):
        pre_y[i + 1] = pre_y[i] + roll5[i]
    lo_i = max(3, a - 12)
    hi_i = m - 3
    best_s = a
    best_d = -1.0
    for sp in range(lo_i, hi_i + 1):
        ml = pre_y[sp] / sp
        mr = (pre_y[m] - pre_y[sp]) / (m - sp)
        d = abs(mr - ml)
        if d > best_d:
            best_d = d
            best_s = sp
    # walk back from the split while roll5 stays above the departure bar;
    # the cap is in days (a step cap is density-dependent: 25 readings can
    # be 2 days on a dense series and strand the anchor far past the
    # departure, which then fails every rise test)
    thr = base + max(0.25 * rise, 2.0 * s) if rise > 0 else base
    i0 = best_s
    span = ta[-1] - ta[0]
    while i0 > 0 and roll5[i0 - 1] > thr and \
            ta[best_s] - ta[i0 - 1] <= 0.6 * span:
        i0 -= 1
    # transition span: from i0 to first index reaching base+0.85*rise
    thr85 = base + 0.85 * rise if rise > 0 else base
    i1 = i0
    while i1 < m and roll5[i1] < thr85:
        i1 += 1
    if i1 >= m:
        i1 = m - 1
    trans_span = ta[i1] - ta[i0] if i1 > i0 else 0.0
    k1 = max(3, m // 10)
    if m >= 2 * k1:
        late_rise = med(ya[-k1:]) - med(ya[-2 * k1:-k1])
    else:
        late_rise = 0.0
    # late-post slope: is the level still rising after the departure?
    # Measured on the post-departure region (from i0), skipping the
    # transition quarter. A ramped step is flat there; a (slowing) rise
    # keeps climbing. Least-squares slope with its standard error.
    late_slope = 0.0
    late_slope_se = 0.0
    post_idx = list(range(i0, m))
    skip = len(post_idx) // 4
    region = post_idx[skip:]
    half_n = max(5, len(region) // 2)
    if len(region) >= 6:
        xs = ta[m - half_n:]
        ys = roll5[m - half_n:]
        hn = len(xs)
        mx = sum(xs) / hn
        my = sum(ys) / hn
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        if sxx > 0:
            late_slope = sxy / sxx
            resid = [y - (my + late_slope * (x - mx)) for x, y in zip(xs, ys)]
            s_res = (sum(r * r for r in resid) / max(1, hn - 2)) ** 0.5
            late_slope_se = s_res / (sxx ** 0.5)
    late_span = ta[-1] - ta[m - half_n] if len(region) >= 6 else 0.0
    still_rising = (late_slope > 0 and late_slope > 2.0 * late_slope_se and
                    late_slope * late_span > max(0.03, 0.8 * s) and
                    late_slope * late_span > 0.15 * rise)
    # a rise spreads its transition over much of the post-departure period;
    # a step completes it in a small fraction of it
    post_span = ta[-1] - ta[i0]
    if late_rise > max(0.08 * rise, 2.0 * s) or still_rising or \
            (post_span > 0 and trans_span > 0.4 * post_span):
        # choose the kink model by acceleration: if the second half of the
        # post-departure rise climbs much faster than the first half, the
        # rise is convex (accelerating) and the quadratic kink is the right
        # onset; otherwise the linear kink is safer (the quadratic overfits
        # noise on linear rises and lands far too early)
        lin_t = kink_onset(ta, ya)
        on = lin_t
        # acceleration is measured on the region AFTER the linear kink:
        # the old trigger (from the tail-run start) looks at the late,
        # already-steep part and misses early acceleration, while firing
        # on nearly-linear rises whose late slope merely drifts up
        if lin_t is not None:
            ki = 0
            while ki < m and ta[ki] < lin_t:
                ki += 1
            post = list(range(ki, m))
        else:
            post = []
        if len(post) >= 10:
            half = len(post) // 2

            def _slope(idxs):
                n2 = len(idxs)
                mx = sum(ta[i] for i in idxs) / n2
                my = sum(ya[i] for i in idxs) / n2
                sxx = sum((ta[i] - mx) ** 2 for i in idxs)
                sxy = sum((ta[i] - mx) * (ya[i] - my) for i in idxs)
                return sxy / sxx if sxx > 0 else 0.0

            s1 = _slope(post[:half])
            s2 = _slope(post[half:])
            if s1 > 0 and s2 > 1.4 * s1:
                on = kink_onset_quad(ta, ya)
        if on is None:
            on = kink_onset_quad(ta, ya)
        if on is None:
            on = ta[i0] if i0 == 0 else 0.5 * (ta[i0 - 1] + ta[i0])
        else:
            # kink fit is late for convex rises: walk back on roll5 to the
            # first sustained crossing of base+0.15*rise
            k = 0
            while k < m and ta[k] < on:
                k += 1
            if k >= m:
                k = m - 1
            thr15 = base + 0.15 * rise
            i = k
            while i > 0 and roll5[i - 1] > thr15 and \
                    ta[k] - ta[i - 1] <= 0.6 * (ta[-1] - ta[0]):
                i -= 1
            on = ta[i] if i == 0 else 0.5 * (ta[i - 1] + ta[i])
            # kink fit is early when it lands on a flat pre-rise plateau:
            # advance past the flat stretch
            overall = (late - base) / (ta[-1] - on) if ta[-1] > on else 0.0
            if overall > 0:
                on = advance_past_flat(ta, roll5, on, overall)
        on = min(max(on, ta[0]), ta[-1])
        if not confirmed(at, on):
            return "insufficient_data", None
        return "sustained_rise", on
    if i0 == 0:
        on = ta[0]
    else:
        # onset sits just after the last pre-change reading: for a dense
        # step that is the midpoint, for a gap step it is the start of the
        # gap (the level starts rising right after the last base reading,
        # and the midpoint of a long gap would land far too late)
        gap = ta[i0] - ta[i0 - 1]
        on = ta[i0 - 1] + min(0.25 * gap, 1.0)
    if not confirmed(at, on):
        return "insufficient_data", None
    return "step_stable", on


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outp, exist_ok=True)
    names = sorted(fn for fn in os.listdir(inp) if fn.endswith(".in"))
    for name in names:
        with open(os.path.join(inp, name), encoding="utf-8") as f:
            data = json.loads(f.read())
        t = data.get("timestamps") or data.get("times") or data.get("t")
        v = data.get("values") or data.get("value") or data.get("v")
        label, onset = classify(t, v)
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(outp, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
