import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import html
import sys
import warnings
import time
warnings.filterwarnings('ignore')

STOCK_LIST = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AMD", "AVGO",
    "ADBE", "CRM", "NFLX", "INTC", "PYPL", "SQ", "UBER", "COIN", "SHOP",
    "SNOW", "PLTR", "DDOG", "NET", "MDB", "OKTA", "ZS", "CRWD", "PANW",
    "MRVL", "MPWR", "ON", "SWKS", "QRVO", "TER", "FORM", "MTSI", "POWI",
    "LITE", "COHR", "AEIS", "CLS", "VRT", "FN", "FSLR", "ENPH", "SEDG",
    "SPY", "QQQ", "IWM", "XLE", "XLF", "XLP", "XLV", "GLD", "SLV",
    "SMH", "SOXX", "BOTZ", "ROBO", "TSM", "ASML", "QCOM", "TXN", "AMAT",
    "LRCX", "KLAC", "MU", "WDC", "STX", "FCX", "NEM", "CCJ", "SQM",
    "APD", "DOW", "DD", "PPG", "EOG", "XOM", "CVX", "COP", "OXY",
    "HAL", "FANG", "EPD", "OKE", "MPC", "VLO", "DAL", "UAL", "BA",
    "LMT", "NOC", "RTX", "GD", "GE", "HWM", "HEI", "KTOS",
    "WMT", "COST", "TGT", "MCD", "SBUX", "NKE", "DECK", "LULU",
    "JPM", "BAC", "WFC", "GS", "MS", "C", "BLK", "SCHW", "AXP",
    "V", "MA", "ADEA", "AGX", "APLD", "AFRM", "AMKR", "BE",
    "CELS", "CWEB", "KWEB", "BABA", "BIDU", "JD", "PDD", "BILI",
    "TCEHY", "NIO", "XPEV", "LI", "FUTU", "MPNGY",
    "ARKK", "ARKQ", "ARKW", "ARKG", "ARKX", "ARKB",
    "TQQQ", "SQQQ", "SPXL", "SPXS", "SOXL", "SOXS",
    "BITX", "BITO", "MSTR", "HOOD", "RBLX", "U",
    "MELI", "SE", "GRAB", "LCID", "RIVN", "F",
    "NEE", "CEG", "VST", "GEV", "MOD", "GNRC",
    "EME", "FIX", "STRL", "ATS", "RKLB", "LUNR",
]

def compute_ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def compute_macd(close, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    macd_hist = 2 * (dif - dea)
    return dif, dea, macd_hist

def compute_kdj(high, low, close, n=9, m1=3, m2=3):
    lowest_low = low.rolling(window=n, min_periods=1).min()
    highest_high = high.rolling(window=n, min_periods=1).max()
    rsv = (close - lowest_low) / (highest_high - lowest_low + 1e-10) * 100
    k = rsv.ewm(com=m1 - 1, adjust=False).mean()
    d = k.ewm(com=m2 - 1, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j

def analyze_volume(close, volume):
    result = {"type": "normal", "desc": "", "score_adj": 0.0}
    if volume is None or len(volume) < 20:
        return result

    vol_ma5 = volume.rolling(5).mean()
    vol_ma20 = volume.rolling(20).mean()
    cur_vol = volume.iloc[-1]
    avg5 = vol_ma5.iloc[-1]
    avg20 = vol_ma20.iloc[-1]
    prev_close = close.iloc[-2] if len(close) > 1 else close.iloc[-1]
    cur_close = close.iloc[-1]
    price_up = cur_close > prev_close

    vol_ratio = cur_vol / avg20 if avg20 > 0 else 1.0

    recent_5_vol = volume.iloc[-5:].values
    recent_5_price_chg = close.iloc[-5:].pct_change().dropna().values
    up_days = sum(1 for c in recent_5_price_chg if c > 0)
    down_days = len(recent_5_price_chg) - up_days

    up_vol_sum = sum(recent_5_vol[i+1] for i, c in enumerate(recent_5_price_chg) if c > 0) if len(recent_5_price_chg) > 0 else 0
    down_vol_sum = sum(recent_5_vol[i+1] for i, c in enumerate(recent_5_price_chg) if c <= 0) if len(recent_5_price_chg) > 0 else 0

    if vol_ratio > 2.0 and price_up:
        result["type"] = "volume_breakout"
        result["desc"] = f"放量突破，成交量达均量{vol_ratio:.1f}倍，量价齐升，资金积极介入"
        result["score_adj"] = 0.3
    elif vol_ratio > 1.5 and price_up:
        result["type"] = "volume_surge_up"
        result["desc"] = f"放量上涨，成交量放大至均量{vol_ratio:.1f}倍，量价配合良好"
        result["score_adj"] = 0.2
    elif vol_ratio < 0.5 and not price_up:
        result["type"] = "volume_shrink_down"
        result["desc"] = f"缩量回调，成交量仅为均量{vol_ratio:.1f}倍，下跌无量，抛压较轻"
        result["score_adj"] = 0.1
    elif vol_ratio < 0.6 and price_up:
        result["type"] = "volume_shrink_up"
        result["desc"] = f"缩量上涨，成交量萎缩至均量{vol_ratio:.1f}倍，上攻动能不足"
        result["score_adj"] = -0.1
    elif vol_ratio > 1.5 and not price_up:
        result["type"] = "volume_surge_down"
        result["desc"] = f"放量下跌，成交量放大至均量{vol_ratio:.1f}倍，恐慌性抛售或主力出货"
        result["score_adj"] = -0.3
    elif up_vol_sum > down_vol_sum * 2 and up_days >= 3:
        result["type"] = "volume_healthy_up"
        result["desc"] = "近5日量价配合健康，上涨日放量、下跌日缩量，多头主导"
        result["score_adj"] = 0.15
    elif down_vol_sum > up_vol_sum * 2 and down_days >= 3:
        result["type"] = "volume_unhealthy"
        result["desc"] = "近5日量价结构恶化，下跌日放量、上涨日缩量，空头主导"
        result["score_adj"] = -0.15
    else:
        result["type"] = "normal"
        result["desc"] = "成交量处于正常水平，量价关系无明显异常"
        result["score_adj"] = 0.0

    return result

def detect_patterns(close, high, low, volume):
    patterns = []
    n = min(60, len(close))
    if n < 20:
        return patterns

    recent_close = close.iloc[-n:].values
    recent_low = low.iloc[-n:].values
    recent_high = high.iloc[-n:].values

    window = min(30, n)
    lows = recent_low[-window:]
    highs = recent_high[-window:]
    closes = recent_close[-window:]

    local_min_indices = []
    local_max_indices = []
    for i in range(1, len(lows) - 1):
        if lows[i] <= lows[i-1] and lows[i] <= lows[i+1]:
            local_min_indices.append(i)
        if highs[i] >= highs[i-1] and highs[i] >= highs[i+1]:
            local_max_indices.append(i)

    if len(local_min_indices) >= 2:
        last_two_lows_idx = local_min_indices[-2:]
        l1, l2 = lows[last_two_lows_idx[0]], lows[last_two_lows_idx[1]]
        threshold = abs(l1) * 0.03
        if abs(l1 - l2) < threshold and l2 >= l1 * 0.98:
            neckline = max(l1, l2) * 1.02
            if closes[-1] > neckline:
                patterns.append({
                    "name": "W底突破",
                    "desc": f"在{min(l1,l2):.2f}-{max(l1,l2):.2f}区间形成双底形态，已突破颈线位{neckline:.2f}",
                    "score_adj": 0.4,
                    "type": "double_bottom"
                })
            else:
                patterns.append({
                    "name": "双底构筑中",
                    "desc": f"在{min(l1,l2):.2f}-{max(l1,l2):.2f}区间形成双底雏形，关注颈线{neckline:.2f}突破",
                    "score_adj": 0.2,
                    "type": "double_bottom_forming"
                })

    if len(local_max_indices) >= 2:
        last_two_highs_idx = local_max_indices[-2:]
        h1, h2 = highs[last_two_highs_idx[0]], highs[last_two_highs_idx[1]]
        threshold = abs(h1) * 0.03
        if abs(h1 - h2) < threshold and h2 <= h1 * 1.02:
            neckline = min(h1, h2) * 0.98
            if closes[-1] < neckline:
                patterns.append({
                    "name": "M头破位",
                    "desc": f"在{min(h1,h2):.2f}-{max(h1,h2):.2f}区间形成双顶，已跌破颈线{neckline:.2f}",
                    "score_adj": -0.4,
                    "type": "double_top"
                })

    if len(closes) >= 5:
        recent_5 = closes[-5:]
        is_strict_v = all(recent_5[i] >= recent_5[i+1] for i in range(2)) and \
                      all(recent_5[i] <= recent_5[i+1] for i in range(2, 4))
        if is_strict_v:
            bottom = min(recent_5)
            recovery = closes[-1] - bottom
            drop = max(recent_5[:3]) - bottom
            if drop > 0 and recovery / drop > 0.5:
                patterns.append({
                    "name": "V型反转",
                    "desc": f"近5日形成V型反转形态，从{max(recent_5[:3]):.2f}急跌至{bottom:.2f}后快速收复",
                    "score_adj": 0.3,
                    "type": "v_reversal"
                })

    if len(closes) >= 20:
        ma20 = np.mean(closes[-20:])
        std20 = np.std(closes[-20:])
        if std20 / ma20 < 0.03:
            patterns.append({
                "name": "盘整收敛",
                "desc": f"近20日窄幅盘整，波动率仅{std20/ma20*100:.1f}%，面临方向选择",
                "score_adj": 0.0,
                "type": "consolidation"
            })

    if len(closes) >= 5:
        gap_up = closes[-5] < lows[-4] if len(lows) > 4 else False
        gap_down = closes[-5] > highs[-4] if len(highs) > 4 else False
        if gap_up:
            patterns.append({
                "name": "向上跳空缺口",
                "desc": f"出现向上跳空缺口({closes[-5]:.2f}→{lows[-4]:.2f})，多头强势信号",
                "score_adj": 0.2,
                "type": "gap_up"
            })
        elif gap_down:
            patterns.append({
                "name": "向下跳空缺口",
                "desc": f"出现向下跳空缺口({closes[-5]:.2f}→{highs[-4]:.2f})，空头压力明显",
                "score_adj": -0.2,
                "type": "gap_down"
            })

    if len(closes) >= 30:
        highs_30 = highs[-30:]
        if max(highs_30[:-5]) >= max(highs_30[-5:]) * 1.01:
            prev_high = max(highs_30[:-5])
            if closes[-1] > prev_high:
                patterns.append({
                    "name": "突破前高",
                    "desc": f"突破前期高点{prev_high:.2f}，打开上行空间",
                    "score_adj": 0.25,
                    "type": "breakout_high"
                })

    return patterns

def detect_kdj_divergence(close, k, d, j):
    result = {"type": "none", "desc": "", "score_adj": 0.0}
    n = min(30, len(close))
    if n < 15:
        return result

    recent_close = close.iloc[-n:].values
    recent_j = j.iloc[-n:].values

    price_highs_idx = []
    price_lows_idx = []
    for i in range(2, n - 2):
        if recent_close[i] >= recent_close[i-1] and recent_close[i] >= recent_close[i+1]:
            price_highs_idx.append(i)
        if recent_close[i] <= recent_close[i-1] and recent_close[i] <= recent_close[i+1]:
            price_lows_idx.append(i)

    if len(price_highs_idx) >= 2:
        h1, h2 = price_highs_idx[-2], price_highs_idx[-1]
        if recent_close[h2] > recent_close[h1] and recent_j[h2] < recent_j[h1]:
            result["type"] = "top_divergence"
            result["desc"] = f"KDJ顶背离：价格创新高({recent_close[h2]:.2f}>{recent_close[h1]:.2f})但J线未创新高({recent_j[h2]:.1f}<{recent_j[h1]:.1f})，上涨动能衰竭"
            result["score_adj"] = -0.3
            return result

    if len(price_lows_idx) >= 2:
        l1, l2 = price_lows_idx[-2], price_lows_idx[-1]
        if recent_close[l2] < recent_close[l1] and recent_j[l2] > recent_j[l1]:
            result["type"] = "bottom_divergence"
            result["desc"] = f"KDJ底背离：价格创新低({recent_close[l2]:.2f}<{recent_close[l1]:.2f})但J线未创新低({recent_j[l2]:.1f}>{recent_j[l1]:.1f})，下跌动能衰竭"
            result["score_adj"] = 0.3
            return result

    return result

def find_support_resistance(close, high, low):
    levels = {"support": [], "resistance": []}
    n = min(120, len(close))
    if n < 20:
        return levels

    recent_high = high.iloc[-n:].values
    recent_low = low.iloc[-n:].values
    recent_close = close.iloc[-n:].values
    current = recent_close[-1]

    price_levels = set()
    for i in range(1, n - 1):
        if recent_high[i] >= recent_high[i-1] and recent_high[i] >= recent_high[i+1]:
            price_levels.add(round(recent_high[i], 2))
        if recent_low[i] <= recent_low[i-1] and recent_low[i] <= recent_low[i+1]:
            price_levels.add(round(recent_low[i], 2))

    rounded_levels = set()
    for p in recent_close[-60:]:
        for mult in [1, 5, 10, 50, 100]:
            base = round(p / mult) * mult
            if abs(p - base) / p < 0.02:
                rounded_levels.add(round(base, 2))

    all_levels = sorted(price_levels | rounded_levels)

    for lvl in all_levels:
        if lvl < current * 0.95:
            continue
        if lvl > current * 1.15:
            continue
        if lvl < current:
            levels["support"].append(lvl)
        elif lvl > current:
            levels["resistance"].append(lvl)

    levels["support"] = sorted(levels["support"], reverse=True)[:3]
    levels["resistance"] = sorted(levels["resistance"])[:3]

    return levels

def analyze_trend(close, ema_dict):
    ema5 = ema_dict.get(5)
    ema10 = ema_dict.get(10)
    ema20 = ema_dict.get(20)
    ema55 = ema_dict.get(55)
    ema144 = ema_dict.get(144)
    ema200 = ema_dict.get(200)
    current = close.iloc[-1]

    v5 = ema5.iloc[-1] if ema5 is not None else current
    v10 = ema10.iloc[-1] if ema10 is not None else current
    v20 = ema20.iloc[-1] if ema20 is not None else current
    v55 = ema55.iloc[-1] if ema55 is not None else current
    v144 = ema144.iloc[-1] if ema144 is not None else None
    v200 = ema200.iloc[-1] if ema200 is not None else None

    short_bull = (v5 > v10 > v20)
    mid_bull = v20 > v55
    long_bull = v55 > v200 if v200 is not None else mid_bull
    above_all = current > v5 and current > v10 and current > v20

    short_bear = (v5 < v10 < v20)
    mid_bear = v20 < v55

    if short_bull and mid_bull and above_all:
        if long_bull:
            desc = f"标准多头排列延续；均线系统EMA5({v5:.2f})/EMA10({v10:.2f})/EMA20({v20:.2f})/EMA55({v55:.2f})"
            if v144:
                desc += f"/EMA144({v144:.2f})"
            if v200:
                desc += f"/EMA200({v200:.2f})"
            desc += "呈扇形发散，股价沿短期均线上行，属于典型右侧强势上升通道。"
            return "strong_bull", desc
        else:
            desc = f"右侧多头排列初步形成；短期均线EMA5({v5:.2f})/EMA10({v10:.2f})/EMA20({v20:.2f})已呈多头排列"
            if v200:
                desc += f"，但EMA200({v200:.2f})尚未走好"
            desc += "。"
            return "bull", desc
    elif short_bull and above_all:
        desc = f"短期均线金叉向上；股价({current:.2f})站上EMA5({v5:.2f})/EMA10({v10:.2f})/EMA20({v20:.2f})，但均线系统发散度不足，趋势延续性待确认。"
        return "weak_bull", desc
    elif short_bear and mid_bear:
        if current < v20 and current < v55:
            desc = f"标准空头排列；均线系统EMA5({v5:.2f})/EMA10({v10:.2f})/EMA20({v20:.2f})/EMA55({v55:.2f})"
            if v200:
                desc += f"/EMA200({v200:.2f})"
            desc += "呈空头向下发散，股价运行于所有短期及中长期均线下方，趋势重心持续下移。"
            return "strong_bear", desc
        else:
            desc = f"空头排列初期；短期均线EMA5({v5:.2f})/EMA10({v10:.2f})已拐头向下，EMA20({v20:.2f})走平或下弯，趋势转弱信号明显。"
            return "bear", desc
    else:
        desc = f"均线系统纠缠震荡；EMA5({v5:.2f})/EMA10({v10:.2f})/EMA20({v20:.2f})"
        if v55:
            desc += f"/EMA55({v55:.2f})"
        desc += "短期趋势不明朗，股价在关键均线附近反复整理，方向选择阶段。"
        return "neutral", desc

def analyze_macd_state(dif, dea, macd_hist):
    dif_val = dif.iloc[-1]
    dea_val = dea.iloc[-1]
    hist_val = macd_hist.iloc[-1]
    prev_hist = macd_hist.iloc[-2] if len(macd_hist) > 1 else 0

    golden_cross = False
    if len(dif) >= 3:
        if dif.iloc[-2] <= dea.iloc[-2] and dif.iloc[-1] > dea.iloc[-1]:
            golden_cross = True

    second_golden = False
    if len(dif) >= 30:
        cross_count = 0
        for i in range(1, 30):
            if dif.iloc[-(i+1)] <= dea.iloc[-(i+1)] and dif.iloc[-i] > dea.iloc[-i]:
                cross_count += 1
                if cross_count >= 2:
                    second_golden = True
                    break

    is_golden = dif_val > dea_val
    above_zero = dif_val > 0 and dea_val > 0
    dif_high = dif_val > 0.5 * max(dif.iloc[-60:].abs()) if len(dif) >= 60 else False

    if above_zero and is_golden:
        if second_golden:
            return "second_golden_above", "零轴上方二次金叉；DIF与DEA在强势区间再次形成金叉，多头动能二次启动，属于极强右侧信号。"
        if hist_val > prev_hist:
            return "strong_bull", "DIF与DEA在零轴上方运行，红柱动能持续放大，处于强势多头区间，多头动能充沛。"
        else:
            return "bull", "零轴上方金叉状态；红柱虽略有缩短但金叉状态稳固，动能处于高位整理期。"
    elif above_zero and not is_golden:
        return "weak_bull", "零轴上方运行但快慢线收敛；红柱萎缩暗示短期调整动能增强，关注是否形成高位死叉。"
    elif dif_val > 0 and is_golden:
        if dif_high:
            return "high_golden", "高位金叉；DIF处于较高位置形成金叉，需警惕高位追涨风险。"
        return "trans_bull", "MACD金叉向上发散，正向零轴靠拢，短期多头动能正在修复。"
    elif golden_cross and dif_val < 0:
        if dif_val > dif.iloc[-60:].mean() if len(dif) >= 60 else True:
            return "low_golden", "低位金叉；DIF在零轴下方低位形成金叉，空头动能减弱，关注能否带动DIF上穿零轴。"
        return "weak_bear", "零轴下方金叉但位置偏低，反弹力度有限，需等待进一步确认。"
    elif dif_val < 0 and dea_val < 0:
        if dif_val < dea_val:
            return "strong_bear", "零轴下方死叉运行；绿色动能柱持续扩散，下行动能占主导，空头趋势明确。"
        else:
            return "weak_bear", "零轴下方低位金叉向上，红柱小幅增长，显示空头动能减弱，处于指标修复期。"
    else:
        return "neutral_macd", "MACD在零轴附近震荡，多空方向不明。"

def analyze_kdj_state(k, d, j, kdj_divergence=None):
    k_val = k.iloc[-1]
    d_val = d.iloc[-1]
    j_val = j.iloc[-1]
    prev_k = k.iloc[-2] if len(k) > 1 else k_val
    prev_d = d.iloc[-2] if len(d) > 1 else d_val

    div_suffix = ""
    if kdj_divergence and kdj_divergence["type"] != "none":
        div_suffix = "；" + kdj_divergence["desc"]

    if j_val > 80:
        if k_val > d_val:
            desc = f"KDJ指标在80上方超买区钝化（J={j_val:.1f}），显示短线动能极强，但也暗示短线乖离率偏高，存在技术性回踩需求。"
            return "overbought_bull", desc + div_suffix
        else:
            desc = f"KDJ在高位出现死叉迹象（J={j_val:.1f}），指标由超买区掉头向下，短期向下修正压力增大。"
            return "overbought_turn", desc + div_suffix
    elif j_val < 20:
        if k_val > prev_k:
            desc = f"J线从超卖区回升（J={j_val:.1f}），存在超跌反抽动能；需等待金叉确认后才有参考价值。"
            return "oversold_bounce", desc + div_suffix
        else:
            desc = f"KDJ处于20以下低位钝化区（J={j_val:.1f}），未见有效金叉，超跌反抽动力不足。"
            return "oversold_bear", desc + div_suffix
    else:
        if k_val > d_val and prev_k <= prev_d:
            desc = f"KDJ金叉向上（K={k_val:.1f}/D={d_val:.1f}/J={j_val:.1f}），短期具备修复动能，关注能否突破80超买区。"
            return "golden_cross", desc + div_suffix
        elif k_val < d_val and prev_k >= prev_d:
            desc = f"KDJ高位死叉确认（K={k_val:.1f}/D={d_val:.1f}/J={j_val:.1f}），短期向下修正压力增大。"
            return "death_cross", desc + div_suffix
        else:
            desc = f"KDJ在中轨区域震荡（K={k_val:.1f}/D={d_val:.1f}/J={j_val:.1f}），方向不明确。"
            return "neutral_kdj", desc + div_suffix

def compute_score(trend_type, macd_type, kdj_type, current, ema_dict, close,
                  vol_result=None, patterns=None, kdj_divergence=None):
    score = 3.0

    if trend_type == "strong_bull":
        score += 1.5
    elif trend_type == "bull":
        score += 1.0
    elif trend_type == "weak_bull":
        score += 0.5
    elif trend_type == "strong_bear":
        score -= 1.5
    elif trend_type == "bear":
        score -= 1.0
    elif trend_type == "neutral":
        score -= 0.2

    if macd_type == "second_golden_above":
        score += 1.0
    elif macd_type in ("strong_bull",):
        score += 0.8
    elif macd_type in ("bull", "trans_bull"):
        score += 0.5
    elif macd_type in ("weak_bull",):
        score += 0.2
    elif macd_type == "high_golden":
        score += 0.3
    elif macd_type == "low_golden":
        score += 0.3
    elif macd_type in ("strong_bear",):
        score -= 0.8
    elif macd_type in ("weak_bear",):
        score -= 0.3

    if kdj_type in ("overbought_bull",):
        score += 0.3
    elif kdj_type in ("oversold_bounce", "golden_cross"):
        score += 0.2
    elif kdj_type in ("overbought_turn", "death_cross"):
        score -= 0.3
    elif kdj_type in ("oversold_bear",):
        score -= 0.3

    if vol_result:
        score += vol_result.get("score_adj", 0.0)

    if patterns:
        for p in patterns:
            score += p.get("score_adj", 0.0)

    if kdj_divergence and kdj_divergence["type"] != "none":
        score += kdj_divergence.get("score_adj", 0.0)

    ema20 = ema_dict.get(20)
    if ema20 is not None:
        dist_pct = (current - ema20.iloc[-1]) / ema20.iloc[-1] * 100
        if dist_pct > 5:
            score -= 0.2
        elif dist_pct < -5:
            score -= 0.2

    if len(close) >= 20:
        vol = close.pct_change().iloc[-20:].std()
        if vol > 0.04:
            score -= 0.1

    return round(min(max(score, 1), 5) * 2) / 2

def determine_action(score, trend_type, macd_type, kdj_type, vol_result=None, patterns=None):
    has_bullish_pattern = patterns and any(p.get("score_adj", 0) > 0.2 for p in patterns)
    has_bearish_pattern = patterns and any(p.get("score_adj", 0) < -0.2 for p in patterns)
    vol_healthy = vol_result and vol_result.get("score_adj", 0) > 0.1

    if score >= 4.5:
        return "多头"
    elif score >= 4.0:
        if trend_type in ("strong_bull", "bull"):
            return "多头"
        elif has_bullish_pattern:
            return "多头"
        else:
            return "多头/观察回踩"
    elif score >= 3.5:
        if trend_type in ("strong_bull", "bull", "weak_bull"):
            if vol_healthy:
                return "多头（回踩低吸或突破追领）"
            return "多头观察"
        else:
            return "观察"
    elif score >= 3.0:
        if trend_type in ("bull", "weak_bull"):
            if vol_healthy:
                return "观察/轻仓试探"
            return "观察中"
        elif trend_type == "neutral":
            if has_bullish_pattern:
                return "观察/轻仓试探"
            return "观察中"
        else:
            if macd_type in ("low_golden", "weak_bear") and kdj_type in ("oversold_bounce", "golden_cross"):
                return "观察/中性"
            return "不交易"
    elif score >= 2.0:
        if has_bearish_pattern:
            return "不交易"
        if trend_type == "neutral" and macd_type in ("weak_bear", "low_golden"):
            return "不交易/观察"
        return "不交易"
    else:
        if trend_type in ("strong_bear", "bear"):
            return "不交易/空头观察"
        return "不交易"

def generate_reason(trend_type, trend_desc, macd_type, macd_desc, kdj_type, kdj_desc,
                    score, action, vol_result=None, patterns=None, kdj_divergence=None,
                    support_resistance=None):
    reasons = []

    if trend_type in ("strong_bull", "bull"):
        reasons.append("趋势结构完好，均线系统多头支撑明确")
        if macd_type in ("strong_bull", "second_golden_above", "bull"):
            reasons.append("MACD动能延续性强，多头占据主导")
        if vol_result and vol_result["type"] in ("volume_breakout", "volume_surge_up", "volume_healthy_up"):
            reasons.append(vol_result["desc"])
        else:
            reasons.append("量价配合显示趋势健康，属于右侧确认标的")
        if kdj_type == "overbought_bull":
            reasons.append("KDJ超买钝化在强趋势中属于正常现象，顺势操作风险收益比合理")
    elif trend_type == "weak_bull":
        reasons.append("短期趋势转强，MACD与均线系统共振向上，具备交易机会")
        if vol_result and vol_result["type"] in ("volume_breakout", "volume_surge_up", "volume_healthy_up"):
            reasons.append(vol_result["desc"])
        reasons.append("但上方长期均线压力仍存，需严格遵循不破位不离场原则")
    elif trend_type == "neutral":
        reasons.append("均线系统纠缠，趋势方向不明确，当前赔率一般")
        if vol_result and vol_result["type"] != "normal":
            reasons.append(vol_result["desc"])
        reasons.append("需等待方向选择后的右侧信号确认再行参与")
    elif trend_type in ("bear", "strong_bear"):
        reasons.append("趋势结构偏空，均线系统空头压制明显")
        if macd_type in ("strong_bear", "weak_bear"):
            reasons.append("MACD零轴下运行，动能向下延续")
        reasons.append("当前赔率较低，缺乏右侧确认信号，盲目入场属于摸底行为")
        if kdj_type == "oversold_bear":
            reasons.append("KDJ低位钝化，超卖不可作为买入依据")

    if kdj_divergence and kdj_divergence["type"] != "none":
        reasons.append(kdj_divergence["desc"])

    if patterns:
        for p in patterns:
            reasons.append(f"形态识别：{p['desc']}")

    if support_resistance:
        if support_resistance["support"]:
            s = support_resistance["support"]
            reasons.append(f"关键支撑位：{', '.join(f'{x:.2f}' for x in s)}")
        if support_resistance["resistance"]:
            r = support_resistance["resistance"]
            reasons.append(f"关键阻力位：{', '.join(f'{x:.2f}' for x in r)}")

    return "；".join(reasons) + "。"

def get_price_levels(current, ema_dict, close, action, trend_type, support_resistance=None):
    ema5 = ema_dict.get(5)
    ema10 = ema_dict.get(10)
    ema20 = ema_dict.get(20)
    ema55 = ema_dict.get(55)

    s_levels = support_resistance or {"support": [], "resistance": []}

    if trend_type in ("strong_bull", "bull", "weak_bull"):
        add_candidates = []
        if ema10 is not None:
            add_candidates.append(ema10.iloc[-1])
        if ema20 is not None:
            add_candidates.append(ema20.iloc[-1])
        if s_levels["support"]:
            add_candidates.extend(s_levels["support"][:2])
        add_candidates = [p for p in add_candidates if p < current]
        if add_candidates:
            add_candidates = sorted(set(add_candidates), reverse=True)[:2]
            if len(add_candidates) >= 2:
                add_price = f"{add_candidates[1]:.2f} - {add_candidates[0]:.2f}"
            else:
                add_price = f"{add_candidates[0]:.2f}"
        else:
            add_price = f"{(current * 0.97):.2f}"

        reduce_candidates = []
        if s_levels["resistance"]:
            reduce_candidates.extend(s_levels["resistance"][:1])
        reduce_candidates.append(current * 1.05)
        reduce_candidates.append(current + (current * 0.05))
        reduce_price = f"{reduce_candidates[0]:.2f}"
    elif trend_type == "neutral":
        support_p = s_levels["support"][0] if s_levels["support"] else current * 0.96
        resistance_p = s_levels["resistance"][0] if s_levels["resistance"] else current * 1.03
        add_price = f"{(support_p * 0.99):.2f} - {(support_p * 1.01):.2f}"
        reduce_price = f"{resistance_p:.2f}"
    else:
        resistance_p = s_levels["resistance"][0] if s_levels["resistance"] else (ema10.iloc[-1] if ema10 is not None else current * 1.03)
        add_price = f"{resistance_p:.2f}"
        support_p = s_levels["support"][0] if s_levels["support"] else current * 0.95
        reduce_price = f"{support_p:.2f}"

    if action in ("不交易", "不交易/空头观察", "不交易/观察"):
        if s_levels["resistance"]:
            add_price = f"{s_levels['resistance'][0]:.2f}"
        else:
            add_price = f"{(current * 1.02):.2f}"
        if s_levels["support"]:
            reduce_price = f"{s_levels['support'][-1]:.2f}"
        else:
            reduce_price = f"{(current * 0.97):.2f}"

    return add_price, reduce_price

def format_market_cap(market_cap):
    if market_cap is None or np.isnan(market_cap):
        return "N/A"
    if market_cap >= 1e12:
        return f"{market_cap / 1e12:.3f}万亿美元"
    elif market_cap >= 1e8:
        return f"{market_cap / 1e8:.1f}亿美元"
    else:
        return f"{market_cap / 1e4:.1f}万"

def generate_html_report(results, output_path):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    date_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    actions_set = sorted(set(r['action'] for r in results))
    scores_set = sorted(set(str(r['score']) for r in results), key=lambda x: float(x))

    cards_html = ""
    for r in results:
        name_escaped = html.escape(r['name'])
        code_escaped = html.escape(r['code'])
        sector_escaped = html.escape(r.get('sector', '未知'))
        market_escaped = html.escape(r.get('market', '美股'))

        change_class = "positive" if r.get('change_pct', 0) >= 0 else "negative"
        change_sign = "+" if r.get('change_pct', 0) >= 0 else ""
        change_str = f"{change_sign}{r.get('change_pct', 0):.2f}%"

        action_class = "long" if "多头" in r['action'] else ("short" if "空头" in r['action'] else "hold")

        trend_escaped = html.escape(r['trend_desc'])
        macd_escaped = html.escape(r['macd_desc'])
        kdj_escaped = html.escape(r['kdj_desc'])
        reason_escaped = html.escape(r['reason'])

        cards_html += f'''
            <div class="card" data-score="{r['score']}" data-action="{html.escape(r['action'])}" data-market="{market_escaped}" data-name="{name_escaped.lower()}" data-code="{code_escaped.lower()}">
                <div class="card-header">
                    <div class="card-title">
                        <h3>{name_escaped}</h3>
                        <div class="stock-code">{code_escaped}</div>
                    </div>
                    <div class="score-badge">{r['score']}</div>
                </div>

                <div class="card-info">
                    <div class="info-item">
                        <div class="info-label">交易动作</div>
                        <div class="info-value"><span class="action-badge {action_class}">{html.escape(r['action'])}</span></div>
                    </div>
                    <div class="info-item">
                        <div class="info-label">所属板块</div>
                        <div class="info-value">{sector_escaped}</div>
                    </div>
                    <div class="info-item">
                        <div class="info-label">当前价格</div>
                        <div class="info-value">{r.get('price', 'N/A')}</div>
                    </div>
                    <div class="info-item">
                        <div class="info-label">涨跌幅</div>
                        <div class="info-value"><span class="info-value {change_class}">{change_str}</span></div>
                    </div>
                    <div class="info-item">
                        <div class="info-label">市值</div>
                        <div class="info-value">{r.get('market_cap_str', 'N/A')}</div>
                    </div>
                    <div class="info-item">
                        <div class="info-label">市场</div>
                        <div class="info-value">{market_escaped}</div>
                    </div>
                    <div class="info-item">
                        <div class="info-label">加仓价格</div>
                        <div class="info-value">{r.get('add_price', 'N/A')}</div>
                    </div>
                    <div class="info-item">
                        <div class="info-label">减仓价格</div>
                        <div class="info-value">{r.get('reduce_price', 'N/A')}</div>
                    </div>
                </div>

                <div class="card-section">
                    <div class="card-section-title">趋势结构</div>
                    <div class="card-section-content">{trend_escaped}</div>
                </div>

                <div class="card-section">
                    <div class="card-section-title">MACD状态</div>
                    <div class="card-section-content">{macd_escaped}</div>
                </div>

                <div class="card-section">
                    <div class="card-section-title">KDJ状态</div>
                    <div class="card-section-content">{kdj_escaped}</div>
                </div>

                <div class="card-section">
                    <div class="card-section-title">分析原因</div>
                    <div class="card-section-content">{reason_escaped}</div>
                </div>
            </div>'''

    score_checkboxes = ""
    for s in scores_set:
        score_checkboxes += f'<label class="filter-checkbox"><input type="checkbox" value="{s}" checked><span>{s}</span></label>'

    action_checkboxes = ""
    for a in actions_set:
        action_checkboxes += f'<label class="filter-checkbox"><input type="checkbox" value="{html.escape(a)}" checked><span>{html.escape(a)}</span></label>'

    html_content = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>股票分析结果 - analysis_results_{date_str}</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI',
                'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei',
                sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            min-height: 100vh;
        }}

        .container {{
            max-width: 1600px;
            margin: 0 auto;
        }}

        .header {{
            background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
            border-radius: 16px;
            padding: 35px 40px;
            margin-bottom: 25px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.8);
        }}

        .header h1 {{
            color: #1a1a1a;
            font-size: 32px;
            margin-bottom: 12px;
            font-weight: 700;
            letter-spacing: -0.5px;
        }}

        .header-info {{
            color: #6c757d;
            font-size: 15px;
            line-height: 1.8;
        }}

        .controls {{
            background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
            border-radius: 16px;
            padding: 25px 30px;
            margin-bottom: 25px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.8);
            display: flex;
            flex-wrap: wrap;
            gap: 25px;
            align-items: flex-start;
        }}

        .control-group {{
            display: flex;
            flex-direction: column;
            gap: 10px;
            min-width: 200px;
        }}

        .control-group label {{
            font-weight: 700;
            color: #2d3748;
            font-size: 14px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}

        .filter-multi-select {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            padding: 12px;
            border: 2px solid #e2e8f0;
            border-radius: 12px;
            background: #ffffff;
            min-width: 200px;
            max-width: 450px;
            transition: border-color 0.3s;
        }}

        .filter-multi-select:hover {{
            border-color: #667eea;
        }}

        .filter-checkbox {{
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 8px 14px;
            background: #f7fafc;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.3s ease;
            border: 1px solid transparent;
        }}

        .filter-checkbox:hover {{
            background: #edf2f7;
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        }}

        .filter-checkbox input[type="checkbox"] {{
            cursor: pointer;
            width: 18px;
            height: 18px;
            accent-color: #667eea;
        }}

        .filter-checkbox input[type="checkbox"]:checked + span {{
            font-weight: 700;
            color: #667eea;
        }}

        .filter-checkbox:has(input:checked) {{
            background: #e6f2ff;
            border-color: #667eea;
        }}

        .sort-select {{
            padding: 12px 18px;
            border: 2px solid #e2e8f0;
            border-radius: 12px;
            font-size: 14px;
            cursor: pointer;
            background: #ffffff;
            color: #2d3748;
            font-weight: 500;
            transition: all 0.3s;
            min-width: 180px;
        }}

        .sort-select:hover {{
            border-color: #667eea;
            box-shadow: 0 4px 8px rgba(102, 126, 234, 0.15);
        }}

        .sort-select:focus {{
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }}

        .stats {{
            display: flex;
            gap: 15px;
            margin-left: auto;
            align-items: center;
        }}

        .stat-button {{
            padding: 12px 24px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 12px;
            font-weight: 700;
            font-size: 15px;
            cursor: default;
            box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
            letter-spacing: 0.3px;
        }}

        .cards-container {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(380px, 1fr));
            gap: 25px;
        }}

        @media (max-width: 1400px) {{
            .cards-container {{
                grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
            }}
        }}

        @media (max-width: 900px) {{
            .cards-container {{
                grid-template-columns: 1fr;
            }}
        }}

        .card {{
            background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
            border-radius: 16px;
            padding: 25px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            display: block;
            border: 1px solid rgba(255, 255, 255, 0.8);
            position: relative;
            overflow: hidden;
        }}

        .card::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            transform: scaleX(0);
            transition: transform 0.4s;
        }}

        .card:hover::before {{
            transform: scaleX(1);
        }}

        .card.hidden {{
            display: none;
        }}

        .card:hover {{
            transform: translateY(-8px) scale(1.02);
            box-shadow: 0 16px 40px rgba(0, 0, 0, 0.2);
        }}

        .card-header {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            margin-bottom: 20px;
            padding-bottom: 20px;
            border-bottom: 2px solid #e2e8f0;
        }}

        .card-title {{
            flex: 1;
        }}

        .card-title h3 {{
            color: #1a1a1a;
            font-size: 20px;
            margin-bottom: 8px;
            font-weight: 700;
            letter-spacing: -0.3px;
        }}

        .card-title .stock-code {{
            color: #6c757d;
            font-size: 14px;
            font-weight: 500;
            background: #f7fafc;
            padding: 4px 10px;
            border-radius: 6px;
            display: inline-block;
        }}

        .score-badge {{
            width: 60px;
            height: 60px;
            background: linear-gradient(135deg, #f6d365 0%, #fda085 100%);
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 28px;
            font-weight: 800;
            color: white;
            flex-shrink: 0;
            box-shadow: 0 4px 12px rgba(246, 211, 101, 0.4);
        }}

        .card-info {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 15px;
            margin-bottom: 20px;
        }}

        .info-item {{
            display: flex;
            flex-direction: column;
            padding: 12px;
            background: #f7fafc;
            border-radius: 10px;
            transition: all 0.3s;
        }}

        .info-item:hover {{
            background: #edf2f7;
            transform: translateY(-2px);
        }}

        .info-label {{
            font-size: 11px;
            color: #718096;
            margin-bottom: 6px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}

        .info-value {{
            font-size: 15px;
            color: #2d3748;
            font-weight: 600;
        }}

        .info-value.positive {{
            color: #10b981;
            font-weight: 700;
        }}

        .info-value.negative {{
            color: #ef4444;
            font-weight: 700;
        }}

        .action-badge {{
            display: inline-block;
            padding: 6px 14px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.3px;
        }}

        .action-badge.long {{
            background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%);
            color: #1e40af;
            box-shadow: 0 2px 8px rgba(30, 64, 175, 0.2);
        }}

        .action-badge.short {{
            background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
            color: #991b1b;
            box-shadow: 0 2px 8px rgba(153, 27, 27, 0.2);
        }}

        .action-badge.hold {{
            background: linear-gradient(135deg, #f3f4f6 0%, #e5e7eb 100%);
            color: #4b5563;
            box-shadow: 0 2px 8px rgba(75, 85, 99, 0.2);
        }}

        .card-section {{
            margin-top: 18px;
            padding-top: 18px;
            border-top: 1px solid #e2e8f0;
        }}

        .card-section-title {{
            font-size: 13px;
            font-weight: 700;
            color: #2d3748;
            margin-bottom: 10px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}

        .card-section-content {{
            font-size: 14px;
            color: #4a5568;
            line-height: 1.7;
            background: #f7fafc;
            padding: 12px;
            border-radius: 8px;
        }}

        .no-results {{
            text-align: center;
            padding: 80px 20px;
            color: #718096;
            font-size: 18px;
            background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
            border-radius: 16px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
            font-weight: 500;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>analysis_results_{date_str}</h1>
            <div class="header-info">
                <div>生成时间: {now}</div>
            </div>
        </div>

        <div class="controls">
            <div class="control-group">
                <label>排序方式</label>
                <select class="sort-select" id="sortSelect">
                    <option value="score-desc">评分(高到低)</option>
                    <option value="score-asc">评分(低到高)</option>
                    <option value="name-asc">股票名称(A-Z)</option>
                    <option value="name-desc">股票名称(Z-A)</option>
                    <option value="price-desc">当前股价(高到低)</option>
                    <option value="price-asc">当前股价(低到高)</option>
                </select>
            </div>

            <div class="control-group">
                <label>评分筛选</label>
                <div class="filter-multi-select" id="scoreFilter">
                    {score_checkboxes}
                </div>
            </div>

            <div class="control-group">
                <label>交易动作筛选</label>
                <div class="filter-multi-select" id="actionFilter">
                    {action_checkboxes}
                </div>
            </div>

            <div class="control-group">
                <label>市场筛选</label>
                <div class="filter-multi-select" id="marketFilter">
                    <label class="filter-checkbox"><input type="checkbox" value="美股" checked><span>美股</span></label>
                </div>
            </div>

            <div class="stats">
                <div class="stat-button">总计: <span id="totalCount">{len(results)}</span></div>
                <div class="stat-button">显示: <span id="displayCount">{len(results)}</span></div>
            </div>
        </div>

        <div class="cards-container" id="cardsContainer">
            {cards_html}
        </div>

        <div class="no-results" id="noResults" style="display: none;">
            没有找到匹配的结果
        </div>
    </div>

    <script>
        const cards = Array.from(document.querySelectorAll('.card'));
        const totalCount = {len(results)};
        document.getElementById('totalCount').textContent = totalCount;

        function filterAndSort() {{
            const selectedScores = Array.from(
                document.querySelectorAll('#scoreFilter input:checked')
            ).map(cb => cb.value);
            const selectedActions = Array.from(
                document.querySelectorAll('#actionFilter input:checked')
            ).map(cb => cb.value);
            const selectedMarkets = Array.from(
                document.querySelectorAll('#marketFilter input:checked')
            ).map(cb => cb.value);
            const sortBy = document.getElementById('sortSelect').value;

            let visibleCards = cards.filter(card => {{
                const score = card.getAttribute('data-score') || '';
                const action = card.getAttribute('data-action') || '';
                const market = card.getAttribute('data-market') || '';

                const matchScore = selectedScores.length === 0 ||
                    selectedScores.includes(score);
                const matchAction = selectedActions.length === 0 ||
                    selectedActions.includes(action);
                const matchMarket = selectedMarkets.length === 0 ||
                    selectedMarkets.includes(market);

                return matchScore && matchAction && matchMarket;
            }});

            visibleCards.sort((a, b) => {{
                switch(sortBy) {{
                    case 'score-desc': {{
                        const scoreA = parseFloat(a.getAttribute('data-score') || 0);
                        const scoreB = parseFloat(b.getAttribute('data-score') || 0);
                        return scoreB - scoreA;
                    }}
                    case 'score-asc': {{
                        const scoreA = parseFloat(a.getAttribute('data-score') || 0);
                        const scoreB = parseFloat(b.getAttribute('data-score') || 0);
                        return scoreA - scoreB;
                    }}
                    case 'name-asc': {{
                        const nameA = a.getAttribute('data-name') || '';
                        const nameB = b.getAttribute('data-name') || '';
                        return nameA.localeCompare(nameB, 'zh-CN');
                    }}
                    case 'name-desc': {{
                        const nameA = a.getAttribute('data-name') || '';
                        const nameB = b.getAttribute('data-name') || '';
                        return nameB.localeCompare(nameA, 'zh-CN');
                    }}
                    case 'price-desc': {{
                        const priceA = parseFloat(
                            a.querySelector('.info-item:nth-child(3) .info-value')
                                .textContent.replace(/,/g, '') || 0
                        );
                        const priceB = parseFloat(
                            b.querySelector('.info-item:nth-child(3) .info-value')
                                .textContent.replace(/,/g, '') || 0
                        );
                        return priceB - priceA;
                    }}
                    case 'price-asc': {{
                        const priceA = parseFloat(
                            a.querySelector('.info-item:nth-child(3) .info-value')
                                .textContent.replace(/,/g, '') || 0
                        );
                        const priceB = parseFloat(
                            b.querySelector('.info-item:nth-child(3) .info-value')
                                .textContent.replace(/,/g, '') || 0
                        );
                        return priceA - priceB;
                    }}
                    default:
                        return 0;
                }}
            }});

            cards.forEach(card => {{
                card.classList.add('hidden');
            }});

            const container = document.getElementById('cardsContainer');
            const noResults = document.getElementById('noResults');

            if (visibleCards.length === 0) {{
                noResults.style.display = 'block';
            }} else {{
                noResults.style.display = 'none';
                visibleCards.forEach(card => {{
                    card.classList.remove('hidden');
                    container.appendChild(card);
                }});
            }}

            document.getElementById('displayCount').textContent = visibleCards.length;
        }}

        document.getElementById('sortSelect').addEventListener('change', filterAndSort);
        document.querySelectorAll(
            '#scoreFilter input, #actionFilter input, #marketFilter input'
        ).forEach(cb => {{
            cb.addEventListener('change', filterAndSort);
        }});

        document.getElementById('displayCount').textContent = totalCount;
    </script>
</body>
</html>'''

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    print(f"报告已生成: {output_path}")

def main():
    stock_list = list(set(STOCK_LIST))
    print(f"共需分析 {len(stock_list)} 只股票...")

    results = []
    failed = []

    for i, symbol in enumerate(stock_list):
        try:
            print(f"[{i+1}/{len(stock_list)}] 正在分析 {symbol}...", end=" ", flush=True)
            ticker = yf.Ticker(symbol)

            hist = ticker.history(period="1y", interval="1d")
            if hist.empty or len(hist) < 60:
                print("数据不足，跳过")
                failed.append(symbol)
                continue

            close = hist['Close']
            high = hist['High']
            low = hist['Low']
            volume = hist['Volume'] if 'Volume' in hist.columns else None
            current = close.iloc[-1]

            info = ticker.info or {}
            name = info.get('longName') or info.get('shortName') or symbol
            sector = info.get('sector', '未知')
            industry = info.get('industry', '')
            market_cap = info.get('marketCap', None)

            prev_close = close.iloc[-2] if len(close) > 1 else current
            change_pct = ((current - prev_close) / prev_close) * 100

            ema_periods = [5, 10, 20, 55, 144, 200]
            ema_dict = {}
            for p in ema_periods:
                if len(close) >= p:
                    ema_dict[p] = compute_ema(close, p)

            dif, dea, macd_hist = compute_macd(close)
            k, d, j = compute_kdj(high, low, close)

            vol_result = analyze_volume(close, volume)

            patterns = detect_patterns(close, high, low, volume)

            kdj_divergence = detect_kdj_divergence(close, k, d, j)

            support_resistance = find_support_resistance(close, high, low)

            trend_type, trend_desc = analyze_trend(close, ema_dict)
            macd_type, macd_desc = analyze_macd_state(dif, dea, macd_hist)
            kdj_type, kdj_desc = analyze_kdj_state(k, d, j, kdj_divergence)

            score = compute_score(trend_type, macd_type, kdj_type, current, ema_dict, close,
                                  vol_result, patterns, kdj_divergence)
            action = determine_action(score, trend_type, macd_type, kdj_type, vol_result, patterns)
            reason = generate_reason(trend_type, trend_desc, macd_type, macd_desc, kdj_type, kdj_desc,
                                     score, action, vol_result, patterns, kdj_divergence, support_resistance)

            add_price, reduce_price = get_price_levels(current, ema_dict, close, action, trend_type, support_resistance)

            sector_display = f"{sector}"
            if industry:
                sector_display = f"{sector}-{industry}"

            results.append({
                'symbol': symbol,
                'name': name,
                'code': symbol,
                'sector': sector_display,
                'market': '美股',
                'price': round(current, 2),
                'change_pct': round(change_pct, 2),
                'market_cap': market_cap,
                'market_cap_str': format_market_cap(market_cap),
                'score': score,
                'action': action,
                'trend_desc': trend_desc,
                'macd_desc': macd_desc,
                'kdj_desc': kdj_desc,
                'reason': reason,
                'add_price': add_price,
                'reduce_price': reduce_price,
            })
            print(f"完成 (评分:{score}, 动作:{action})")

            if (i + 1) % 10 == 0:
                time.sleep(1)

        except Exception as e:
            print(f"失败: {e}")
            failed.append(symbol)
            continue

    print(f"\n分析完成！成功: {len(results)}, 失败: {len(failed)}")
    if failed:
        print(f"失败列表: {failed}")

    results.sort(key=lambda x: (-x['score'], x['name']))

    date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"/Users/dake/Documents/trae_projects/US_{datetime.now().strftime('%Y-%m-%d')}_量化选股报告_v2.html"
    generate_html_report(results, output_path)

if __name__ == "__main__":
    main()
