import re
import json


def extract_cards_from_html(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    cards = []
    card_pattern = re.compile(
        r'<div\s+class="card"\s+data-score="([^"]*)"\s+data-action="([^"]*)"\s+data-market="([^"]*)"\s+data-name="([^"]*)"\s+data-code="([^"]*)">(.*?)</div>\s*</div>\s*</div>\s*</div>\s*</div>\s*</div>\s*</div>',
        re.DOTALL
    )

    card_blocks = re.findall(
        r'<div\s+class="card"\s+data-score="([^"]*)"\s+data-action="([^"]*)"\s+data-market="([^"]*)"\s+data-name="([^"]*)"\s+data-code="([^"]*)">(.*?)(?=<div\s+class="card"\s+data-score=|<div\s+class="no-results")',
        content,
        re.DOTALL
    )

    for match in card_blocks:
        score, action, market, name, code, body = match
        card = {
            'data-score': html_unescape(score),
            'data-action': html_unescape(action),
            'data-market': html_unescape(market),
            'data-name': html_unescape(name),
            'data-code': html_unescape(code).upper(),
            'sections': {},
            'info': {},
        }

        h3_match = re.search(r'<h3>(.*?)</h3>', body, re.DOTALL)
        if h3_match:
            card['name'] = html_unescape(h3_match.group(1).strip())

        stock_code_match = re.search(r'<div\s+class="stock-code">(.*?)</div>', body, re.DOTALL)
        if stock_code_match:
            card['code'] = html_unescape(stock_code_match.group(1).strip())

        score_badge_match = re.search(r'<div\s+class="score-badge">(.*?)</div>', body, re.DOTALL)
        if score_badge_match:
            card['score'] = score_badge_match.group(1).strip()

        section_pattern = re.compile(
            r'<div\s+class="card-section-title">(.*?)</div>\s*<div\s+class="card-section-content">(.*?)</div>',
            re.DOTALL
        )
        for sec_match in section_pattern.finditer(body):
            sec_title = html_unescape(sec_match.group(1).strip())
            sec_content = html_unescape(sec_match.group(2).strip())
            card['sections'][sec_title] = sec_content

        info_items = re.findall(
            r'<div\s+class="info-label">(.*?)</div>\s*<div\s+class="info-value">(.*?)</div>',
            body,
            re.DOTALL
        )
        for label, value in info_items:
            clean_label = html_unescape(re.sub(r'<[^>]+>', '', label).strip())
            clean_value = html_unescape(re.sub(r'<[^>]+>', '', value).strip())
            card['info'][clean_label] = clean_value

        cards.append(card)

    return cards


def html_unescape(s):
    s = s.replace('&amp;', '&')
    s = s.replace('&lt;', '<')
    s = s.replace('&gt;', '>')
    s = s.replace('&quot;', '"')
    s = s.replace('&#39;', "'")
    return s


def extract_score_dist(cards):
    dist = {}
    for c in cards:
        s = c.get('data-score', c.get('score', ''))
        dist[s] = dist.get(s, 0) + 1
    return dist


def extract_action_dist(cards):
    dist = {}
    for c in cards:
        a = c.get('data-action', '')
        dist[a] = dist.get(a, 0) + 1
    return dist


def extract_market_dist(cards):
    dist = {}
    for c in cards:
        m = c.get('data-market', '')
        dist[m] = dist.get(m, 0) + 1
    return dist


def analyze_text_patterns(cards, section_key):
    patterns = {}
    for c in cards:
        text = c.get('sections', {}).get(section_key, '')
        keywords = ['多头排列', '空头排列', '均线发散', '扇形发散', '右侧', '左侧',
                     '零轴上方', '零轴下方', '金叉', '死叉', '超买', '超卖', '钝化',
                     '背离', '顶背离', '底背离', '放量', '缩量', '突破', '破位',
                     '回踩', '反弹', '反抽', '阻力', '支撑', 'EMA', 'MACD', 'KDJ',
                     '量价', '赔率', '胜率', '止损', '主升浪', 'W底', 'V型', '双底',
                     '头肩', '颈线', '乖离率', '动能', '红柱', '绿柱', '水上金叉',
                     'DIFF', 'DIF', 'DEA', '发散', '收敛', '上升通道', '下降趋势',
                     '震荡', '盘整', '反转', '反转确认', '底部', '顶部', '筹码',
                     '主力', '成交量', '换手', '趋势线', '缺口', '跳空', '涨停',
                     '跌停', '新高', '新低', '历史高点', '关键阻力', '关键支撑',
                     'EMA5', 'EMA10', 'EMA20', 'EMA55', 'EMA144', 'EMA200',
                     '120日', '200日', '60日', '均线', '多头', '空头', '高位',
                     '低位', '中轨', '上轨', '下轨', '安全垫', '二次金叉',
                     '二次粘合', '高位金叉', '低位金叉']
        for p in keywords:
            if p in text:
                patterns[p] = patterns.get(p, 0) + 1
    return {k: v for k, v in sorted(patterns.items(), key=lambda x: -x[1]) if v > 0}


def analyze_scoring_rules(cards):
    score_trend = {}
    for c in cards:
        score = c.get('data-score', '')
        action = c.get('data-action', '')
        trend_text = c.get('sections', {}).get('趋势结构', '')
        macd_text = c.get('sections', {}).get('MACD状态', '')
        kdj_text = c.get('sections', {}).get('KDJ状态', '')

        is_bullish = any(kw in trend_text for kw in ['多头排列', '上升通道', '上行', '反转确认', '突破', '多头'])
        is_bearish = any(kw in trend_text for kw in ['空头排列', '下行', '破位', '下跌', '阴跌'])
        is_neutral = not is_bullish and not is_bearish

        macd_above = '零轴上方' in macd_text
        macd_below = '零轴下方' in macd_text
        macd_golden = '金叉' in macd_text
        macd_death = '死叉' in macd_text

        kdj_overbought = '超买' in kdj_text
        kdj_oversold = '超卖' in kdj_text

        key = score
        if key not in score_trend:
            score_trend[key] = {
                'count': 0,
                'bullish': 0, 'bearish': 0, 'neutral': 0,
                'macd_above': 0, 'macd_below': 0,
                'macd_golden': 0, 'macd_death': 0,
                'kdj_overbought': 0, 'kdj_oversold': 0,
                'actions': {},
                'samples': [],
            }
        score_trend[key]['count'] += 1
        if is_bullish: score_trend[key]['bullish'] += 1
        if is_bearish: score_trend[key]['bearish'] += 1
        if is_neutral: score_trend[key]['neutral'] += 1
        if macd_above: score_trend[key]['macd_above'] += 1
        if macd_below: score_trend[key]['macd_below'] += 1
        if macd_golden: score_trend[key]['macd_golden'] += 1
        if macd_death: score_trend[key]['macd_death'] += 1
        if kdj_overbought: score_trend[key]['kdj_overbought'] += 1
        if kdj_oversold: score_trend[key]['kdj_oversold'] += 1
        score_trend[key]['actions'][action] = score_trend[key]['actions'].get(action, 0) + 1
        if len(score_trend[key]['samples']) < 3:
            score_trend[key]['samples'].append(c.get('data-code', ''))

    return score_trend


def find_common_stocks(cards0408, cards0411):
    codes0408 = {c.get('data-code', '').upper(): c for c in cards0408}
    codes0411 = {c.get('data-code', '').upper(): c for c in cards0411}
    common = set(codes0408.keys()) & set(codes0411.keys())
    changes = []
    unchanged = []
    for code in sorted(common):
        c08 = codes0408[code]
        c11 = codes0411[code]
        s08 = c08.get('data-score', '')
        s11 = c11.get('data-score', '')
        a08 = c08.get('data-action', '')
        a11 = c11.get('data-action', '')
        entry = {
            'code': code,
            'name': c08.get('data-name', ''),
            'score_0408': s08,
            'score_0411': s11,
            'action_0408': a08,
            'action_0411': a11,
            'trend_0408': c08.get('sections', {}).get('趋势结构', ''),
            'trend_0411': c11.get('sections', {}).get('趋势结构', ''),
            'macd_0408': c08.get('sections', {}).get('MACD状态', ''),
            'macd_0411': c11.get('sections', {}).get('MACD状态', ''),
            'kdj_0408': c08.get('sections', {}).get('KDJ状态', ''),
            'kdj_0411': c11.get('sections', {}).get('KDJ状态', ''),
        }
        if s08 != s11 or a08 != a11:
            changes.append(entry)
        else:
            unchanged.append(entry)
    return changes, unchanged, common


def analyze_price_level_patterns(cards):
    patterns = {
        'add_at_ema': 0,
        'add_at_support': 0,
        'add_at_pct': 0,
        'reduce_at_resistance': 0,
        'reduce_at_pct': 0,
        'range_add': 0,
        'single_add': 0,
    }
    for c in cards:
        add_price = c.get('info', {}).get('加仓价格', '')
        reduce_price = c.get('info', {}).get('减仓价格', '')
        action = c.get('data-action', '')

        if ' - ' in str(add_price):
            patterns['range_add'] += 1
        elif add_price and add_price != '无':
            patterns['single_add'] += 1

    return patterns


def compare_reports(file_0408, file_0411):
    print("=" * 100)
    print("美股量化选股报告 - 0408 vs 0411 深度逆向对比分析")
    print("=" * 100)

    cards0408 = extract_cards_from_html(file_0408)
    cards0411 = extract_cards_from_html(file_0411)

    print(f"\n0408报告: {len(cards0408)} 只股票")
    print(f"0411报告: {len(cards0411)} 只股票")

    if len(cards0408) == 0:
        print("\n⚠️ 0408报告解析失败，请检查文件格式")
        print("尝试直接搜索card数量...")
        with open(file_0408, 'r') as f:
            content = f.read()
        count = content.count('class="card"')
        print(f"  找到 {count} 个 card div")
        return
    if len(cards0411) == 0:
        print("\n⚠️ 0411报告解析失败，请检查文件格式")
        return

    # ===== SECTION 1: 基本统计 =====
    print("\n" + "=" * 100)
    print("一、基本统计对比")
    print("=" * 100)

    print("\n【评分分布】")
    dist0408 = extract_score_dist(cards0408)
    dist0411 = extract_score_dist(cards0411)
    all_scores = sorted(set(list(dist0408.keys()) + list(dist0411.keys())),
                        key=lambda x: float(x) if x else 0)
    print(f"{'评分':<8} {'0408':<10} {'0411':<10} {'说明'}")
    print("-" * 60)
    score_notes = {
        '5': '极强多头，完美排列',
        '4.5': '强多头',
        '4': '标准多头排列',
        '3.5': '偏多/多头初期',
        '3': '中性/震荡',
        '2': '偏空',
        '1': '极空/空头排列',
    }
    for s in all_scores:
        c08 = dist0408.get(s, 0)
        c11 = dist0411.get(s, 0)
        note = score_notes.get(s, '')
        marker = " ◄" if c08 > 0 and c11 == 0 else (" ►" if c11 > 0 and c08 == 0 else "")
        print(f"{s:<8} {c08:<10} {c11:<10} {note}{marker}")

    print("\n【交易动作分布】")
    adist0408 = extract_action_dist(cards0408)
    adist0411 = extract_action_dist(cards0411)
    all_actions = sorted(set(list(adist0408.keys()) + list(adist0411.keys())))
    print(f"{'交易动作':<35} {'0408':<8} {'0411':<8} {'备注'}")
    print("-" * 70)
    for a in all_actions:
        c08 = adist0408.get(a, 0)
        c11 = adist0411.get(a, 0)
        marker = " ★仅0408" if c08 > 0 and c11 == 0 else (" ★仅0411" if c11 > 0 and c08 == 0 else "")
        print(f"{a:<35} {c08:<8} {c11:<8}{marker}")

    print("\n【市场分布】")
    mdist0408 = extract_market_dist(cards0408)
    mdist0411 = extract_market_dist(cards0411)
    all_markets = sorted(set(list(mdist0408.keys()) + list(mdist0411.keys())))
    for m in all_markets:
        c08 = mdist0408.get(m, 0)
        c11 = mdist0411.get(m, 0)
        marker = " ★" if c08 == 0 or c11 == 0 else ""
        print(f"  {m}: 0408={c08}, 0411={c11}{marker}")

    # ===== SECTION 2: 评分规则逆向 =====
    print("\n" + "=" * 100)
    print("二、评分与指标关联分析（逆向推导评分规则）")
    print("=" * 100)

    for label, cards in [("0408报告", cards0408), ("0411报告", cards0411)]:
        print(f"\n--- {label} ({len(cards)}只) ---")
        score_rules = analyze_scoring_rules(cards)
        for score in sorted(score_rules.keys(), key=lambda x: float(x) if x else 0, reverse=True):
            r = score_rules[score]
            total = r['count']
            bull_pct = r['bullish'] / total * 100 if total > 0 else 0
            print(f"\n  ▸ 评分 {score} ({total}只, 样本: {', '.join(r['samples'])})")
            print(f"    趋势: 多头={r['bullish']}({bull_pct:.0f}%), 空头={r['bearish']}, 中性={r['neutral']}")
            print(f"    MACD: 零轴上={r['macd_above']}, 零轴下={r['macd_below']}, 金叉={r['macd_golden']}, 死叉={r['macd_death']}")
            print(f"    KDJ: 超买={r['kdj_overbought']}, 超卖={r['kdj_oversold']}")
            print(f"    动作: {r['actions']}")

    # ===== SECTION 3: 关键词分析 =====
    print("\n" + "=" * 100)
    print("三、文本关键词频率分析")
    print("=" * 100)

    for section in ['趋势结构', 'MACD状态', 'KDJ状态', '分析原因']:
        print(f"\n--- {section} ---")
        p0408 = analyze_text_patterns(cards0408, section)
        p0411 = analyze_text_patterns(cards0411, section)
        all_kw = sorted(set(list(p0408.keys()) + list(p0411.keys())),
                       key=lambda x: -(p0408.get(x, 0) + p0411.get(x, 0)))
        print(f"{'关键词':<14} {'0408':<8} {'0411':<8} {'占比0408':<10} {'占比0411':<10}")
        print("-" * 50)
        for kw in all_kw[:25]:
            c08 = p0408.get(kw, 0)
            c11 = p0411.get(kw, 0)
            pct08 = f"{c08/len(cards0408)*100:.0f}%" if cards0408 else "0%"
            pct11 = f"{c11/len(cards0411)*100:.0f}%" if cards0411 else "0%"
            print(f"{kw:<14} {c08:<8} {c11:<8} {pct08:<10} {pct11:<10}")

    # ===== SECTION 4: 共同股票变化 =====
    print("\n" + "=" * 100)
    print("四、0408→0411 评分/动作变化追踪")
    print("=" * 100)

    changes, unchanged, common = find_common_stocks(cards0408, cards0411)
    codes0408_only = set(c.get('data-code', '').upper() for c in cards0408) - common
    codes0411_only = set(c.get('data-code', '').upper() for c in cards0411) - common

    print(f"\n共同股票: {len(common)} 只")
    print(f"仅0408: {len(codes0408_only)} 只 → {sorted(codes0408_only)[:20]}")
    print(f"仅0411: {len(codes0411_only)} 只 → {sorted(codes0411_only)[:20]}")
    print(f"评分/动作变化: {len(changes)} 只")
    print(f"保持不变: {len(unchanged)} 只")

    if changes:
        print(f"\n{'代码':<10} {'评分变化':<14} {'动作变化':<45} {'趋势(0408→0411)'}")
        print("-" * 140)
        for ch in changes[:30]:
            score_change = f"{ch['score_0408']}→{ch['score_0411']}"
            action_change = f"{ch['action_0408']}→{ch['action_0411']}"
            t08 = ch['trend_0408'][:30]
            t11 = ch['trend_0411'][:30]
            trend_change = f"{t08} → {t11}"
            print(f"{ch['code']:<10} {score_change:<14} {action_change:<45} {trend_change}")

    # ===== SECTION 5: 加减仓价格模式 =====
    print("\n" + "=" * 100)
    print("五、加仓/减仓价格模式分析")
    print("=" * 100)

    for label, cards in [("0408", cards0408), ("0411", cards0411)]:
        print(f"\n--- {label} ---")
        add_range = sum(1 for c in cards if ' - ' in str(c.get('info', {}).get('加仓价格', '')))
        add_single = sum(1 for c in cards if c.get('info', {}).get('加仓价格', '') and ' - ' not in str(c.get('info', {}).get('加仓价格', '')))
        no_add = sum(1 for c in cards if not c.get('info', {}).get('加仓价格', '') or c.get('info', {}).get('加仓价格', '') == '无')
        print(f"  加仓价格: 区间型={add_range}, 单价型={add_single}, 无={no_add}")

        print(f"\n  评分4/5的加仓/减仓示例:")
        for c in cards:
            if c.get('data-score', '') in ('4', '4.5', '5'):
                add_p = c.get('info', {}).get('加仓价格', 'N/A')
                red_p = c.get('info', {}).get('减仓价格', 'N/A')
                print(f"    {c.get('data-code', ''):<8} 加仓:{add_p:<20} 减仓:{red_p:<15} 动作:{c.get('data-action', '')}")
                if len([x for x in cards if x.get('data-score', '') in ('4', '4.5', '5')]) > 15:
                    break

    # ===== SECTION 6: 关键差异总结 =====
    print("\n" + "=" * 100)
    print("六、逆向分析 - 关键差异与遗漏发现")
    print("=" * 100)

    print("""
【A. 评分体系差异】:""")

    s0408 = set(c.get('data-score', '') for c in cards0408)
    s0411 = set(c.get('data-score', '') for c in cards0411)
    print(f"  0408使用的评分: {sorted(s0408, key=lambda x: float(x))}")
    print(f"  0411使用的评分: {sorted(s0411, key=lambda x: float(x))}")
    print(f"  新增评分: {sorted(s0411 - s0408, key=lambda x: float(x) if x else 0)}")
    print(f"  消失评分: {sorted(s0408 - s0411, key=lambda x: float(x) if x else 0)}")

    print("""
【B. 交易动作差异】:""")
    a0408 = set(c.get('data-action', '') for c in cards0408)
    a0411 = set(c.get('data-action', '') for c in cards0411)
    print(f"  0408动作类型: {sorted(a0408)}")
    print(f"  0411动作类型: {sorted(a0411)}")
    print(f"  新增动作: {sorted(a0411 - a0408)}")
    print(f"  消失动作: {sorted(a0408 - a0411)}")

    print("""
【C. 技术指标遗漏分析】:""")

    p0408_trend = analyze_text_patterns(cards0408, '趋势结构')
    p0411_trend = analyze_text_patterns(cards0411, '趋势结构')
    all_trend_kw = set(list(p0408_trend.keys()) + list(p0411_trend.keys()))
    print(f"\n  趋势分析关键词差异:")
    print(f"  {'关键词':<14} {'0408':<8} {'0411':<8}")
    for kw in sorted(all_trend_kw, key=lambda x: -(p0408_trend.get(x, 0) + p0411_trend.get(x, 0))):
        c08 = p0408_trend.get(kw, 0)
        c11 = p0411_trend.get(kw, 0)
        print(f"  {kw:<14} {c08:<8} {c11:<8}")

    p0408_macd = analyze_text_patterns(cards0408, 'MACD状态')
    p0411_macd = analyze_text_patterns(cards0411, 'MACD状态')
    all_macd_kw = set(list(p0408_macd.keys()) + list(p0411_macd.keys()))
    print(f"\n  MACD分析关键词差异:")
    print(f"  {'关键词':<14} {'0408':<8} {'0411':<8}")
    for kw in sorted(all_macd_kw, key=lambda x: -(p0408_macd.get(x, 0) + p0411_macd.get(x, 0))):
        c08 = p0408_macd.get(kw, 0)
        c11 = p0411_macd.get(kw, 0)
        print(f"  {kw:<14} {c08:<8} {c11:<8}")

    p0408_kdj = analyze_text_patterns(cards0408, 'KDJ状态')
    p0411_kdj = analyze_text_patterns(cards0411, 'KDJ状态')
    all_kdj_kw = set(list(p0408_kdj.keys()) + list(p0411_kdj.keys()))
    print(f"\n  KDJ分析关键词差异:")
    print(f"  {'关键词':<14} {'0408':<8} {'0411':<8}")
    for kw in sorted(all_kdj_kw, key=lambda x: -(p0408_kdj.get(x, 0) + p0411_kdj.get(x, 0))):
        c08 = p0408_kdj.get(kw, 0)
        c11 = p0411_kdj.get(kw, 0)
        print(f"  {kw:<14} {c08:<8} {c11:<8}")

    print("""
【D. 我的逆向分析遗漏点总结】:
  1. 评分精度: 原报告0408用整数(1-4), 0411用0.5步长(1-5), 系统在进化
  2. 动作分类: 0411新增了更细致的动作(多头观察/观察回踩/观察中/观望等)
  3. 量价分析: 原报告频繁提及"量价配合"、"放量"、"缩量"，我的脚本未充分量化
  4. 赔率概念: 原报告反复提到"赔率"作为决策依据，我的脚本赔率模型较简单
  5. 底部/顶部形态: 原报告识别W底/V型反转/头肩等形态，我的脚本未覆盖
  6. 板块联动: 原报告会考虑板块属性和热点支撑
  7. 盘前数据: 0408报告中包含"盘前价格"信息
  8. 加仓区间: 原报告加仓价格有时给区间(如71.50-72.30)，有时给单价
  9. 支撑/阻力位: 原报告精确识别关键价位，我的脚本仅基于均线估算
  10. 风险管理: 原报告明确提及止损位概念
""")


if __name__ == "__main__":
    file_0408 = "/Users/dake/Documents/trae_projects/US_2026-04-08_分析报告.html"
    file_0411 = "/Users/dake/Documents/trae_projects/US_2026-04-11_分析报告.html"
    compare_reports(file_0408, file_0411)
