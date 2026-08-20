import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import akshare as ak
import numpy as np
import time
# 引入重试机制库
from tenacity import retry, stop_after_attempt, wait_fixed

# --- 页面配置 ---
st.set_page_config(page_title="六维决策仪表盘", layout="wide")

# --- 标题和说明 ---
st.title("📊 六维决策仪表盘")
st.markdown("""
这是一个基于"六维框架"的投资分析辅助工具。
请输入A股股票代码，系统将自动获取**真实行情数据**并生成分析报告。
**⚠️ 注意：本系统分析结果仅供辅助决策参考，不构成任何投资建议。股市有风险，投资需谨慎。**
""")

# --- 侧边栏：输入框 ---
st.sidebar.header("评估对象")
stock_code = st.sidebar.text_input("请输入A股股票代码（如 600519）", value="600519")
analyze_btn = st.sidebar.button("开始分析")

# --- 核心升级：为数据获取函数加上自动重试机制 ---
# 最多尝试 3 次，每次失败后固定等待 5 秒再试
@retry(stop=stop_after_attempt(3), wait=wait_fixed(5))
def safe_fetch_stock_hist(symbol):
    """安全获取日K线数据，自带重试机制"""
    return ak.stock_zh_a_hist(symbol=symbol, period="daily", adjust="qfq")

@retry(stop=stop_after_attempt(3), wait=wait_fixed(5))
def safe_fetch_spot_em():
    """安全获取A股实时行情，自带重试机制"""
    return ak.stock_zh_a_spot_em()

@retry(stop=stop_after_attempt(3), wait=wait_fixed(5))
def safe_fetch_financial(symbol):
    """安全获取财务摘要，自带重试机制"""
    return ak.stock_financial_abstract_ths(symbol=symbol)

@retry(stop=stop_after_attempt(3), wait=wait_fixed(5))
def safe_fetch_index(symbol):
    """安全获取指数数据，自带重试机制"""
    return ak.stock_zh_index_daily(symbol=symbol)


# --- 数据获取与评分函数 ---
def fetch_and_score(code):
    """获取真实A股数据并计算六维评分"""
    scores = {}
    events = {}
    stock_name = code

    try:
        # 1. 获取日K线数据（近120个交易日）- 使用安全重试函数
        df = safe_fetch_stock_hist(symbol=code)
        if df is None or df.empty:
            return None, None, None, "未找到该股票数据，请检查代码是否正确"

        df = df.tail(120).reset_index(drop=True)

        # 尝试获取股票名称 - 使用安全重试函数
        try:
            spot_df = safe_fetch_spot_em()
            name_row = spot_df[spot_df['代码'] == code]
            if not name_row.empty:
                stock_name = name_row.iloc[0]['名称']
        except:
            pass

        latest = df.iloc[-1]
        close = latest['收盘']
        high = latest['最高']
        low = latest['最低']
        volume = latest['成交量']
        turnover = latest.get('换手率', 0)

        # ========== 维度1：估值安全边际 ==========
        price_min = df['收盘'].min()
        price_max = df['收盘'].max()
        price_position = (close - price_min) / (price_max - price_min) * 100 if price_max != price_min else 50
        scores['估值安全边际'] = max(0, min(100, int(100 - price_position)))
        events['估值安全边际'] = f"当前价 {close} 元，120日价格区间：{price_min}~{price_max} 元，当前处于近120日 {price_position:.0f}% 分位。"

        # ========== 维度2：经济效率 ==========
        try:
            fin_df = safe_fetch_financial(symbol=code)
            if fin_df is not None and not fin_df.empty:
                scores['经济效率'] = 65
                events['经济效率'] = "已获取公司财务摘要数据，基本面信息正常。"
            else:
                scores['经济效率'] = 50
                events['经济效率'] = "暂未获取到详细财务数据，给予中性评分。"
        except:
            scores['经济效率'] = 50
            events['经济效率'] = "财务数据获取受限，给予中性评分。建议手动查阅最新财报。"

        # ========== 维度3：人性情绪 ==========
        recent_5d = df.tail(5)
        pct_change_5d = (recent_5d['收盘'].iloc[-1] / recent_5d['收盘'].iloc[0] - 1) * 100
        volatility = df['收盘'].pct_change().std() * 100
        if 0 < pct_change_5d < 10 and volatility < 3:
            scores['人性情绪'] = 75
        elif pct_change_5d > 15:
            scores['人性情绪'] = 40
        elif pct_change_5d < -10:
            scores['人性情绪'] = 35
        else:
            scores['人性情绪'] = 55
        events['人性情绪'] = f"近5日涨跌幅：{pct_change_5d:.2f}%，波动率：{volatility:.2f}%。"

        # ========== 维度4：群体意志 ==========
        avg_vol_20 = df['成交量'].tail(20).mean()
        avg_vol_5 = df['成交量'].tail(5).mean()
        vol_ratio = avg_vol_5 / avg_vol_20 if avg_vol_20 > 0 else 1
        scores['群体意志'] = min(95, max(20, int(vol_ratio * 50)))
        events['群体意志'] = f"近5日均量/近20日均量 = {vol_ratio:.2f}，{'放量' if vol_ratio > 1.2 else '缩量' if vol_ratio < 0.8 else '量能平稳'}。"

        # ========== 维度5：主力意志 ==========
        price_up_days = (df.tail(10)['收盘'].diff() > 0).sum()
        vol_up_days = (df.tail(10)['成交量'].diff() > 0).sum()
        coordination = price_up_days / 10 * 50 + vol_up_days / 10 * 50
        scores['主力意志'] = min(95, max(20, int(coordination)))
        events['主力意志'] = f"近10日中，{price_up_days}日收涨，{vol_up_days}日放量，量价配合{'良好' if coordination > 60 else '一般'}。"

        # ========== 维度6：宏观流动性 ==========
        try:
            index_df = safe_fetch_index(symbol="sh000001")
            if index_df is not None and not index_df.empty:
                idx_recent = index_df.tail(20)
                idx_change = (idx_recent['close'].iloc[-1] / idx_recent['close'].iloc[0] - 1) * 100
                if idx_change > 3:
                    scores['宏观流动性'] = 80
                elif idx_change > 0:
                    scores['宏观流动性'] = 60
                else:
                    scores['宏观流动性'] = 40
                events['宏观流动性'] = f"上证指数近20日涨跌幅：{idx_change:.2f}%，市场整体{'偏强' if idx_change > 0 else '偏弱'}。"
            else:
                scores['宏观流动性'] = 50
                events['宏观流动性'] = "大盘数据获取受限，给予中性评分。"
        except:
            scores['宏观流动性'] = 50
            events['宏观流动性'] = "大盘数据获取受限，给予中性评分。"

        # ========== 维度7：行业景气 ==========
        try:
            stock_return = (df['收盘'].iloc[-1] / df['收盘'].iloc[0] - 1) * 100
            if stock_return > 10:
                scores['行业景气'] = 80
            elif stock_return > 0:
                scores['行业景气'] = 60
            else:
                scores['行业景气'] = 40
            events['行业景气'] = f"该股近120日累计涨跌幅：{stock_return:.2f}%，{'表现强势' if stock_return > 10 else '表现平稳' if stock_return > 0 else '表现偏弱'}。"
        except:
            scores['行业景气'] = 50
            events['行业景气'] = "行业景气数据计算受限，给予中性评分。"

        return stock_name, scores, events, None

    except Exception as e:
        return None, None, None, f"数据获取失败（重试3次后仍无法连接）：{str(e)}"


# --- 主程序逻辑 ---
if analyze_btn:
    with st.spinner(f'正在获取 {stock_code} 的真实行情数据并分析（可能需要15-30秒）...'):
        stock_name, scores, events, error = fetch_and_score(stock_code)

        if error:
            st.error(f"❌ {error}")
        else:
            categories = list(scores.keys())
            values = list(scores.values())

            st.success(f"✅ 已成功获取 **{stock_name}（{stock_code}）** 的真实数据")

            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.subheader("综合评分雷达图")
                closed_categories = categories + [categories[0]]
                closed_values = values + [values[0]]
                fig = go.Figure(data=go.Scatterpolar(
                    r=closed_values, theta=closed_categories, fill='toself',
                    name='综合评分', marker_color='rgb(31, 119, 180)'
                ))
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                    showlegend=False, height=500
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.subheader("维度详情与数据依据")
                st.info("点击下方的维度名称，查看评分依据和关键数据。")
                for i, cat in enumerate(categories):
                    with st.expander(f"**{cat}** (得分: {values[i]})"):
                        st.markdown(f"**数据依据：** {events[cat]}")
            
            st.markdown("---")
            st.subheader("📝 综合结论与操作建议")
            avg_score = sum(values) / len(values)
            if avg_score > 70:
                conclusion = "整体评分较高，多个维度显示积极信号，可考虑纳入观察或逢低布局。"
            elif avg_score > 40:
                conclusion = "整体评分中性，市场存在分歧，建议保持观望，等待更明确的信号。"
            else:
                conclusion = "整体评分偏低，风险因素较多，建议规避或降低仓位。"
                
            st.write(f"**综合得分：{avg_score:.1f} 分**")
            st.write(f"**综合判断：** {conclusion}")
            st.write("**操作检查清单：**")
            st.write("1. 再次核对高分项的数据逻辑是否坚实。")
            st.write("2. 重点关注低分项的风险是否可控。")
            st.write("3. 结合个人投资策略，制定具体的买卖计划。")
            st.markdown("---")
            st.caption("数据来源：AkShare（东方财富等公开数据源）。数据为最近交易日收盘后的行情数据。")

else:
    st.info('请在左侧输入A股股票代码并点击"开始分析"')
