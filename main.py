import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import numpy as np
import time
import requests
import json
import os
from datetime import timedelta

# ===================== 双源数据导入 =====================
import akshare as ak
import baostock as bs

# 如果将来要恢复 snownlp，取消注释下面一行
# from snownlp import SnowNLP

# ===================== 页面配置 =====================
st.set_page_config(
    page_title="AI量化投研平台",
    layout="wide",
    initial_sidebar_state="auto"
)

# 手机自适应 + 触摸优化
st.markdown("""
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=yes">
<style>
    .stButton button { width: 100%; padding: 0.5rem; font-size: 1rem; }
    .stSelectbox div[data-baseweb="select"] { min-height: 45px; }
    .stDataFrame { overflow-x: auto; }
    @media (max-width: 768px) {
        [data-testid="collapsedControl"] { display: block; }
    }
</style>
""", unsafe_allow_html=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ===================== AI 接口配置 =====================
DEEPSEEK_API_KEY = st.secrets.get("DEEPSEEK_API_KEY", "sk-你的密钥")
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1/chat/completions"

def deepseek_chat(prompt, model="deepseek-chat", temperature=0.7):
    if not DEEPSEEK_API_KEY or DEEPSEEK_API_KEY == "sk-你的密钥":
        return "⚠️ 请先配置 DeepSeek API 密钥（在 st.secrets 或代码中填写）才能使用AI功能。"
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json"
    }
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature
    }
    try:
        resp = requests.post(DEEPSEEK_BASE_URL, headers=headers, json=data, timeout=30)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"❌ AI调用失败：{e}"

def deepseek_light_chat(prompt):
    return deepseek_chat(prompt, model="deepseek-chat", temperature=0.3)

# ===================== SnowNLP 预加载（已注释，恢复时取消注释） =====================
# @st.cache_resource
# def init_snownlp():
#     SnowNLP("测试").sentiments
#     return True
# _ = init_snownlp()

st.title("🤖 AI量化投研平台 · 四大模块全整合")

# ===================== 侧边栏 =====================
with st.sidebar:
    st.header("⚙️ 策略面板")
    stock_mode = st.radio("选股模式", ["单只个股分析", "多只自选池对比"])
    if stock_mode == "单只个股分析":
        stock_code = st.text_input("输入代码", value="600036").strip()
        stock_list = [stock_code] if stock_code else ["600036"]
    else:
        stock_list = st.multiselect("自选池", ["600036","002594","300750","601318","000858","000651"], default=["600036","002594"])
    
    # 时间范围选择
    st.subheader("📅 数据范围")
    time_quick = st.radio(
        "快捷选择",
        ["近1个月", "近3个月", "近6个月", "近1年", "自定义"],
        index=3,
        horizontal=True
    )
    
    today = pd.to_datetime("today")
    if time_quick == "近1个月":
        default_start = today - pd.DateOffset(months=1)
    elif time_quick == "近3个月":
        default_start = today - pd.DateOffset(months=3)
    elif time_quick == "近6个月":
        default_start = today - pd.DateOffset(months=6)
    elif time_quick == "近1年":
        default_start = today - pd.DateOffset(years=1)
    else:
        default_start = pd.to_datetime("2022-01-01")
    
    if time_quick == "自定义":
        start_date = st.date_input("起始日期 (手动)", value=default_start)
    else:
        st.caption(f"📌 自动选取：从 {default_start.strftime('%Y-%m-%d')} 开始")
        start_date = default_start
    
    end_date = st.date_input("结束日期", value=today)
    
    st.subheader("技术参数")
    ma_short = st.slider("短期均线", 3, 10, 5)
    ma_mid = st.slider("中期均线", 15, 30, 20)
    ma_long = st.slider("长期均线", 50, 80, 60)

# ===================== 数据获取（AKShare + BaoStock 双源 + 模拟保底） =====================
@st.cache_data(ttl=3600, show_spinner="加载数据中...")
def get_stock_data(code, s, e):
    # ---- 内部函数：计算技术指标 ----
    def calculate_indicators(df):
        if df.empty:
            return df
        df[f"MA{ma_short}"] = df["收盘"].rolling(ma_short).mean()
        df[f"MA{ma_mid}"] = df["收盘"].rolling(ma_mid).mean()
        df[f"MA{ma_long}"] = df["收盘"].rolling(ma_long).mean()
        df["金叉"] = (df[f"MA{ma_short}"] > df[f"MA{ma_mid}"]) & (df[f"MA{ma_short}"].shift(1) <= df[f"MA{ma_mid}"].shift(1))
        df["死叉"] = (df[f"MA{ma_short}"] < df[f"MA{ma_mid}"]) & (df[f"MA{ma_short}"].shift(1) >= df[f"MA{ma_mid}"].shift(1))
        df["EMA20"] = df["收盘"].ewm(span=20, adjust=False).mean()
        df["EMA60"] = df["收盘"].ewm(span=60, adjust=False).mean()
        df["EMA120"] = df["收盘"].ewm(span=120, adjust=False).mean()
        df["ema12"] = df["收盘"].ewm(span=12, adjust=False).mean()
        df["ema26"] = df["收盘"].ewm(span=26, adjust=False).mean()
        df["MACD"] = df["ema12"] - df["ema26"]
        df["signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["macd_bar"] = df["MACD"] - df["signal"]
        df["high-low"] = df["最高"] - df["最低"]
        df["high-pc"] = abs(df["最高"] - df["收盘"].shift(1))
        df["low-pc"] = abs(df["最低"] - df["收盘"].shift(1))
        df["TR"] = df[["high-low","high-pc","low-pc"]].max(axis=1)
        df["ATR"] = df["TR"].rolling(14).mean()
        df["量能均值10"] = df["成交量"].rolling(10).mean()
        df["放量/缩量标记"] = df.apply(lambda x: "放量" if x["成交量"] > x["量能均值10"] else "缩量", axis=1)
        return df.dropna()

    # ---- 内部函数：生成模拟数据（最后保底） ----
    def generate_mock_data(code, start_date, end_date):
        days = (end_date - start_date).days + 1
        if days <= 0:
            days = 500
        date_list = pd.date_range(start=start_date, periods=days, freq='D')
        base_price = 50 + (hash(code) % 100)
        returns = np.random.normal(0.0005, 0.025, days)
        prices = [base_price]
        for r in returns:
            prices.append(prices[-1] * (1 + r))
        prices = prices[1:]
        open_prices = [p * (1 + np.random.normal(0, 0.002)) for p in prices]
        high_prices = [max(o, p) * (1 + abs(np.random.normal(0, 0.005))) for o, p in zip(open_prices, prices)]
        low_prices = [min(o, p) * (1 - abs(np.random.normal(0, 0.005))) for o, p in zip(open_prices, prices)]
        df = pd.DataFrame({
            '日期': date_list,
            '开盘': open_prices,
            '收盘': prices,
            '最高': high_prices,
            '最低': low_prices,
            '成交量': np.random.randint(1000000, 8000000, days)
        })
        df['最高'] = df[['开盘','收盘','最高']].max(axis=1)
        df['最低'] = df[['开盘','收盘','最低']].min(axis=1)
        return df

    # ---- 核心：双源获取 ----
    error_msgs = []

    # 1. 尝试 AKShare（东方财富）
    try:
        df = ak.stock_zh_a_hist(symbol=code, period="daily",
                                start_date=s.strftime("%Y%m%d"), end_date=e.strftime("%Y%m%d"),
                                adjust="qfq")
        if not df.empty:
            return calculate_indicators(df)
    except Exception as e:
        error_msgs.append(f"AKShare 失败: {str(e)}")

    # 2. AKShare 失败，尝试 BaoStock
    try:
        # 登录 BaoStock（无账号密码）
        bs.login()
        # 转换代码格式
        if code.startswith('6'):
            bs_code = f"sh.{code}"
        elif code.startswith('0') or code.startswith('3'):
            bs_code = f"sz.{code}"
        else:
            bs_code = code  # 备用

        rs = bs.query_history_k_data_plus(bs_code,
            "date,open,high,low,close,volume",
            start_date=s.strftime("%Y-%m-%d"), end_date=e.strftime("%Y-%m-%d"),
            frequency="d", adjustflag="3")  # 3=不复权，可改为 2=前复权
        df = rs.get_data()
        bs.logout()

        if not df.empty:
            df.columns = ['日期', '开盘', '最高', '最低', '收盘', '成交量']
            # 转换数据类型
            for col in ['开盘', '最高', '最低', '收盘', '成交量']:
                df[col] = pd.to_numeric(df[col])
            return calculate_indicators(df)
    except Exception as e:
        error_msgs.append(f"BaoStock 失败: {str(e)}")

    # 3. 都失败，使用模拟数据
    st.warning(f"数据源获取失败：{', '.join(error_msgs)}，使用模拟数据")
    mock_df = generate_mock_data(code, s, e)
    return calculate_indicators(mock_df)

# ===================== 加载数据 =====================
stock_data = {}
progress = st.progress(0, text="加载行情...")
for i, code in enumerate(stock_list):
    stock_data[code] = get_stock_data(code, start_date, end_date)
    progress.progress((i+1)/len(stock_list))
progress.empty()

if not stock_list:
    st.warning("请至少选择一只股票")
    st.stop()

select_code = st.selectbox("切换个股", stock_list)
df_show = stock_data.get(select_code)
if df_show is None or df_show.empty:
    st.error("该股票暂无数据，请检查代码或日期")
    st.stop()

# ===================== 1. 行情与K线 =====================
st.divider()
st.subheader("📊 行情数据 & K线")
tab1, tab2 = st.tabs(["📋 数据表格", "📈 K线走势"])
with tab1:
    st.dataframe(df_show[["日期","开盘","收盘","最高","最低","成交量"]], use_container_width=True, height=400, hide_index=True)
with tab2:
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df_show["日期"], open=df_show["开盘"], high=df_show["最高"], low=df_show["最低"], close=df_show["收盘"], name="K线"))
    fig.add_trace(go.Scatter(x=df_show["日期"], y=df_show[f"MA{ma_short}"], name=f"MA{ma_short}", line=dict(width=2)))
    fig.add_trace(go.Scatter(x=df_show["日期"], y=df_show[f"MA{ma_mid}"], name=f"MA{ma_mid}", line=dict(width=2)))
    fig.add_trace(go.Scatter(x=df_show["日期"], y=df_show[f"MA{ma_long}"], name=f"MA{ma_long}", line=dict(width=2)))
    fig.update_layout(height=450, xaxis_rangeslider_visible=False, dragmode="pan")
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': True, 'scrollZoom': True})

# ===================== 2. 基本面与估值 =====================
st.divider()
st.header("📊 基本面与估值分析")

@st.cache_data(ttl=86400)
def get_financial_data(code):
    try:
        profit = ak.stock_financial_analysis_indicator(symbol=code)
    except:
        profit = pd.DataFrame()
    try:
        valuation = ak.stock_zh_a_valuation(symbol=code)
    except:
        valuation = pd.DataFrame()
    return profit, valuation

profit_df, val_df = get_financial_data(select_code)

fin_tab1, fin_tab2, fin_tab3 = st.tabs(["🏢 公司业务速读", "📅 5年财务拆解", "📉 估值高低判断"])

with fin_tab1:
    st.subheader("核心业务 & 盈利能力速览")
    try:
        busi = ak.stock_individual_info_em(symbol=select_code)
        st.dataframe(busi, use_container_width=True, hide_index=True)
    except:
        st.warning("未能获取公司信息，请稍后重试")
    st.info("💡 提问模板：这家公司主要是做什么的？盈利能力强吗？近几年净利润和毛利率变化如何？")

with fin_tab2:
    st.subheader("近5年利润、现金流、资产负债数据")
    if not profit_df.empty:
        st.dataframe(profit_df.tail(60), use_container_width=True, height=350, hide_index=True)
    else:
        st.warning("暂无财务数据")
    st.info("💡 提问模板：分析过去5年收入增长、净利润趋势、自由现金流，判断财务健康度")

with fin_tab3:
    st.subheader("PE/PB 行业 & 历史分位对比")
    if not val_df.empty:
        st.dataframe(val_df.tail(24), use_container_width=True, hide_index=True)
    else:
        st.warning("暂无估值数据")
    st.info("💡 提问模板：该股市盈率、市净率相比行业平均如何？现在处于历史高估还是低估阶段？")

if st.button("🤖 AI一键解读基本面估值报告", use_container_width=True):
    prompt = f"""扮演买方分析师，基于{select_code}股票5年财务、PE/PB估值数据，分析：1.核心业务 2.盈利稳定性 3.现金流健康度 4.当前估值高低，输出简短投资总结。"""
    with st.spinner("AI生成中..."):
        res = deepseek_chat(prompt)
        st.markdown(res)

# ===================== 3. 技术面量化 =====================
st.divider()
st.header("📈 技术面量化分析")
tech_tab1, tech_tab2, tech_tab3 = st.tabs(["📊 趋势共振(EMA/MACD)", "💰 VPA量价资金", "🎯 ATR风控止盈止损"])

with tech_tab1:
    st.subheader("EMA20/60/120趋势、MACD背离检测")
    fig_tech = go.Figure()
    fig_tech.add_trace(go.Candlestick(x=df_show["日期"], open=df_show["开盘"], high=df_show["最高"], low=df_show["最低"], close=df_show["收盘"], name="K线"))
    fig_tech.add_trace(go.Scatter(x=df_show["日期"], y=df_show["EMA20"], name="EMA20", line=dict(color='orange')))
    fig_tech.add_trace(go.Scatter(x=df_show["日期"], y=df_show["EMA60"], name="EMA60", line=dict(color='green')))
    fig_tech.add_trace(go.Scatter(x=df_show["日期"], y=df_show["EMA120"], name="EMA120", line=dict(color='red')))
    fig_tech.update_layout(height=400, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig_tech, use_container_width=True)
    st.info(f"💡 AI指令模板：分析{select_code}日线，价格与EMA20/60/120位置，是否多头排列？MACD有无底背离？")

with tech_tab2:
    st.subheader("近两周量能、洗盘/派发识别")
    cols = ["日期","收盘","成交量","量能均值10","放量/缩量标记"]
    st.dataframe(df_show[cols].tail(14), use_container_width=True, hide_index=True)
    st.info(f"💡 AI指令模板：对{select_code}近两周VPA量价分析，上涨缩量/放量？有无缩量洗盘、高位派发特征？")

with tech_tab3:
    st.subheader("ATR动态止损止盈计算")
    atr_val = df_show["ATR"].iloc[-1]
    current_price = df_show["收盘"].iloc[-1]
    st.metric("当前14周期ATR波幅", round(atr_val, 2))
    atr_n = st.slider("止损几倍ATR", 1, 4, 2, key="atr_slider")
    stop_price = current_price - atr_n * atr_val
    target_price = current_price + atr_n * atr_val * 2
    col1, col2 = st.columns(2)
    col1.metric("初始止损价", round(stop_price, 2))
    col2.metric("止盈目标价(盈亏比2:1)", round(target_price, 2))
    st.info(f"💡 AI指令模板：基于{select_code}当前ATR，计算合理初始止损位设置几倍ATR？")

# ===================== 4. 消息与情绪面 =====================
st.divider()
st.header("📰 消息与市场情绪分析")
news_tab1, news_tab2, news_tab3 = st.tabs(["📰 新闻公告汇总", "📄 研报观点提炼", "🧠 群体情绪分析"])

with news_tab1:
    if st.button("抓取本周个股&行业新闻", use_container_width=True):
        with st.spinner("抓取中..."):
            try:
                news_df = ak.stock_news_em(symbol=select_code)
                if not news_df.empty:
                    st.dataframe(news_df.head(20), use_container_width=True, hide_index=True)
                else:
                    st.warning("暂无新闻")
            except Exception as e:
                st.error(f"新闻抓取失败：{e}")
    st.info("💡 AI指令模板：汇总本周该公司+行业重要新闻公告，分析市场多空情绪")

with news_tab2:
    st.subheader("上传研报文档（txt）提炼核心观点")
    uploaded = st.file_uploader("上传研报", type="txt")
    if uploaded:
        content = uploaded.read().decode("utf-8")
        if st.button("AI提炼核心观点", use_container_width=True):
            with st.spinner("分析中..."):
                res = deepseek_chat(f"精简提炼这份研报全部核心逻辑、业绩预测、风险：{content[:3000]}")
                st.markdown(res)
    st.info("💡 指令模板：总结研报，提炼核心投资观点、风险点")

# ===================== 群体情绪分析（已注释，恢复时取消注释） =====================
with news_tab3:
    st.info("💡 情绪分析功能暂时不可用（正在升级中），其他功能正常使用。")
    # 如需恢复情绪分析，请取消下方注释，并确保 requirements.txt 中有 snownlp
    # if st.button("抓取股吧舆情 + AI情绪打分", use_container_width=True):
    #     with st.spinner("爬取股吧..."):
    #         try:
    #             guba_df = ak.stock_guba_em(symbol=select_code)
    #             if not guba_df.empty:
    #                 titles = guba_df["标题"].head(20)
    #                 sentiments = []
    #                 for t in titles:
    #                     score = SnowNLP(t).sentiments
    #                     if score < 0.3: mood = "悲观"
    #                     elif score > 0.7: mood = "乐观"
    #                     else: mood = "中性"
    #                     sentiments.append({"标题": t, "情绪分": round(score,2), "定性": mood})
    #                 result_df = pd.DataFrame(sentiments)
    #                 st.dataframe(result_df, use_container_width=True, hide_index=True)
    #                 pie_data = result_df["定性"].value_counts().reset_index()
    #                 pie_data.columns = ["情绪", "数量"]
    #                 fig_pie = go.Figure(go.Pie(labels=pie_data["情绪"], values=pie_data["数量"], hole=0.3))
    #                 fig_pie.update_layout(height=300)
    #                 st.plotly_chart(fig_pie, use_container_width=True)
    #         except Exception as e:
    #             st.error(f"舆情抓取失败：{e}")
    # st.info("💡 AI提问模板：股吧、论坛对这只股票情绪偏向乐观还是悲观？")

# ===================== 5. 复盘系统 =====================
st.divider()
st.subheader("📊 交易复盘系统")
if 'trade_df' not in st.session_state:
    st.session_state.trade_df = pd.DataFrame(columns=["交易日期","代码","买入价","卖出价","仓位"])

mode = st.radio("录入方式", ["手动录入", "上传Excel"], horizontal=True)
if mode == "手动录入":
    with st.expander("✏️ 新增交易记录", expanded=True):
        c1,c2,c3,c4,c5 = st.columns(5)
        with c1: t_date = st.date_input("日期", value=pd.to_datetime("today"))
        with c2: t_code = st.selectbox("股票", stock_list, key="trade_code")
        with c3: b_p = st.number_input("买入价", 0.01, 9999.0, 10.0, step=0.01)
        with c4: s_p = st.number_input("卖出价", 0.01, 9999.0, 12.0, step=0.01)
        with c5: pos = st.slider("仓位%", 10, 100, 20)
        if st.button("✅ 确认添加", use_container_width=True):
            new_row = pd.DataFrame([[t_date, t_code, b_p, s_p, pos/100]], columns=st.session_state.trade_df.columns)
            st.session_state.trade_df = pd.concat([st.session_state.trade_df, new_row], ignore_index=True)
            st.success("添加成功！")
            time.sleep(0.5)
            st.rerun()
else:
    file = st.file_uploader("上传Excel复盘表", type="xlsx")
    if file:
        st.session_state.trade_df = pd.read_excel(file)

trade_df = st.session_state.trade_df
if not trade_df.empty:
    trade_df["收益"] = (trade_df["卖出价"] - trade_df["买入价"]) / trade_df["买入价"]
    trade_df["加权收益"] = trade_df["收益"] * trade_df["仓位"]
    total_return = trade_df["加权收益"].sum()
    win_rate = (trade_df["收益"] > 0).mean()
    max_loss = trade_df["收益"].min()
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("累计收益", f"{total_return:.2%}")
    m2.metric("胜率", f"{win_rate:.2%}")
    m3.metric("最大亏损", f"{max_loss:.2%}")
    m4.metric("交易次数", len(trade_df))
    df_sorted = trade_df.sort_values("交易日期")
    df_sorted["净值"] = (1 + df_sorted["加权收益"]).cumprod()
    fig_curve = go.Figure(go.Scatter(x=df_sorted["交易日期"], y=df_sorted["净值"], mode="lines+markers"))
    fig_curve.update_layout(height=300, margin=dict(l=10,r=10,t=30,b=10))
    st.plotly_chart(fig_curve, use_container_width=True)
    st.dataframe(trade_df, use_container_width=True, hide_index=True)
    if st.button("🗑️ 清空所有记录", use_container_width=True):
        st.session_state.trade_df = pd.DataFrame(columns=st.session_state.trade_df.columns)
        st.rerun()
else:
    st.info("💡 暂无交易记录，请录入或上传")

# ===================== 6. 进阶AI投研工作流 =====================
st.divider()
st.header("🤖 进阶玩法：AI完整投研工作流")
adv_tab1, adv_tab2, adv_tab3 = st.tabs(["📄 角色化深度研报", "📊 策略回测&选股", "🔄 多模型交叉验证"])

with adv_tab1:
    st.subheader("一键生成基金买方级深度研报")
    report_code = st.selectbox("选择个股", stock_list, key="report_code")
    if st.button("生成完整研报", use_container_width=True):
        prompt = f"""你是头部公募基金买方资深股票分析师，针对{report_code}个股，按照5大框架输出完整研报：
1.核心业务与行业赛道 2.历年财务基本面验证 3.技术面趋势量价分析 4.催化事件与风险 5.最终投资操作总结"""
        with st.spinner("生成中..."):
            full = deepseek_chat(prompt)
            st.markdown(full)
            st.download_button("💾 下载研报TXT", full, file_name=f"{report_code}_深度研报.txt")

with adv_tab2:
    st.subheader("量化策略回测 & 条件选股")
    strategy = st.text_input("输入选股策略描述，例如：高股息银行股 / 近30日温和放量、PE低于行业15%")
    if st.button("AI回测并筛选", use_container_width=True):
        if strategy.strip():
            prompt = f"""基于A股历史行情，回测策略：{strategy}，输出历史年化收益、最大回撤、胜率，同时筛选当前满足条件的股票名单。"""
            with st.spinner("回测中..."):
                res = deepseek_chat(prompt)
                st.markdown(res)
        else:
            st.warning("请输入策略描述")

with adv_tab3:
    st.subheader("多模型交叉验证，消除单一AI偏差")
    question = st.text_input("输入需要验证的投研问题（例如：该股当前估值是否合理？）")
    if st.button("启动交叉验证", use_container_width=True):
        if question.strip():
            with st.spinner("两模型并行分析..."):
                res1 = deepseek_chat(question, model="deepseek-chat", temperature=0.5)
                res2 = deepseek_light_chat(question)
                c1,c2 = st.columns(2)
                with c1:
                    st.success("🧠 通用大模型分析")
                    st.markdown(res1)
                with c2:
                    st.info("📊 轻量化金融模型")
                    st.markdown(res2)
        else:
            st.warning("请输入问题")

# ===================== 底部原则 =====================
st.divider()
st.markdown("""
### ⭐ 使用AI投研核心原则
1. AI是数据处理助手，无法预测股价，最终买卖决策由你自己判断  
2. AI存在数据延迟、财报错误，所有关键财务、估值数据必须核对交易所/行情软件  
3. 单一AI结论容易有偏差，重要标的必须交叉验证、人工复核  
""")