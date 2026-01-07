import os
from datetime import date, timedelta
from io import StringIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

try:
    import openai
except Exception:
    openai = None

st.set_page_config(page_title="量价分析器", layout="wide")

# --- Helper functions -------------------------------------------------
@st.cache_data
def fetch_data(ticker: str, start: date, end: date) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end)
    # Ensure we always return a DataFrame (avoid returning None)
    if df is None:
        return pd.DataFrame(columns=['Open', 'High', 'Low', 'Close', 'Volume'])
    # yfinance may return a MultiIndex columns (Price, Ticker); flatten to first level
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    # ensure required columns exist
    required = ['Open', 'High', 'Low', 'Close', 'Volume']
    if not set(required).issubset(df.columns):
        return pd.DataFrame(columns=required)
    df = df[required].copy()
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    df['Return'] = df['Close'].pct_change()
    return df


def compute_obv(df: pd.DataFrame) -> pd.Series:
    # guard against None/empty and MultiIndex columns
    if df is None or df.empty:
        return pd.Series(dtype='int64')
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    close = df['Close'].astype(float)
    vol = df['Volume'].astype(float)
    obv = [0]
    for i in range(1, len(close)):
        # skip if close is NaN
        if pd.isna(close.iat[i]) or pd.isna(close.iat[i - 1]):
            obv.append(obv[-1])
            continue
        if close.iat[i] > close.iat[i - 1]:
            obv.append(obv[-1] + int(vol.iat[i]))
        elif close.iat[i] < close.iat[i - 1]:
            obv.append(obv[-1] - int(vol.iat[i]))
        else:
            obv.append(obv[-1])
    return pd.Series(obv, index=df.index)



def slope(series: pd.Series) -> float:
    s = series.dropna()
    if len(s) < 2:
        return 0.0
    x = np.arange(len(s))
    y = s.to_numpy(dtype=float)
    try:
        m, _ = np.polyfit(x, y, 1)
    except Exception:
        return 0.0
    return float(m)



def find_local_extrema(series: pd.Series, order: int = 5):
    # return indices of local maxima and minima
    maxima, minima = [], []
    n = len(series)
    for i in range(order, n - order):
        window = series[i - order:i + order + 1]
        if series.iat[i] == window.max():
            maxima.append(i)
        if series.iat[i] == window.min():
            minima.append(i)
    return maxima, minima


def detect_divergences(df: pd.DataFrame) -> list:
    msgs = []
    lookback = min(90, len(df))
    if lookback < 10:
        return msgs
    sub = df[-lookback:]
    price = sub['Close']
    obv = sub['OBV']
    max_idx, min_idx = find_local_extrema(price, order=3)
    # check last two peaks for bearish divergence
    if len(max_idx) >= 2:
        p1, p2 = max_idx[-2], max_idx[-1]
        price_p1, price_p2 = price.iat[p1], price.iat[p2]
        obv_p1, obv_p2 = obv.iat[p1], obv.iat[p2]
        if price_p2 > price_p1 and obv_p2 <= obv_p1:
            # bearish divergence
            strength = abs(price_p2 - price_p1) / price_p1
            level = "弱" if strength < 0.02 else ("中等" if strength < 0.05 else "强")
            msgs.append(f"可能存在{level}的看跌量价背离（价格创出新高，但OBV未跟随）。")
    # check last two troughs for bullish divergence
    if len(min_idx) >= 2:
        t1, t2 = min_idx[-2], min_idx[-1]
        price_t1, price_t2 = price.iat[t1], price.iat[t2]
        obv_t1, obv_t2 = obv.iat[t1], obv.iat[t2]
        if price_t2 < price_t1 and obv_t2 >= obv_t1:
            strength = abs(price_t2 - price_t1) / price_t1
            level = "弱" if strength < 0.02 else ("中等" if strength < 0.05 else "强")
            msgs.append(f"可能存在{level}的看涨量价背离（价格创出新低，但OBV未确认下行）。")
    return msgs


def support_resistance(df: pd.DataFrame, n_lines=3):
    high_idx, low_idx = find_local_extrema(df['Close'], order=5)
    highs = sorted(df['Close'].iat[i] for i in high_idx)
    lows = sorted(df['Close'].iat[i] for i in low_idx)
    sr = {
        'resistance': highs[-n_lines:] if len(highs) >= n_lines else highs,
        'support': lows[:n_lines] if len(lows) >= n_lines else lows
    }
    return sr


def generate_time_series(df: pd.DataFrame):
    fig = make_time_series_fig(df)
    st.plotly_chart(fig, use_container_width=True)


def make_time_series_fig(df: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['Close'], name='Close', line=dict(color='royalblue')))
    fig.add_trace(go.Bar(x=df.index, y=df['Volume'], name='Volume', yaxis='y2', marker_color='lightgrey', opacity=0.5))
    fig.update_layout(
        yaxis=dict(title='Price'),
        yaxis2=dict(title='Volume', overlaying='y', side='right', showgrid=False, position=1.0, automargin=True),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )
    return fig


def plot_obv(df: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['Close'], name='Close', yaxis='y1'))
    fig.add_trace(go.Scatter(x=df.index, y=df['OBV'], name='OBV', yaxis='y2'))
    fig.update_layout(
        yaxis=dict(title='Price'),
        yaxis2=dict(title='OBV', overlaying='y', side='right', showgrid=False),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )
    st.plotly_chart(fig, use_container_width=True)


def plot_scatter(df: pd.DataFrame):
    df2 = df.dropna()
    c1 = df2['Volume'].corr(df2['Close'])
    c2 = df2['Volume'].corr(df2['Return'])
    col1, col2 = st.columns(2)
    with col1:
        st.subheader('成交量 vs 收盘价')
        try:
            fig = px.scatter(df2, x='Volume', y='Close', trendline='ols', labels={'Volume': '成交量', 'Close': '收盘价'})
        except Exception as e:
            # most likely statsmodels missing; fallback without trendline
            fig = px.scatter(df2, x='Volume', y='Close', labels={'Volume': '成交量', 'Close': '收盘价'})
            st.info('回归线不可用（缺少 statsmodels），已显示无回归线的散点图。')
        st.plotly_chart(fig, use_container_width=True)
        st.write(f'Pearson 相关系数: {c1:.4f}')
    with col2:
        st.subheader('成交量 vs 日收益率')
        try:
            fig = px.scatter(df2, x='Volume', y='Return', trendline='ols', labels={'Volume': '成交量', 'Return': '日收益率'})
        except Exception as e:
            fig = px.scatter(df2, x='Volume', y='Return', labels={'Volume': '成交量', 'Return': '日收益率'})
            st.info('回归线不可用（缺少 statsmodels），已显示无回归线的散点图。')
        st.plotly_chart(fig, use_container_width=True)
        st.write(f'Pearson 相关系数: {c2:.4f}')


def simple_trend_state(df: pd.DataFrame):
    # use MA crossovers and slope
    df2 = df.dropna()
    if len(df2) < 20:
        return '样本过短，无法判断趋势'
    ma_short = df2['Close'].rolling(20).mean()
    ma_long = df2['Close'].rolling(50).mean()
    s = '平稳'
    if ma_short.iloc[-1] > ma_long.iloc[-1]:
        s = '上升趋势偏强'
    elif ma_short.iloc[-1] < ma_long.iloc[-1]:
        s = '下降趋势偏强'
    # slope
    m = slope(df2['Close'].iloc[-60:])
    if abs(m) > 0 and (m / df2['Close'].mean()) > 0.001:
        s += '（短期斜率显著）'
    return s


def ask_openai_summary(text_prompt: str) -> str:
    # Safely obtain API key from env or Streamlit secrets (safe if no secrets present)
    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        try:
            if hasattr(st, 'secrets'):
                api_key = st.secrets.get('OPENAI_API_KEY')
        except Exception:
            api_key = None
    if not api_key:
        return '未检测到 OpenAI API Key，无法生成文字分析。如需启用，请将环境变量 OPENAI_API_KEY 设置到系统或通过 Streamlit secrets。'
    if openai is None:
        return 'openai 包未安装或不可用'
    try:
        openai.api_key = api_key
        # prefer ChatCompletion API when available
        Chat = getattr(openai, 'ChatCompletion', None)
        if Chat is not None and hasattr(Chat, 'create'):
            resp = Chat.create(
                model='gpt-3.5-turbo',
                messages=[{"role": "user", "content": text_prompt}],
                max_tokens=300,
                temperature=0.4,
            )
            return resp['choices'][0]['message']['content'].strip()
        # fallback to legacy Completion API
        Completion = getattr(openai, 'Completion', None)
        if Completion is not None and hasattr(Completion, 'create'):
            resp = Completion.create(engine='text-davinci-003', prompt=text_prompt, max_tokens=300, temperature=0.4)
            return resp['choices'][0]['text'].strip()
        return 'openai 包当前版本不支持 ChatCompletion 或 Completion API'
    except Exception as e:
        return f'调用 OpenAI 失败：{e}'

# --- Streamlit UI -----------------------------------------------------
st.title('量价分析器 📊')
st.markdown('输入股票代码与日期区间，自动获取历史价格/成交量，计算量价关系、OBV、背离并生成图表与简要解读。')

with st.sidebar:
    ticker = st.text_input('股票代码 (Ticker)', value='AAPL')
    today = date.today()
    default_start = today - timedelta(days=180)
    start_date = st.date_input('开始日期', value=default_start)
    end_date = st.date_input('结束日期', value=today)
    analyze = st.button('获取并分析')
    do_openai = st.checkbox('启用 OpenAI 文本解读（需要 OPENAI_API_KEY）', value=False)

if analyze:
    with st.spinner('获取历史数据...'):
        df = fetch_data(ticker, start_date, end_date + timedelta(days=1))
    if df.empty:
        st.error('未能获取到数据，请检查股票代码或时间区间。')
    else:
        st.success('获取成功！')
        df['OBV'] = compute_obv(df)
        st.subheader('基本信息')
        colA, colB, colC = st.columns(3)
        with colA:
            st.metric('最新收盘价', f"{df['Close'].iloc[-1]:.2f}")
        with colB:
            st.metric('期间收益率', f"{(df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100:.2f}%")
        with colC:
            st.metric('样本天数', len(df))

        # correlations
        corr_price = df['Volume'].corr(df['Close'])
        corr_return = df['Volume'].corr(df['Return'])
        st.subheader('相关性指标')
        st.write(f'- 成交量 & 收盘价 Pearson 相关系数: **{corr_price:.4f}**')
        st.write(f'- 成交量 & 日收益率 Pearson 相关系数: **{corr_return:.4f}**')

        # charts
        st.subheader('价格与成交量（双轴）')
        st.plotly_chart(make_time_series_fig(df), use_container_width=True)

        st.subheader('散点图')
        plot_scatter(df)

        st.subheader('OBV 指标与一致性判断')
        plot_obv(df)
        price_slope = slope(df['Close'].iloc[-60:])
        obv_slope = slope(df['OBV'].iloc[-60:])
        same_dir = (price_slope * obv_slope) > 0
        st.write(f'- 价格短期斜率: {price_slope:.4e}')
        st.write(f'- OBV 短期斜率: {obv_slope:.4e}')
        st.write('- 一致性判断: **' + ('一致（同向）' if same_dir else '不一致（可能存在背离）') + '**')

        # divergences
        div_msgs = detect_divergences(df)
        st.subheader('量价背离检测')
        if div_msgs:
            for m in div_msgs:
                st.warning(m)
        else:
            st.info('未检测到明显的局部量价背离。')

        # trend state and S/R
        st.subheader('趋势与支撑/阻力')
        ts = simple_trend_state(df)
        st.write(f'趋势判断：**{ts}**')
        sr = support_resistance(df, n_lines=3)
        if sr['resistance']:
            for r in sr['resistance']:
                st.write(f'- 阻力位: {r:.2f}')
        if sr['support']:
            for s in sr['support']:
                st.write(f'- 支撑位: {s:.2f}')

        # Add SR lines to chart
        fig = make_time_series_fig(df)
        for r in sr['resistance']:
            fig.add_hline(y=r, line=dict(color='red', dash='dash'))
        for s in sr['support']:
            fig.add_hline(y=s, line=dict(color='green', dash='dash'))
        st.plotly_chart(fig, use_container_width=True)

        # CSV download
        csv = df.to_csv().encode('utf-8')
        st.download_button('下载历史数据 CSV', data=csv, file_name=f'{ticker}_history.csv', mime='text/csv')

        # OpenAI analysis
        if do_openai:
            prompt = f"为下列股票量价分析生成一个简要的研究风格中文结论（3-4 句）：\n股票：{ticker}\n期间：{start_date} 到 {end_date}\n样本天数：{len(df)}\n收盘价：{df['Close'].iloc[0]:.2f} -> {df['Close'].iloc[-1]:.2f}\n收益率：{(df['Close'].iloc[-1]/df['Close'].iloc[0]-1)*100:.2f}%\n成交量-价格相关：{corr_price:.4f}\n成交量-收益率相关：{corr_return:.4f}\nOBV 与价格短期一致性：{'一致' if same_dir else '不一致'}\n检测到的背离：{';'.join(div_msgs) if div_msgs else '无明显背离'}\n趋势判断：{ts}\n请给出简短结论并提示风险要点。"
            with st.spinner('调用 OpenAI 生成解读...'):
                result = ask_openai_summary(prompt)
            st.subheader('AI 解读（来自 OpenAI）')
            st.write(result)

        st.success('分析完成')
