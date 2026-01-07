# 🎈 Blank app template

这是一个基于 Streamlit 的交互式股票量价分析应用。用户输入股票代码和起止日期后，系统会自动获取历史价格与成交量数据，并生成量价相关性、OBV 指标、散点图、背离提示、趋势判断与支撑/阻力可视化，同时可调用 OpenAI API 生成简短研究型文字解读。

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://blank-app-template.streamlit.app/)

## 运行指南 🔧

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 启动应用：

```bash
streamlit run streamlit_app.py
```

3. （可选）如果要启用 OpenAI 文本解读功能，请将你的 API Key 设置为环境变量 `OPENAI_API_KEY`，或使用 Streamlit secrets。示例（Linux/macOS）：

```bash
export OPENAI_API_KEY="sk-..."
```

## 使用建议与注意事项 ⚠️

- 数据来源为 Yahoo Finance（yfinance），在极少数情况下可能无法返回完整时间序列。
- 自动背离检测使用局部极值方法并依赖于样本长度，判断为辅助提示而非绝对信号，建议结合其他指标与风险管理。
- OpenAI 生成的文本仅做研究型参考，不构成任何投资建议。

---

如果你希望我为该应用添加更多指标（如 RSI、成交量均线、回归通道等），或者把图表导出为图片/报告，告诉我具体需求，我会继续实现。
