# 信用风险评估系统

基于 Streamlit 和 Scikit-learn 构建的交互式信用风险评估可视化系统。

## 功能特点
- 用户登录/注册（密码加密）
- 信用数据录入与实时预测
- 信用评分仪表盘展示
- 特征重要性分析
- 预测历史记录（MySQL存储）

## 环境要求
- Python 3.8+
- MySQL 5.7+

## 安装与运行
```bash
pip install -r requirements.txt
# 修改 app.py 中的数据库密码
streamlit run app.py