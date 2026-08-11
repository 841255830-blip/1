import streamlit as st
import pandas as pd
import numpy as np
import os
import json
import pymysql
import bcrypt
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from typing import Tuple, Optional
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

DB_CONFIG = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': 'MYSQL_PASSWORD',   #
    'database': 'credit_risk',     # 数据库名（自动创建）
    'charset': 'utf8mb4',
    'autocommit': True,
    'connect_timeout': 10
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ================= 数据库连接（缓存+自动重连） =================
@st.cache_resource(ttl=3600, show_spinner=False)
def get_db_connection():
    """获取数据库连接，自动重连"""
    try:
        conn = pymysql.connect(**DB_CONFIG)
        conn.ping(reconnect=True)
        return conn
    except Exception as e:
        st.error(f"数据库连接失败: {e}")
        return None

def init_database():
    """自动创建数据库和表（首次运行）"""
    # 1. 连接到 mysql 系统库（确保可以执行 CREATE DATABASE）
    try:
        temp_conn = pymysql.connect(
            host=DB_CONFIG['host'],
            port=DB_CONFIG['port'],
            user=DB_CONFIG['user'],
            password=DB_CONFIG['password'],
            database='mysql',
            charset='utf8mb4'
        )
        cursor = temp_conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        temp_conn.commit()
        cursor.close()
        temp_conn.close()
    except Exception as e:
        st.error(f"创建数据库失败: {e}")
        return False

    # 2. 连接到目标数据库并创建表
    conn = get_db_connection()
    if conn is None:
        return False
    try:
        with conn.cursor() as cursor:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    username VARCHAR(50) UNIQUE NOT NULL,
                    password_hash VARCHAR(255) NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    user_id INT NOT NULL,
                    prediction_time DATETIME NOT NULL,
                    input_data_json TEXT NOT NULL,
                    prediction_result INT NOT NULL,
                    confidence FLOAT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                )
            """)
            # 插入默认管理员 root/root（如果不存在）
            cursor.execute("SELECT id FROM users WHERE username = 'root'")
            if not cursor.fetchone():
                hashed = bcrypt.hashpw('root'.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
                cursor.execute("INSERT INTO users (username, password_hash) VALUES (%s, %s)", ('root', hashed))
                conn.commit()
        return True
    except Exception as e:
        st.error(f"初始化表失败: {e}")
        return False

def execute_query(query, params=None, fetch=False):
    conn = get_db_connection()
    if conn is None:
        return None if fetch else False
    try:
        conn.ping(reconnect=True)
        with conn.cursor() as cursor:
            cursor.execute(query, params or ())
            if fetch:
                return cursor.fetchall()
            else:
                conn.commit()
                return True
    except Exception as e:
        st.error(f"数据库操作失败: {e}")
        return None if fetch else False

def register_user(username: str, password: str) -> bool:
    hashed = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
    try:
        result = execute_query("INSERT INTO users (username, password_hash) VALUES (%s, %s)", (username, hashed), fetch=False)
        return bool(result)
    except Exception:
        st.error("用户名已存在或注册失败")
        return False

def login_user(username: str, password: str) -> Optional[int]:
    rows = execute_query("SELECT id, password_hash FROM users WHERE username = %s", (username,), fetch=True)
    if rows and bcrypt.checkpw(password.encode('utf-8'), rows[0][1].encode('utf-8')):
        return rows[0][0]
    else:
        st.error("用户名或密码错误")
        return None

def save_prediction_to_db(user_id: int, input_df: pd.DataFrame, prediction: int, confidence: float):
    input_dict = input_df.iloc[0].to_dict()
    for k, v in input_dict.items():
        if isinstance(v, (np.integer, np.floating)):
            input_dict[k] = float(v)
        elif isinstance(v, np.bool_):
            input_dict[k] = bool(v)
    input_json = json.dumps(input_dict, ensure_ascii=False)
    now = datetime.now()
    execute_query(
        "INSERT INTO prediction_history (user_id, prediction_time, input_data_json, prediction_result, confidence) VALUES (%s, %s, %s, %s, %s)",
        (user_id, now, input_json, int(prediction), float(confidence)),
        fetch=False
    )

def get_user_history(user_id: int, limit: int = 10) -> pd.DataFrame:
    conn = get_db_connection()
    if conn is None:
        return pd.DataFrame()
    try:
        conn.ping(reconnect=True)
        query = """
            SELECT id, prediction_time, prediction_result, confidence, input_data_json
            FROM prediction_history
            WHERE user_id = %s
            ORDER BY prediction_time DESC
            LIMIT %s
        """
        df = pd.read_sql(query, conn, params=(user_id, limit))
        return df
    except Exception as e:
        st.error(f"查询历史失败: {e}")
        return pd.DataFrame()

# ================= 数据加载与模型 =================
@st.cache_data
def load_data() -> Optional[pd.DataFrame]:
    cleaned_path = os.path.join(BASE_DIR, "data", "german_credit_cleaned.csv")
    raw_path = os.path.join(BASE_DIR, "data", "german.data")
    if os.path.exists(cleaned_path):
        df = pd.read_csv(cleaned_path)
        if 'target' not in df.columns and 'class' in df.columns:
            df = df.rename(columns={'class': 'target'})
        if 'target' in df.columns:
            df['target'] = df['target'].astype(int)
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].astype(str)
        return df
    elif os.path.exists(raw_path):
        col_names = ['status','duration','credit_history','purpose','credit_amount','savings',
                     'employment','installment_rate','personal_status','other_parties','residence_since',
                     'property','age','other_plans','housing','existing_credits','job','people_liable',
                     'telephone','foreign_worker','class']
        df = pd.read_csv(raw_path, sep=r'\s+', header=None, names=col_names, engine='python')
        df = df.rename(columns={'class': 'target'})
        df['target'] = df['target'].map({1:1, 2:0})
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].astype(str)
        return df
    else:
        st.error("未找到数据文件，请确保 data/german.data 或 data/german_credit_cleaned.csv 存在")
        return None

@st.cache_resource
def get_model(df: pd.DataFrame):
    model_path = os.path.join(BASE_DIR, "models", "credit_risk_model.pkl")
    info_path = os.path.join(BASE_DIR, "models", "feature_info.pkl")
    if os.path.exists(model_path) and os.path.exists(info_path):
        try:
            model = joblib.load(model_path)
            info = joblib.load(info_path)
            st.sidebar.success("已加载预训练模型")
            return model, info['numeric_features'], info['categorical_features']
        except:
            pass
    st.sidebar.info("训练新模型中...")
    X = df.drop('target', axis=1)
    y = df['target']
    num = X.select_dtypes(include=['int64','float64']).columns.tolist()
    cat = X.select_dtypes(include=['object']).columns.tolist()
    preprocessor = ColumnTransformer([('num', StandardScaler(), num), ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat)])
    clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    pipeline = Pipeline([('pre', preprocessor), ('clf', clf)])
    pipeline.fit(X, y)
    acc = accuracy_score(y, pipeline.predict(X))
    st.sidebar.success(f"训练完成，准确率: {acc:.2%}")
    return pipeline, num, cat

# ================= 以下为界面函数 =================
CODE_TO_CHINESE = {
    'A11': '<0 德国马克', 'A12': '0-200 德国马克', 'A13': '>=200 德国马克', 'A14': '无支票账户',
    'A30': '无信用记录或全部还清', 'A31': '现有信用记录全部还清', 'A32': '现有信用记录无逾期',
    'A33': '有逾期记录但已还清', 'A34': '有严重逾期记录',
    'A40': '新车', 'A41': '二手车', 'A42': '家具或设备', 'A43': '收音机或电视',
    'A44': '家用电器', 'A45': '维修', 'A46': '教育', 'A47': '度假', 'A48': '再培训',
    'A49': '商业', 'A410': '其他',
    'A61': '少于100德国马克', 'A62': '100-500德国马克', 'A63': '500-1000德国马克',
    'A64': '1000德国马克以上', 'A65': '未知或没有储蓄',
    'A71': '失业', 'A72': '少于1年', 'A73': '1至4年', 'A74': '4至7年', 'A75': '7年以上',
    'A91': '男性：离婚或分居', 'A92': '女性：离婚、分居或已婚', 'A93': '男性：单身',
    'A94': '男性：已婚或丧偶', 'A95': '女性：单身',
    'A101': '无', 'A102': '共同申请人', 'A103': '担保人',
    'A121': '房地产', 'A122': '建房协会储蓄或人寿保险', 'A123': '汽车或其他', 'A124': '未知或无财产',
    'A141': '银行', 'A142': '商店', 'A143': '无',
    'A151': '租房', 'A152': '自有住房', 'A153': '免费住房',
    'A171': '失业或非居民无技能', 'A172': '居民无技能', 'A173': '有技能员工或官员', 'A174': '管理层、自雇或高资质',
    'A191': '无', 'A192': '有',
    'A201': '是', 'A202': '否'
}

COLUMN_TO_CHINESE = {
    'status': '现有支票状态', 'duration': '贷款期限(月)', 'credit_history': '信用记录',
    'purpose': '贷款目的', 'credit_amount': '贷款金额(德国马克)', 'savings': '储蓄状况',
    'employment': '就业年限', 'installment_rate': '分期支付率(百分比)', 'personal_status': '个人状态',
    'other_parties': '其他当事人', 'residence_since': '现住址居住年限', 'property': '财产状况',
    'age': '年龄', 'other_plans': '其他还款计划', 'housing': '住房情况',
    'existing_credits': '现有银行信贷数', 'job': '职业', 'people_liable': '抚养人数',
    'telephone': '电话注册', 'foreign_worker': '外籍员工'
}

def translate_code_to_chinese(code: str) -> str:
    return CODE_TO_CHINESE.get(code, code)

def translate_column_to_chinese(column: str) -> str:
    return COLUMN_TO_CHINESE.get(column, column)

def create_select_options(codes: list) -> tuple:
    options = []
    code_to_chinese = {}
    chinese_to_code = {}
    for code in codes:
        chinese_label = translate_code_to_chinese(code)
        options.append(chinese_label)
        code_to_chinese[code] = chinese_label
        chinese_to_code[chinese_label] = code
    return options, code_to_chinese, chinese_to_code

def display_applicant_profile(input_df: pd.DataFrame, input_mappings: dict):
    st.subheader("申请人画像预览")
    rows = []
    for col, value in input_df.iloc[0].items():
        chinese_col = translate_column_to_chinese(col)
        if col in input_mappings:
            code_to_chinese, _ = input_mappings[col]
            chinese_value = code_to_chinese.get(str(value), str(value))
        else:
            chinese_value = str(value)
        if col == 'credit_amount':
            chinese_value = f"{int(value):,} 德国马克"
        elif col == 'duration':
            chinese_value = f"{value} 个月"
        elif col == 'age':
            chinese_value = f"{value} 岁"
        elif col == 'installment_rate':
            chinese_value = f"{value}%"
        elif col in ['existing_credits', 'people_liable', 'residence_since']:
            chinese_value = f"{value} 个"
        rows.append({"字段": chinese_col, "值": chinese_value})
    df_display = pd.DataFrame(rows)
    st.dataframe(df_display, use_container_width=True, hide_index=True)

def display_evaluation_results(model_pipeline, input_df: pd.DataFrame, user_id: int):
    st.subheader("评估结果")
    try:
        prediction = model_pipeline.predict(input_df)[0]
        proba = model_pipeline.predict_proba(input_df)[0][1]
        col1, col2 = st.columns(2)
        with col1:
            if prediction == 1:
                st.markdown('<div style="background: linear-gradient(135deg, #2ecc71, #27ae60); color: white; padding: 20px; border-radius: 10px;">', unsafe_allow_html=True)
                st.markdown("### 批准贷款")
                st.markdown("**信用评级**: 良好")
                st.markdown("**风险等级**: 低风险")
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.markdown('<div style="background: linear-gradient(135deg, #f093fb, #f5576c); color: white; padding: 20px; border-radius: 10px;">', unsafe_allow_html=True)
                st.markdown("### 拒绝贷款")
                st.markdown("**信用评级**: 不良")
                st.markdown("**风险等级**: 高风险")
                st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=proba * 100,
                title={'text': "信用评分"},
                delta={'reference': 50},
                gauge={'axis': {'range': [0, 100]}, 'bar': {'color': '#2ecc71' if prediction==1 else '#e74c3c'},
                       'steps': [{'range': [0, 30], 'color': '#fadbd8'},
                                 {'range': [30, 70], 'color': '#fcf3cf'},
                                 {'range': [70, 100], 'color': '#d5f5e3'}],
                       'threshold': {'value': 50, 'line': {'color': 'red'}}}))
            fig.update_layout(height=300)
            st.plotly_chart(fig, width='stretch')
        st.metric("好信用置信度", f"{proba:.2%}")
        save_prediction_to_db(user_id, input_df, prediction, proba)
    except Exception as e:
        st.error(f"预测失败: {e}")

def get_feature_display_name(feat_name: str) -> str:
    if '_' in feat_name and feat_name.split('_')[0] in COLUMN_TO_CHINESE:
        base, code = feat_name.split('_', 1)
        chinese_base = COLUMN_TO_CHINESE.get(base, base)
        chinese_code = CODE_TO_CHINESE.get(code, code)
        return f"{chinese_base}: {chinese_code}"
    else:
        return COLUMN_TO_CHINESE.get(feat_name, feat_name)

def create_input_form() -> Tuple[pd.DataFrame, dict]:
    mappings = {}
    with st.sidebar.expander("基本信息", expanded=True):
        opts, c2c, rev = create_select_options(['A11','A12','A13','A14'])
        sel = st.selectbox("现有支票状态", opts)
        status = rev[sel]
        mappings['status'] = (c2c, rev)
        duration = st.slider("贷款期限 (月)", 1, 72, 12)
        opts, c2c, rev = create_select_options(['A30','A31','A32','A33','A34'])
        sel = st.selectbox("信用记录", opts)
        credit_history = rev[sel]
        mappings['credit_history'] = (c2c, rev)
        opts, c2c, rev = create_select_options(['A40','A41','A42','A43','A44','A45','A46','A47','A48','A49','A410'])
        sel = st.selectbox("贷款目的", opts)
        purpose = rev[sel]
        mappings['purpose'] = (c2c, rev)
        credit_amount = st.number_input("贷款金额 (德国马克)", 1, 20000, 5000)
    with st.sidebar.expander("财务状况"):
        opts, c2c, rev = create_select_options(['A61','A62','A63','A64','A65'])
        sel = st.selectbox("储蓄状况", opts)
        savings = rev[sel]
        mappings['savings'] = (c2c, rev)
        opts, c2c, rev = create_select_options(['A71','A72','A73','A74','A75'])
        sel = st.selectbox("就业年限", opts)
        employment = rev[sel]
        mappings['employment'] = (c2c, rev)
        installment_rate = st.slider("分期支付率 (百分比)", 1, 4, 2)
    with st.sidebar.expander("个人信息"):
        opts, c2c, rev = create_select_options(['A91','A92','A93','A94','A95'])
        sel = st.selectbox("个人状态", opts)
        personal_status = rev[sel]
        mappings['personal_status'] = (c2c, rev)
        opts, c2c, rev = create_select_options(['A101','A102','A103'])
        sel = st.selectbox("其他当事人", opts)
        other_parties = rev[sel]
        mappings['other_parties'] = (c2c, rev)
        residence_since = st.slider("现住址居住年限", 1, 4, 2)
        opts, c2c, rev = create_select_options(['A121','A122','A123','A124'])
        sel = st.selectbox("财产状况", opts)
        property = rev[sel]
        mappings['property'] = (c2c, rev)
        age = st.slider("年龄", 18, 75, 30)
    with st.sidebar.expander("住房与工作"):
        opts, c2c, rev = create_select_options(['A141','A142','A143'])
        sel = st.selectbox("其他还款计划", opts)
        other_plans = rev[sel]
        mappings['other_plans'] = (c2c, rev)
        opts, c2c, rev = create_select_options(['A151','A152','A153'])
        sel = st.selectbox("住房情况", opts)
        housing = rev[sel]
        mappings['housing'] = (c2c, rev)
        existing_credits = st.slider("现有银行信贷数", 1, 4, 1)
        opts, c2c, rev = create_select_options(['A171','A172','A173','A174'])
        sel = st.selectbox("职业", opts)
        job = rev[sel]
        mappings['job'] = (c2c, rev)
        people_liable = st.slider("抚养人数", 1, 2, 1)
        opts, c2c, rev = create_select_options(['A191','A192'])
        sel = st.selectbox("电话注册", opts)
        telephone = rev[sel]
        mappings['telephone'] = (c2c, rev)
        opts, c2c, rev = create_select_options(['A201','A202'])
        sel = st.selectbox("外籍员工", opts)
        foreign_worker = rev[sel]
        mappings['foreign_worker'] = (c2c, rev)
    data = { 'status': status, 'duration': duration, 'credit_history': credit_history,
             'purpose': purpose, 'credit_amount': credit_amount, 'savings': savings,
             'employment': employment, 'installment_rate': installment_rate,
             'personal_status': personal_status, 'other_parties': other_parties,
             'residence_since': residence_since, 'property': property, 'age': age,
             'other_plans': other_plans, 'housing': housing, 'existing_credits': existing_credits,
             'job': job, 'people_liable': people_liable, 'telephone': telephone,
             'foreign_worker': foreign_worker }
    return pd.DataFrame(data, index=[0]), mappings

def login_register_page():
    st.markdown('<p style="font-size:2rem; text-align:center;">信用风险评估系统</p>', unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["登录", "注册"])
    with tab1:
        username = st.text_input("用户名")
        password = st.text_input("密码", type="password")
        if st.button("登录"):
            if username and password:
                user_id = login_user(username, password)
                if user_id:
                    st.session_state['logged_in'] = True
                    st.session_state['user_id'] = user_id
                    st.session_state['username'] = username
                    st.rerun()
            else:
                st.warning("请输入用户名和密码")
    with tab2:
        new_username = st.text_input("新用户名")
        new_password = st.text_input("新密码", type="password")
        confirm_password = st.text_input("确认密码", type="password")
        if st.button("注册"):
            if not new_username or not new_password:
                st.warning("用户名和密码不能为空")
            elif new_password != confirm_password:
                st.error("两次输入的密码不一致")
            else:
                if register_user(new_username, new_password):
                    st.success("注册成功，请登录")
                else:
                    st.error("注册失败，用户名可能已存在")

def main_app():
    st.sidebar.title(f"欢迎，{st.session_state['username']}")
    if st.sidebar.button("退出登录"):
        for key in ['logged_in', 'user_id', 'username']:
            st.session_state.pop(key, None)
        st.rerun()
    df = load_data()
    if df is None:
        st.stop()
    model, num_cols, cat_cols = get_model(df)
    input_df, mappings = create_input_form()
    col_left, col_right = st.columns([1, 3])
    with col_left:
        display_applicant_profile(input_df, mappings)
    with col_right:
        display_evaluation_results(model, input_df, st.session_state['user_id'])
    st.markdown("---")
    st.subheader("深度分析与数据洞察")
    tab1, tab2, tab3 = st.tabs(["特征重要性", "数据分布", "决策分析"])
    with tab1:
        try:
            classifier = model.named_steps.get('clf', model.named_steps.get('classifier'))
            if classifier is None:
                classifier = model.named_steps[list(model.named_steps.keys())[-1]]
            preprocessor = model.named_steps.get('pre', model.named_steps.get('preprocessor'))
            importances = classifier.feature_importances_
            ohe = None
            for name, trans in preprocessor.named_transformers_.items():
                if isinstance(trans, OneHotEncoder):
                    ohe = trans
                    break
            if ohe:
                cat_feature_names = ohe.get_feature_names_out(cat_cols)
            else:
                cat_feature_names = cat_cols
            all_names = np.concatenate([num_cols, cat_feature_names])
            imp_df = pd.DataFrame({'原始特征': all_names, '重要性': importances}).sort_values('重要性', ascending=False).head(15)
            imp_df['特征名称'] = imp_df['原始特征'].apply(get_feature_display_name)
            fig = px.bar(imp_df, x='重要性', y='特征名称', orientation='h', title='最重要的15个特征', color='重要性')
            fig.update_layout(yaxis={'categoryorder': 'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.warning(f"无法显示特征重要性: {e}")
    with tab2:
        col_a, col_b = st.columns(2)
        with col_a:
            fig = px.histogram(df, x='credit_amount', color='target', nbins=30, title='贷款金额分布',
                               color_discrete_map={1:'#2ecc71',0:'#e74c3c'},
                               labels={'credit_amount':'贷款金额(德国马克)'})
            fig.for_each_trace(lambda t: t.update(name='好信用' if t.name=='1' else '坏信用'))
            fig.add_vline(x=input_df['credit_amount'].iloc[0], line_dash='dash', line_color='blue', annotation_text='当前申请人')
            st.plotly_chart(fig, use_container_width=True)
        with col_b:
            df_box = df.copy()
            df_box['信用状态'] = df_box['target'].map({1:'好信用',0:'坏信用'})
            fig = px.box(df_box, x='信用状态', y='age', color='信用状态', title='年龄分布',
                         color_discrete_map={'好信用':'#2ecc71','坏信用':'#e74c3c'})
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    with tab3:
        df_scatter = df.copy()
        df_scatter['信用状态'] = df_scatter['target'].map({1:'好信用',0:'坏信用'})
        fig = px.scatter(df_scatter, x='age', y='credit_amount', color='信用状态', title='年龄与贷款金额分布',
                         color_discrete_map={'好信用':'#2ecc71','坏信用':'#e74c3c'}, opacity=0.5,
                         labels={'age':'年龄','credit_amount':'贷款金额(德国马克)'})
        fig.add_scatter(x=[input_df['age'].iloc[0]], y=[input_df['credit_amount'].iloc[0]],
                        mode='markers', marker=dict(size=20, symbol='star', color='blue'), name='当前申请人')
        fig.add_shape(type='rect', x0=df['age'].quantile(0.25), y0=df['credit_amount'].quantile(0.25),
                      x1=df['age'].quantile(0.75), y1=df['credit_amount'].quantile(0.75),
                      line=dict(color='RoyalBlue', width=2, dash='dot'), fillcolor='LightSkyBlue', opacity=0.2)
        st.plotly_chart(fig, use_container_width=True)
        st.info("蓝色星星代表当前申请人。绿色为好信用，红色为坏信用。蓝色虚线区域表示低风险区域。")
    with st.expander("模型性能详情"):
        X_all = df.drop('target', axis=1)
        y_all = df['target']
        y_pred_all = model.predict(X_all)
        acc = accuracy_score(y_all, y_pred_all)
        col1, col2, col3 = st.columns(3)
        col1.metric("准确率", f"{acc:.2%}")
        col2.metric("好信用比例", f"{df['target'].mean():.2%}")
        col3.metric("数据量", f"{len(df):,}")
        report = classification_report(y_all, y_pred_all, output_dict=True)
        report_cn = {}
        for k, v in report.items():
            if k == 'accuracy':
                report_cn['准确率'] = v
            elif k == 'macro avg':
                report_cn['宏平均'] = v
            elif k == 'weighted avg':
                report_cn['加权平均'] = v
            else:
                report_cn['坏信用' if k=='0' else ('好信用' if k=='1' else k)] = v
        report_df = pd.DataFrame(report_cn).transpose()
        report_df = report_df.rename(columns={'precision':'精确率','recall':'召回率','f1-score':'F1分数','support':'样本数'})
        st.dataframe(report_df.style.format("{:.2f}"), use_container_width=True)
    st.sidebar.markdown("---")
    st.sidebar.subheader("我的预测历史")
    if st.sidebar.button("刷新"):
        st.rerun()
    history = get_user_history(st.session_state['user_id'], limit=10)
    if not history.empty:
        history['预测时间'] = pd.to_datetime(history['prediction_time']).dt.strftime('%Y-%m-%d %H:%M:%S')
        history['结果'] = history['prediction_result'].map({1:'批准',0:'拒绝'})
        history['置信度'] = history['confidence'].apply(lambda x: f"{x:.2%}")
        st.sidebar.dataframe(history[['预测时间','结果','置信度']], use_container_width=True, hide_index=True)
    else:
        st.sidebar.info("暂无预测记录")
    st.markdown("---")
    st.markdown('<div style="text-align:center; color:#666;"><p>© 2024 信用风险评估系统 | 基于 UCI German Credit Data | 支持用户登录</p></div>', unsafe_allow_html=True)

# ================= 入口 =================
st.set_page_config(page_title="信用风险评估系统", page_icon=None, layout="wide")
if not init_database():
    st.stop()
if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
if st.session_state['logged_in']:
    main_app()
else:
    login_register_page()