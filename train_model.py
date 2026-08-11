import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score


class CreditRiskSystem:
    def __init__(self, data_path: str = "data/german.data"):
        self.data_path = Path(data_path)
        self.df = None
        self.model = None
        self.preprocessor = None
        self.numeric_features = []
        self.categorical_features = []

    def load_data(self) -> pd.DataFrame:
        print("正在加载数据...")
        if not self.data_path.exists():
            raise FileNotFoundError(f"找不到数据文件: {self.data_path}")
        col_names = [
            'status', 'duration', 'credit_history', 'purpose', 'credit_amount',
            'savings', 'employment', 'installment_rate', 'personal_status',
            'other_parties', 'residence_since', 'property', 'age', 'other_plans',
            'housing', 'existing_credits', 'job', 'people_liable', 'telephone',
            'foreign_worker', 'target'
        ]
        self.df = pd.read_csv(
            self.data_path, sep=r'\s+', header=None, names=col_names,
            encoding='latin-1', engine='python'
        )
        print(f"数据加载成功: {self.df.shape[0]} 行, {self.df.shape[1]} 列")
        return self.df

    def preprocess_data(self) -> pd.DataFrame:
        print("正在预处理数据...")
        if self.df is None:
            raise ValueError("请先加载数据")
        self.df['target'] = self.df['target'].map({1: 1, 2: 0})
        X = self.df.drop('target', axis=1)
        self.numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        self.categorical_features = X.select_dtypes(include=['object']).columns.tolist()
        print(f"数值特征: {len(self.numeric_features)} 个")
        print(f"分类特征: {len(self.categorical_features)} 个")
        print(f"好信用比例: {self.df['target'].mean():.2%}")
        return self.df

    def save_processed_data(self, output_path: str = "data/german_credit_cleaned.csv"):
        if self.df is None:
            raise ValueError("数据未加载")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"已保存处理后的数据至: {output_path}")
        stats_path = output_path.parent / "data_statistics.txt"
        with open(stats_path, 'w', encoding='utf-8') as f:
            f.write(f"数据统计信息 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*50 + "\n")
            f.write(f"数据形状: {self.df.shape}\n")
            f.write(f"好信用比例: {self.df['target'].mean():.2%}\n")
            f.write(f"数值特征数: {len(self.numeric_features)}\n")
            f.write(f"分类特征数: {len(self.categorical_features)}\n")
            f.write("\n数值特征统计:\n")
            f.write(str(self.df[self.numeric_features].describe()) + "\n")
        print(f"数据统计信息已保存至: {stats_path}")

    def train_model(self, test_size: float = 0.2, random_state: int = 42):
        print("正在训练模型...")
        if self.df is None:
            raise ValueError("请先加载和预处理数据")
        X = self.df.drop('target', axis=1)
        y = self.df['target']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        print(f"训练集: {X_train.shape[0]} 样本")
        print(f"测试集: {X_test.shape[0]} 样本")
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), self.numeric_features),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), self.categorical_features)
            ])
        model = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_split=5,
            min_samples_leaf=2, random_state=random_state, n_jobs=-1
        )
        self.model = Pipeline(steps=[('preprocessor', self.preprocessor), ('classifier', model)])
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        print(f"模型训练完成")
        print(f"测试集准确率: {accuracy:.2%}")
        print(f"测试集AUC: {auc:.2%}")
        print("\n分类报告:")
        print(classification_report(y_test, y_pred, target_names=['坏信用', '好信用']))
        return self.model

    def save_model(self, model_path: str = "models/credit_risk_model.pkl"):
        if self.model is None:
            raise ValueError("请先训练模型")
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, model_path)
        print(f"模型已保存至: {model_path}")
        feature_info = {
            'numeric_features': self.numeric_features,
            'categorical_features': self.categorical_features,
            'model_type': 'RandomForestClassifier',
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        feature_info_path = model_path.parent / "feature_info.pkl"
        joblib.dump(feature_info, feature_info_path)
        print(f"特征信息已保存至: {feature_info_path}")

    def run_full_pipeline(self):
        print("="*50)
        print("开始运行信用风险评估系统完整流程")
        print("="*50)
        try:
            self.load_data()
            self.preprocess_data()
            self.save_processed_data()
            self.train_model()
            self.save_model()
            print("\n" + "="*50)
            print("系统初始化完成！")
            print("="*50)
            print("\n下一步操作:")
            print("1. 运行 Streamlit 应用: streamlit run app.py")
            print("2. 查看数据统计: data/data_statistics.txt")
            print("3. 模型文件: models/credit_risk_model.pkl")
        except Exception as e:
            print(f"\n流程执行失败: {e}")
            import traceback
            traceback.print_exc()


def main():
    # 获取当前脚本所在目录（D:\信用风险\风险）
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "german.data")
    print(f"数据文件路径: {data_path}")
    system = CreditRiskSystem(data_path)
    system.run_full_pipeline()


if __name__ == "__main__":
    main()