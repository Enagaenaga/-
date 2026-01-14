# 完全無料版 為替変動予測システム 詳細設計仕様書（Part 2）

## 6. モデル学習・管理詳細

### 6.1 予測タスク定義

| 項目 | 設定値 | 説明 |
|------|--------|------|
| **予測対象** | 4時間後の価格変化率 | `return_4h = (close_t+4 / close_t) - 1` |
| **タスク種別** | 回帰 | 連続値予測 |
| **補助タスク** | 方向分類 | 上昇/下落の二値分類 |
| **学習データ期間** | 過去1年（8,760時間分） | Walk-Forward用に分割 |
| **検証方法** | 時系列5-Fold CV | Gap付きWalk-Forward |

### 6.2 モデル学習 (trainer.py)

```python
"""
モデル学習モジュール
LightGBM + Optuna によるハイパーパラメータ最適化
"""
import lightgbm as lgb
import optuna
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from typing import Dict, Tuple, Optional
import joblib
import json
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class ForexModelTrainer:
    """為替予測モデル学習クラス"""
    
    def __init__(
        self,
        n_trials: int = 100,
        cv_splits: int = 5,
        gap: int = 4,  # 予測ホライズン分のギャップ
        model_dir: str = "models/trained"
    ):
        self.n_trials = n_trials
        self.cv_splits = cv_splits
        self.gap = gap
        self.model_dir = model_dir
        self.best_params: Dict = {}
        self.best_model: Optional[lgb.Booster] = None
    
    def optimize_hyperparameters(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> Dict:
        """Optunaでハイパーパラメータ最適化"""
        
        def objective(trial):
            params = {
                'objective': 'regression',
                'metric': 'rmse',
                'boosting_type': 'gbdt',
                'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
                'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 0.95),
                'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 0.95),
                'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 1.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 1.0, log=True),
                'verbose': -1,
            }
            
            # 時系列交差検証
            tscv = TimeSeriesSplit(n_splits=self.cv_splits, gap=self.gap)
            scores = []
            
            for train_idx, val_idx in tscv.split(X):
                X_train = X.iloc[train_idx]
                X_val = X.iloc[val_idx]
                y_train = y.iloc[train_idx]
                y_val = y.iloc[val_idx]
                
                train_data = lgb.Dataset(X_train, label=y_train)
                val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
                
                model = lgb.train(
                    params,
                    train_data,
                    num_boost_round=1000,
                    valid_sets=[val_data],
                    callbacks=[
                        lgb.early_stopping(50),
                        lgb.log_evaluation(0)
                    ]
                )
                
                pred = model.predict(X_val)
                
                # 方向的中率で評価
                direction_acc = ((pred > 0) == (y_val > 0)).mean()
                scores.append(direction_acc)
            
            return np.mean(scores)
        
        # Optuna最適化
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=True)
        
        self.best_params = study.best_params
        logger.info(f"最適パラメータ: {self.best_params}")
        logger.info(f"最高方向的中率: {study.best_value:.4f}")
        
        return self.best_params
    
    def train_final_model(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        params: Optional[Dict] = None
    ) -> lgb.Booster:
        """最終モデルを学習"""
        
        if params is None:
            params = self.best_params
        
        # 検証用に最後の1週間を分離
        val_size = 24 * 7
        X_train = X.iloc[:-val_size]
        X_val = X.iloc[-val_size:]
        y_train = y.iloc[:-val_size]
        y_val = y.iloc[-val_size:]
        
        full_params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'verbose': -1,
            **params
        }
        
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        self.best_model = lgb.train(
            full_params,
            train_data,
            num_boost_round=1500,
            valid_sets=[val_data],
            callbacks=[
                lgb.early_stopping(100),
                lgb.log_evaluation(100)
            ]
        )
        
        logger.info(f"最終モデル学習完了: {self.best_model.num_trees()} trees")
        
        return self.best_model
    
    def train_quantile_models(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        quantiles: list = [0.1, 0.5, 0.9]
    ) -> Dict[float, lgb.Booster]:
        """分位点回帰モデルを学習（信頼区間推定用）"""
        
        models = {}
        
        for q in quantiles:
            params = {
                'objective': 'quantile',
                'alpha': q,
                'boosting_type': 'gbdt',
                'verbose': -1,
                **self.best_params
            }
            
            train_data = lgb.Dataset(X, label=y)
            model = lgb.train(params, train_data, num_boost_round=500)
            models[q] = model
            
            logger.info(f"分位点 {q} モデル学習完了")
        
        return models
    
    def save_model(
        self,
        model: lgb.Booster,
        name: str,
        metadata: Dict = {}
    ) -> str:
        """モデルを保存"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = f"{self.model_dir}/{name}_{timestamp}.txt"
        meta_path = f"{self.model_dir}/{name}_{timestamp}_meta.json"
        
        # モデル保存
        model.save_model(model_path)
        
        # メタデータ保存
        full_metadata = {
            'name': name,
            'timestamp': timestamp,
            'num_trees': model.num_trees(),
            'params': self.best_params,
            **metadata
        }
        
        with open(meta_path, 'w') as f:
            json.dump(full_metadata, f, indent=2)
        
        logger.info(f"モデル保存: {model_path}")
        
        return model_path
```

### 6.3 モデル評価 (evaluator.py)

```python
"""
モデル評価モジュール
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """モデル評価クラス"""
    
    @staticmethod
    def calculate_metrics(
        y_true: pd.Series,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """各種評価指標を計算"""
        
        # RMSE
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        
        # MAE
        mae = np.mean(np.abs(y_true - y_pred))
        
        # 方向的中率
        direction_correct = ((y_pred > 0) == (y_true > 0))
        direction_accuracy = direction_correct.mean()
        
        # 予測が正しい方向の場合のリターン（シンプルなシャープレシオの代替）
        signed_returns = y_true * np.sign(y_pred)
        sharpe_approx = signed_returns.mean() / (signed_returns.std() + 1e-8) * np.sqrt(252 * 6)
        
        # 強い予測（上位/下位25%）の精度
        strong_positive_mask = y_pred > np.percentile(y_pred, 75)
        strong_negative_mask = y_pred < np.percentile(y_pred, 25)
        
        if strong_positive_mask.sum() > 0:
            strong_positive_acc = (y_true[strong_positive_mask] > 0).mean()
        else:
            strong_positive_acc = 0.0
        
        if strong_negative_mask.sum() > 0:
            strong_negative_acc = (y_true[strong_negative_mask] < 0).mean()
        else:
            strong_negative_acc = 0.0
        
        return {
            'rmse': rmse,
            'mae': mae,
            'direction_accuracy': direction_accuracy,
            'sharpe_approx': sharpe_approx,
            'strong_positive_accuracy': strong_positive_acc,
            'strong_negative_accuracy': strong_negative_acc,
        }
    
    @staticmethod
    def walk_forward_evaluation(
        model_trainer,
        X: pd.DataFrame,
        y: pd.Series,
        train_size: int = 24 * 365,  # 1年分
        test_size: int = 24 * 7,      # 1週間
        step_size: int = 24 * 7       # 1週間ずつスライド
    ) -> pd.DataFrame:
        """Walk-Forward検証"""
        
        results = []
        
        for start in range(0, len(X) - train_size - test_size, step_size):
            train_end = start + train_size
            test_end = train_end + test_size
            
            X_train = X.iloc[start:train_end]
            X_test = X.iloc[train_end:test_end]
            y_train = y.iloc[start:train_end]
            y_test = y.iloc[train_end:test_end]
            
            # モデル学習（簡易版、本番では最適化済みパラメータ使用）
            # import lightgbm as lgb  # 既にトップレベルでインポート済みと想定、もしくはここでインポートするなら関数内スコープで維持
            import lightgbm as lgb
            train_data = lgb.Dataset(X_train, label=y_train)
            model = lgb.train(
                {'objective': 'regression', 'verbose': -1},
                train_data,
                num_boost_round=300
            )
            
            pred = model.predict(X_test)
            metrics = ModelEvaluator.calculate_metrics(y_test, pred)
            
            results.append({
                'period_end': X_test.index[-1],
                **metrics
            })
            
            logger.info(f"Period: {X_test.index[-1]} - Direction Acc: {metrics['direction_accuracy']:.4f}")
        
        return pd.DataFrame(results)
```

---

## 7. 予測実行詳細

### 7.1 予測器 (predictor.py)

```python
"""
予測実行モジュール
"""
import lightgbm as lgb
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from datetime import datetime
import json
import logging

logger = logging.getLogger(__name__)

class ForexPredictor:
    """為替予測クラス"""
    
    def __init__(
        self,
        model_path: str,
        quantile_models: Optional[Dict[float, str]] = None
    ):
        self.model = lgb.Booster(model_file=model_path)
        
        self.quantile_models = {}
        if quantile_models:
            for q, path in quantile_models.items():
                self.quantile_models[q] = lgb.Booster(model_file=path)
    
    def predict(
        self,
        X: pd.DataFrame
    ) -> pd.DataFrame:
        """予測を実行"""
        
        predictions = pd.DataFrame(index=X.index)
        
        # メイン予測（中央値）
        predictions['prediction'] = self.model.predict(X)
        
        # 予測方向
        predictions['direction'] = np.where(
            predictions['prediction'] > 0, 'UP', 'DOWN'
        )
        
        # 分位点予測（信頼区間）
        if self.quantile_models:
            predictions['pred_lower'] = self.quantile_models[0.1].predict(X)
            predictions['pred_upper'] = self.quantile_models[0.9].predict(X)
            
            # 信頼度スコア（区間の狭さ）
            interval_width = predictions['pred_upper'] - predictions['pred_lower']
            predictions['confidence'] = 1 / (interval_width + 1e-6)
            predictions['confidence'] = (
                (predictions['confidence'] - predictions['confidence'].min()) /
                (predictions['confidence'].max() - predictions['confidence'].min() + 1e-8)
            )
        else:
            predictions['confidence'] = 0.5  # デフォルト
        
        # 強度分類
        abs_pred = np.abs(predictions['prediction'])
        try:
            p33 = np.percentile(abs_pred, 33)
            p66 = np.percentile(abs_pred, 66)
        except IndexError:
            p33, p66 = 0.001, 0.002 # データ不足時のデフォルト

        predictions['strength'] = pd.cut(
            abs_pred,
            bins=[-1, p33, p66, np.inf], # 0を含めるために-1から開始
            labels=['WEAK', 'MODERATE', 'STRONG']
        )
        
        return predictions
    
    def predict_latest(
        self,
        features: pd.DataFrame
    ) -> Dict:
        """最新の予測を取得"""
        
        latest = features.iloc[[-1]]
        pred = self.predict(latest)
        
        result = {
            'timestamp': str(latest.index[0]),
            'prediction': float(pred['prediction'].iloc[0]),
            'direction': pred['direction'].iloc[0],
            'confidence': float(pred['confidence'].iloc[0]),
            'strength': pred['strength'].iloc[0],
            'generated_at': datetime.utcnow().isoformat()
        }
        
        logger.info(f"予測結果: {result}")
        
        return result
    
    def save_predictions(
        self,
        predictions: pd.DataFrame,
        filepath: str
    ):
        """予測結果をJSONで保存"""
        
        # DataFrameをJSON形式に変換
        records = predictions.reset_index().to_dict(orient='records')
        
        # datetime を文字列に変換
        for record in records:
            for key, value in record.items():
                if isinstance(value, (pd.Timestamp, datetime)):
                    record[key] = value.isoformat()
        
        with open(filepath, 'w') as f:
            json.dump(records, f, indent=2)
        
        logger.info(f"予測結果保存: {filepath}")
```

---

## 8. GitHub Actions 自動化

### 8.1 日次データ更新 (.github/workflows/daily_data_update.yml)

```yaml
name: Daily Data Update

on:
  schedule:
    # 平日 JST 7:00 (UTC 22:00 前日)
    - cron: '0 22 * * 0-4'
  workflow_dispatch:

jobs:
  update-data:
    runs-on: ubuntu-latest
    
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4
      
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      
      - name: Update forex data
        env:
          FRED_API_KEY: ${{ secrets.FRED_API_KEY }}
          ALPHA_VANTAGE_KEY: ${{ secrets.ALPHA_VANTAGE_KEY }}
        run: |
          python -m src.pipeline.data_pipeline
      
      - name: Commit updated data
        run: |
          git config --local user.email "github-actions[bot]@users.noreply.github.com"
          git config --local user.name "github-actions[bot]"
          git add data/
          git diff --staged --quiet || git commit -m "📊 Update data $(date +%Y-%m-%d)"
          git push
```

### 8.2 週次モデル再学習 (.github/workflows/weekly_training.yml)

```yaml
name: Weekly Model Training

on:
  schedule:
    # 毎週日曜 JST 5:00 (UTC 土曜 20:00)
    - cron: '0 20 * * 6'
  workflow_dispatch:

jobs:
  train-model:
    runs-on: ubuntu-latest
    timeout-minutes: 60
    
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4
      
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      
      - name: Train model
        run: |
          python -m src.pipeline.train_pipeline --n-trials 50
      
      - name: Commit trained model
        run: |
          git config --local user.email "github-actions[bot]@users.noreply.github.com"
          git config --local user.name "github-actions[bot]"
          git add models/
          git diff --staged --quiet || git commit -m "🤖 Update model $(date +%Y-%m-%d)"
          git push
```

### 8.3 日次予測実行 (.github/workflows/daily_prediction.yml)

```yaml
name: Daily Prediction

on:
  schedule:
    # 平日 JST 8:00 (UTC 23:00 前日)
    - cron: '0 23 * * 0-4'
  workflow_dispatch:

jobs:
  predict:
    runs-on: ubuntu-latest
    
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4
      
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      
      - name: Run prediction
        run: |
          python -m src.pipeline.predict_pipeline
      
      - name: Commit predictions
        run: |
          git config --local user.email "github-actions[bot]@users.noreply.github.com"
          git config --local user.name "github-actions[bot]"
          git add data/predictions/
          git diff --staged --quiet || git commit -m "🔮 Update predictions $(date +%Y-%m-%d)"
          git push
```

---

## 9. ダッシュボード詳細

### 9.1 Streamlit アプリ (dashboard/app.py)

```python
"""
Streamlit ダッシュボード
Streamlit Community Cloud で無料ホスティング
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
from datetime import datetime, timedelta
from pathlib import Path

# ページ設定
st.set_page_config(
    page_title="為替予測ダッシュボード",
    page_icon="💹",
    layout="wide"
)

# データ読み込み
@st.cache_data(ttl=300)  # 5分キャッシュ
def load_predictions():
    with open("data/predictions/latest.json") as f:
        return json.load(f)

@st.cache_data(ttl=300)
def load_historical_data():
    return pd.read_parquet("data/processed/AUDJPY_1h.parquet")

@st.cache_data(ttl=300)
def load_performance():
    return pd.read_csv("data/predictions/performance_history.csv", parse_dates=['date'])

# ヘッダー
st.title("💹 AUD/JPY 為替予測ダッシュボード")
st.markdown("**完全無料版** - LightGBMによる4時間先予測")

# 最新予測表示
st.header("🔮 最新予測")
predictions = load_predictions()

col1, col2, col3, col4 = st.columns(4)

with col1:
    direction = predictions.get('direction', 'N/A')
    direction_color = "🟢" if direction == "UP" else "🔴"
    st.metric(
        label="予測方向",
        value=f"{direction_color} {direction}"
    )

with col2:
    pred_value = predictions.get('prediction', 0) * 100
    st.metric(
        label="予測変化率",
        value=f"{pred_value:+.3f}%"
    )

with col3:
    confidence = predictions.get('confidence', 0) * 100
    st.metric(
        label="信頼度",
        value=f"{confidence:.1f}%"
    )

with col4:
    strength = predictions.get('strength', 'N/A')
    st.metric(
        label="シグナル強度",
        value=strength
    )

st.caption(f"更新時刻: {predictions.get('generated_at', 'N/A')}")

# 価格チャート
st.header("📈 価格チャート")

df = load_historical_data()
df_recent = df.tail(24 * 7)  # 直近1週間

fig = make_subplots(
    rows=2, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.03,
    row_heights=[0.7, 0.3]
)

# ローソク足チャート
fig.add_trace(
    go.Candlestick(
        x=df_recent.index,
        open=df_recent['open'],
        high=df_recent['high'],
        low=df_recent['low'],
        close=df_recent['close'],
        name='AUD/JPY'
    ),
    row=1, col=1
)

# RSI
fig.add_trace(
    go.Scatter(
        x=df_recent.index,
        y=df_recent.get('rsi_14', [50]*len(df_recent)),
        name='RSI(14)',
        line=dict(color='purple')
    ),
    row=2, col=1
)

fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

fig.update_layout(
    title="AUD/JPY 1時間足",
    height=600,
    xaxis_rangeslider_visible=False
)

st.plotly_chart(fig, use_container_width=True)

# パフォーマンス推移
st.header("📊 予測パフォーマンス")

performance = load_performance()

col1, col2 = st.columns(2)

with col1:
    fig_acc = px.line(
        performance,
        x='date',
        y='direction_accuracy',
        title='方向的中率の推移'
    )
    fig_acc.add_hline(y=0.5, line_dash="dash", line_color="gray", annotation_text="ランダム(50%)")
    st.plotly_chart(fig_acc, use_container_width=True)

with col2:
    avg_acc = performance['direction_accuracy'].mean()
    recent_acc = performance['direction_accuracy'].tail(30).mean()
    
    st.metric(
        label="全期間平均精度",
        value=f"{avg_acc*100:.1f}%"
    )
    st.metric(
        label="直近30日平均精度",
        value=f"{recent_acc*100:.1f}%",
        delta=f"{(recent_acc - avg_acc)*100:+.1f}%"
    )

# 特徴量重要度
st.header("🔍 特徴量重要度（上位10）")

with open("models/trained/feature_importance.json") as f:
    importance = json.load(f)

importance_df = pd.DataFrame(importance).head(10)

fig_imp = px.bar(
    importance_df,
    x='importance',
    y='feature',
    orientation='h',
    title='特徴量重要度'
)
fig_imp.update_layout(yaxis={'categoryorder': 'total ascending'})
st.plotly_chart(fig_imp, use_container_width=True)

# フッター
st.markdown("---")
st.markdown("""
**免責事項**: 本ダッシュボードは教育・研究目的で提供されています。
投資判断の根拠としての使用は推奨しません。
""")
```

---

## 10. 設定ファイル

### 10.1 メイン設定 (configs/config.yaml)

```yaml
# 完全無料版 為替予測システム 設定ファイル

# データ取得設定
data:
  currency_pairs:
    - AUDJPY
  intervals:
    - 1h
  history_period: 2y
  
  # データソース
  sources:
    forex:
      primary: yfinance
      secondary: alpha_vantage
    macro:
      us: fred
      jp: manual_csv
      au: manual_csv

# 特徴量設定
features:
  warmup_period: 200
  target_count: 40
  selection_method: combined

# モデル設定
model:
  prediction_horizon: 4  # 4時間先予測
  train_size_days: 365
  validation_size_hours: 168  # 1週間
  
  # Optuna設定
  optuna:
    n_trials: 100
    cv_splits: 5
    gap: 4

# パス設定
paths:
  data_raw: data/raw
  data_processed: data/processed
  data_features: data/features
  predictions: data/predictions
  models: models/trained
  mlflow: models/mlflow

# ログ設定
logging:
  level: INFO
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
```

### 10.2 依存パッケージ (requirements.txt)

```
# Core
python>=3.11

# Data Processing
pandas>=2.0.0
numpy>=1.24.0
pyarrow>=12.0.0

# Data Collection
yfinance>=0.2.30
fredapi>=0.5.0
requests>=2.31.0

# Technical Analysis
pandas-ta>=0.3.14b

# Machine Learning
lightgbm>=4.0.0
optuna>=3.3.0
scikit-learn>=1.3.0

# NLP (Sentiment)
transformers>=4.30.0
torch>=2.0.0

# Model Management
mlflow>=2.9.0

# Dashboard
streamlit>=1.28.0
plotly>=5.17.0

# Utilities
pyyaml>=6.0.0
python-dotenv>=1.0.0

# Testing
pytest>=7.4.0
pytest-cov>=4.1.0
```

---

## 11. 期待性能と制約

### 11.1 期待される精度

| 指標 | 目標値 | 最低許容値 |
|------|--------|------------|
| 方向的中率 | 55-60% | 52% |
| RMSE | < 0.5% | < 0.8% |
| 強シグナル精度 | > 60% | > 55% |

### 11.2 システム制約

| 制約 | 値 | 対策 |
|------|-----|------|
| API呼び出し | 25回/日 (Alpha Vantage) | バッチ処理で効率化 |
| GitHub Actions | 2,000分/月 | 必要最小限の実行 |
| Streamlit | 1GBメモリ | 軽量なデータ処理 |
| データ履歴 | 1時間足: 2年分 | 日足との組み合わせ |

### 11.3 運用スケジュール

| タスク | 実行タイミング | 所要時間 |
|--------|----------------|----------|
| データ更新 | 平日 7:00 JST | 約5分 |
| 予測実行 | 平日 8:00 JST | 約3分 |
| モデル再学習 | 週1回（日曜） | 約30-60分 |

---

## 12. 将来の拡張計画

### Phase 1 (現在): MVP

- [x] 単一通貨ペア（AUD/JPY）対応
- [x] 4時間先予測
- [x] 基本的なテクニカル指標

### Phase 2 (3ヶ月後): 機能拡張

- [ ] 複数通貨ペア対応（USD/JPY, EUR/JPY追加）
- [ ] センチメント分析の本格導入
- [ ] アラート通知（Discord/LINE）

### Phase 3 (6ヶ月後): 高度化

- [ ] アンサンブルモデル
- [ ] 経済イベント対応
- [ ] バックテストフレームワーク

---

**作成完了日**: 2026年1月12日
