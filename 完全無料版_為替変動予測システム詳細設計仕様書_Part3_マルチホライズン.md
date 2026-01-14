# 完全無料版 為替変動予測システム 詳細設計仕様書（Part 3）

## マルチホライズン予測機能

---

## 1. 機能概要

### 1.1 目的

ユーザーが任意の予測ホライズン（予測対象の時間軸）を選択できる機能を実装し、
短期から中長期まで柔軟な予測を可能にする。

### 1.2 対応ホライズン

| ホライズンID | 説明 | データ粒度 | 無料データ制約 |
|--------------|------|------------|----------------|
| `1h` | 1時間先 | 1時間足 | ✅ 2年分取得可能 |
| `4h` | 4時間先 | 1時間足 | ✅ 2年分取得可能 |
| `1d` | 1日先（24時間） | 1時間足 or 日足 | ✅ 2年分取得可能 |
| `1w` | 1週間先 | 日足 | ✅ 10年以上取得可能 |
| `1M` | 1か月先（約30日） | 週足 or 日足 | ✅ 10年以上取得可能 |

### 1.3 ホライズンによる特性の違い

| ホライズン | ノイズ影響 | 予測難易度 | 推奨用途 |
|------------|------------|------------|----------|
| 1時間 | 高 | 高 | スキャルピング参考 |
| 4時間 | 中 | 中 | デイトレード参考 |
| 1日 | 低 | 中 | スイングトレード参考 |
| 1週間 | 最低 | 低〜中 | ポジショントレード参考 |
| 1か月 | 最低 | 低 | 長期投資・マクロ分析参考 |

---

## 2. アーキテクチャ設計

### 2.1 マルチホライズン対応構成

```
┌─────────────────────────────────────────────────────────────────┐
│                        データ取得層                              │
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│  │ 1時間足データ │    │ 日足データ    │    │ マクロ経済   │      │
│  │ (2年分)      │    │ (10年分)     │    │ データ       │      │
│  └──────────────┘    └──────────────┘    └──────────────┘      │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                    特徴量エンジニアリング層                      │
│                                                                 │
│  各ホライズン専用の特徴量セットを生成                            │
│  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐               │
│  │1h特徴量│  │4h特徴量│  │1d特徴量│  │1w特徴量│               │
│  └────────┘  └────────┘  └────────┘  └────────┘               │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                    モデル学習・管理層                            │
│                                                                 │
│  ホライズンごとに独立したモデルを学習・管理                      │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐               │
│  │Model_1h    │  │Model_4h    │  │Model_1d    │...            │
│  │(LightGBM)  │  │(LightGBM)  │  │(LightGBM)  │               │
│  └────────────┘  └────────────┘  └────────────┘               │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                    予測・統合層                                  │
│                                                                 │
│  ユーザー選択に応じたホライズンの予測を返却                      │
│  複数ホライズンの整合性チェック（オプション）                    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. モジュール設計

### 3.1 ホライズン設定クラス (horizon_config.py)

```python
"""
予測ホライズン設定モジュール
"""
from dataclasses import dataclass
from typing import List, Dict
from enum import Enum

class HorizonType(Enum):
    """予測ホライズンの種類"""
    H1 = "1h"    # 1時間先
    H4 = "4h"    # 4時間先
    D1 = "1d"    # 1日先
    W1 = "1w"    # 1週間先
    M1 = "1M"    # 1か月先

@dataclass
class HorizonConfig:
    """各ホライズンの設定"""
    horizon_id: str
    horizon_hours: int          # 予測先の時間数
    data_interval: str          # 使用するデータ間隔
    data_period: str            # 必要なデータ期間
    lookback_periods: int       # 特徴量計算に必要な過去バー数
    warmup_periods: int         # ウォームアップ期間
    
    # 特徴量パラメータ
    ema_periods: List[int]      # EMA期間のリスト
    rsi_period: int             # RSI期間
    atr_period: int             # ATR期間
    
    # 学習パラメータ
    train_size_periods: int     # 学習データサイズ（バー数）
    validation_size_periods: int # 検証データサイズ

# ホライズン設定の定義
HORIZON_CONFIGS: Dict[str, HorizonConfig] = {
    "1h": HorizonConfig(
        horizon_id="1h",
        horizon_hours=1,
        data_interval="1h",
        data_period="2y",
        lookback_periods=200,
        warmup_periods=200,
        ema_periods=[5, 10, 20, 50],
        rsi_period=14,
        atr_period=14,
        train_size_periods=24 * 365,      # 約1年分
        validation_size_periods=24 * 7,    # 1週間
    ),
    "4h": HorizonConfig(
        horizon_id="4h",
        horizon_hours=4,
        data_interval="1h",
        data_period="2y",
        lookback_periods=200,
        warmup_periods=200,
        ema_periods=[10, 20, 50, 100],
        rsi_period=14,
        atr_period=14,
        train_size_periods=24 * 365,
        validation_size_periods=24 * 7,
    ),
    "1d": HorizonConfig(
        horizon_id="1d",
        horizon_hours=24,
        data_interval="1h",
        data_period="2y",
        lookback_periods=200,
        warmup_periods=200,
        ema_periods=[20, 50, 100, 200],
        rsi_period=14,
        atr_period=14,
        train_size_periods=24 * 365,
        validation_size_periods=24 * 14,   # 2週間
    ),
    "1w": HorizonConfig(
        horizon_id="1w",
        horizon_hours=24 * 7,
        data_interval="1d",
        data_period="10y",
        lookback_periods=200,
        warmup_periods=200,
        ema_periods=[10, 20, 50, 200],
        rsi_period=14,
        atr_period=14,
        train_size_periods=365 * 3,        # 3年分
        validation_size_periods=30,        # 1ヶ月
    ),
    "1M": HorizonConfig(
        horizon_id="1M",
        horizon_hours=24 * 30,              # 約1か月（30日）
        data_interval="1w",                 # 週足データを使用
        data_period="10y",
        lookback_periods=100,               # 週足100本 ≒ 約2年
        warmup_periods=52,                  # 週足52本 = 1年
        ema_periods=[4, 13, 26, 52],        # 週足用（1か月, 四半期, 半年, 1年）
        rsi_period=14,
        atr_period=14,
        train_size_periods=52 * 5,          # 5年分
        validation_size_periods=12,         # 約3ヶ月
    ),
}

def get_horizon_config(horizon_id: str) -> HorizonConfig:
    """ホライズン設定を取得"""
    if horizon_id not in HORIZON_CONFIGS:
        raise ValueError(f"未対応のホライズン: {horizon_id}. 対応: {list(HORIZON_CONFIGS.keys())}")
    return HORIZON_CONFIGS[horizon_id]

def get_available_horizons() -> List[str]:
    """利用可能なホライズン一覧を取得"""
    return list(HORIZON_CONFIGS.keys())
```

### 3.2 マルチホライズン特徴量計算 (multi_horizon_features.py)

```python
"""
マルチホライズン対応特徴量計算モジュール
"""
import pandas as pd
import numpy as np
import pandas_ta as ta
from typing import Dict, Tuple
from .horizon_config import HorizonConfig, get_horizon_config
import logging

logger = logging.getLogger(__name__)

class MultiHorizonFeatureCalculator:
    """マルチホライズン対応特徴量計算クラス"""
    
    def __init__(self):
        self.feature_cache: Dict[str, pd.DataFrame] = {}
    
    def calculate_features(
        self,
        df: pd.DataFrame,
        horizon_id: str
    ) -> pd.DataFrame:
        """
        指定ホライズン用の特徴量を計算
        
        Args:
            df: OHLCVデータ
            horizon_id: ホライズンID ('1h', '4h', '1d', '1w')
        
        Returns:
            特徴量DataFrame
        """
        config = get_horizon_config(horizon_id)
        features = pd.DataFrame(index=df.index)
        
        # === ホライズン固有のリターン計算 ===
        # 短期リターン（予測ホライズンの1/4, 1/2, 1倍, 2倍）
        horizon_bars = self._hours_to_bars(config.horizon_hours, config.data_interval)
        
        for multiplier in [0.25, 0.5, 1, 2]:
            period = max(1, int(horizon_bars * multiplier))
            features[f'return_{multiplier}x'] = df['close'].pct_change(period)
        
        # === 移動平均（ホライズンに応じた期間） ===
        for period in config.ema_periods:
            features[f'ema_{period}'] = ta.ema(df['close'], length=period)
            features[f'price_ema_{period}_ratio'] = df['close'] / features[f'ema_{period}']
        
        # トレンド強度: 短期EMA/長期EMA
        short_ema = config.ema_periods[0]
        long_ema = config.ema_periods[-1]
        features['ema_trend_ratio'] = features[f'ema_{short_ema}'] / features[f'ema_{long_ema}']
        
        # === モメンタム指標 ===
        features['rsi'] = ta.rsi(df['close'], length=config.rsi_period)
        
        macd = ta.macd(df['close'])
        features['macd'] = macd['MACD_12_26_9']
        features['macd_signal'] = macd['MACDs_12_26_9']
        features['macd_hist'] = macd['MACDh_12_26_9']
        
        stoch = ta.stoch(df['high'], df['low'], df['close'])
        features['stoch_k'] = stoch['STOCHk_14_3_3']
        features['stoch_d'] = stoch['STOCHd_14_3_3']
        
        # === ボラティリティ指標 ===
        features['atr'] = ta.atr(df['high'], df['low'], df['close'], length=config.atr_period)
        features['atr_pct'] = features['atr'] / df['close']
        
        # ボラティリティ変化率（ホライズンに応じて）
        vol_change_period = max(1, horizon_bars // 2)
        features['atr_change'] = features['atr'].pct_change(vol_change_period)
        
        # ボリンジャーバンド
        bb = ta.bbands(df['close'], length=20)
        features['bb_width'] = (bb['BBU_20_2.0'] - bb['BBL_20_2.0']) / df['close']
        features['bb_position'] = (df['close'] - bb['BBL_20_2.0']) / (bb['BBU_20_2.0'] - bb['BBL_20_2.0'])
        
        # === トレンド指標 ===
        features['adx'] = ta.adx(df['high'], df['low'], df['close'])['ADX_14']
        
        # === 時間特徴量 ===
        if config.data_interval == "1h":
            features['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
            features['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
        
        features['dow_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 5)
        features['dow_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 5)
        
        if config.data_interval == "1d" or horizon_id == "1w":
            features['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
            features['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)
        
        # === ターゲット変数（学習用） ===
        features[f'target_return_{horizon_id}'] = df['close'].pct_change(horizon_bars).shift(-horizon_bars)
        features[f'target_direction_{horizon_id}'] = (features[f'target_return_{horizon_id}'] > 0).astype(int)
        
        # ウォームアップ期間を除外
        features = features.iloc[config.warmup_periods:]
        
        logger.info(f"特徴量計算完了 [{horizon_id}]: {len(features.columns)}個")
        
        # キャッシュに保存
        self.feature_cache[horizon_id] = features
        
        return features
    
    def _hours_to_bars(self, hours: int, interval: str) -> int:
        """時間をバー数に変換"""
        if interval == "1h":
            return hours
        elif interval == "4h":
            return hours // 4
        elif interval == "1d":
            return hours // 24
        else:
            return hours
    
    def calculate_all_horizons(
        self,
        df_1h: pd.DataFrame,
        df_1d: pd.DataFrame
    ) -> Dict[str, pd.DataFrame]:
        """全ホライズンの特徴量を一括計算"""
        results = {}
        
        # 1時間足ベースのホライズン
        for horizon_id in ['1h', '4h', '1d']:
            results[horizon_id] = self.calculate_features(df_1h, horizon_id)
        
        # 日足ベースのホライズン
        results['1w'] = self.calculate_features(df_1d, '1w')
        
        return results
```

### 3.3 マルチホライズンモデル管理 (multi_horizon_model.py)

```python
"""
マルチホライズン対応モデル管理モジュール
"""
import lightgbm as lgb
import pandas as pd
import numpy as np
from typing import Dict, Optional, List
from pathlib import Path
import json
from datetime import datetime
from .horizon_config import HorizonConfig, get_horizon_config, get_available_horizons
import logging

logger = logging.getLogger(__name__)

class MultiHorizonModelManager:
    """マルチホライズンモデル管理クラス"""
    
    def __init__(self, model_dir: str = "models/trained"):
        self.model_dir = Path(model_dir)
        self.models: Dict[str, lgb.Booster] = {}
        self.quantile_models: Dict[str, Dict[float, lgb.Booster]] = {}
        self.model_metadata: Dict[str, Dict] = {}
    
    def train_model(
        self,
        horizon_id: str,
        X: pd.DataFrame,
        y: pd.Series,
        best_params: Optional[Dict] = None
    ) -> lgb.Booster:
        """
        指定ホライズンのモデルを学習
        """
        config = get_horizon_config(horizon_id)
        
        # デフォルトパラメータ
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
        }
        
        if best_params:
            params.update(best_params)
        
        # 学習/検証分割
        val_size = config.validation_size_periods
        X_train, X_val = X.iloc[:-val_size], X.iloc[-val_size:]
        y_train, y_val = y.iloc[:-val_size], y.iloc[-val_size:]
        
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        model = lgb.train(
            params,
            train_data,
            num_boost_round=1500,
            valid_sets=[val_data],
            callbacks=[
                lgb.early_stopping(100),
                lgb.log_evaluation(100)
            ]
        )
        
        self.models[horizon_id] = model
        
        # メタデータ保存
        self.model_metadata[horizon_id] = {
            'horizon_id': horizon_id,
            'trained_at': datetime.now().isoformat(),
            'num_trees': model.num_trees(),
            'feature_names': list(X.columns),
            'params': params
        }
        
        logger.info(f"モデル学習完了 [{horizon_id}]: {model.num_trees()} trees")
        
        return model
    
    def train_all_horizons(
        self,
        features_dict: Dict[str, pd.DataFrame],
        optimize: bool = False
    ) -> Dict[str, lgb.Booster]:
        """全ホライズンのモデルを学習"""
        
        for horizon_id, features in features_dict.items():
            config = get_horizon_config(horizon_id)
            target_col = f'target_return_{horizon_id}'
            
            if target_col not in features.columns:
                logger.warning(f"ターゲット列が見つかりません: {target_col}")
                continue
            
            # 欠損値を除外
            valid_mask = features[target_col].notna()
            X = features.loc[valid_mask].drop(columns=[
                col for col in features.columns if col.startswith('target_')
            ])
            y = features.loc[valid_mask, target_col]
            
            self.train_model(horizon_id, X, y)
        
        return self.models
    
    def predict(
        self,
        horizon_id: str,
        X: pd.DataFrame
    ) -> pd.DataFrame:
        """
        指定ホライズンの予測を実行
        """
        if horizon_id not in self.models:
            raise ValueError(f"モデルが存在しません: {horizon_id}")
        
        model = self.models[horizon_id]
        
        predictions = pd.DataFrame(index=X.index)
        predictions['horizon'] = horizon_id
        predictions['prediction'] = model.predict(X)
        predictions['direction'] = np.where(predictions['prediction'] > 0, 'UP', 'DOWN')
        
        # 強度分類
        abs_pred = np.abs(predictions['prediction'])
        try:
            p33 = np.percentile(abs_pred, 33)
            p66 = np.percentile(abs_pred, 66)
        except IndexError:
            p33, p66 = 0.001, 0.002 # データ不足時のデフォルト

        predictions['strength'] = pd.cut(
            abs_pred,
            bins=[-1, p33, p66, np.inf],
            labels=['WEAK', 'MODERATE', 'STRONG']
        )
        
        return predictions
    
    def predict_all_horizons(
        self,
        features_dict: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """全ホライズンの予測を実行"""
        results = {}
        
        for horizon_id in self.models.keys():
            if horizon_id not in features_dict:
                continue
            
            features = features_dict[horizon_id]
            X = features.drop(columns=[
                col for col in features.columns if col.startswith('target_')
            ], errors='ignore')
            
            results[horizon_id] = self.predict(horizon_id, X)
        
        return results
    
    def save_models(self):
        """全モデルを保存"""
        for horizon_id, model in self.models.items():
            model_path = self.model_dir / f"model_{horizon_id}.txt"
            meta_path = self.model_dir / f"model_{horizon_id}_meta.json"
            
            model.save_model(str(model_path))
            
            with open(meta_path, 'w') as f:
                json.dump(self.model_metadata[horizon_id], f, indent=2)
            
            logger.info(f"モデル保存: {model_path}")
    
    def load_models(self, horizon_ids: Optional[List[str]] = None):
        """モデルを読み込み"""
        if horizon_ids is None:
            horizon_ids = get_available_horizons()
        
        for horizon_id in horizon_ids:
            model_path = self.model_dir / f"model_{horizon_id}.txt"
            meta_path = self.model_dir / f"model_{horizon_id}_meta.json"
            
            if model_path.exists():
                self.models[horizon_id] = lgb.Booster(model_file=str(model_path))
                
                if meta_path.exists():
                    with open(meta_path) as f:
                        self.model_metadata[horizon_id] = json.load(f)
                
                logger.info(f"モデル読み込み: {model_path}")
            else:
                logger.warning(f"モデルファイルが見つかりません: {model_path}")
```

---

## 4. API・ダッシュボード拡張

### 4.1 ホライズン選択UI (dashboard/app.py 拡張)

```python
"""
マルチホライズン対応ダッシュボード
"""
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from pathlib import Path

# ページ設定
st.set_page_config(
    page_title="為替予測ダッシュボード",
    page_icon="💹",
    layout="wide"
)

# ホライズン設定
HORIZON_LABELS = {
    "1h": "1時間先",
    "4h": "4時間先",
    "1d": "1日先",
    "1w": "1週間先",
    "1M": "1か月先"
}

# サイドバー: ホライズン選択
st.sidebar.header("⚙️ 予測設定")

selected_horizon = st.sidebar.selectbox(
    "予測ホライズン",
    options=list(HORIZON_LABELS.keys()),
    format_func=lambda x: f"{HORIZON_LABELS[x]} ({x})",
    index=1  # デフォルト: 4時間
)

# 複数ホライズン比較モード
compare_mode = st.sidebar.checkbox("複数ホライズン比較", value=False)

if compare_mode:
    compare_horizons = st.sidebar.multiselect(
        "比較するホライズン",
        options=list(HORIZON_LABELS.keys()),
        default=["1h", "4h", "1d"]
    )

# メインコンテンツ
st.title("💹 AUD/JPY 為替予測ダッシュボード")

# データ読み込み
@st.cache_data(ttl=300)
def load_predictions(horizon: str):
    filepath = Path(f"data/predictions/{horizon}/latest.json")
    if filepath.exists():
        with open(filepath) as f:
            return json.load(f)
    return None

@st.cache_data(ttl=300)
def load_all_predictions():
    results = {}
    for h in HORIZON_LABELS.keys():
        pred = load_predictions(h)
        if pred:
            results[h] = pred
    return results

# 単一ホライズン表示
if not compare_mode:
    st.header(f"🔮 予測結果: {HORIZON_LABELS[selected_horizon]}")
    
    pred = load_predictions(selected_horizon)
    
    if pred:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            direction = pred.get('direction', 'N/A')
            icon = "🟢" if direction == "UP" else "🔴"
            st.metric("予測方向", f"{icon} {direction}")
        
        with col2:
            value = pred.get('prediction', 0) * 100
            st.metric("予測変化率", f"{value:+.3f}%")
        
        with col3:
            conf = pred.get('confidence', 0) * 100
            st.metric("信頼度", f"{conf:.1f}%")
        
        with col4:
            strength = pred.get('strength', 'N/A')
            st.metric("シグナル強度", strength)
        
        st.caption(f"予測対象時刻: {pred.get('target_time', 'N/A')}")
        st.caption(f"更新時刻: {pred.get('generated_at', 'N/A')}")
    else:
        st.warning(f"予測データがありません: {selected_horizon}")

# 複数ホライズン比較表示
else:
    st.header("📊 マルチホライズン比較")
    
    all_preds = load_all_predictions()
    
    # 比較テーブル
    comparison_data = []
    for h in compare_horizons:
        if h in all_preds:
            pred = all_preds[h]
            comparison_data.append({
                'ホライズン': HORIZON_LABELS[h],
                '予測方向': pred.get('direction', 'N/A'),
                '変化率 (%)': f"{pred.get('prediction', 0) * 100:+.3f}",
                '信頼度 (%)': f"{pred.get('confidence', 0) * 100:.1f}",
                '強度': pred.get('strength', 'N/A')
            })
    
    if comparison_data:
        df_comp = pd.DataFrame(comparison_data)
        
        # 方向の一致度表示
        directions = [d['予測方向'] for d in comparison_data]
        if len(set(directions)) == 1 and 'N/A' not in directions:
            st.success(f"✅ 全ホライズンが同じ方向 ({directions[0]}) を予測しています")
        else:
            st.warning("⚠️ ホライズンによって予測方向が異なります")
        
        st.dataframe(df_comp, use_container_width=True)
        
        # 視覚化
        fig = go.Figure()
        
        for h in compare_horizons:
            if h in all_preds:
                pred_val = all_preds[h].get('prediction', 0) * 100
                color = 'green' if pred_val > 0 else 'red'
                fig.add_trace(go.Bar(
                    name=HORIZON_LABELS[h],
                    x=[HORIZON_LABELS[h]],
                    y=[pred_val],
                    marker_color=color
                ))
        
        fig.update_layout(
            title="ホライズン別 予測変化率",
            yaxis_title="予測変化率 (%)",
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("比較データがありません")

# パフォーマンス比較
st.header("📈 ホライズン別パフォーマンス")

@st.cache_data(ttl=600)
def load_performance_all():
    results = {}
    for h in HORIZON_LABELS.keys():
        filepath = Path(f"data/predictions/{h}/performance.csv")
        if filepath.exists():
            results[h] = pd.read_csv(filepath, parse_dates=['date'])
    return results

perf_data = load_performance_all()

if perf_data:
    fig_perf = go.Figure()
    
    for h, df in perf_data.items():
        fig_perf.add_trace(go.Scatter(
            x=df['date'],
            y=df['direction_accuracy'].rolling(7).mean(),
            mode='lines',
            name=f"{HORIZON_LABELS[h]} (7日移動平均)"
        ))
    
    fig_perf.add_hline(y=0.5, line_dash="dash", line_color="gray", 
                       annotation_text="ランダム (50%)")
    
    fig_perf.update_layout(
        title="ホライズン別 方向的中率の推移",
        xaxis_title="日付",
        yaxis_title="方向的中率",
        yaxis_tickformat=".0%"
    )
    
    st.plotly_chart(fig_perf, use_container_width=True)
else:
    st.info("パフォーマンスデータがまだありません")

# ホライズン選択ガイド
with st.expander("📖 ホライズン選択ガイド"):
    st.markdown("""
    | ホライズン | 推奨用途 | 特徴 |
    |------------|----------|------|
    | **1時間** | スキャルピング参考 | ノイズが多いがタイミング判断に有用 |
    | **4時間** | デイトレード参考 | バランスの良い予測精度 |
    | **1日** | スイングトレード参考 | 安定した予測、イベント影響を反映 |
    | **1週間** | ポジショントレード参考 | マクロトレンドを捉える |
    
    **💡 ヒント**: 複数ホライズンが同じ方向を示している場合、より信頼性が高い可能性があります。
    """)
```

---

## 5. 設定ファイル更新

### 5.1 config.yaml 追加設定

```yaml
# マルチホライズン設定
horizons:
  enabled:
    - 1h
    - 4h
    - 1d
    - 1w
  
  default: 4h
  
  # ホライズン固有設定（デフォルト上書き用）
  overrides:
    1h:
      optuna_trials: 50      # 短いホライズンは過学習しやすいため少なめ
    1w:
      optuna_trials: 100     # 長いホライズンは十分な試行を
      train_size_years: 5    # より長い学習期間

# 予測保存設定
predictions:
  save_format: json
  history_days: 90           # 予測履歴保存日数
  
  # ホライズン別ディレクトリ
  directories:
    1h: data/predictions/1h
    4h: data/predictions/4h
    1d: data/predictions/1d
    1w: data/predictions/1w
```

---

## 6. GitHub Actions 更新

### 6.1 マルチホライズン対応予測ワークフロー

```yaml
name: Multi-Horizon Daily Prediction

on:
  schedule:
    - cron: '0 23 * * 0-4'   # 平日 JST 8:00
  workflow_dispatch:
    inputs:
      horizons:
        description: '予測するホライズン (カンマ区切り)'
        required: false
        default: '1h,4h,1d,1w'

jobs:
  predict:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        horizon: [1h, 4h, 1d, 1w]
    
    steps:
      - uses: actions/checkout@v4
      
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'
      
      - name: Install dependencies
        run: pip install -r requirements.txt
      
      - name: Run prediction for ${{ matrix.horizon }}
        run: |
          python -m src.pipeline.predict_pipeline --horizon ${{ matrix.horizon }}
      
      - name: Upload predictions
        uses: actions/upload-artifact@v4
        with:
          name: predictions-${{ matrix.horizon }}
          path: data/predictions/${{ matrix.horizon }}/
  
  commit:
    needs: predict
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Download all predictions
        uses: actions/download-artifact@v4
        with:
          path: data/predictions/
          pattern: predictions-*
          merge-multiple: true
      
      - name: Commit predictions
        run: |
          git config --local user.email "github-actions[bot]@users.noreply.github.com"
          git config --local user.name "github-actions[bot]"
          git add data/predictions/
          git diff --staged --quiet || git commit -m "🔮 Multi-horizon predictions $(date +%Y-%m-%d)"
          git push
```

---

## 7. CLI インターフェース

### 7.1 予測実行コマンド (src/cli.py)

```python
"""
CLI インターフェース
"""
import argparse
from typing import Optional, List
from .pipeline.predict_pipeline import run_prediction
from .pipeline.train_pipeline import run_training
from .models.multi_horizon_model import MultiHorizonModelManager
from .features.horizon_config import get_available_horizons
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="為替予測システム CLI")
    subparsers = parser.add_subparsers(dest="command", help="コマンド")
    
    # 予測コマンド
    predict_parser = subparsers.add_parser("predict", help="予測を実行")
    predict_parser.add_argument(
        "--horizon", "-H",
        type=str,
        choices=get_available_horizons(),
        default="4h",
        help="予測ホライズン (default: 4h)"
    )
    predict_parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="全ホライズンで予測"
    )
    
    # 学習コマンド
    train_parser = subparsers.add_parser("train", help="モデルを学習")
    train_parser.add_argument(
        "--horizon", "-H",
        type=str,
        choices=get_available_horizons(),
        help="学習するホライズン (省略時: 全て)"
    )
    train_parser.add_argument(
        "--optimize", "-o",
        action="store_true",
        help="ハイパーパラメータ最適化を実行"
    )
    train_parser.add_argument(
        "--n-trials",
        type=int,
        default=100,
        help="Optuna試行回数"
    )
    
    # ホライズン一覧
    subparsers.add_parser("horizons", help="利用可能なホライズン一覧")
    
    args = parser.parse_args()
    
    if args.command == "predict":
        if args.all:
            logger.info("全ホライズンで予測を実行...")
            for h in get_available_horizons():
                run_prediction(horizon_id=h)
        else:
            logger.info(f"予測を実行: {args.horizon}")
            run_prediction(horizon_id=args.horizon)
    
    elif args.command == "train":
        if args.horizon:
            logger.info(f"モデル学習: {args.horizon}")
            run_training(
                horizon_id=args.horizon,
                optimize=args.optimize,
                n_trials=args.n_trials
            )
        else:
            logger.info("全ホライズンのモデル学習...")
            for h in get_available_horizons():
                run_training(
                    horizon_id=h,
                    optimize=args.optimize,
                    n_trials=args.n_trials
                )
    
    elif args.command == "horizons":
        print("利用可能なホライズン:")
        for h in get_available_horizons():
            print(f"  - {h}")
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
```

### 7.2 使用例

```bash
# 4時間先予測を実行
python -m src.cli predict --horizon 4h

# 全ホライズンで予測
python -m src.cli predict --all

# 1日先モデルを最適化付きで学習
python -m src.cli train --horizon 1d --optimize --n-trials 100

# 利用可能なホライズン一覧
python -m src.cli horizons
```

---

## 8. 整合性チェック機能

### 8.1 マルチホライズン整合性分析 (consistency_analyzer.py)

```python
"""
マルチホライズン予測の整合性分析
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

class ConsistencyAnalyzer:
    """予測整合性分析クラス"""
    
    def analyze_direction_consistency(
        self,
        predictions: Dict[str, pd.DataFrame]
    ) -> Dict:
        """
        複数ホライズンの方向一致度を分析
        
        Returns:
            整合性分析結果
        """
        directions = {}
        for horizon, pred in predictions.items():
            if 'direction' in pred.columns:
                directions[horizon] = pred['direction'].iloc[-1]
        
        unique_directions = set(directions.values())
        
        # 一致度計算
        if len(unique_directions) == 1:
            consistency_score = 1.0
            consensus = list(unique_directions)[0]
        else:
            up_count = sum(1 for d in directions.values() if d == 'UP')
            down_count = len(directions) - up_count
            consistency_score = max(up_count, down_count) / len(directions)
            consensus = 'UP' if up_count > down_count else 'DOWN'
        
        return {
            'consistency_score': consistency_score,
            'consensus_direction': consensus,
            'horizon_directions': directions,
            'unanimous': len(unique_directions) == 1,
            'recommendation': self._get_recommendation(consistency_score, consensus)
        }
    
    def _get_recommendation(self, score: float, direction: str) -> str:
        """整合性スコアに基づく推奨文"""
        if score >= 0.75:
            return f"高い整合性: 全ホライズンが{direction}方向を示唆"
        elif score >= 0.5:
            return f"やや整合性あり: 多数が{direction}方向だがホライズン間で乖離あり"
        else:
            return "低い整合性: ホライズン間で予測が分かれています。慎重な判断を推奨"
    
    def analyze_strength_alignment(
        self,
        predictions: Dict[str, pd.DataFrame]
    ) -> Dict:
        """
        強度の整合性を分析
        長期ホライズンが強いシグナルを出している場合、
        短期ホライズンの信頼性が上がる可能性がある
        """
        strengths = {}
        for horizon, pred in predictions.items():
            if 'prediction' in pred.columns:
                strengths[horizon] = abs(pred['prediction'].iloc[-1])
        
        # 長期ホライズンの強度が高いか
        long_term = ['1d', '1w']
        short_term = ['1h', '4h']
        
        long_term_strength = np.mean([
            strengths.get(h, 0) for h in long_term if h in strengths
        ])
        short_term_strength = np.mean([
            strengths.get(h, 0) for h in short_term if h in strengths
        ])
        
        return {
            'long_term_strength': long_term_strength,
            'short_term_strength': short_term_strength,
            'trend_confirmed': long_term_strength > short_term_strength * 0.5,
            'strengths': strengths
        }
```

---

**作成完了**: マルチホライズン予測機能の詳細設計
