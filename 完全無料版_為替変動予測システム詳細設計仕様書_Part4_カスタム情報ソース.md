# 完全無料版 為替変動予測システム 詳細設計仕様書（Part 4）

## ユーザーカスタム情報ソース機能

---

## 1. 機能概要

### 1.1 目的

自動取得される定期的な情報ソース（yfinance、FRED API、Alpha Vantage等）に加えて、ユーザーが独自の情報ソースを追加し、予測の精度向上や判断材料の拡充を可能にする。

### 1.2 対応情報ソース

| 種類 | 対応形式 | 処理方法 | 特徴量化 |
|------|----------|----------|----------|
| **テキスト** | .txt, .md, .csv, .json | 直接読み込み | NLP/センチメント分析 |
| **画像** | .png, .jpg, .jpeg, .webp | Gemini Vision API | 画像キャプション→センチメント |
| **音声** | .mp3, .wav, .m4a | Whisper API (無料枠) → テキスト化 | NLP/センチメント分析 |
| **動画** | .mp4, .webm | フレーム抽出 + 音声分離 | 画像+音声の複合分析 |
| **URL** | Webページ | スクレイピング/API | テキスト抽出→NLP |

### 1.3 ユースケース例

- 経済ニュースのスクリーンショット追加
- 中央銀行の声明文PDF/テキスト追加
- 専門家のポッドキャスト/インタビュー音声追加
- SNS投稿のスクリーンショット追加
- 経済レポートURLの追加

### 1.4 無料版の制約

| 制約事項 | 制限値 | 対策 |
|----------|--------|------|
| 最大ソース数 | 100件 | 古いソースの自動アーカイブ |
| Gemini API日次制限 | 100リクエスト/日 | バッチ処理で効率化 |
| 最大ファイルサイズ | 10MB | ファイル圧縮・リサイズ |
| 音声ファイル長 | 5分以内 | 分割処理 |

---

## 2. アーキテクチャ設計

### 2.1 全体構成図

```
┌─────────────────────────────────────────────────────────────────┐
│                  ユーザー入力インターフェース                     │
│                                                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐        │
│  │ファイル   │  │URL入力   │  │テキスト  │  │ドラッグ  │        │
│  │アップロード│  │          │  │直接入力  │  │&ドロップ │        │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘        │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                  メディア処理・変換層                            │
│                                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ ImageProcessor│  │ AudioProcessor│  │ URLProcessor  │         │
│  │ (Gemini Vision)│  │ (Whisper)    │  │ (trafilatura) │         │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                  テキスト統合・特徴量化層                        │
│                                                                 │
│  ┌──────────────────────────────────────────────────┐          │
│  │ UnifiedTextProcessor                             │          │
│  │ - FinBERT センチメント分析                        │          │
│  │ - 経済キーワード抽出                              │          │
│  │ - トピック分類                                    │          │
│  └──────────────────────────────────────────────────┘          │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                  特徴量統合                                      │
│                                                                 │
│  自動取得特徴量 + カスタムソース特徴量 → 統合特徴量セット        │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 ディレクトリ構造（追加分）

```
forex-prediction-free/
├── src/
│   ├── custom_sources/             # 新規: カスタムソース処理
│   │   ├── __init__.py
│   │   ├── source_manager.py       # ソース管理
│   │   ├── processors/
│   │   │   ├── __init__.py
│   │   │   ├── base.py             # 基底プロセッサ
│   │   │   ├── text_processor.py   # テキスト処理
│   │   │   ├── image_processor.py  # 画像処理 (Gemini Vision)
│   │   │   ├── audio_processor.py  # 音声処理 (Whisper)
│   │   │   ├── video_processor.py  # 動画処理
│   │   │   └── url_processor.py    # URL処理
│   │   ├── extractors/
│   │   │   ├── __init__.py
│   │   │   ├── sentiment.py        # センチメント抽出
│   │   │   ├── keywords.py         # キーワード抽出
│   │   │   └── topic.py            # トピック分類
│   │   └── integrator.py           # 特徴量統合
│   └── ...
├── data/
│   ├── custom_sources/             # 新規: ユーザーアップロードデータ
│   │   ├── uploads/                # 生ファイル
│   │   ├── processed/              # 処理済みテキスト
│   │   └── features/               # 抽出済み特徴量
│   └── ...
├── dashboard/
│   └── pages/
│       └── custom_sources.py       # 新規: カスタムソース管理UI
└── ...
```

---

## 3. モジュール設計

### 3.1 データクラス定義

```python
"""
カスタムソース データモデル
"""
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any

class SourceType(Enum):
    """ソースの種類"""
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    URL = "url"

class ProcessingStatus(Enum):
    """処理状態"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class CustomSource:
    """カスタムソースのデータクラス"""
    source_id: str                    # 一意識別子
    source_type: SourceType           # ソース種類
    original_filename: Optional[str]  # 元ファイル名
    url: Optional[str]                # URL（URL型の場合）
    upload_time: datetime             # アップロード時刻
    target_time: Optional[datetime]   # 対象時刻（ユーザー指定）
    status: ProcessingStatus = ProcessingStatus.PENDING
    extracted_text: Optional[str] = None  # 抽出テキスト
    features: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None

@dataclass
class ExtractedFeatures:
    """抽出された特徴量"""
    sentiment_score: float            # -1.0 ~ 1.0
    sentiment_label: str              # positive/negative/neutral
    forex_impact: str                 # yen_bullish/yen_bearish/neutral
    confidence: float                 # 0.0 ~ 1.0
    keywords: List[str]               # 抽出キーワード
    topic: Optional[str]              # トピック分類
    importance: int                   # 重要度 1-5
```

### 3.2 ソース管理クラス (source_manager.py)

```python
"""
ユーザーカスタムソース管理モジュール
"""
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import json
import hashlib
import shutil
import logging
import pandas as pd

logger = logging.getLogger(__name__)

class CustomSourceManager:
    """カスタムソース管理クラス"""
    
    def __init__(
        self,
        data_dir: str = "data/custom_sources",
        max_sources: int = 100
    ):
        self.data_dir = Path(data_dir)
        self.uploads_dir = self.data_dir / "uploads"
        self.processed_dir = self.data_dir / "processed"
        self.features_dir = self.data_dir / "features"
        self.max_sources = max_sources
        
        # ディレクトリ作成
        for d in [self.uploads_dir, self.processed_dir, self.features_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        self.sources: Dict[str, CustomSource] = self._load_sources()
    
    def add_source(
        self,
        file_path: Optional[Path] = None,
        url: Optional[str] = None,
        text_content: Optional[str] = None,
        target_time: Optional[datetime] = None,
        metadata: Optional[Dict] = None
    ) -> CustomSource:
        """新しいソースを追加"""
        if len(self.sources) >= self.max_sources:
            raise ValueError(f"ソース数上限: {self.max_sources}")
        
        # ソース種類を判定
        if url:
            source_type = SourceType.URL
            source_id = self._generate_id(url)
        elif file_path:
            source_type = self._detect_type(file_path)
            source_id = self._generate_id(str(file_path))
            self._save_upload(file_path, source_id)
        elif text_content:
            source_type = SourceType.TEXT
            source_id = self._generate_id(text_content[:100])
        else:
            raise ValueError("入力が必要です")
        
        source = CustomSource(
            source_id=source_id,
            source_type=source_type,
            original_filename=file_path.name if file_path else None,
            url=url,
            upload_time=datetime.now(),
            target_time=target_time or datetime.now(),
            metadata=metadata or {}
        )
        
        if text_content:
            source.extracted_text = text_content
        
        self.sources[source_id] = source
        self._save_sources()
        
        logger.info(f"ソース追加: {source_id} ({source_type.value})")
        return source
    
    def _detect_type(self, file_path: Path) -> SourceType:
        """ファイル形式からソース種類を判定"""
        suffix = file_path.suffix.lower()
        type_map = {
            '.txt': SourceType.TEXT, '.md': SourceType.TEXT,
            '.csv': SourceType.TEXT, '.json': SourceType.TEXT,
            '.png': SourceType.IMAGE, '.jpg': SourceType.IMAGE,
            '.jpeg': SourceType.IMAGE, '.webp': SourceType.IMAGE,
            '.mp3': SourceType.AUDIO, '.wav': SourceType.AUDIO,
            '.m4a': SourceType.AUDIO,
            '.mp4': SourceType.VIDEO, '.webm': SourceType.VIDEO,
        }
        if suffix not in type_map:
            raise ValueError(f"未対応形式: {suffix}")
        return type_map[suffix]
    
    def _generate_id(self, content: str) -> str:
        """IDを生成"""
        hash_obj = hashlib.md5(content.encode())
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        return f"{timestamp}_{hash_obj.hexdigest()[:8]}"
    
    def get_pending_sources(self) -> List[CustomSource]:
        """未処理ソースを取得"""
        return [s for s in self.sources.values() 
                if s.status == ProcessingStatus.PENDING]
    
    def get_features_for_prediction(
        self,
        target_time: datetime,
        lookback_hours: int = 24
    ) -> Dict[str, float]:
        """予測用特徴量を取得"""
        cutoff = target_time - timedelta(hours=lookback_hours)
        
        relevant = [
            s for s in self.sources.values()
            if s.status == ProcessingStatus.COMPLETED
            and s.target_time and cutoff <= s.target_time <= target_time
        ]
        
        if not relevant:
            return self._get_default_features()
        
        return self._aggregate_features(relevant)
    
    def _aggregate_features(
        self, 
        sources: List[CustomSource]
    ) -> Dict[str, float]:
        """複数ソースの特徴量を集計"""
        sentiments = [s.features.get('sentiment_score', 0) for s in sources]
        confidences = [s.features.get('confidence', 0.5) for s in sources]
        
        # 信頼度で重み付け平均
        weighted_sum = sum(s * c for s, c in zip(sentiments, confidences))
        total_weight = sum(confidences)
        
        return {
            'custom_sentiment_mean': weighted_sum / total_weight if total_weight > 0 else 0,
            'custom_sentiment_std': pd.Series(sentiments).std() if len(sentiments) > 1 else 0,
            'custom_source_count': len(sources),
            'custom_avg_confidence': sum(confidences) / len(confidences),
        }
    
    def _get_default_features(self) -> Dict[str, float]:
        """デフォルト特徴量"""
        return {
            'custom_sentiment_mean': 0.0,
            'custom_sentiment_std': 0.0,
            'custom_source_count': 0,
            'custom_avg_confidence': 0.0,
        }
    
    def _load_sources(self) -> Dict[str, CustomSource]:
        """ソースリストを読み込み"""
        index_path = self.data_dir / "sources_index.json"
        if index_path.exists():
            with open(index_path) as f:
                data = json.load(f)
            # JSONからCustomSourceに変換
            return {k: self._dict_to_source(v) for k, v in data.items()}
        return {}
    
    def _save_sources(self):
        """ソースリストを保存"""
        index_path = self.data_dir / "sources_index.json"
        data = {k: self._source_to_dict(v) for k, v in self.sources.items()}
        with open(index_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
```

---

## 4. プロセッサ詳細

### 4.1 基底プロセッサ (base.py)

```python
"""
プロセッサ基底クラス
"""
from abc import ABC, abstractmethod
from typing import Dict, Any
from pathlib import Path

class BaseProcessor(ABC):
    """プロセッサ基底クラス"""
    
    @abstractmethod
    def process(self, input_data: Any) -> Dict:
        """処理を実行"""
        pass
    
    @abstractmethod
    def validate(self, input_data: Any) -> bool:
        """入力を検証"""
        pass
```

### 4.2 画像プロセッサ (image_processor.py)

```python
"""
画像処理モジュール - Gemini Vision API使用
"""
import google.generativeai as genai
from pathlib import Path
from typing import Dict, Optional
import os
import json
import logging

logger = logging.getLogger(__name__)

class ImageProcessor:
    """画像処理クラス"""
    
    ECONOMIC_PROMPT = """
    この画像は為替市場や経済に関連するものです。
    以下の形式で分析してください：
    
    1. 内容の要約（2-3文）
    2. 経済的な意味合い（ポジティブ/ネガティブ/中立）
    3. 為替への影響予測（円高要因/円安要因/影響なし）
    4. 信頼度（高/中/低）
    
    JSON形式で回答:
    {"summary": "要約", "sentiment": "positive/negative/neutral",
     "forex_impact": "yen_bullish/yen_bearish/neutral",
     "confidence": "high/medium/low", "keywords": ["キーワード"]}
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get('GOOGLE_API_KEY')
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel('gemini-1.5-flash')
        else:
            self.model = None
            logger.warning("Gemini API キー未設定")
    
    def process(self, image_path: Path) -> Dict:
        """画像を処理"""
        if not self.model:
            raise ValueError("Gemini API キーが必要")
        
        with open(image_path, 'rb') as f:
            image_data = f.read()
        
        mime_type = f"image/{image_path.suffix[1:].lower()}"
        if mime_type == "image/jpg":
            mime_type = "image/jpeg"
        
        response = self.model.generate_content([
            self.ECONOMIC_PROMPT,
            {"mime_type": mime_type, "data": image_data}
        ])
        
        return self._parse_response(response.text)
    
    def _parse_response(self, text: str) -> Dict:
        """レスポンスをパース"""
        try:
            # JSON部分を抽出
            start = text.find('{')
            end = text.rfind('}') + 1
            if start >= 0 and end > start:
                return json.loads(text[start:end])
        except:
            pass
        
        return {
            "summary": text,
            "sentiment": "neutral",
            "forex_impact": "neutral",
            "confidence": "low",
            "keywords": []
        }
```

### 4.3 音声プロセッサ (audio_processor.py)

```python
"""
音声処理モジュール - Whisper使用
"""
import whisper
from pathlib import Path
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)

class AudioProcessor:
    """音声処理クラス"""
    
    def __init__(self, model_size: str = "base"):
        """
        Args:
            model_size: whisperモデルサイズ (tiny/base/small/medium/large)
        """
        self.model = whisper.load_model(model_size)
        logger.info(f"Whisperモデル読み込み完了: {model_size}")
    
    def process(self, audio_path: Path) -> Dict:
        """音声をテキストに変換"""
        result = self.model.transcribe(str(audio_path), language="ja")
        
        return {
            "text": result["text"],
            "language": result.get("language", "ja"),
            "segments": len(result.get("segments", [])),
            "duration": result.get("segments", [{}])[-1].get("end", 0) if result.get("segments") else 0
        }
    
    def validate(self, audio_path: Path) -> bool:
        """音声ファイルを検証"""
        if not audio_path.exists():
            return False
        # 5分 = 300秒以内
        # 実際の長さチェックは処理時に行う
        return audio_path.suffix.lower() in ['.mp3', '.wav', '.m4a', '.ogg']
```

### 4.4 URLプロセッサ (url_processor.py)

```python
"""
URL処理モジュール
"""
import trafilatura
import requests
from typing import Dict, List
from urllib.parse import urlparse
import logging

logger = logging.getLogger(__name__)

class URLProcessor:
    """URL処理クラス"""
    
    TRUSTED_DOMAINS = [
        'reuters.com', 'bloomberg.com', 'nikkei.com',
        'rba.gov.au', 'boj.or.jp', 'federalreserve.gov',
        'ecb.europa.eu', 'imf.org', 'worldbank.org'
    ]
    
    def __init__(self, timeout: int = 10):
        self.timeout = timeout
    
    def process(self, url: str) -> Dict:
        """URLからテキストを抽出"""
        domain = urlparse(url).netloc
        is_trusted = any(td in domain for td in self.TRUSTED_DOMAINS)
        
        try:
            response = requests.get(url, timeout=self.timeout, 
                                   headers={'User-Agent': 'Mozilla/5.0'})
            response.raise_for_status()
        except Exception as e:
            logger.error(f"URL取得失敗: {url} - {e}")
            return {"error": str(e), "text": None}
        
        text = trafilatura.extract(response.text)
        
        if not text:
            return {"error": "テキスト抽出失敗", "text": None}
        
        return {
            "url": url,
            "domain": domain,
            "is_trusted": is_trusted,
            "text": text,
            "length": len(text)
        }
```

### 4.5 テキストプロセッサ (text_processor.py)

```python
"""
テキスト処理モジュール
"""
from pathlib import Path
from typing import Dict, Optional
import json
import csv
import logging

logger = logging.getLogger(__name__)

class TextProcessor:
    """テキスト処理クラス"""
    
    MAX_LENGTH = 10000
    
    def process(self, file_path: Path) -> Dict:
        """テキストファイルを処理"""
        suffix = file_path.suffix.lower()
        
        if suffix == '.json':
            return self._process_json(file_path)
        elif suffix == '.csv':
            return self._process_csv(file_path)
        else:
            return self._process_plain(file_path)
    
    def _process_plain(self, file_path: Path) -> Dict:
        """プレーンテキストを処理"""
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        if len(text) > self.MAX_LENGTH:
            text = text[:self.MAX_LENGTH]
            logger.warning(f"テキストを{self.MAX_LENGTH}文字に切り詰め")
        
        return {"text": text, "length": len(text)}
    
    def _process_json(self, file_path: Path) -> Dict:
        """JSONファイルを処理"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # テキストフィールドを探して連結
        text = self._extract_text_from_dict(data)
        return {"text": text, "original_structure": "json"}
    
    def _process_csv(self, file_path: Path) -> Dict:
        """CSVファイルを処理"""
        texts = []
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                texts.append(' '.join(str(v) for v in row.values()))
        
        return {"text": '\n'.join(texts), "row_count": len(texts)}
    
    def _extract_text_from_dict(self, data, depth=0) -> str:
        """辞書からテキストを再帰的に抽出"""
        if depth > 5:
            return ""
        
        if isinstance(data, str):
            return data
        elif isinstance(data, list):
            return ' '.join(self._extract_text_from_dict(item, depth+1) for item in data)
        elif isinstance(data, dict):
            return ' '.join(self._extract_text_from_dict(v, depth+1) for v in data.values())
        return str(data)
```

---

## 5. 特徴量抽出

### 5.1 センチメント抽出 (sentiment.py)

```python
"""
センチメント抽出モジュール - FinBERT使用
"""
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)

class SentimentExtractor:
    """センチメント抽出クラス"""
    
    def __init__(self):
        model_name = "ProsusAI/finbert"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        logger.info("FinBERTモデルロード完了")
    
    def extract(self, text: str) -> Dict:
        """テキストからセンチメントを抽出"""
        # 長いテキストは分割して処理
        chunks = self._split_text(text, max_length=512)
        
        sentiments = []
        for chunk in chunks:
            sent = self._analyze_chunk(chunk)
            sentiments.append(sent)
        
        # 集計
        avg_score = sum(s['score'] for s in sentiments) / len(sentiments)
        
        return {
            'sentiment_score': avg_score,
            'sentiment_label': self._score_to_label(avg_score),
            'chunk_count': len(chunks),
            'details': sentiments
        }
    
    def _analyze_chunk(self, text: str) -> Dict:
        """チャンクを分析"""
        inputs = self.tokenizer(
            text, return_tensors="pt",
            truncation=True, max_length=512
        )
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
        
        # positive(0), negative(1), neutral(2)
        score = float(probs[0] - probs[1])  # -1 to 1
        
        return {
            'score': score,
            'positive': float(probs[0]),
            'negative': float(probs[1]),
            'neutral': float(probs[2])
        }
    
    def _split_text(self, text: str, max_length: int = 512) -> List[str]:
        """テキストを分割"""
        words = text.split()
        chunks = []
        current = []
        
        for word in words:
            current.append(word)
            if len(' '.join(current)) > max_length:
                chunks.append(' '.join(current[:-1]))
                current = [word]
        
        if current:
            chunks.append(' '.join(current))
        
        return chunks or [text]
    
    def _score_to_label(self, score: float) -> str:
        """スコアをラベルに変換"""
        if score > 0.1:
            return "positive"
        elif score < -0.1:
            return "negative"
        return "neutral"
```

### 5.2 キーワード抽出 (keywords.py)

```python
"""
経済キーワード抽出モジュール
"""
from typing import List, Dict
import re

class KeywordExtractor:
    """キーワード抽出クラス"""
    
    # 経済関連キーワード辞書
    ECONOMIC_KEYWORDS = {
        'bullish': ['景気回復', '利上げ', '成長', '上昇', 'rally', 'growth'],
        'bearish': ['景気後退', '利下げ', '下落', 'recession', 'decline'],
        'central_bank': ['FRB', 'BOJ', 'RBA', 'ECB', '中央銀行', '金融政策'],
        'inflation': ['インフレ', 'CPI', '物価', 'inflation'],
        'employment': ['雇用', '失業率', 'employment', 'jobs'],
    }
    
    def extract(self, text: str) -> Dict:
        """テキストからキーワードを抽出"""
        found = []
        categories = {}
        
        for category, keywords in self.ECONOMIC_KEYWORDS.items():
            matches = []
            for kw in keywords:
                if kw.lower() in text.lower():
                    matches.append(kw)
                    found.append(kw)
            if matches:
                categories[category] = matches
        
        return {
            'keywords': found,
            'categories': categories,
            'keyword_count': len(found)
        }
```

---

## 6. 特徴量統合 (integrator.py)

```python
"""
カスタムソース特徴量を既存特徴量に統合
"""
import pandas as pd
from typing import Dict, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class FeatureIntegrator:
    """特徴量統合クラス"""
    
    def __init__(self, source_manager):
        self.source_manager = source_manager
    
    def integrate(
        self,
        base_features: pd.DataFrame,
        lookback_hours: int = 24
    ) -> pd.DataFrame:
        """
        基本特徴量にカスタムソース特徴量を統合
        
        Args:
            base_features: 既存の特徴量DataFrame
            lookback_hours: 過去何時間分のソースを使用するか
        
        Returns:
            統合された特徴量DataFrame
        """
        result = base_features.copy()
        
        # 各行（時点）に対してカスタム特徴量を追加
        custom_features = []
        
        for idx in result.index:
            target_time = idx.to_pydatetime() if hasattr(idx, 'to_pydatetime') else idx
            features = self.source_manager.get_features_for_prediction(
                target_time=target_time,
                lookback_hours=lookback_hours
            )
            custom_features.append(features)
        
        # DataFrameに変換して結合
        custom_df = pd.DataFrame(custom_features, index=result.index)
        result = pd.concat([result, custom_df], axis=1)
        
        logger.info(f"カスタム特徴量統合完了: {len(custom_df.columns)}列追加")
        
        return result
```

---

## 7. ダッシュボードUI拡張

### 7.1 カスタムソース管理ページ (dashboard/pages/custom_sources.py)

```python
"""
カスタムソース管理ページ
"""
import streamlit as st
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd

st.set_page_config(page_title="カスタムソース管理", page_icon="📎", layout="wide")

st.title("📎 カスタム情報ソース管理")
st.markdown("為替予測に活用する追加情報を管理します")

# タブ構成
tab_upload, tab_list, tab_features = st.tabs([
    "📤 ソース追加", "📋 ソース一覧", "📊 特徴量確認"
])

with tab_upload:
    st.header("新しいソースを追加")
    
    source_type = st.selectbox(
        "ソースタイプ",
        ["ファイルアップロード", "URL入力", "テキスト直接入力"]
    )
    
    if source_type == "ファイルアップロード":
        uploaded_file = st.file_uploader(
            "ファイルを選択",
            type=['txt', 'md', 'csv', 'json', 'png', 'jpg', 
                  'jpeg', 'webp', 'mp3', 'wav', 'm4a', 'mp4', 'webm']
        )
        if uploaded_file:
            st.info(f"📄 {uploaded_file.name} ({uploaded_file.size:,} bytes)")
    
    elif source_type == "URL入力":
        url_input = st.text_input("URL", placeholder="https://...")
    
    else:
        text_input = st.text_area("テキスト内容", height=200)
    
    # 対象時刻設定
    st.subheader("📅 対象時刻")
    col1, col2 = st.columns(2)
    with col1:
        target_date = st.date_input("日付", datetime.now())
    with col2:
        target_time = st.time_input("時刻", datetime.now().time())
    
    # メタデータ
    with st.expander("追加設定（任意）"):
        title = st.text_input("タイトル/ラベル")
        notes = st.text_area("メモ")
        importance = st.slider("重要度", 1, 5, 3)
    
    if st.button("➕ ソースを追加", type="primary"):
        with st.spinner("処理中..."):
            # process_and_add_source()
            st.success("✅ ソースを追加しました")

with tab_list:
    st.header("登録済みソース一覧")
    
    # フィルタ
    col1, col2 = st.columns(2)
    with col1:
        filter_type = st.multiselect(
            "タイプ", ["テキスト", "画像", "音声", "動画", "URL"]
        )
    with col2:
        filter_status = st.selectbox(
            "状態", ["すべて", "処理済み", "未処理"]
        )
    
    # 一覧表示
    st.info("登録されているソースはありません")

with tab_features:
    st.header("抽出済み特徴量")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("平均センチメント", "N/A")
    with col2:
        st.metric("ソース数", "0")
    with col3:
        st.metric("信頼度", "N/A")
```

---

## 8. 設定ファイル拡張 (config.yaml 追加)

```yaml
# カスタムソース設定
custom_sources:
  enabled: true
  max_sources: 100
  
  # 対応形式
  supported_formats:
    text: ['.txt', '.md', '.csv', '.json']
    image: ['.png', '.jpg', '.jpeg', '.webp', '.gif']
    audio: ['.mp3', '.wav', '.m4a', '.ogg']
    video: ['.mp4', '.webm']
  
  # 処理設定
  processing:
    max_file_size_mb: 10
    max_text_length: 10000
    image_max_dimension: 2048
    audio_max_duration_sec: 300
  
  # API設定
  apis:
    gemini:
      model: gemini-1.5-flash
      daily_limit: 100
    whisper:
      model: base
  
  # 特徴量設定
  features:
    lookback_hours: 24
    aggregation: weighted_mean
    weight_by_importance: true
```

---

## 9. 依存パッケージ追加 (requirements.txt)

```
# Custom Sources (追加分)
google-generativeai>=0.3.0   # Gemini API
trafilatura>=1.6.0           # URL テキスト抽出
openai-whisper>=20231117     # 音声文字起こし
Pillow>=10.0.0               # 画像処理
```

---

## 10. CLI拡張

### 10.1 カスタムソースコマンド追加

```python
# src/cli.py への追加

# カスタムソースコマンド
source_parser = subparsers.add_parser("source", help="カスタムソース管理")
source_subparsers = source_parser.add_subparsers(dest="source_command")

# ソース追加
add_parser = source_subparsers.add_parser("add", help="ソースを追加")
add_parser.add_argument("--file", "-f", type=str, help="ファイルパス")
add_parser.add_argument("--url", "-u", type=str, help="URL")
add_parser.add_argument("--text", "-t", type=str, help="テキスト")
add_parser.add_argument("--time", type=str, help="対象時刻 (YYYY-MM-DD HH:MM)")

# ソース一覧
source_subparsers.add_parser("list", help="ソース一覧表示")

# ソース処理
process_parser = source_subparsers.add_parser("process", help="未処理ソースを処理")
process_parser.add_argument("--all", "-a", action="store_true", help="全て処理")
```

### 10.2 使用例

```bash
# ファイルからソース追加
python -m src.cli source add --file news.png --time "2026-01-14 10:00"

# URLからソース追加
python -m src.cli source add --url "https://reuters.com/article/..."

# ソース一覧
python -m src.cli source list

# 未処理ソースを処理
python -m src.cli source process --all
```

---

**作成完了**: ユーザーカスタム情報ソース機能の詳細設計  
**作成日**: 2026年1月14日
