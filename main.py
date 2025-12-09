import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from typing import Optional

# uvicorn main:app --reload으로 실행

app = FastAPI()

# ==========================================
# 1. 모델 파일 경로 설정 (파일명 변경됨)
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# [수정] 파일명을 최신 모델로 변경
MODEL_PATH = os.path.join(BASE_DIR, 'lstm_model.h5') 

print(f"모델 파일 찾는 위치: {MODEL_PATH}")

try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"파일이 없습니다: {MODEL_PATH}")
    
    # compile=False: 예측 전용으로 로드 (속도 향상)
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print("✅ 모델 로드 성공!")
except Exception as e:
    print(f"❌ 모델 로드 실패: {e}")
    model = None

WINDOW_SIZE = 30
COLS = ['open', 'high', 'low', 'close', 'volume', 'ma5', 'ma20', 'ma60']

# ==========================================
# 2. 데이터 모델 정의
# ==========================================
class StockData(BaseModel):
    open: Optional[float] = 0.0
    high: Optional[float] = 0.0
    low: Optional[float] = 0.0
    close: Optional[float] = 0.0
    volume: Optional[float] = 0.0
    ma5: Optional[float] = 0.0
    ma20: Optional[float] = 0.0
    ma60: Optional[float] = 0.0
    
    class Config:
        extra = "ignore" 

# ==========================================
# 3. [추가] 액면분할 보정 함수
# ==========================================
def adjust_stock_split(df):
    """
    API로 들어온 데이터에서도 액면분할(급락)이 감지되면
    과거 데이터를 현재 주가 수준으로 맞춰줍니다.
    """
    # 원본 보호를 위해 복사
    df = df.copy()
    
    # (API 데이터는 이미 날짜순 정렬되어 들어온다고 가정)
    prev_close = df['close'].shift(1)
    curr_open = df['open']
    
    # 1.8배 이상 차이나면 분할로 간주
    split_mask = (prev_close / curr_open) > 1.8
    split_indices = df.index[split_mask]

    for idx in split_indices:
        ratio = round(prev_close[idx] / curr_open[idx])
        if ratio < 2: continue

        # 해당 날짜 이전 데이터 보정
        price_cols = ['open', 'high', 'low', 'close', 'ma5', 'ma20', 'ma60']
        df.loc[:idx-1, price_cols] = df.loc[:idx-1, price_cols] / ratio
        df.loc[:idx-1, 'volume'] = df.loc[:idx-1, 'volume'] * ratio
        
    return df

# ==========================================
# 4. 예측 API (7일치 예측으로 업그레이드)
# ==========================================
@app.post("/predict")
def predict(data_list: list[StockData]):
    if model is None:
        return {"error": "모델 로드 실패 상태"}

    # 1. 데이터 프레임 변환 및 전처리 (기존과 동일)
    df = pd.DataFrame([d.dict() for d in data_list])
    df = df[COLS].fillna(0)
    df = df[df['volume'] > 0]
    if len(df) > 1:
        df = adjust_stock_split(df).reset_index(drop=True)

    if len(df) < WINDOW_SIZE:
        raise HTTPException(status_code=400, detail=f"데이터 부족")

    # 2. 스케일링
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df)

    scaler_close = MinMaxScaler()
    scaler_close.fit(df[['close']])

    # 3. 초기 입력 데이터 (마지막 20일)
    current_batch = scaled_data[-WINDOW_SIZE:].reshape(1, WINDOW_SIZE, len(COLS))
    
    predicted_prices = []

    # 4. [핵심] 7일간 반복 예측 (Recursive Prediction)
    DAYS_TO_PREDICT = 7
    
    for i in range(DAYS_TO_PREDICT):
        # 1. 현재 배치로 다음 날 예측
        pred_scaled = model.predict(current_batch, verbose=0) # verbose=0 로그 숨김
        pred_price = scaler_close.inverse_transform(pred_scaled)[0][0]
        
        # 결과 리스트에 추가
        predicted_prices.append(float(pred_price))

        # 2. 다음 배치를 위해 입력 데이터 업데이트 (Shift)
        # (새로운 줄을 만들어서 예측값을 채워 넣고 기존 데이터 뒤에 붙임)
        new_row = current_batch[0, -1, :].copy() # 마지막 날 데이터 복사
        
        # 예측된 종가를 'close'(인덱스 3) 자리에 넣음
        # (주의: Volume이나 MA는 예측할 수 없으므로 전날 값을 그대로 유지하거나 평균을 쓰는 '가정'을 사용)
        new_row[3] = pred_scaled[0][0] # 종가 업데이트
        
        # 맨 앞 데이터를 버리고, 뒤에 새로운 데이터를 붙임 (Window Sliding)
        current_batch = np.append(current_batch[:, 1:, :], [[new_row]], axis=1)

    # 5. 7일치 예측값 리스트 반환
    return {"predicted_prices": predicted_prices}