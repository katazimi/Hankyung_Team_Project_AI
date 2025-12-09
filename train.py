import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
import os

# ==========================================
# 1. DB 연결 설정 (MacBook)
# ==========================================
# ★ 비밀번호를 본인 것으로 꼭 수정해주세요!
db_connection_str = 'mysql+pymysql://root:wlgns5002!@localhost:3306/chart'
db_connection = create_engine(db_connection_str)

print("🚀 [MacBook] 우량주 집중 학습 (액면분할 보정 + 노이즈 제거 + 차원 오류 해결) 시작")

# ==========================================
# [함수] 액면분할 자동 보정 (수정주가 적용)
# ==========================================
def adjust_stock_split(df):
    """
    주가가 하루 만에 50% 이상 급락하면 액면분할로 간주하고,
    과거 데이터를 비율에 맞춰 보정합니다.
    """
    # 날짜순 정렬 보장 및 인덱스 재설정
    df = df.sort_values('date').reset_index(drop=True) 

    # 어제 종가 vs 오늘 시가 비교
    prev_close = df['close'].shift(1)
    curr_open = df['open']
    
    # 분할 감지 조건: 어제 종가가 오늘 시가보다 1.8배 이상 비쌀 때 (약 2:1 분할 이상)
    split_mask = (prev_close / curr_open) > 1.8
    split_indices = df.index[split_mask]

    for idx in split_indices:
        # 비율 계산 (예: 50 -> 50:1 액면분할)
        ratio = prev_close[idx] / curr_open[idx]
        ratio = round(ratio) # 정수로 반올림
        
        if ratio < 2: continue 

        # 해당 날짜(idx) 이전의 모든 데이터 보정
        # 가격은 나눔 (/ ratio)
        price_cols = ['open', 'high', 'low', 'close', 'ma5', 'ma20', 'ma60']
        df.loc[:idx-1, price_cols] = df.loc[:idx-1, price_cols] / ratio
        
        # 거래량은 곱함 (* ratio)
        df.loc[:idx-1, 'volume'] = df.loc[:idx-1, 'volume'] * ratio
        
    return df

# ==========================================
# 2. 우량주 리스트 (코스피 상위)
# ==========================================
blue_chips = [
    '005930', '000660', '373220', '207940', '005380', 
    '000270', '068270', '005490', '035420', '035720', 
    '006400', '051910', '028260', '105560', '055550', 
    '012330', '003550', '032830', '086790', '000810'
]

print(f"1. 학습 대상 종목: {len(blue_chips)}개")

# ==========================================
# 3. 데이터 수집 및 전처리
# ==========================================
WINDOW_SIZE = 30
CLOSE_IDX = 3 # open(0), high(1), low(2), close(3) ... (date 제거 후 순서)

all_x = []
all_y = []
count = 0

for code in blue_chips:
    # [수정] date 컬럼 포함해서 조회 (액면분할 보정용)
    query = f"""
    SELECT date, open, high, low, close, volume, ma5, ma20, ma60
    FROM stock_candle
    WHERE stock_code = '{code}'
    ORDER BY date ASC
    """
    
    try:
        df = pd.read_sql(query, db_connection)
    except:
        continue

    # [1] 거래량 0 데이터 제거 (노이즈 제거)
    df = df[df['volume'] > 0]
    
    # [2] 결측치 제거
    df = df.dropna()

    # [3] 액면분할 보정 적용
    if len(df) > 0:
        df = adjust_stock_split(df)

    # [4] 데이터 부족 체크
    if len(df) < 500:
        continue

    # ========================================================
    # [★ 핵심 수정] 학습 직전에 'date' 컬럼 제거
    # AI는 날짜(String)를 계산할 수 없으므로 숫자 8개만 남깁니다.
    # ========================================================
    df_features = df.drop(columns=['date'])

    # [5] 스케일링 (0~1) -> df_features 사용
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df_features)

    # [6] 슬라이딩 윈도우 데이터 생성
    for i in range(len(scaled_data) - WINDOW_SIZE):
        all_x.append(scaled_data[i : i + WINDOW_SIZE])
        all_y.append(scaled_data[i + WINDOW_SIZE, CLOSE_IDX])
    
    count += 1
    print(f"   -> {code} 처리 완료 (데이터: {len(df)}일)")

# Numpy 변환 (M1 메모리 최적화: float32)
x_data = np.array(all_x).astype('float32')
y_data = np.array(all_y).astype('float32')

print(f"\n✅ 최종 데이터 준비 완료! 총 샘플 수: {x_data.shape[0]}")
print(f"   데이터 형태(Shape): {x_data.shape}") # (N, 20, 8) 인지 확인

# =========================================================
# 4. 데이터 섞기 (Train/Val 분리)
# =========================================================
print("🎲 데이터를 무작위로 섞는 중 (Shuffle)...")
x_train, x_val, y_train, y_val = train_test_split(
    x_data, y_data, 
    test_size=0.1, 
    random_state=42, 
    shuffle=True
)

# ==========================================
# 5. 모델 구성 (우량주 패턴용 경량화 모델)
# ==========================================
model = Sequential()
# Input Shape는 (20, 8) 이어야 함 (date가 빠져서 8개가 됨)
model.add(Input(shape=(WINDOW_SIZE, 8)))

# [1층] LSTM 128 노드
# return_sequences=True: 다음 LSTM 층으로 시계열 데이터를 그대로 넘겨줌 (필수!)
# L2 규제 적용하여 과적합 방지
model.add(LSTM(128, return_sequences=True, kernel_regularizer=l2(0.001)))
model.add(Dropout(0.3)) # 드롭아웃 (30% 끄기)

# [2층] LSTM 64 노드
# return_sequences=False: 이제 마지막이므로 결과값 하나만 냄
model.add(LSTM(64, return_sequences=False, kernel_regularizer=l2(0.001)))
model.add(Dropout(0.3)) 

# [Dense 층] 결과 정제
model.add(Dense(32, activation='relu'))
model.add(Dense(1))

# 천천히 꼼꼼하게 학습
optimizer = Adam(learning_rate=0.0001)
model.compile(optimizer=optimizer, loss='mse')

# ==========================================
# 6. 학습 실행 (MacBook M1 최적화)
# ==========================================
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, verbose=1, mode='min'),
    ModelCheckpoint('all_stock_model.h5', monitor='val_loss', save_best_only=True, verbose=1, mode='min')
]

print("\n🚀 MacBook(M1) 학습 시작!")
# M1에서는 256 배치가 가장 효율적입니다.
model.fit(
    x_train, 
    y_train, 
    batch_size=256, 
    epochs=100, 
    validation_data=(x_val, y_val),
    callbacks=callbacks
)

print("\n🎉 학습 완료! 깨끗한 데이터로 학습된 'all_stock_model.h5'가 생성되었습니다.")