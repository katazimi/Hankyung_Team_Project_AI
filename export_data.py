import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import shuffle
import os

# 1. DB 연결 (MacBook 설정)
db_connection_str = 'mysql+pymysql://root:wlgns5002!@localhost:3306/chart'
db_connection = create_engine(db_connection_str)

print("🚀 데이터 추출 및 변환 시작 (MacBook)...")

# 2. 종목 가져오기
code_query = "SELECT code FROM stock_info"
try:
    codes = pd.read_sql(code_query, db_connection)['code'].tolist()
except:
    print("DB 연결 실패"); exit()

WINDOW_SIZE = 20
CLOSE_IDX = 3
all_x = []
all_y = []
count = 0

# 3. 데이터 수집 및 전처리
for code in codes:
    query = f"SELECT open, high, low, close, volume, ma5, ma20, ma60 FROM stock_candle WHERE stock_code = '{code}' ORDER BY date ASC"
    try:
        df = pd.read_sql(query, db_connection)
    except: continue

    if len(df) < 100: continue
    df = df.dropna()

    # 스케일링 (0~1)
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df)

    # 슬라이딩 윈도우
    for i in range(len(scaled_data) - WINDOW_SIZE):
        all_x.append(scaled_data[i : i + WINDOW_SIZE])
        all_y.append(scaled_data[i + WINDOW_SIZE, CLOSE_IDX])
    
    count += 1
    if count % 100 == 0: print(f"   ... {count}개 종목 처리")

# 4. Numpy 배열 변환
x_train = np.array(all_x)
y_train = np.array(all_y)

print(f"   => [중요] 용량 최적화 중 (float64 -> float32)...")
# ★ 이 부분이 핵심입니다! 용량을 절반으로 줄입니다.
x_train = x_train.astype('float32')
y_train = y_train.astype('float32')

print(f"   => 전체 데이터 셔플링 중... (Shape: {x_train.shape})")
# 셔플링도 용량이 작아져서 훨씬 빨라집니다.
x_train, y_train = shuffle(x_train, y_train, random_state=42)

# ========================================================
# ★ 핵심: 파일로 저장
# ========================================================
print("💾 파일로 저장하는 중... (training_data.npz)")
np.savez_compressed('training_data.npz', x=x_train, y=y_train)

print("\n🎉 저장 완료!")