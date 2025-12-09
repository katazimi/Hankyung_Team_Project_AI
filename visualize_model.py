import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
import os

# 1. 한글 폰트 설정
import platform
from matplotlib import font_manager, rc
plt.rcParams['axes.unicode_minus'] = False
if platform.system() == 'Darwin': # Mac
    rc('font', family='AppleGothic')
elif platform.system() == 'Windows': # Windows
    font_name = font_manager.FontProperties(fname="c:/Windows/Fonts/malgun.ttf").get_name()
    rc('font', family=font_name)

# ==========================================
# 2. 설정 및 데이터 로드
# ==========================================
db_connection_str = 'mysql+pymysql://root:wlgns5002!@localhost:3306/chart'
db_connection = create_engine(db_connection_str)

TARGET_CODE = '004020' # 삼성전자 (테스트용)
WINDOW_SIZE = 30

print(f"🚀 [{TARGET_CODE}] 데이터 불러오는 중...")

query = f"""
SELECT date, open, high, low, close, volume, ma5, ma20, ma60
FROM stock_candle
WHERE stock_code = '{TARGET_CODE}'
ORDER BY date ASC
"""
df = pd.read_sql(query, db_connection)

# ==========================================
# [★ 추가] 액면분할 보정 함수 (학습 코드와 동일)
# ==========================================
def adjust_stock_split(df):
    df = df.sort_values('date').reset_index(drop=True) 
    prev_close = df['close'].shift(1)
    curr_open = df['open']
    split_mask = (prev_close / curr_open) > 1.8
    split_indices = df.index[split_mask]

    for idx in split_indices:
        ratio = round(prev_close[idx] / curr_open[idx])
        if ratio < 2: continue
        
        price_cols = ['open', 'high', 'low', 'close', 'ma5', 'ma20', 'ma60']
        df.loc[:idx-1, price_cols] = df.loc[:idx-1, price_cols] / ratio
        df.loc[:idx-1, 'volume'] = df.loc[:idx-1, 'volume'] * ratio
        print(f"   ✂️ 액면분할 보정 적용됨 (비율 1/{ratio})")

    return df

# ==========================================
# 3. 전처리 (학습 코드와 순서 일치)
# ==========================================
# 1. 거래량 0 제거
df = df[df['volume'] > 0] 
df = df.dropna()

# 2. 액면분할 보정 적용 (★ 이게 없어서 가격이 튀었던 것!)
if len(df) > 0:
    df = adjust_stock_split(df)

# 날짜 데이터 저장 (그래프용)
dates = pd.to_datetime(df['date'])

# 학습용 데이터에는 날짜 제외
df_features = df.drop(columns=['date'])

# 3. 스케일링
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df_features)

scaler_close = MinMaxScaler()
scaler_close.fit(df_features[['close']])

# ==========================================
# 4. 데이터셋 구성
# ==========================================
x_test = []
y_real = []
CLOSE_IDX = 3 

for i in range(len(scaled_data) - WINDOW_SIZE):
    x_test.append(scaled_data[i : i + WINDOW_SIZE])
    # 실제 정답도 보정된 가격을 가져와야 비교가 됨
    y_real.append(df_features.iloc[i + WINDOW_SIZE]['close'])

x_test = np.array(x_test)

# ==========================================
# 5. 예측 및 시각화
# ==========================================
print("🤖 AI 예측 중...")

if not os.path.exists('lstm_model.h5'):
    print("❌ 모델 파일 없음")
    exit()

model = tf.keras.models.load_model('lstm_model.h5', compile=False)

# 과거 데이터 예측
pred_scaled = model.predict(x_test, batch_size=1024)
pred_price = scaler_close.inverse_transform(pred_scaled)

# 내일 예측
last_20_days = scaled_data[-WINDOW_SIZE:].reshape(1, WINDOW_SIZE, 8)
tomorrow_price = scaler_close.inverse_transform(model.predict(last_20_days))[0][0]

print(f"📈 내일 예측가: {int(tomorrow_price):,}원")

# 차트 그리기
plt.figure(figsize=(12, 6))
plot_dates = dates[WINDOW_SIZE:]

plt.plot(plot_dates, y_real, label='실제 주가', color='black', alpha=0.6)
plt.plot(plot_dates, pred_price, label='AI 예측값', color='red', alpha=0.8)

next_day = dates.iloc[-1] + pd.Timedelta(days=1)
plt.scatter(next_day, tomorrow_price, color='blue', s=100, marker='*', label='내일 예측', zorder=5)

plt.title(f'{TARGET_CODE} 주가 예측 (보정 완료)')
plt.legend()
plt.grid(True, alpha=0.3)

# 최근 1년치만 보고 싶으면 아래 주석 해제
# plt.xlim(plot_dates.iloc[-250], next_day + pd.Timedelta(days=5))

plt.show()