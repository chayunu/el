
import numpy as np
import matplotlib.pyplot as plt
from TwoLayerNet import TwoLayerNet

x_mean = 39572.25
x_std = 7893.61

y_mean = 39667.64
y_std = 7782.43

network = TwoLayerNet(
    input_size=12,
    hidden_size=8,
    output_size=1
)

network.load_params("electric.pkl")

current_data = [

    33172,30671,44055,33099,
    41575,32552,26456,36982,
    44289,35316,29160,47276

]

predictions = current_data[-4:-1]

for i in range(8):

    x_input = np.array([current_data])

    x_input = (x_input - x_mean) / x_std

    y_pred = network.predict(x_input)

    result = y_pred[0][0] * y_std + y_mean

    predictions.append(result)

    current_data.pop(0)
    current_data.append(result)


months = np.arange(5,18)
for i in range(len(months)):
    if months[i] != 12:
        months[i]%= 12


print()
print("1년 예측 결과")
print()

for month, value in zip(months, predictions):
    print(f"{month}월 : {value:.2f}")
months = [
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "11",

]
plt.plot(months, predictions)

plt.xlabel("Month")
plt.ylabel("Electric Usage")
plt.title("1 Year Electricity Prediction")
plt.axvspan(0, 3.5, alpha=0.3)

plt.xticks(months)

plt.show()
