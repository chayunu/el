import numpy as np
import matplotlib.pyplot as plt
from TwoLayerNet import TwoLayerNet
from Adam import Adam

data = np.array([

    54663,27586,27431,39275,
    37644,35309,45397,49165,
    50362,38542,35612,47717,

    50360,32136,30792,54719,
    35694,31097,45749,41868,
    47749,37858,34282,41033,

    50161,32275,34206,41108,
    33172,30571,44055,33099,
    41575,32552,26456,36982,

    44289,35316,29160,47276

])

x = []
y = []

window_size = 12

for i in range(len(data) - window_size):

    x.append(data[i:i + window_size])

    y.append([data[i + window_size]])

x = np.array(x)
y = np.array(y)

x_mean = np.mean(x)
x_std = np.std(x)

y_mean = np.mean(y)
y_std = np.std(y)

x = (x - x_mean) / x_std
y = (y - y_mean) / y_std

network = TwoLayerNet(
    input_size=12,
    hidden_size=8,
    output_size=1
)

optimizer = Adam(lr=0.001)

iters_num = 10000
batch_size = 8

train_size = x.shape[0]

train_loss_list = []

for i in range(iters_num):

    batch_mask = np.random.choice(train_size,batch_size)

    x_batch = x[batch_mask]
    y_batch = y[batch_mask]

    grad = network.gradient(x_batch,y_batch)

    optimizer.update(network.params,grad)

    if i % 100 == 0:

        loss = network.loss(x, y)

        train_loss_list.append(loss)

        print(f"\r iter {i} loss :{loss}")
pred = network.predict(x)

pred_real = pred * y_std + y_mean
y_real = y * y_std + y_mean

rmse = np.sqrt(
    np.mean((pred_real - y_real) ** 2)
)

print()
print("RMSE :", rmse)
network.save_params("electric.pkl")



plt.plot(train_loss_list)

plt.xlabel("iteration(x100)")
plt.ylabel("loss")
TwoLayerNet.save_params()
plt.show()