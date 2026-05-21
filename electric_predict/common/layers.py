import numpy as np
from common.function import softmax,cross_entropy_error

#곱셈 구현

class MulLayer:
    def __init__(self):
        self.x=None
        self.y=None

    def forward(self,x,y):
        self.x=x
        self.y=y
        return x*y

    def backward(self,dout):
        dx = dout * self.y
        dy = dout * self.x

        return dx,dy

#덧셈 구현

class AddLayer:
    def __init__(self):
        pass
    def forward(self,x,y):
        return x+y
    def backward(self,dout):
        dx = dout*1
        dy = dout*1
        return dx,dy

#Relu 구현

class Relu:
    def __init__(self):
        self.mask = None
    def forward(self,x):
        self.mask = (x<=0)
        out = x.copy()
        out[self.mask]=0

        return out
    def backward(self,dout):
        dout[self.mask] = 0
        dx=dout

        return dx

# sigmoid 함수 구현

class sigmoid:
    def __init__(self):
        self.out=None
    def forward(self,x):
        out = 1/(1+np.exp(x))
        self.out - out
        return out
    def backward(self,dout):
        dx = dout * (1.0-self.out) * self.out

        return dx
class Affine:
    def __init__(self,W,b):
        self.W=W
        self.b=b
        self.x=None
        self.dW=None
        self.db=None
    def forward(self,x):
        self.x=x
        out= np.dot(x,self.W)+self.b

        return out
    def backward(self,dout):
        dx = np.dot(dout,self.W.T)
        self.dW = np.dot(self.x.T,dout)
        self.db = np.sum(dout, axis=0)

        return dx

    class Relu:
        def __init__(self):
            self.mask = None

        def forward(self, x):
            self.mask = (x <= 0)
            out = x.copy()
            out[self.mask] = 0
            return out

        def backward(self, dout):
            dout[self.mask] = 0
            return dout

    class MSE:
        def __init__(self):
            self.y = None
            self.t = None

        def forward(self, y, t):
            self.y = y
            self.t = t
            return np.mean((y - t) ** 2)

        def backward(self, dout=1):
            batch_size = self.t.shape[0]
            return (2 / batch_size) * (self.y - self.t)

class MeanSquaredError:
    def __init__(self):
        self.y = None
        self.t = None

    def forward(self, y, t):
        self.y = y
        self.t = t
        return np.mean((y - t) ** 2)

    def backward(self, dout=1):
        batch_size = self.t.shape[0]
        return (2 / batch_size) * (self.y - self.t)

class SoftmaxWithLoss:
    def __init__(self):
        self.loss=None
        self.y=None
        self.t=None
    def forward(self,x,t):
        self.t=t
        self.y= softmax(x)
        self.loss = cross_entropy_error(self.y,self.t)

        return self.loss

    def backward(self,dout=1):
        batch_size = self.t.shape[0]
        dx = (self.y-self.t)/batch_size

        return dx