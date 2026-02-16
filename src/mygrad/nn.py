from mygrad.engine import *
from sklearn import metrics
from tqdm import tqdm
class Layer:
    def __init__(self,input,value = Value()):
        self.value = value
        self.shape = value.data.shape
        self.input = input
    def __repr__(self):
        return f"Shape: {self.shape}, Value: {self.value}"
    def compute_grad(self):
        return self.value.compute_grad()
    def forward_pass(self):
        self.value.forward_pass()
    def predict(self,X):
        self.input.set(X)
        self.forward_pass()
        return self.value.data
    def fit(self,X,y,learning_rate = 0.05,max_iter = 1000):
        X = Value(X,mutable=False)
        y = Value(y, mutable=False)
        target = Loss(self,y)
        self.input.set(X)
        for iter in (pbar := tqdm(range(max_iter))):
            target.forward_pass()
            pbar.set_description(f"Loss: {target.value.data[0,0]}")
            order = target.compute_grad()
            order.reverse()
            for v in order:
                if v.mutable:
                    v.data -= v.grad*learning_rate


class Input(Layer):
    def __init__(self,dim):
        self.value = Value(np.zeros((1,dim)))
        self.shape = (1,dim)
        self.input = self
    def set(self,X):
        self.value.write(X)
        self.shape = self.value.data.shape
class Dense(Layer):
    def __init__(self,prev:Layer,dim):
        self.value = prev.value.dot(Value(np.random.uniform(0,1/np.sqrt(prev.shape[1]*dim),(prev.shape[1],dim))))
        self.shape = (prev.shape[0],dim)
        self.input = prev.input
class Tanh(Layer):
    def __init__(self,prev:Layer):
        self.value = tanh(prev.value)
        self.shape = prev.shape
        self.input = prev.input
class Logistic(Layer):
    def __init__(self,prev:Layer):
        self.value = logistic_sigmoid(prev.value)
        self.shape = prev.shape
        self.input = prev.input
class Loss(Layer):
    def __init__(self,prev:Layer,y:Value):
        self.value = sum(norm2(prev.value-y))
        assert(self.value.data.shape==(1,1))
        self.shape = (1,1)
        self.input = prev.input
    
