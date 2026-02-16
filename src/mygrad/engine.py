import numpy as np
def _dummy():
    pass
class Value:
    def __init__(self, data = 0, op = "",children = set(),mutable=True):
        self.mutable = mutable
        self.data = np.array(data).astype(float)
        if len(self.data.shape)<2:
            self.data = self.data.reshape(-1,1)
        self.op = op
        self.children = children
        self.grad = 0.0
        self._backward = _dummy
        self._compute = _dummy
    def __repr__(self):
        return f"Data={self.data}, Op={self.op}, Grad={self.grad}"
    def write(self,sim):
        self.data = sim.data
        self.op = sim.op
        self.children = sim.children
        self.grad = sim.grad
        self._backward = sim._backward
        self._compute = sim._compute
    #basic arithmetics
    def __add__(self,other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(0,"+",{self,other})
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        def _compute():
            out.data = self.data+other.data
        out._compute = _compute
        out._compute()
        out._backward = _backward
        return out
    def __mul__(self,other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(0,"*",{self,other})
        def _backward():
            self.grad += out.grad*other.data
            other.grad += out.grad*self.data
        def _compute():
            out.data = self.data*other.data
        out._compute = _compute
        out._compute()
        out._backward = _backward
        return out
    def __sub__(self,other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(0,"-",{self,other})
        def _backward():
            self.grad += out.grad
            other.grad -= out.grad
        def _compute():
            out.data = self.data-other.data
        out._compute = _compute
        out._compute()
        out._backward = _backward
        return out
    def __rmul__(self,other):
        return self.__mul__(other)
    def __pow__(self,other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(0,"**",{self,other})
        def _backward():
            self.grad += out.grad*(self.data**(other.data-1))*other.data
            other.grad += out.grad*(self.data**other.data)*np.log(self.data)
        def _compute():
            out.data = self.data**other.data
        out._compute = _compute
        out._compute()
        out._backward = _backward
        return out
    
    def __neg__(self):
        out = Value(0,"neg",{self})
        def _backward():
            self.grad -= out.grad
        def _compute():
            out.data = -self.data
        out._compute = _compute
        out._compute()
        out._backward = _backward
        return out
    def dot(self,other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(0,"dot",{self,other})
        def _backward():
            self.grad += out.grad.dot(other.data.T)
            other.grad += self.data.T.dot(out.grad)
        def _compute():
            out.data = self.data.dot(other.data)
        out._compute = _compute
        out._compute()
        out._backward = _backward
        return out
    def T(self):
        out = Value(0,"T",{self})
        def _backward():
            self.grad += out.grad.T
        def _compute():
            out.data = self.data.T
        out._compute = _compute
        out._compute()
        out._backward = _backward
        return out
    
    def compute_grad(self):
        assert(self.data.shape==(1,1))
        nodes = set()
        order = []
        topsort(self,nodes,order)
        order.reverse()
        for v in order:
            v.grad = 0.0
        self.grad = np.array([1]).reshape(1,1)
        for v in order:
            v._backward()
        return order
    def forward_pass(self):
        nodes = set()
        order = []
        topsort(self,nodes,order)
        for v in order:
            v._compute()
        return self
            
        
#non-linearity
def exp(self:Value):
    out = Value(0,"exp",{self})
    def _backward():
        self.grad += out.grad*np.exp(self.data)
    def __compute():
        out.data = np.exp(self.data)
    out._compute = __compute
    out._compute()
    out._backward = _backward
    return out
def tanh(self:Value):
    out = Value(0,"tanh",{self})
    def _backward():
        self.grad += out.grad*(1-np.tanh(self.data)**2)
    def _compute():
        out.data = np.tanh(self.data)
    out._compute = _compute
    out._compute()
    out._backward = _backward
    return out

def sum(self:Value):
    assert(self.data.shape[1]==1)
    out = Value(0,"sum",{self})
    def _backward():
        self.grad = out.grad*np.ones(self.data.shape)
    def _compute():
        out.data = np.sum(self.data,axis=0).reshape(-1,1)
    out._compute = _compute
    out._compute()
    out._backward = _backward
    return out
def norm2(self:Value):
    out = Value(0,"norm2",{self})
    def _backward():
        self.grad += 2*out.grad * self.data
    def _compute():
        out.data = np.sum(self.data*self.data,axis=1).reshape(-1,1)
    out._compute = _compute
    out._compute()
    out._backward = _backward
    return out
def sigmoid(self:Value):
    out = Value(0,"sigmoid",{self})
    def _backward():
        sigmoid = 1/(1+np.exp(-self.data))
        self.grad += out.grad*(sigmoid*(1-sigmoid))
    def _compute():
        out.data = 1/(1+np.exp(-self.data))
    out._compute = _compute
    out._compute()
    out._backward = _backward
    return out
def normalize(self:Value):
    out = Value(0,"normalize",{self})
    def _backward():
        row_sum = np.sum(self.data,axis=1).reshape(-1,1)
        self.grad += (out.grad - np.sum(self.data*out.grad,axis=1).reshape(-1,1)/row_sum)/row_sum
    def _compute():
        out.data = self.data/np.sum(self.data,axis = 1).reshape(-1,1)
    out._compute = _compute
    out._compute()
    out._backward = _backward
    return out
def logistic_sigmoid(self:Value):
    return normalize(sigmoid(self))
# graphs
def topsort(r,nodes,order):
        nodes.add(r)
        for cld in r.children:
            if cld not in nodes:
                topsort(cld,nodes,order)
        order.append(r)