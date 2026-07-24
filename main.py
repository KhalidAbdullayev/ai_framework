from __future__ import annotations
from typing import Optional, Union, Any, Callable
from random import uniform
import numpy as np
import json


def he_init(low, high, size_y, size_x):
    standard_normal = np.random.randn(size_y, size_x)
    fan_in = size_x
    std = np.sqrt(2.0 / fan_in)
    return standard_normal * std

def unifdef(low, high, size_y, size_x):
     return np.random.uniform(low=low, high=high, size=(size_y, size_x))

def zeros_init(low, high, size_y, size_x):
    return np.zeros((1, size_x))


class NeuralMatrix:
    layers: list[Layer]
    batches: Optional[list[MiniBatch]]
    learning_rate: float
    inputs: np.ndarray
    outputs: np.ndarray
    loss: Optional[Loss]
    optimizer: Optional[Optimizer]
    batch_size: int

    def __init__(self, layers: Union[list[Layer], list[int], tuple[int, int, int], list[dict]],
                loss: Optional[Loss] = None, optimizer: Optional[Optimizer] = None,
                rang: Optional[tuple[int, int, Callable]] = None,
                batch_size = 0, norm_res = False, learning_rate: Optional[float] = 0.01,
                activation: Optional[Activation] = None)-> None:
        loss_functions = [CrossEntropy(), MSE()]
        layer_types = [Dense, Relu, Sigmoid, Softmax]
        layer_str = []
        for layer in layer_types:
            layer_str.append(str(layer()))
        optimizer_functions = [SGD(0), Adam(0)]
        def_functions = [unifdef, he_init]
        bias_functions = [unifdef, zeros_init]
        if isinstance(layers, tuple):
            self.layers = []
            for i in range((layers[0] - 1)):
                layer = Dense(None,None)
                layer.set_weights(rang[2], (rang[0], rang[1]), (layers[1], layers[1]))
                b_func = bias_functions[def_functions.index(rang[2])]
                layer.set_bias(b_func, (rang[0], rang[1]), (layers[1], layers[2]))
                self.layers.append(layer)
        elif isinstance(layers, dict):
            self.learning_rate = layers["learning_rate"]
            self.activations = []
            self.loss = None
            for f2 in loss_functions:
                if layers["losses"] == str(f2):
                    self.loss = f2
            for f2 in optimizer_functions:
                if layers["optimizer"] == str(f2):
                    self.optimizer = f2
                    self.optimizer.set_dict(layers["optimizer_info"])
            my_layers = []
            for layer in layers["layers"]:
                for i, layer_type in enumerate(layer_types):
                    if layer_str[i] == layer["type"]:
                        new_layer = layer_type()
                        new_layer.set_dict(layer)
                        my_layers.append(new_layer)
                        break
            self.layers = my_layers
            self.norm_res = layers["normalize_results"]
        elif len(layers) > 0  and isinstance(layers[0], int):
            self.layers = []
            for i in range(len(layers) - 1):
                layer = Dense(None, None)
                layer.set_weights(rang[2], (rang[0], rang[1]), (layers[i], layers[i + 1]))
                self.layers.append(layer)
        else:
            self.layers = layers
            for layer in self.layers:
                if isinstance(layer, Dense):
                    if layer.weights is None:
                        layer.set_weights(rang[2], (rang[0], rang[1]))
                    if layer.bias is None:
                        b_func = bias_functions[def_functions.index(rang[2])]
                        layer.set_bias(b_func, (rang[0], rang[1]))
        if learning_rate is not None:
            self.learning_rate = learning_rate
        if activation is not None:
            for layer in self.layers:
                layer.activation = activation
            self.biases = []
            b_func = bias_functions[def_functions.index(rang[2])]
            for layer in self.layers:
                if isinstance(layer, Dense):
                    layer.set_bias(b_func, (rang[0], rang[1]), (1, layer.weights.shape[1]))
        if loss is not None:
            self.loss = loss
        if optimizer is not None:
            self.optimizer = optimizer
        self.norm_res = norm_res
        self.batches = None
        self.batch_size = batch_size

    def set_inputs(self, inputs: np.ndarray) -> None:
        self.inputs = inputs
        if self.batch_size == 0:
            self.batch_size = len(self.layers)

    def set_outputs(self, outputs: np.ndarray) -> None:
        self.outputs = outputs

    def activate_with_signal(self, powers: np.ndarray) -> Optional[list[float]]:
        for layer in self.layers:
            layer.forward(powers)
            powers = layer.output if layer.output is not None else powers
        return self.layers[-1].get_output()

    def update_weights(self, target: np.ndarray) -> None:
        delta = target
        for layer in reversed(self.layers):
            delta = layer.backward(delta, self.batch_size)
        self.optimizer.update(self.layers)

    def start_learning(self, epochs: int) -> None:
        if self.norm_res:
            self.inputs = (self.inputs - self.inputs.mean()) / self.inputs.std()
        for epoch in range(epochs):
            prediction = self.activate_with_signal(self.inputs)
            total_error = self.loss.find_error(prediction, self.outputs)
            self.update_weights(self.outputs)
            # self.reset_all_signals()
            if epoch % 10000 == 0:
                print(epoch, total_error)

    def summarize_results(self, addinp: Optional[np.ndarray],
                          addout: Optional[np.ndarray]) -> str:
        ans = ""
        results = self.activate_with_signal(self.inputs)
        for i in range(len(self.inputs)):
            ans += "Example: " + str(self.inputs[i]) + "; "
            ans += "Expected: " + str(self.outputs[i]) + "; "
            ans += "Result: " + str(results[i]) + "\n"
        # self.reset_all_signals()
        if addinp is not None:
            results2 = self.activate_with_signal(addinp)
            ans += "\n"
            for i in range(len(self.inputs)):
                ans += "Example: " + str(addinp[i]) + "; "
                ans += "Expected: " + str(addout[i]) + "; "
                ans += "Result: " + str(results2[i]) + "\n"
            # self.reset_all_signals()
        return ans

    def __str__(self) -> str:
        answer = "NeuralNetwork:\n"
        for i, layer in enumerate(self.layers):
            answer += "{Layer " + str(i) + ":\n"
            if isinstance(layer, Dense):
                for row in layer.get_weights():
                    answer += "["
                    for x in row:
                        answer += str(x) + " "
                    answer += "]\n"
                answer += "Bias: "
                for bias in layer.get_bias():
                    answer += str(bias) + " "
                answer += "}\n"
        return answer

    def to_dict(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "layers": [layer.to_dict() for layer in self.layers],
            "losses": str(self.loss),
            "optimizer": str(self.optimizer),
            "optimizer_info": self.optimizer.to_dict(),
            "normalize_results": self.norm_res
        }

    def generate_increasing(self, count: int):
        inputs = []
        outputs = []
        for _ in range(count):
            inputs.append([uniform(0, 1), uniform(0, 1), uniform(0, 1)])
            outputs.append([int(inputs[-1][0] <= inputs[-1][1] <= inputs[-1][2])])
        self.set_inputs(np.array(inputs))
        self.set_outputs(np.array(outputs))


class MiniBatch:
    inputs: np.ndarray
    outputs: np.ndarray

    def __init__(self, inputs: np.ndarray, outputs: np.ndarray):
        self.inputs = inputs
        self.outputs = outputs


class Layer:
    def __init__(self):
        self.input = None
        self.output = None
        self.delta = None

    def forward(self, powers: Optional[np.ndarray]):
        raise NotImplementedError

    def backward(self, grad_output: Optional[np.array], batch):
        raise NotImplementedError

    def to_dict(self):
        raise NotImplementedError

    def set_dict(self, info: dict):
        raise NotImplementedError

    def get_delta(self):
        return self.delta

    def get_weights(self):
        raise NotImplementedError

    def get_bias(self):
        raise NotImplementedError

    def get_output(self):
        return self.output

    def find_grads(self, prev_output: Optional[np.ndarray]):
        raise NotImplementedError


class Dense(Layer):
    weights: Optional[np.ndarray]
    bias: Optional[np.ndarray]
    output: Any
    delta: Any
    grad_w: Optional[float]
    grad_b: Optional[float]
    x: int
    y: int

    def __init__(self, weights: Optional[np.ndarray] = None,
                 bias: Optional[np.ndarray] = None, y=0, x=0):
        super().__init__()
        if weights is not None and y == 0:
            self.y = weights.shape[0]
        else:
            self.y = y
        if weights is not None and x == 0:
            self.x = weights.shape[1]
        else:
            self.x = x
        self.weights = weights
        self.bias = bias
        self.grad_w = None
        self.grad_b = None

    def set_weights(self, init_f: Callable, rang: tuple, size=()):
        if len(size) < 2:
            self.weights = init_f(rang[0], rang[1], self.y, self.x)
        else:
            self.weights = init_f(rang[0], rang[1], size[0], size[1])

    def set_bias(self, init_f: Callable, rang: tuple, size=()):
        if len(size) < 2:
            self.bias = init_f(rang[0], rang[1], 1, self.x)
        else:
            self.bias = init_f(rang[0], rang[1], size[0], size[1])

    def forward(self, powers: Optional[np.ndarray]):
        self.input = powers
        self.output = np.dot(self.input, self.weights) + self.bias
        return self.output

    def backward(self, delta: Optional[np.array], batch):
        # if delta is None:
        #     if isinstance(self.activation, Softmax):
        #         self.delta = self.activation.target_derivative(self.output, target)
        #     else:
        #         error = self.output - target
        #         self.delta = error * self.activation.derivative(self.output)
        # else:
        #     hidden_error = np.dot(target, next_weights.T)
        #     self.delta = hidden_error * self.activation.derivative(self.output)
        self.grad_w = self.input.T @ delta / batch
        self.grad_b = np.sum(delta, axis=0, keepdims=True) / batch
        self.delta = delta @ self.weights.T
        return self.delta

    def get_weights(self):
        return self.weights

    def get_bias(self):
        return self.bias

    def get_output(self):
        return self.output

    # def find_grads(self, prev_output: Optional[np.ndarray]):
    #     batch = self.delta.shape[0]
    #     if prev_output is None:
    #         previous = self.z
    #     else:
    #         previous = prev_output
    #     self.grad_w = previous.T @ self.delta / batch
    #     self.grad_b = np.sum(self.delta, axis=0, keepdims=True) / batch

    def to_dict(self):
        return {
            "type": str(self),
            "weights": self.weights.tolist(),
            "bias": self.bias.tolist()
        }

    def set_dict(self, info: dict):
        self.weights = np.array(info["weights"])
        self.bias = np.array(info["bias"])

    def __str__(self):
        return "Dense"


class Optimizer:
    learning_rate: float

    def __init__(self, learning_rate: float):
        self.learning_rate = learning_rate

    def update(self, layers: list[Layer]):
        raise NotImplementedError

    def __str__(self):
        return "Optimizer"

    def to_dict(self):
        return {"learning_rate": self.learning_rate}

    def set_dict(self, info: dict):
        self.learning_rate = info["learning_rate"]


class SGD(Optimizer):
    def __init__(self, learning_rate: float):
        super().__init__(learning_rate)

    def update(self, layers: list[Layer]):
        for layer in layers:
            if isinstance(layer, Dense):
                layer.weights -= self.learning_rate * layer.grad_w
                layer.bias -= self.learning_rate * layer.grad_b

    def __str__(self):
        return "SGD"


class Adam(Optimizer):

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, eps=1e-8, t = 0):
        super().__init__(learning_rate)

        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        self.t = t

        self.m_w = None
        self.v_w = None

        self.m_b = None
        self.v_b = None

    def set_values(self, learning_rate, beta1, beta2, eps, t, m_w, v_w, m_b, v_b):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = t
        self.m_w = [np.array(x) for x in m_w]
        self.v_w = [np.array(x) for x in v_w]
        self.m_b = [np.array(x) for x in m_b]
        self.v_b = [np.array(x) for x in v_b]

    def update(self, layers: list[Layer]):

        # создаём память при первом вызове
        if self.m_w is None:

            self.m_w = [np.zeros_like(layer.get_weights()) for layer in layers]
            self.v_w = [np.zeros_like(layer.get_weights()) for layer in layers]

            self.m_b = [np.zeros_like(layer.get_bias()) for layer in layers]
            self.v_b = [np.zeros_like(layer.get_bias()) for layer in layers]

        self.t += 1

        for i, layer in enumerate(layers):
            if isinstance(layer, Dense):

                # ----- weights -----

                self.m_w[i] = (self.beta1 * self.m_w[i] + (1 - self.beta1) * layer.grad_w)

                self.v_w[i] = (self.beta2 * self.v_w[i] + (1 - self.beta2) * layer.grad_w ** 2)

                m_hat = self.m_w[i] / (1 - self.beta1 ** self.t)
                v_hat = self.v_w[i] / (1 - self.beta2 ** self.t)

                layer.weights -= (self.learning_rate * m_hat/ (np.sqrt(v_hat) + self.eps))

                # ----- biases -----

                self.m_b[i] = (self.beta1 * self.m_b[i] + (1 - self.beta1) * layer.grad_b)

                self.v_b[i] = (self.beta2 * self.v_b[i] + (1 - self.beta2) * layer.grad_b ** 2)

                m_hat = self.m_b[i] / (1 - self.beta1 ** self.t)
                v_hat = self.v_b[i] / (1 - self.beta2 ** self.t)

                layer.bias -= (self.learning_rate * m_hat / (np.sqrt(v_hat) + self.eps))

    def __str__(self):
        return "Adam"

    def to_dict(self):
        return {"learning_rate": self.learning_rate,
                "beta1": self.beta1,
                "beta2": self.beta2,
                "eps": self.eps, "t": self.t,
                "m_w": [m_w.tolist() for m_w in self.m_w],
                "v_w": [v_w.tolist() for v_w in self.v_w],
                "m_b": [m_b.tolist() for m_b in self.m_b],
                "v_b": [v_b.tolist() for v_b in self.v_b]}

    def set_dict(self, info: dict):
        self.set_values(info["learning_rate"], info["beta1"], info["beta2"], info["eps"], info["t"],
            info["m_w"], info["v_w"], info["m_b"], info["v_b"])


class Activation(Layer):
    @staticmethod
    def derivative(x):
        pass

    def __str__(self):
        return "Activation"

    def get_weights(self):
        return None

    def get_bias(self):
        return None

    def find_grads(self, prev_output: Optional[np.ndarray]):
        return None

    def to_dict(self):
        return {"type": str(self)}

    def set_dict(self, info: dict):
        pass


class Relu(Activation):
    def forward(self, powers: Optional[np.ndarray]):
        self.input = powers
        self.output = np.maximum(0, powers)
        return self.output

    def backward(self, delta: Optional[np.array], batch):
        self.delta = delta * (self.input > 0)
        return delta * (self.input > 0)

    @staticmethod
    def derivative(x):
        return (x > 0).astype(float)

    def __str__(self):
        return "Relu"


class Sigmoid(Activation):
    def forward(self, powers: Optional[np.ndarray]):
        self.input = powers
        self.output =  1 / (1 + np.exp(-powers))
        return self.output

    def backward(self, delta: Optional[np.array], batch):
        self.delta = delta * self.output * (1 - self.output)
        return self.delta

    @staticmethod
    def derivative(x):
        return x * (1 - x)

    def __str__(self):
        return "Sigmoid"


class Softmax(Activation):
    def forward(self, powers: Optional[np.ndarray]):
        self.input = powers
        x = powers - np.max(powers, axis=1, keepdims=True)
        exp = np.exp(x)
        self.output = exp / np.sum(exp, axis=1, keepdims=True)
        return self.output

    def backward(self, delta: Optional[np.array], batch):
        self.delta = self.output - delta
        return self.delta

    @staticmethod
    def derivative(x):
        pass

    @staticmethod
    def target_derivative(x, target):
        return x - target

    def __str__(self):
        return "Softmax"


class Loss:
    @staticmethod
    def find_error(prediction, target):
        pass

    def __str__(self):
        return "Loss"


class CrossEntropy(Loss):
    @staticmethod
    def find_error(prediction, target):
        eps = 1e-15
        prediction = np.clip(prediction, eps, 1 - eps)
        return -np.mean(np.sum(target * np.log(prediction), axis=1))

    def __str__(self):
        return "CrossEntropy"


class MSE(Loss):
    @staticmethod
    def find_error(prediction, target):
        return (prediction - target) ** 2

    def __str__(self):
        return "MSE"



network = NeuralMatrix([Dense(y = 3, x = 3), Relu(),
                        Dense(y = 3, x = 3), Relu(),
                        Dense(y = 3, x = 3), Softmax()],
                        CrossEntropy(), Adam(0.01), (-1, 1, he_init),
                        norm_res = True)

# with open('FindGreatest.txt', 'r', encoding='utf-8') as file:
#     data_dict = json.load(file)
# network = NeuralMatrix(data_dict)

network.set_inputs(np.array([
    [0.0, 0.1, 0.2],
    [1.3, 0.4, 0.2],
    [6.5, 7.9, 1.2],
    [8.2, 3.4, 5.6],
    [1.2, 4.6, 8.9],
    [0.1, 0.3, 0.2],
    [0.0, 7.0, 10.6],
    [8.9, 5.6, 8.5],
    [6.5, 6.8, 4.3],
    [8.6, 5.5, 3.4],
    [4.2, 8.9, 0.1],
    [3.4, 2.1, 5.6]
]))

network.set_outputs(np.array([
    [0, 0, 1],[1, 0, 0],[0, 1, 0],[1, 0, 0],[0, 0, 1],[0, 1, 0],
    [0, 0, 1],[1, 0, 0],[0, 1, 0],[1, 0, 0],[0, 1, 0],[0, 0, 1]
]))

adinp = (np.array([
    [1.0, 1.3, 1.8],
    [2.3, 3.4, 2.5],
    [2.6, 7.8, 1.7],
    [3.4, 1.9, 0.9],
    [4.5, 2.2, 8.9],
    [7.8, 6.5, 7.2],
    [3.4, 3.7, 4.0],
    [3.4, 7.8, 5.6],
    [2.1, 4.5, 2.0],
    [1.3, 0.9, 0.3],
    [3.1, 2.9, 3.5],
    [9.8, 7.6, 9.5]
]))

adout = (np.array([
    [0, 0, 1],[0, 1, 0],[0, 1, 0],[1, 0, 0],[0, 0, 1],[1, 0, 0],
    [0, 0, 1],[0, 1, 0],[0, 1, 0],[1, 0, 0],[0, 0, 1],[1, 0, 0]
]))

network.start_learning(100000)
print(str(network))
print(network.summarize_results(adinp, adout))
with open("FindGreatest.txt", "w") as json_file:
    # noinspection PyTypeChecker
    json.dump(network.to_dict(), json_file, indent=4, sort_keys=True)