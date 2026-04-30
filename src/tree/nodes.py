import math
from enum import Enum


class Kind(Enum):
    EXPR = 1


class Node:
    arity = 0
    kind = Kind.EXPR
    commutative = False

    def __init__(self, children=None, weights=None):
        self.children = children or []
        self.weights = [1.0] * self.arity if weights is None else list(weights)

    @classmethod
    def create(cls, rng):
        return cls()

    def child(self, i, state):
        return self.weights[i] * self.children[i].eval(state)

    def eval(self, state):
        raise NotImplementedError

    def __str__(self):
        raise NotImplementedError
    

class Constant0Node(Node):
    arity = 0

    def eval(self, state):
        return 0.0

    def __str__(self):
        return "0"


class Constant1Node(Node):
    arity = 0

    def eval(self, state):
        return 1.0

    def __str__(self):
        return "1"


class XNode(Node):
    arity = 0

    def eval(self, state):
        return state[0]

    def __str__(self):
        return "x"


class XDotNode(Node):
    arity = 0

    def eval(self, state):
        return state[1]

    def __str__(self):
        return "x_dot"


class ThetaNode(Node):
    arity = 0

    def eval(self, state):
        return state[2]

    def __str__(self):
        return "theta"


class ThetaDotNode(Node):
    arity = 0

    def eval(self, state):
        return state[3]

    def __str__(self):
        return "theta_dot"


class PlusNode(Node):
    arity = 2
    commutative = True

    def eval(self, state):
        return self.child(0, state) + self.child(1, state)

    def __str__(self):
        return f"({self.weights[0]:.4g}*{self.children[0]} + {self.weights[1]:.4g}*{self.children[1]})"


class SubNode(Node):
    arity = 2

    def eval(self, state):
        return self.child(0, state) - self.child(1, state)

    def __str__(self):
        return f"({self.weights[0]:.4g}*{self.children[0]} - {self.weights[1]:.4g}*{self.children[1]})"


class MulNode(Node):
    arity = 2
    commutative = True

    def eval(self, state):
        return self.child(0, state) * self.child(1, state)

    def __str__(self):
        return f"({self.weights[0]:.4g}*{self.children[0]} * {self.weights[1]:.4g}*{self.children[1]})"


class SinNode(Node):
    arity = 1

    def eval(self, state):
        return math.sin(self.child(0, state))

    def __str__(self):
        return f"sin({self.weights[0]:.4g}*{self.children[0]})"


class CosNode(Node):
    arity = 1

    def eval(self, state):
        return math.cos(self.child(0, state))

    def __str__(self):
        return f"cos({self.weights[0]:.4g}*{self.children[0]})"


class TanhNode(Node):
    arity = 1

    def eval(self, state):
        return math.tanh(self.child(0, state))

    def __str__(self):
        return f"tanh({self.weights[0]:.4g}*{self.children[0]})"


class ProtectedDivNode(Node):
    arity = 2

    def eval(self, state):
        a = self.child(0, state)
        b = self.child(1, state)
        if abs(b) < 1e-12:
            return a
        return a / b

    def __str__(self):
        return f"pdiv({self.weights[0]:.4g}*{self.children[0]}, {self.weights[1]:.4g}*{self.children[1]})"


class ProtectedLogNode(Node):
    arity = 1

    def eval(self, state):
        return math.log(abs(self.child(0, state)) + 1e-12)

    def __str__(self):
        return f"plog({self.weights[0]:.4g}*{self.children[0]})"


class ProtectedSqrtNode(Node):
    arity = 1

    def eval(self, state):
        return math.sqrt(abs(self.child(0, state)))

    def __str__(self):
        return f"psqrt({self.weights[0]:.4g}*{self.children[0]})"


class ProtectedExpNode(Node):
    arity = 1

    def eval(self, state):
        x = max(-50.0, min(50.0, self.child(0, state)))
        return math.exp(x)

    def __str__(self):
        return f"pexp({self.weights[0]:.4g}*{self.children[0]})"