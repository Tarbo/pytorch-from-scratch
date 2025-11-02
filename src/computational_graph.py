"""
Scalar Autograd Engine - Computational Graph Implementation

This module implements automatic differentiation (autograd) for scalar values.
It builds a computational graph during forward pass and computes gradients
during backward pass using reverse-mode differentiation (backpropagation).

Key concepts:
- Value: Wraps a scalar number and tracks how it was computed
- Forward pass: Build graph by performing operations
- Backward pass: Traverse graph in reverse, computing gradients via chain rule
"""
from __future__ import annotations
from typing import Union, Tuple, Set, Callable


class Value:
    """
    Wraps a scalar value and builds a computational graph for automatic differentiation.
    
    A Value object stores:
    - data: The actual scalar value
    - grad: The gradient (∂L/∂self) - starts at 0, computed during backward()
    - _prev: Set of parent Values that created this Value
    - _op: String describing the operation that created this Value
    - _backward: Function that computes gradients for parent nodes
    
    Example:
        >>> a = Value(2.0)
        >>> b = Value(3.0)
        >>> c = a + b  # c.data = 5.0
        >>> d = c * Value(4.0)  # d.data = 20.0
        >>> d.backward()  # Compute all gradients
        >>> print(a.grad, b.grad)  # 4.0, 4.0
    """
    
    def __init__(
        self,
        data: Union[float, int],
        _children: Tuple[Value, ...] = (),
        _op: str = '',
        label: str = ''
    ) -> None:
        """
        Initialize a Value node.
        
        Args:
            data: The scalar value (float or int)
            _children: Tuple of parent Values (used internally)
            _op: String describing operation ('+', '*', etc.)
            label: Optional name for debugging/visualization
        """
        self.data: float = float(data)
        self.grad: float = 0.0  # Gradient starts at zero
        self._prev: Set[Value] = set(_children)  # Parents in the computational graph
        self._op: str = _op  # Operation that created this node
        self._backward: Callable[[], None] = lambda: None  # Default: do nothing on backward
        self.label: str = label  # Optional name for printing
    
    def __repr__(self) -> str:
        """String representation for debugging."""
        return f"Value(data={self.data}, grad={self.grad})"
    
    def __add__(self, other: Union[Value, float, int]) -> Value:
        """
        Addition: self + other
        
        Forward: out = self + other
        Backward: ∂out/∂self = 1, ∂out/∂other = 1
        
        Chain rule: 
            self.grad += out.grad × 1
            other.grad += out.grad × 1
        """
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        
        def _backward() -> None:
            # Gradient flows unchanged through addition
            self.grad += out.grad * 1.0
            other.grad += out.grad * 1.0
        
        out._backward = _backward
        return out
    
    def __mul__(self, other: Union[Value, float, int]) -> Value:
        """
        Multiplication: self * other
        
        Forward: out = self × other
        Backward: ∂out/∂self = other, ∂out/∂other = self
        
        Chain rule:
            self.grad += out.grad × other.data
            other.grad += out.grad × self.data
        """
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        
        def _backward() -> None:
            # Gradient scaled by the "other" operand
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data
        
        out._backward = _backward
        return out
    
    def __pow__(self, other: Union[float, int]) -> Value:
        """
        Power: self ** other (only supports constant exponents)
        
        Forward: out = self^other
        Backward: ∂out/∂self = other × self^(other-1)
        
        Chain rule:
            self.grad += out.grad × (other × self^(other-1))
        """
        assert isinstance(other, (int, float)), "Only supporting int/float powers for now"
        out = Value(self.data ** other, (self,), f'**{other}')
        
        def _backward() -> None:
            # Power rule: d/dx(x^n) = n × x^(n-1)
            self.grad += out.grad * (other * self.data ** (other - 1))
        
        out._backward = _backward
        return out
    
    def __truediv__(self, other: Union[Value, float, int]) -> Value:
        """
        Division: self / other
        
        Implemented as: self × other^(-1)
        This reuses multiplication and power operations.
        """
        return self * other**-1
    
    def __neg__(self) -> Value:
        """
        Negation: -self
        
        Implemented as: self × (-1)
        """
        return self * -1
    
    def __sub__(self, other: Union[Value, float, int]) -> Value:
        """
        Subtraction: self - other
        
        Implemented as: self + (-other)
        """
        return self + (-other)
    
    def __radd__(self, other: Union[float, int]) -> Value:
        """Reverse addition: other + self (when other is not a Value)"""
        return self + other
    
    def __rmul__(self, other: Union[float, int]) -> Value:
        """Reverse multiplication: other * self"""
        return self * other
    
    def __rsub__(self, other: Union[float, int]) -> Value:
        """Reverse subtraction: other - self"""
        return Value(other) - self
    
    def __rtruediv__(self, other: Union[float, int]) -> Value:
        """Reverse division: other / self"""
        return Value(other) / self
    
    def tanh(self) -> Value:
        """
        Hyperbolic tangent activation function.
        
        Forward: out = tanh(self) = (e^(2x) - 1) / (e^(2x) + 1)
        Backward: ∂out/∂self = 1 - tanh(self)^2
        """
        import math
        x = self.data
        t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)
        out = Value(t, (self,), 'tanh')
        
        def _backward() -> None:
            # Derivative of tanh: 1 - tanh^2
            self.grad += out.grad * (1 - t**2)
        
        out._backward = _backward
        return out
    
    def exp(self) -> Value:
        """
        Exponential function.
        
        Forward: out = e^self
        Backward: ∂out/∂self = e^self
        """
        import math
        x = self.data
        out = Value(math.exp(x), (self,), 'exp')
        
        def _backward() -> None:
            # Derivative of e^x is e^x (which is out.data)
            self.grad += out.grad * out.data
        
        out._backward = _backward
        return out
    
    def backward(self) -> None:
        """
        Compute gradients for all nodes in the computational graph.
        
        This implements reverse-mode automatic differentiation (backpropagation):
        1. Build topological order (leaves to root)
        2. Set gradient of output to 1.0 (∂self/∂self = 1)
        3. Traverse in reverse order, calling _backward() on each node
        4. Each _backward() updates its parents' gradients using chain rule
        
        Example:
            >>> a = Value(2.0)
            >>> b = Value(3.0)
            >>> c = a * b
            >>> c.backward()
            >>> print(a.grad)  # 3.0 (∂c/∂a = b)
            >>> print(b.grad)  # 2.0 (∂c/∂b = a)
        """
        # Build topological order: each node appears after all its parents
        topo: list[Value] = []
        visited: Set[Value] = set()
        
        def build_topo(v: Value) -> None:
            if v not in visited:
                visited.add(v)
                for parent in v._prev:
                    build_topo(parent)
                topo.append(v)
        
        build_topo(self)
        
        # Initialize: gradient of output with respect to itself is 1
        self.grad = 1.0
        
        # Traverse in reverse topological order, computing gradients
        for node in reversed(topo):
            node._backward()


# Convenience functions for creating Values
def value(x: Union[Value, float, int]) -> Value:
    """Create a Value from a number."""
    return Value(x) if not isinstance(x, Value) else x

