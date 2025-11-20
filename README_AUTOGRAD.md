# Scalar Autograd Engine - Computational Graph Implementation

## 🎯 What You've Built

A **scalar automatic differentiation engine** that implements:
- ✅ Computational graph construction during forward pass
- ✅ Reverse-mode automatic differentiation (backpropagation)
- ✅ Gradient computation via chain rule
- ✅ All basic operations (+, -, *, /, **)
- ✅ Neural network operations (tanh, exp)

This is the **foundation of PyTorch, TensorFlow, and JAX**!

## 📁 Files Created

```
pytorch-from-scratch/
├── src/
│   └── computational_graph.py    # Value class with autograd
├── tests/
│   └── test_computational_graph.py    # Comprehensive tests
├── demo_autograd.py              # Interactive demos
└── README_AUTOGRAD.md            # This file
```

## 🚀 How to Use

### 1. Run the Demo

```bash
python demo_autograd.py
```

This will show 5 demos including the examples we discussed!

### 2. Run the Tests

```bash
pytest tests/test_computational_graph.py -v
```

All tests should pass! ✅

### 3. Try It Yourself

```python
from src.computational_graph import Value

# Create values
a = Value(2.0)
b = Value(3.0)
c = Value(4.0)

# Build computational graph (forward pass)
e = (a + b) * c

# Compute gradients (backward pass)
e.backward()

# Check gradients
print(f"∂e/∂a = {a.grad}")  # 4.0
print(f"∂e/∂b = {b.grad}")  # 4.0
print(f"∂e/∂c = {c.grad}")  # 5.0
```

## 🧠 Key Concepts Implemented

### 1. Value Class
Each `Value` wraps a scalar and tracks:
- `data` - The actual number
- `grad` - Gradient (∂Loss/∂this_value)
- `_prev` - Parent nodes (dependencies)
- `_op` - Operation that created this
- `_backward` - Function to compute parent gradients

### 2. Forward Pass
Operations (+, *, etc.) create new Values and build the graph:
```python
a = Value(2)
b = Value(3)
c = a + b  # Creates new Value with _prev={a, b}
```

### 3. Backward Pass
`.backward()` walks the graph in reverse, computing gradients:
```python
c.backward()  # Computes a.grad and b.grad automatically
```

### 4. Chain Rule
Each operation knows its local derivative:
```python
# For c = a * b:
# ∂c/∂a = b  (local derivative)
# Chain rule: a.grad += c.grad * b
```

## 📚 What Each Test Shows

| Test | Concept |
|------|---------|
| `test_addition` | Basic operation and gradient |
| `test_multiplication` | Product rule |
| `test_simple_graph` | Multi-step chain rule |
| `test_complex_graph` | Gradient accumulation (when variable used twice) |
| `test_simple_neuron` | Neural network building block |
| `test_mse_loss_and_gradients` | How neural networks learn |

## 🎓 How It Works (Technical)

### Topological Sort
Backward pass visits nodes in reverse topological order:
1. Start at output (e.g., loss)
2. Recursively visit all dependencies
3. Reverse the order
4. Apply gradients in that order

### Gradient Accumulation
Uses `+=` not `=` because a value might contribute through multiple paths:
```python
f = a * b + a * c  # 'a' appears twice
f.backward()
# a.grad = b + c (sum of both paths)
```

### Closures for _backward
Each operation's `_backward` function is a closure that "remembers" values at forward time:
```python
def __mul__(self, other):
    out = Value(self.data * other.data)
    
    def _backward():
        # These values are "captured" from forward pass
        self.grad += out.grad * other.data
        other.grad += out.grad * self.data
    
    out._backward = _backward
    return out
```

## 💡 Study Guide

### 1. Read the Code
Start with `src/computational_graph.py`:
1. Read `__init__` and `__repr__`
2. Understand `__add__` (simplest operation)
3. Understand `__mul__` (uses values from forward pass)
4. Study `backward()` (topological sort + gradient flow)

### 2. Run Tests One at a Time
```bash
pytest tests/test_computational_graph.py::TestBasicOperations::test_addition -v
```

### 3. Modify and Experiment
Try adding new operations:
- ReLU activation: `max(0, x)`
- Sigmoid: `1 / (1 + exp(-x))`
- MSE loss function

### 4. Compare with PyTorch
```python
import torch

# PyTorch version
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
c = a + b
c.backward()
print(a.grad, b.grad)

# Your version
from src.computational_graph import Value
a = Value(2.0)
b = Value(3.0)
c = a + b
c.backward()
print(a.grad, b.grad)

# Same result! 🎉
```

## 🔥 Next Steps

### Immediate (Deepen Understanding)
1. **Add ReLU**: Implement `relu()` method with correct backward pass
2. **Add Sigmoid**: Implement sigmoid activation
3. **Visualize Graph**: Create function to visualize computational graph

### Next Phase (Move to Tensors)
1. Extend from scalars to multi-dimensional arrays (tensors)
2. Add matrix operations (@, reshape, etc.)
3. Handle broadcasting
4. This is what PyTorch actually uses!

## 📖 Resources

- **[Micrograd](https://github.com/karpathy/micrograd)** - Similar implementation by Karpathy
- **[Building micrograd video](https://www.youtube.com/watch?v=VMj-3S1tku0)** - Step-by-step walkthrough
- **[Backprop Calculus](http://colah.github.io/posts/2015-08-Backprop/)** - Visualizations

## 🎯 Achievement Unlocked!

You've built the **core of automatic differentiation** - the engine that powers all modern deep learning frameworks! This is what makes neural networks trainable.

**You now understand:**
- ✅ How computational graphs work
- ✅ How backpropagation computes gradients
- ✅ How the chain rule enables multi-layer learning
- ✅ The foundation of PyTorch, TensorFlow, JAX

---

**Ready for the next challenge?** Ask me about the follow-up exercise to solidify your knowledge!

