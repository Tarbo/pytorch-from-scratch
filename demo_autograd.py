"""
Demo: Scalar Autograd Engine in Action

This script demonstrates the computational graph and automatic differentiation
we discussed in our conversation. Run this to see it work!

Usage:
    python demo_autograd.py
"""

from src.computational_graph import Value


def demo_basic_example():
    """
    Example from our discussion: e = (a + b) * c
    
    We calculated these gradients by hand:
    - ∂e/∂a = 4
    - ∂e/∂b = 4  
    - ∂e/∂c = 5
    """
    print("=" * 60)
    print("DEMO 1: Basic Example - e = (a + b) * c")
    print("=" * 60)
    
    a = Value(2.0, label='a')
    b = Value(3.0, label='b')
    c = Value(4.0, label='c')
    
    print(f"\nInputs:")
    print(f"  a = {a.data}")
    print(f"  b = {b.data}")
    print(f"  c = {c.data}")
    
    # Forward pass
    d = a + b
    e = d * c
    
    print(f"\nForward Pass:")
    print(f"  d = a + b = {d.data}")
    print(f"  e = d * c = {e.data}")
    
    # Backward pass
    e.backward()
    
    print(f"\nBackward Pass (Gradients):")
    print(f"  ∂e/∂a = {a.grad} (expected: 4.0) ✓" if abs(a.grad - 4.0) < 1e-6 else f"  ∂e/∂a = {a.grad} ✗")
    print(f"  ∂e/∂b = {b.grad} (expected: 4.0) ✓" if abs(b.grad - 4.0) < 1e-6 else f"  ∂e/∂b = {b.grad} ✗")
    print(f"  ∂e/∂c = {c.grad} (expected: 5.0) ✓" if abs(c.grad - 5.0) < 1e-6 else f"  ∂e/∂c = {c.grad} ✗")


def demo_gradient_accumulation():
    """
    Example with gradient accumulation: f = (a * b) + (a * c)
    
    'a' appears twice, so gradients from both paths sum up.
    """
    print("\n" + "=" * 60)
    print("DEMO 2: Gradient Accumulation - f = (a * b) + (a * c)")
    print("=" * 60)
    
    a = Value(2.0, label='a')
    b = Value(3.0, label='b')
    c = Value(4.0, label='c')
    
    print(f"\nInputs:")
    print(f"  a = {a.data}")
    print(f"  b = {b.data}")
    print(f"  c = {c.data}")
    
    # Forward pass
    path1 = a * b
    path2 = a * c
    f = path1 + path2
    
    print(f"\nForward Pass:")
    print(f"  path1 = a * b = {path1.data}")
    print(f"  path2 = a * c = {path2.data}")
    print(f"  f = path1 + path2 = {f.data}")
    
    # Backward pass
    f.backward()
    
    print(f"\nBackward Pass (Gradients):")
    print(f"  ∂f/∂a = {a.grad} (expected: 7.0 = b + c) ✓" if abs(a.grad - 7.0) < 1e-6 else f"  ∂f/∂a = {a.grad} ✗")
    print(f"  ∂f/∂b = {b.grad} (expected: 2.0 = a) ✓" if abs(b.grad - 2.0) < 1e-6 else f"  ∂f/∂b = {b.grad} ✗")
    print(f"  ∂f/∂c = {c.grad} (expected: 2.0 = a) ✓" if abs(c.grad - 2.0) < 1e-6 else f"  ∂f/∂c = {c.grad} ✗")
    
    print("\n  Note: a.grad = b + c because 'a' contributes through TWO paths!")


def demo_simple_neuron():
    """
    Example of a simple neuron with activation function.
    This is the building block of neural networks!
    """
    print("\n" + "=" * 60)
    print("DEMO 3: Simple Neuron - output = tanh(w1*x1 + w2*x2 + b)")
    print("=" * 60)
    
    # Inputs
    x1 = Value(1.0, label='x1')
    x2 = Value(2.0, label='x2')
    
    # Parameters (weights and bias)
    w1 = Value(0.5, label='w1')
    w2 = Value(0.3, label='w2')
    b = Value(0.1, label='b')
    
    print(f"\nInputs:")
    print(f"  x1 = {x1.data}")
    print(f"  x2 = {x2.data}")
    
    print(f"\nParameters:")
    print(f"  w1 = {w1.data}")
    print(f"  w2 = {w2.data}")
    print(f"  b  = {b.data}")
    
    # Forward pass: neuron computation
    z = w1*x1 + w2*x2 + b  # Weighted sum
    output = z.tanh()       # Activation function
    
    print(f"\nForward Pass:")
    print(f"  z = w1*x1 + w2*x2 + b = {z.data}")
    print(f"  output = tanh(z) = {output.data}")
    
    # Backward pass
    output.backward()
    
    print(f"\nBackward Pass (Gradients):")
    print(f"  ∂output/∂w1 = {w1.grad:.4f}")
    print(f"  ∂output/∂w2 = {w2.grad:.4f}")
    print(f"  ∂output/∂b  = {b.grad:.4f}")
    print(f"  ∂output/∂x1 = {x1.grad:.4f}")
    print(f"  ∂output/∂x2 = {x2.grad:.4f}")
    
    print("\n  These gradients tell us how to adjust weights to change output!")


def demo_training_step():
    """
    Example of a simple training step with loss and weight update.
    This is how neural networks learn!
    """
    print("\n" + "=" * 60)
    print("DEMO 4: Training Step - Learn from Error")
    print("=" * 60)
    
    # Simple model: prediction = w * x + b
    w = Value(0.5, label='weight')
    b = Value(0.0, label='bias')
    x = Value(2.0, label='input')
    target = Value(3.0, label='target')
    
    print(f"\nScenario: Learn to predict target from input")
    print(f"  Input (x) = {x.data}")
    print(f"  Target = {target.data}")
    print(f"  Initial weight (w) = {w.data}")
    print(f"  Initial bias (b) = {b.data}")
    
    # Forward pass
    prediction = w * x + b
    print(f"\nForward Pass:")
    print(f"  Prediction = w * x + b = {prediction.data}")
    print(f"  Error = {prediction.data - target.data}")
    
    # Loss: Mean Squared Error
    error = prediction - target
    loss = error ** 2
    
    print(f"  Loss (MSE) = {loss.data}")
    
    # Backward pass
    loss.backward()
    
    print(f"\nBackward Pass:")
    print(f"  ∂Loss/∂w = {w.grad}")
    print(f"  ∂Loss/∂b = {b.grad}")
    
    # Gradient descent update
    learning_rate = 0.1
    w_new = w.data - learning_rate * w.grad
    b_new = b.data - learning_rate * b.grad
    
    print(f"\nGradient Descent Update (lr = {learning_rate}):")
    print(f"  w_new = {w.data} - {learning_rate} × {w.grad} = {w_new}")
    print(f"  b_new = {b.data} - {learning_rate} × {b.grad} = {b_new}")
    
    # Show prediction with new weights
    prediction_new = w_new * x.data + b_new
    print(f"\nWith new weights:")
    print(f"  New prediction = {prediction_new}")
    print(f"  New error = {prediction_new - target.data}")
    print(f"  Improvement: Error went from {prediction.data - target.data:.4f} to {prediction_new - target.data:.4f}!")
    
    print("\n  This is EXACTLY how neural networks learn! 🎉")


def demo_complex_expression():
    """
    Example with a more complex expression to show the power of autograd.
    """
    print("\n" + "=" * 60)
    print("DEMO 5: Complex Expression - Autograd Handles It!")
    print("=" * 60)
    
    x = Value(2.0, label='x')
    y = Value(3.0, label='y')
    
    # Complex expression: f = (x^2 + y) / (x * y - 1)
    numerator = x**2 + y
    denominator = x * y - 1
    f = numerator / denominator
    
    print(f"\nExpression: f = (x² + y) / (x*y - 1)")
    print(f"  x = {x.data}")
    print(f"  y = {y.data}")
    
    print(f"\nForward Pass:")
    print(f"  x² = {x.data**2}")
    print(f"  numerator = x² + y = {numerator.data}")
    print(f"  denominator = x*y - 1 = {denominator.data}")
    print(f"  f = {f.data}")
    
    # Backward pass - autograd computes this automatically!
    f.backward()
    
    print(f"\nBackward Pass (computed automatically!):")
    print(f"  ∂f/∂x = {x.grad:.4f}")
    print(f"  ∂f/∂y = {y.grad:.4f}")
    
    print("\n  Imagine computing these gradients by hand... painful!")
    print("  Autograd does it instantly! This is the power you've built! 💪")


def main():
    """Run all demos."""
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 58 + "║")
    print("║" + "  🔥 SCALAR AUTOGRAD ENGINE - COMPUTATIONAL GRAPH DEMO 🔥  ".center(58) + "║")
    print("║" + " " * 58 + "║")
    print("╚" + "═" * 58 + "╝")
    print("\nThis demonstrates the concepts we discussed:")
    print("  • Computational graphs")
    print("  • Forward pass (compute outputs)")
    print("  • Backward pass (compute gradients via chain rule)")
    print("  • Gradient accumulation")
    print("  • How neural networks learn")
    
    demo_basic_example()
    demo_gradient_accumulation()
    demo_simple_neuron()
    demo_training_step()
    demo_complex_expression()
    
    print("\n" + "=" * 60)
    print("CONGRATULATIONS! 🎉")
    print("=" * 60)
    print("\nYou now understand the core of PyTorch, TensorFlow, and JAX!")
    print("This is automatic differentiation - the foundation of deep learning.")
    print("\nNext steps:")
    print("  1. Study the code in src/computational_graph.py")
    print("  2. Run the tests: pytest tests/test_computational_graph.py -v")
    print("  3. Modify and experiment!")
    print("  4. Ready for the follow-up challenge? Ask me!")
    print()


if __name__ == "__main__":
    main()

