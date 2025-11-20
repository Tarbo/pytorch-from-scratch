"""
Tests for the scalar autograd engine (computational graph).

These tests verify that:
1. Forward pass computes correct values
2. Backward pass computes correct gradients
3. Gradients match hand-calculated values from chain rule
"""
import pytest
import sys
sys.path.insert(0, '../src')
from src.computational_graph import Value


class TestBasicOperations:
    """Test individual operations and their gradients."""
    
    def test_addition(self):
        """Test forward and backward pass for addition."""
        a = Value(2.0, label='a')
        b = Value(3.0, label='b')
        c = a + b
        
        # Forward pass
        assert c.data == 5.0, "Forward pass: 2 + 3 should equal 5"
        
        # Backward pass
        c.backward()
        assert a.grad == 1.0, "∂c/∂a should be 1"
        assert b.grad == 1.0, "∂c/∂b should be 1"
    
    def test_multiplication(self):
        """Test forward and backward pass for multiplication."""
        a = Value(2.0, label='a')
        b = Value(3.0, label='b')
        c = a * b
        
        # Forward pass
        assert c.data == 6.0, "Forward pass: 2 * 3 should equal 6"
        
        # Backward pass
        c.backward()
        assert a.grad == 3.0, "∂c/∂a should be b = 3"
        assert b.grad == 2.0, "∂c/∂b should be a = 2"
    
    def test_subtraction(self):
        """Test subtraction (implemented as addition + negation)."""
        a = Value(5.0)
        b = Value(3.0)
        c = a - b
        
        # Forward pass
        assert c.data == 2.0, "Forward pass: 5 - 3 should equal 2"
        
        # Backward pass
        c.backward()
        assert a.grad == 1.0, "∂c/∂a should be 1"
        assert b.grad == -1.0, "∂c/∂b should be -1"
    
    def test_division(self):
        """Test division (implemented as multiplication by power)."""
        a = Value(6.0)
        b = Value(3.0)
        c = a / b
        
        # Forward pass
        assert c.data == 2.0, "Forward pass: 6 / 3 should equal 2"
        
        # Backward pass
        c.backward()
        assert abs(a.grad - 1/3) < 1e-6, "∂c/∂a should be 1/b = 1/3"
        assert abs(b.grad - (-2/3)) < 1e-6, "∂c/∂b should be -a/b² = -6/9 = -2/3"
    
    def test_power(self):
        """Test power operation."""
        a = Value(2.0)
        b = a ** 3
        
        # Forward pass
        assert b.data == 8.0, "Forward pass: 2^3 should equal 8"
        
        # Backward pass
        b.backward()
        assert abs(a.grad - 12.0) < 1e-6, "∂b/∂a should be 3*a² = 3*4 = 12"


class TestComputationalGraph:
    """Test the example from our discussion: e = (a + b) * c"""
    
    def test_simple_graph(self):
        """
        Test: e = (a + b) * c with a=2, b=3, c=4
        
        Expected:
            e = 20
            ∂e/∂a = 4 (= c)
            ∂e/∂b = 4 (= c)
            ∂e/∂c = 5 (= a + b)
        """
        a = Value(2.0, label='a')
        b = Value(3.0, label='b')
        c = Value(4.0, label='c')
        
        # Build computational graph
        d = a + b
        e = d * c
        
        # Forward pass
        assert d.data == 5.0, "d = a + b = 5"
        assert e.data == 20.0, "e = d * c = 20"
        
        # Backward pass
        e.backward()
        
        # Check gradients match our hand calculations
        assert abs(a.grad - 4.0) < 1e-6, "∂e/∂a should be 4"
        assert abs(b.grad - 4.0) < 1e-6, "∂e/∂b should be 4"
        assert abs(c.grad - 5.0) < 1e-6, "∂e/∂c should be 5"
    
    def test_complex_graph(self):
        """
        Test more complex expression: f = (a * b) + (a * c)
        
        This tests gradient accumulation: 'a' appears twice,
        so gradients from both paths should sum.
        """
        a = Value(2.0, label='a')
        b = Value(3.0, label='b')
        c = Value(4.0, label='c')
        
        # f = (a * b) + (a * c)
        d = a * b  # 6
        e = a * c  # 8
        f = d + e  # 14
        
        # Forward pass
        assert f.data == 14.0, "f = (2*3) + (2*4) = 14"
        
        # Backward pass
        f.backward()
        
        # ∂f/∂a comes from two paths: b + c
        assert abs(a.grad - 7.0) < 1e-6, "∂f/∂a = b + c = 3 + 4 = 7"
        assert abs(b.grad - 2.0) < 1e-6, "∂f/∂b = a = 2"
        assert abs(c.grad - 2.0) < 1e-6, "∂f/∂c = a = 2"


class TestNeuralNetworkOperations:
    """Test operations commonly used in neural networks."""
    
    def test_tanh_activation(self):
        """Test tanh activation function."""
        import math
        
        x = Value(0.5)
        y = x.tanh()
        
        # Forward pass
        expected = math.tanh(0.5)
        assert abs(y.data - expected) < 1e-6, f"tanh(0.5) should be {expected}"
        
        # Backward pass
        y.backward()
        expected_grad = 1 - math.tanh(0.5)**2
        assert abs(x.grad - expected_grad) < 1e-6, f"∂tanh/∂x should be {expected_grad}"
    
    def test_exp_function(self):
        """Test exponential function."""
        import math
        
        x = Value(2.0)
        y = x.exp()
        
        # Forward pass
        assert abs(y.data - math.exp(2.0)) < 1e-6, "exp(2) should be e^2"
        
        # Backward pass
        y.backward()
        assert abs(x.grad - math.exp(2.0)) < 1e-6, "∂exp(x)/∂x should be exp(x)"
    
    def test_simple_neuron(self):
        """
        Test a simple neuron: output = tanh(w1*x1 + w2*x2 + b)
        
        This mimics a real neural network computation.
        """
        # Inputs
        x1 = Value(1.0, label='x1')
        x2 = Value(2.0, label='x2')
        
        # Weights
        w1 = Value(0.5, label='w1')
        w2 = Value(0.3, label='w2')
        
        # Bias
        b = Value(0.1, label='b')
        
        # Forward pass: neuron computation
        z = w1*x1 + w2*x2 + b  # weighted sum
        output = z.tanh()       # activation
        
        # Forward values should be computed
        assert output.data != 0, "Neuron should produce output"
        
        # Backward pass
        output.backward()
        
        # All parameters should have gradients
        assert w1.grad != 0, "Weight 1 should have gradient"
        assert w2.grad != 0, "Weight 2 should have gradient"
        assert b.grad != 0, "Bias should have gradient"
        assert x1.grad != 0, "Input 1 should have gradient"
        assert x2.grad != 0, "Input 2 should have gradient"


class TestEdgeCases:
    """Test edge cases and special scenarios."""
    
    def test_scalar_operations(self):
        """Test operations with regular Python numbers."""
        a = Value(2.0)
        
        # These should work due to __radd__, __rmul__, etc.
        b = 3 + a      # 3.__add__(a) fails, calls a.__radd__(3)
        c = 4 * a      # Similar
        d = a + 5      # Normal __add__
        e = a * 6      # Normal __mul__
        
        assert b.data == 5.0
        assert c.data == 8.0
        assert d.data == 7.0
        assert e.data == 12.0
    
    def test_multiple_backward_calls(self):
        """
        Test that calling backward() multiple times accumulates gradients.
        (This is similar to batch gradient accumulation in training)
        """
        a = Value(2.0)
        b = Value(3.0)
        
        # First computation
        c = a * b
        c.backward()
        
        first_grad_a = a.grad
        first_grad_b = b.grad
        
        # Second computation (gradients should accumulate)
        d = a * b
        d.backward()
        
        # Gradients should have accumulated (doubled)
        assert a.grad == 2 * first_grad_a, "Gradients should accumulate"
        assert b.grad == 2 * first_grad_b, "Gradients should accumulate"
    
    def test_zero_gradient_initialization(self):
        """Test that gradients start at zero."""
        a = Value(5.0)
        b = Value(3.0)
        c = a + b
        
        # Before backward, all gradients should be zero
        assert a.grad == 0.0, "Initial gradient should be zero"
        assert b.grad == 0.0, "Initial gradient should be zero"
        assert c.grad == 0.0, "Initial gradient should be zero"


class TestRealWorldExample:
    """Test a real-world scenario: computing loss and gradients."""
    
    def test_mse_loss_and_gradients(self):
        """
        Simulate training scenario:
        1. Forward pass: compute prediction
        2. Compute loss (MSE)
        3. Backward pass: get gradients for weights
        4. Check gradients point in right direction
        """
        # Simple model: y = w * x + b
        w = Value(0.5, label='weight')
        b = Value(0.0, label='bias')
        x = Value(2.0, label='input')
        target = Value(3.0, label='target')
        
        # Forward pass
        prediction = w * x + b  # 0.5 * 2 + 0 = 1.0
        
        # Loss: MSE = (prediction - target)^2
        error = prediction - target  # 1.0 - 3.0 = -2.0
        loss = error ** 2            # 4.0
        
        assert loss.data == 4.0, "Loss should be (1-3)² = 4"
        
        # Backward pass
        loss.backward()
        
        # Check gradient directions
        # prediction < target, so we should increase w (grad should be negative for gradient descent)
        # ∂L/∂w = ∂L/∂pred × ∂pred/∂w = 2*(pred-target) × x = 2*(-2) × 2 = -8
        assert w.grad == -8.0, "Weight gradient should be -8"
        
        # Update weight (gradient descent step)
        learning_rate = 0.1
        w_new = w.data - learning_rate * w.grad  # 0.5 - 0.1*(-8) = 0.5 + 0.8 = 1.3
        
        # New weight should be closer to optimal (target/x = 3/2 = 1.5)
        assert w_new > w.data, "Weight should increase (we're under-predicting)"
        assert abs(w_new - 1.5) < abs(w.data - 1.5), "New weight should be closer to optimal"


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "--tb=short"])
