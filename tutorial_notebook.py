"""
Hardy Attention Networks - Basic Tutorial
==========================================

This notebook demonstrates the basic usage of Hardy Attention Networks
for solving PDEs with adaptive precision.
"""

# %% [markdown]
# # Hardy Attention Networks: Basic Tutorial
# 
# In this tutorial, we'll learn how to:
# 1. Create Hardy weight functions
# 2. Build a HardyPINN model
# 3. Train it on the heat equation
# 4. Visualize results and attention weights

# %%
import torch
import numpy as np
import matplotlib.pyplot as plt
from hardy_nets import HardyWeight1D, HardyPINN

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# %% [markdown]
# ## 1. Understanding Hardy Weights
# 
# Hardy weights are computed from a coefficient function $a(x)$:
# 
# $$w(x) = \frac{a(x)}{A^2(x)B^2(x)}$$
# 
# where:
# - $A(x) = \int_0^x \frac{d\xi}{a(\xi)}$
# - $B(x) = \int_x^L \frac{d\xi}{a(\xi)}$

# %%
# Define coefficient function
def a_func(x):
    """Spatially varying coefficient"""
    return 1.0 + 0.5 * torch.sin(2 * torch.pi * x)

# Create Hardy weight
hardy = HardyWeight1D(
    a_func=a_func,
    domain=[0, 1],
    c_min=0.5  # minimum value of a(x)
)

# Evaluate on grid
x = torch.linspace(0.01, 0.99, 200)
w = hardy.compute_weight(x)
A = hardy.compute_A(x)
B = hardy.compute_B(x)

# %% [markdown]
# ### Visualize Hardy Weight Components

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Coefficient function
axes[0, 0].plot(x.numpy(), a_func(x).numpy(), 'b-', linewidth=2)
axes[0, 0].set_title('Coefficient Function a(x)', fontsize=14)
axes[0, 0].set_xlabel('x')
axes[0, 0].set_ylabel('a(x)')
axes[0, 0].grid(True, alpha=0.3)

# Integral functions
axes[0, 1].plot(x.numpy(), A.numpy(), 'r-', linewidth=2, label='A(x)')
axes[0, 1].plot(x.numpy(), B.numpy(), 'g-', linewidth=2, label='B(x)')
axes[0, 1].set_title('Integral Functions', fontsize=14)
axes[0, 1].set_xlabel('x')
axes[0, 1].legend(fontsize=12)
axes[0, 1].grid(True, alpha=0.3)

# Hardy weight (log scale)
axes[1, 0].semilogy(x.numpy(), w.numpy(), 'purple', linewidth=2)
axes[1, 0].set_title('Hardy Weight w(x) [log scale]', fontsize=14)
axes[1, 0].set_xlabel('x')
axes[1, 0].set_ylabel('w(x)')
axes[1, 0].grid(True, alpha=0.3)

# Normalized weight (attention)
w_norm = w / torch.trapz(w, x)
axes[1, 1].plot(x.numpy(), w_norm.numpy(), 'orange', linewidth=2)
axes[1, 1].fill_between(x.numpy(), 0, w_norm.numpy(), alpha=0.3, color='orange')
axes[1, 1].set_title('Normalized Hardy Weight (Attention)', fontsize=14)
axes[1, 1].set_xlabel('x')
axes[1, 1].set_ylabel('α(x)')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Print Hardy constant
print(f"Hardy constant C_H = {hardy.hardy_constant():.4f}")

# %% [markdown]
# ## 2. Solving the Heat Equation
# 
# We'll solve:
# 
# $$\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}$$
# 
# with:
# - Domain: $x \in [0,1]$, $t \in [0,1]$
# - IC: $u(x,0) = \sin(\pi x)$
# - BC: $u(0,t) = u(1,t) = 0$

# %%
# Heat equation parameters
alpha = 0.01

def pde_heat(x, t, u, u_x, u_xx, u_t):
    """Heat equation residual"""
    return u_t - alpha * u_xx

def initial_condition(x):
    """Initial temperature distribution"""
    return torch.sin(torch.pi * x)

# %% [markdown]
# ### Create and Train HardyPINN Model

# %%
# Create model
model = HardyPINN(
    layers=[2, 64, 64, 64, 1],  # [input, hidden, hidden, hidden, output]
    activation='tanh',
    hardy_weight=hardy,
    attention_type='basic',
    use_adaptive_sampling=True
)

print("Model Architecture:")
print(model)
print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")

# %%
# Train the model
history = model.train_pde(
    pde_func=pde_heat,
    initial_condition=initial_condition,
    boundary_conditions={'dirichlet': 0.0},
    domain_x=[0, 1],
    domain_t=[0, 1],
    n_collocation=5000,
    n_initial=200,
    n_boundary=200,
    epochs=3000,
    lr=1e-3,
    loss_weights={
        'physics': 1.0,
        'ic': 10.0,
        'bc': 10.0,
        'hardy': 0.1
    },
    verbose=True
)

# %% [markdown]
# ### Visualize Training History

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Total loss
axes[0].semilogy(history['loss_total'], 'b-', linewidth=2)
axes[0].set_title('Total Loss', fontsize=14)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].grid(True, alpha=0.3)

# Component losses
axes[1].semilogy(history['loss_physics'], label='Physics', linewidth=2)
axes[1].semilogy(history['loss_ic'], label='IC', linewidth=2)
axes[1].semilogy(history['loss_bc'], label='BC', linewidth=2)
axes[1].semilogy(history['loss_hardy'], label='Hardy', linewidth=2)
axes[1].set_title('Loss Components', fontsize=14)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Visualize the Solution

# %%
# Create grid for plotting
x_plot = torch.linspace(0, 1, 100)
t_plot = torch.linspace(0, 1, 100)
X, T = torch.meshgrid(x_plot, t_plot, indexing='ij')

# Predict solution
u_pred = model.predict(X.flatten(), T.flatten())
U = u_pred.reshape(100, 100).detach().numpy()

# Analytical solution (for comparison)
def analytical_solution(x, t):
    return np.exp(-alpha * np.pi**2 * t) * np.sin(np.pi * x)

U_exact = analytical_solution(X.numpy(), T.numpy())

# %%
# Plot results
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Predicted solution
im1 = axes[0].contourf(T.numpy(), X.numpy(), U, levels=50, cmap='viridis')
axes[0].set_title('HardyPINN Prediction', fontsize=14)
axes[0].set_xlabel('Time t')
axes[0].set_ylabel('Position x')
plt.colorbar(im1, ax=axes[0])

# Exact solution
im2 = axes[1].contourf(T.numpy(), X.numpy(), U_exact, levels=50, cmap='viridis')
axes[1].set_title('Analytical Solution', fontsize=14)
axes[1].set_xlabel('Time t')
axes[1].set_ylabel('Position x')
plt.colorbar(im2, ax=axes[1])

# Error
error = np.abs(U - U_exact)
im3 = axes[2].contourf(T.numpy(), X.numpy(), error, levels=50, cmap='Reds')
axes[2].set_title('Absolute Error', fontsize=14)
axes[2].set_xlabel('Time t')
axes[2].set_ylabel('Position x')
plt.colorbar(im3, ax=axes[2])

plt.tight_layout()
plt.show()

# Compute L2 relative error
l2_error = np.sqrt(np.sum(error**2)) / np.sqrt(np.sum(U_exact**2))
print(f"L² Relative Error: {l2_error:.6f}")

# %% [markdown]
# ## 4. Analyze Hardy Attention

# %%
# Plot attention weights
model.plot_attention_weights(n_points=200)

# %% [markdown]
# ### Visualize Sampling Distribution

# %%
# Sample points using Hardy-based adaptive sampling
x_samples, _ = model.sample_collocation_points(
    n_points=1000,
    domain_x=[0, 1],
    domain_t=[0, 1]
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram of sampled points
axes[0].hist(x_samples.numpy(), bins=50, density=True, alpha=0.7, color='blue', edgecolor='black')
x_plot = torch.linspace(0.01, 0.99, 200)
w_plot = hardy.compute_weight(x_plot)
w_norm_plot = (w_plot / w_plot.sum()) * 50  # Scale for visualization
axes[0].plot(x_plot.numpy(), w_norm_plot.numpy(), 'r-', linewidth=2, label='Hardy weight')
axes[0].set_title('Adaptive Sampling Distribution', fontsize=14)
axes[0].set_xlabel('x')
axes[0].set_ylabel('Density')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Cumulative distribution
axes[1].hist(x_samples.numpy(), bins=50, density=True, cumulative=True, 
             alpha=0.7, color='green', edgecolor='black')
axes[1].set_title('Cumulative Distribution', fontsize=14)
axes[1].set_xlabel('x')
axes[1].set_ylabel('Cumulative Density')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"Sampled {len(x_samples)} points")
print(f"Mean position: {x_samples.mean():.4f}")
print(f"Std deviation: {x_samples.std():.4f}")

# %% [markdown]
# ## 5. Comparison: With vs Without Hardy Attention

# %%
# Train a standard PINN without Hardy attention for comparison
model_standard = HardyPINN(
    layers=[2, 64, 64, 64, 1],
    activation='tanh',
    hardy_weight=None,  # No Hardy attention
    use_adaptive_sampling=False
)

print("Training standard PINN (no Hardy attention)...")
history_standard = model_standard.train_pde(
    pde_func=pde_heat,
    initial_condition=initial_condition,
    boundary_conditions={'dirichlet': 0.0},
    domain_x=[0, 1],
    domain_t=[0, 1],
    n_collocation=5000,
    n_initial=200,
    n_boundary=200,
    epochs=3000,
    lr=1e-3,
    verbose=False
)

# %%
# Compare training curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss comparison
axes[0].semilogy(history['loss_total'], label='HardyPINN', linewidth=2)
axes[0].semilogy(history_standard['loss_total'], label='Standard PINN', linewidth=2, linestyle='--')
axes[0].set_title('Total Loss Comparison', fontsize=14)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend(fontsize=12)
axes[0].grid(True, alpha=0.3)

# Physics loss comparison
axes[1].semilogy(history['loss_physics'], label='HardyPINN', linewidth=2)
axes[1].semilogy(history_standard['loss_physics'], label='Standard PINN', linewidth=2, linestyle='--')
axes[1].set_title('Physics Loss Comparison', fontsize=14)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend(fontsize=12)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Compute final errors
u_hardy = model.predict(X.flatten(), T.flatten()).reshape(100, 100).detach().numpy()
u_standard = model_standard.predict(X.flatten(), T.flatten()).reshape(100, 100).detach().numpy()

error_hardy = np.sqrt(np.sum((u_hardy - U_exact)**2)) / np.sqrt(np.sum(U_exact**2))
error_standard = np.sqrt(np.sum((u_standard - U_exact)**2)) / np.sqrt(np.sum(U_exact**2))

print("\n" + "="*60)
print("Final L² Relative Errors:")
print(f"  HardyPINN:     {error_hardy:.6f}")
print(f"  Standard PINN: {error_standard:.6f}")
print(f"  Improvement:   {(1 - error_hardy/error_standard)*100:.2f}%")
print("="*60)

# %% [markdown]
# ## Key Takeaways
# 
# 1. **Hardy weights** automatically identify regions of high solution variability
# 2. **Adaptive sampling** focuses computational effort where it's needed most
# 3. **Hardy attention** provides physics-informed feature weighting
# 4. **Better accuracy** and **faster convergence** compared to standard PINNs
# 
# ## Next Steps
# 
# - Try different PDEs (wave equation, Burgers' equation)
# - Experiment with multi-scale Hardy attention
# - Apply to inverse problems
# - Explore domain decomposition strategies

# %% [markdown]
# ## Save the Trained Model

# %%
# Save model
torch.save({
    'model_state_dict': model.state_dict(),
    'history': history,
    'hardy_constant': hardy.hardy_constant()
}, 'hardy_pinn_heat_equation.pt')

print("Model saved to: hardy_pinn_heat_equation.pt")

# %% [markdown]
# ## Load and Use Saved Model

# %%
# Load model
checkpoint = torch.load('hardy_pinn_heat_equation.pt')
model_loaded = HardyPINN(
    layers=[2, 64, 64, 64, 1],
    hardy_weight=hardy,
    attention_type='basic'
)
model_loaded.load_state_dict(checkpoint['model_state_dict'])
model_loaded.eval()

print("Model loaded successfully!")
print(f"Hardy constant: {checkpoint['hardy_constant']:.4f}")

# Test prediction
x_test = torch.tensor([0.5])
t_test = torch.tensor([0.5])
u_test = model_loaded.predict(x_test, t_test)
u_exact_test = analytical_solution(0.5, 0.5)

print(f"\nPrediction at (x=0.5, t=0.5):")
print(f"  Predicted: {u_test.item():.6f}")
print(f"  Exact:     {u_exact_test:.6f}")
print(f"  Error:     {abs(u_test.item() - u_exact_test):.6f}")
