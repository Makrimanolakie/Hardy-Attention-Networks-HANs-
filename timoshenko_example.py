"""
Timoshenko Beam Example using Hardy Attention Networks

This example demonstrates solving the Timoshenko beam equations
using Hardy-based attention and domain decomposition.

Equations:
    γ = GA(θ - du/dx)
    -dγ/dx = q(x)
    -d/dx(EI dθ/dx) + γ = 0
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List

import sys
sys.path.append('..')
from hardy_nets import HardyPINN, HardyWeight1D, MultiScaleHardyAttention


class TimoshenkoBeamPINN(nn.Module):
    """
    Physics-Informed Neural Network for Timoshenko Beam
    
    Solves the coupled system of equations for deflection (u),
    rotation (θ), and shear force (γ).
    
    Parameters:
    -----------
    layers : list
        Network architecture [1, hidden, ..., 3] (outputs: u, θ, γ)
    E_func : callable
        Young's modulus E(x)
    I_func : callable
        Moment of inertia I(x)
    G_func : callable
        Shear modulus G(x)
    A_func : callable
        Cross-sectional area A(x)
    domain : list [L_min, L_max]
        Beam length
    """
    
    def __init__(
        self,
        layers: List[int],
        E_func,
        I_func,
        G_func,
        A_func,
        domain: List[float] = [0, 1]
    ):
        super().__init__()
        
        self.E_func = E_func
        self.I_func = I_func
        self.G_func = G_func
        self.A_func = A_func
        self.domain = domain
        
        # Create Hardy weights for multi-scale attention
        self.hardy_weight_1 = HardyWeight1D(
            a_func=lambda x: self.E_func(x) * self.I_func(x),
            domain=domain
        )
        
        self.hardy_weight_2 = HardyWeight1D(
            a_func=lambda x: self.G_func(x) * self.A_func(x),
            domain=domain
        )
        
        # Build network
        self.network = self._build_network(layers)
        
        # Multi-scale Hardy attention
        self.attention = MultiScaleHardyAttention(
            hardy_weights=[self.hardy_weight_1, self.hardy_weight_2],
            fusion_method='learned'
        )
        
        # Training history
        self.history = {
            'loss_total': [],
            'loss_eq1': [],
            'loss_eq2': [],
            'loss_eq3': [],
            'loss_bc': []
        }
    
    def _build_network(self, layers):
        """Build neural network"""
        network = nn.ModuleList()
        for i in range(len(layers) - 1):
            network.append(nn.Linear(layers[i], layers[i+1]))
            if i < len(layers) - 2:
                network.append(nn.Tanh())
        return network
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Parameters:
        -----------
        x : torch.Tensor, shape (n_points,)
            Spatial coordinates
            
        Returns:
        --------
        u : torch.Tensor
            Deflection
        theta : torch.Tensor
            Rotation
        gamma : torch.Tensor
            Shear force
        """
        # Ensure x is 2D for network
        if x.dim() == 1:
            x_input = x.unsqueeze(1)
        else:
            x_input = x
        
        # Pass through network
        h = x_input
        for layer in self.network:
            h = layer(h)
        
        # Apply multi-scale attention
        h_attended, _ = self.attention(x, h)
        
        # Split outputs
        u = h_attended[:, 0:1]
        theta = h_attended[:, 1:2]
        gamma = h_attended[:, 2:3]
        
        return u, theta, gamma
    
    def compute_derivatives(
        self,
        x: torch.Tensor
    ) -> Tuple:
        """
        Compute all required derivatives
        
        Returns:
        --------
        u, theta, gamma, u_x, theta_x, gamma_x
        """
        x.requires_grad_(True)
        
        u, theta, gamma = self.forward(x)
        
        # First derivatives
        u_x = torch.autograd.grad(
            u.sum(), x,
            create_graph=True, retain_graph=True
        )[0]
        
        theta_x = torch.autograd.grad(
            theta.sum(), x,
            create_graph=True, retain_graph=True
        )[0]
        
        gamma_x = torch.autograd.grad(
            gamma.sum(), x,
            create_graph=True, retain_graph=True
        )[0]
        
        return u, theta, gamma, u_x, theta_x, gamma_x
    
    def residuals(
        self,
        x: torch.Tensor,
        q: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute PDE residuals
        
        Equations:
        1. γ = GA(θ - du/dx)
        2. -dγ/dx = q(x)
        3. -d/dx(EI dθ/dx) + γ = 0
        
        Parameters:
        -----------
        x : torch.Tensor
            Spatial points
        q : torch.Tensor
            Distributed load
            
        Returns:
        --------
        r1, r2, r3 : torch.Tensor
            Residuals of the three equations
        """
        u, theta, gamma, u_x, theta_x, gamma_x = self.compute_derivatives(x)
        
        # Get material properties
        G = self.G_func(x).unsqueeze(1) if self.G_func(x).dim() == 1 else self.G_func(x)
        A = self.A_func(x).unsqueeze(1) if self.A_func(x).dim() == 1 else self.A_func(x)
        E = self.E_func(x).unsqueeze(1) if self.E_func(x).dim() == 1 else self.E_func(x)
        I = self.I_func(x).unsqueeze(1) if self.I_func(x).dim() == 1 else self.I_func(x)
        
        # Equation 1: γ - GA(θ - du/dx) = 0
        r1 = gamma - G * A * (theta - u_x)
        
        # Equation 2: -dγ/dx - q = 0
        r2 = -gamma_x - q.unsqueeze(1)
        
        # Equation 3: -d/dx(EI dθ/dx) + γ = 0
        # First compute EI * theta_x
        EI_theta_x = E * I * theta_x
        
        # Then compute d/dx(EI dθ/dx)
        EI_theta_x_sum = EI_theta_x.sum()
        d_EI_theta_x = torch.autograd.grad(
            EI_theta_x_sum, x,
            create_graph=True, retain_graph=True
        )[0]
        
        r3 = -d_EI_theta_x.unsqueeze(1) + gamma
        
        return r1, r2, r3
    
    def loss_pde(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        use_hardy_weighting: bool = True
    ) -> torch.Tensor:
        """
        Compute PDE loss
        
        Parameters:
        -----------
        x : torch.Tensor
            Collocation points
        q : torch.Tensor
            Distributed load values
        use_hardy_weighting : bool
            Whether to use Hardy weights
            
        Returns:
        --------
        loss : torch.Tensor
            Total PDE loss
        """
        r1, r2, r3 = self.residuals(x, q)
        
        if use_hardy_weighting:
            # Weight by Hardy weights
            w1 = self.hardy_weight_1.compute_weight(x)
            w2 = self.hardy_weight_2.compute_weight(x)
            
            loss1 = torch.mean(w1.unsqueeze(1) * r1**2)
            loss2 = torch.mean(w1.unsqueeze(1) * r2**2)
            loss3 = torch.mean(w2.unsqueeze(1) * r3**2)
        else:
            loss1 = torch.mean(r1**2)
            loss2 = torch.mean(r2**2)
            loss3 = torch.mean(r3**2)
        
        # Store individual losses
        self.history['loss_eq1'].append(loss1.item())
        self.history['loss_eq2'].append(loss2.item())
        self.history['loss_eq3'].append(loss3.item())
        
        return loss1 + loss2 + loss3
    
    def loss_boundary(
        self,
        bc_type: str = 'clamped-free'
    ) -> torch.Tensor:
        """
        Compute boundary condition loss
        
        Parameters:
        -----------
        bc_type : str
            'clamped-free', 'simply-supported', or 'clamped-clamped'
            
        Returns:
        --------
        loss : torch.Tensor
            Boundary condition loss
        """
        x_left = torch.tensor([self.domain[0]], requires_grad=True)
        x_right = torch.tensor([self.domain[1]], requires_grad=True)
        
        u_left, theta_left, _ = self.forward(x_left)
        u_right, theta_right, _ = self.forward(x_right)
        
        if bc_type == 'clamped-free':
            # Left: clamped (u = 0, θ = 0)
            # Right: free (moment = 0, shear = 0)
            _, _, _, u_x_right, theta_x_right, _ = self.compute_derivatives(x_right)
            
            loss = (
                u_left**2 + theta_left**2 +  # Clamped at left
                theta_x_right**2  # Free at right (moment = EI*θ_x = 0)
            )
        
        elif bc_type == 'simply-supported':
            # Both ends: u = 0, moment = 0
            _, _, _, _, theta_x_left, _ = self.compute_derivatives(x_left)
            _, _, _, _, theta_x_right, _ = self.compute_derivatives(x_right)
            
            loss = (
                u_left**2 + u_right**2 +
                theta_x_left**2 + theta_x_right**2
            )
        
        elif bc_type == 'clamped-clamped':
            # Both ends: u = 0, θ = 0
            loss = (
                u_left**2 + theta_left**2 +
                u_right**2 + theta_right**2
            )
        
        else:
            raise ValueError(f"Unknown BC type: {bc_type}")
        
        return loss.squeeze()
    
    def train_beam(
        self,
        q_func,
        n_collocation: int = 1000,
        epochs: int = 10000,
        lr: float = 1e-3,
        bc_type: str = 'clamped-free',
        loss_weight_bc: float = 100.0,
        verbose: bool = True
    ):
        """
        Train the Timoshenko beam model
        
        Parameters:
        -----------
        q_func : callable
            Distributed load function q(x)
        n_collocation : int
            Number of collocation points
        epochs : int
            Training epochs
        lr : float
            Learning rate
        bc_type : str
            Boundary condition type
        loss_weight_bc : float
            Weight for boundary condition loss
        verbose : bool
            Print progress
        """
        from tqdm import tqdm
        
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        
        pbar = tqdm(range(epochs), desc='Training') if verbose else range(epochs)
        
        for epoch in pbar:
            # Sample collocation points using Hardy weights
            x_grid = torch.linspace(self.domain[0], self.domain[1], 1000)
            w_combined = (
                self.hardy_weight_1.compute_weight(x_grid) +
                self.hardy_weight_2.compute_weight(x_grid)
            ) / 2
            
            p = w_combined / w_combined.sum()
            indices = torch.multinomial(p, n_collocation, replacement=True)
            x_col = x_grid[indices]
            
            # Evaluate load
            q_col = q_func(x_col)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Compute losses
            loss_pde = self.loss_pde(x_col, q_col)
            loss_bc = self.loss_boundary(bc_type)
            
            # Total loss
            loss = loss_pde + loss_weight_bc * loss_bc
            
            # Backward and optimize
            loss.backward()
            optimizer.step()
            
            # Store history
            self.history['loss_total'].append(loss.item())
            self.history['loss_bc'].append(loss_bc.item())
            
            # Update progress
            if verbose and epoch % 100 == 0:
                pbar.set_postfix({
                    'Loss': f"{loss.item():.4e}",
                    'PDE': f"{loss_pde.item():.4e}",
                    'BC': f"{loss_bc.item():.4e}"
                })
    
    def plot_solution(self, n_points: int = 100, save_path: str = None):
        """Plot beam deflection, rotation, and shear force"""
        x = torch.linspace(self.domain[0], self.domain[1], n_points)
        
        with torch.no_grad():
            u, theta, gamma = self.forward(x)
        
        fig, axes = plt.subplots(3, 1, figsize=(10, 10))
        
        # Deflection
        axes[0].plot(x.numpy(), u.numpy(), 'b-', linewidth=2)
        axes[0].set_ylabel('Deflection u(x)', fontsize=12)
        axes[0].grid(True, alpha=0.3)
        axes[0].set_title('Timoshenko Beam Solution', fontsize=14, fontweight='bold')
        
        # Rotation
        axes[1].plot(x.numpy(), theta.numpy(), 'r-', linewidth=2)
        axes[1].set_ylabel('Rotation θ(x)', fontsize=12)
        axes[1].grid(True, alpha=0.3)
        
        # Shear force
        axes[2].plot(x.numpy(), gamma.numpy(), 'g-', linewidth=2)
        axes[2].set_ylabel('Shear Force γ(x)', fontsize=12)
        axes[2].set_xlabel('Position x', fontsize=12)
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
    
    def plot_attention_weights(self, n_points: int = 100, save_path: str = None):
        """Plot Hardy attention weights"""
        x = torch.linspace(self.domain[0], self.domain[1], n_points)
        
        _, attention_weights = self.attention(x, torch.randn(n_points, 3))
        
        fig, axes = plt.subplots(2, 1, figsize=(10, 6))
        
        # Individual attention weights
        w1 = self.hardy_weight_1.compute_weight(x)
        w2 = self.hardy_weight_2.compute_weight(x)
        
        w1_norm = w1 / w1.sum()
        w2_norm = w2 / w2.sum()
        
        axes[0].plot(x.numpy(), w1_norm.numpy(), label='EI weight', linewidth=2)
        axes[0].plot(x.numpy(), w2_norm.numpy(), label='GA weight', linewidth=2)
        axes[0].set_ylabel('Attention Weight', fontsize=12)
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        axes[0].set_title('Multi-Scale Hardy Attention', fontsize=14, fontweight='bold')
        
        # Combined attention
        for i, alpha in enumerate(attention_weights):
            axes[1].plot(x.numpy(), alpha.detach().numpy(), 
                        label=f'Scale {i+1}', linewidth=2)
        
        axes[1].set_ylabel('Normalized Attention', fontsize=12)
        axes[1].set_xlabel('Position x', fontsize=12)
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()


def main():
    """Run Timoshenko beam example"""
    
    # Beam properties (uniform for simplicity)
    E_0 = 2.1e11  # Young's modulus (Pa)
    I_0 = 1e-4    # Moment of inertia (m^4)
    G_0 = 8.1e10  # Shear modulus (Pa)
    A_0 = 1e-2    # Cross-sectional area (m^2)
    L = 1.0       # Beam length (m)
    
    # Uniform properties
    E_func = lambda x: torch.full_like(x, E_0)
    I_func = lambda x: torch.full_like(x, I_0)
    G_func = lambda x: torch.full_like(x, G_0)
    A_func = lambda x: torch.full_like(x, A_0)
    
    # Distributed load: uniform load
    q_0 = 1000.0  # N/m
    q_func = lambda x: torch.full_like(x, q_0)
    
    # Create model
    model = TimoshenkoBeamPINN(
        layers=[1, 100, 100, 100, 3],
        E_func=E_func,
        I_func=I_func,
        G_func=G_func,
        A_func=A_func,
        domain=[0, L]
    )
    
    print("=" * 60)
    print("Timoshenko Beam with Hardy Attention Networks")
    print("=" * 60)
    print(f"Beam length: {L} m")
    print(f"Young's modulus: {E_0:.2e} Pa")
    print(f"Shear modulus: {G_0:.2e} Pa")
    print(f"Distributed load: {q_0} N/m")
    print(f"Boundary conditions: Clamped-Free")
    print("=" * 60)
    
    # Train
    model.train_beam(
        q_func=q_func,
        n_collocation=2000,
        epochs=5000,
        lr=1e-3,
        bc_type='clamped-free',
        loss_weight_bc=100.0,
        verbose=True
    )
    
    # Plot results
    print("\nGenerating plots...")
    model.plot_solution(save_path='timoshenko_solution.png')
    model.plot_attention_weights(save_path='timoshenko_attention.png')
    
    # Plot training history
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    axes[0, 0].semilogy(model.history['loss_total'])
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].semilogy(model.history['loss_eq1'], label='Eq 1')
    axes[0, 1].semilogy(model.history['loss_eq2'], label='Eq 2')
    axes[0, 1].semilogy(model.history['loss_eq3'], label='Eq 3')
    axes[0, 1].set_title('PDE Losses')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].semilogy(model.history['loss_bc'])
    axes[1, 0].set_title('Boundary Condition Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('timoshenko_training_history.png', dpi=150)
    
    print("\nResults saved:")
    print("  - timoshenko_solution.png")
    print("  - timoshenko_attention.png")
    print("  - timoshenko_training_history.png")
    print("\nDone!")


if __name__ == "__main__":
    main()
