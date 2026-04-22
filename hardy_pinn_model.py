"""
Hardy Physics-Informed Neural Network (HardyPINN)

Main model class combining neural networks with Hardy-based attention
for solving partial differential equations.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Callable, Optional, Dict, List, Tuple
import numpy as np
from tqdm import tqdm

from .hardy_weights import HardyWeight1D
from .attention import create_hardy_attention


class HardyPINN(nn.Module):
    """
    Physics-Informed Neural Network with Hardy Attention
    
    Combines:
    - Deep neural network for solution approximation
    - Hardy inequality-based attention mechanism
    - Adaptive sampling based on Hardy weights
    - Physics-informed loss with Hardy regularization
    
    Parameters:
    -----------
    layers : list of int
        Network architecture [input_dim, hidden1, hidden2, ..., output_dim]
    activation : str or nn.Module
        Activation function ('tanh', 'relu', 'sin', etc.)
    hardy_weight : HardyWeight1D or list
        Hardy weight function(s)
    attention_type : str
        Type of attention mechanism ('basic', 'multiscale', 'self', etc.)
    use_adaptive_sampling : bool
        Whether to use Hardy-based adaptive sampling
    """
    
    def __init__(
        self,
        layers: List[int],
        activation: str = 'tanh',
        hardy_weight: Optional[HardyWeight1D] = None,
        attention_type: str = 'basic',
        use_adaptive_sampling: bool = True,
        **kwargs
    ):
        super().__init__()
        
        self.layers = layers
        self.n_layers = len(layers) - 1
        self.hardy_weight = hardy_weight
        self.use_adaptive_sampling = use_adaptive_sampling
        
        # Build neural network
        self.network = self._build_network(activation)
        
        # Initialize Hardy attention if weight provided
        if hardy_weight is not None:
            self.attention = create_hardy_attention(
                attention_type, 
                hardy_weight,
                **kwargs
            )
            self.use_attention = True
        else:
            self.attention = None
            self.use_attention = False
        
        # Initialize weights
        self.init_weights()
        
        # Training history
        self.history = {
            'loss_total': [],
            'loss_physics': [],
            'loss_ic': [],
            'loss_bc': [],
            'loss_hardy': []
        }
        
    def _build_network(self, activation: str) -> nn.ModuleList:
        """Build the neural network layers"""
        # Select activation function
        if activation == 'tanh':
            act_fn = nn.Tanh()
        elif activation == 'relu':
            act_fn = nn.ReLU()
        elif activation == 'sigmoid':
            act_fn = nn.Sigmoid()
        elif activation == 'sin':
            act_fn = lambda x: torch.sin(x)
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Build layers
        network = nn.ModuleList()
        for i in range(self.n_layers):
            network.append(nn.Linear(self.layers[i], self.layers[i+1]))
            if i < self.n_layers - 1:  # No activation on output layer
                if callable(act_fn):
                    network.append(nn.Module())
                    network[-1].forward = act_fn
                else:
                    network.append(act_fn)
        
        return network
    
    def init_weights(self):
        """Initialize network weights using Xavier initialization"""
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network
        
        Parameters:
        -----------
        x : torch.Tensor, shape (batch_size, input_dim)
            Input coordinates
            
        Returns:
        --------
        u : torch.Tensor, shape (batch_size, output_dim)
            Network output (solution)
        """
        # Pass through network
        h = x
        for layer in self.network:
            h = layer(h)
        
        # Apply Hardy attention if enabled
        if self.use_attention and x.requires_grad:
            # Extract spatial coordinates (assuming first column is x)
            x_spatial = x[:, 0] if x.dim() > 1 else x
            h, _ = self.attention(x_spatial, h)
        
        return h
    
    def predict(self, x: torch.Tensor, t: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Make predictions
        
        Parameters:
        -----------
        x : torch.Tensor
            Spatial coordinates
        t : torch.Tensor, optional
            Temporal coordinates (for time-dependent problems)
            
        Returns:
        --------
        u_pred : torch.Tensor
            Predicted solution
        """
        self.eval()
        with torch.no_grad():
            if t is not None:
                # Combine space and time
                X = torch.stack([x, t], dim=1)
            else:
                X = x.unsqueeze(1) if x.dim() == 1 else x
            
            u_pred = self.forward(X)
        
        return u_pred
    
    def compute_pde_residual(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        pde_func: Callable
    ) -> torch.Tensor:
        """
        Compute PDE residual f(x,t)
        
        Parameters:
        -----------
        x : torch.Tensor
            Spatial coordinates
        t : torch.Tensor
            Temporal coordinates
        pde_func : callable
            Function that computes PDE residual given (x, t, u, u_x, u_xx, u_t, ...)
            
        Returns:
        --------
        residual : torch.Tensor
            PDE residual
        """
        x.requires_grad_(True)
        t.requires_grad_(True)
        
        # Combine inputs
        X = torch.stack([x, t], dim=1)
        
        # Forward pass
        u = self.forward(X)
        
        # Compute derivatives using autograd
        u_x = torch.autograd.grad(
            u.sum(), x,
            create_graph=True, retain_graph=True
        )[0]
        
        u_t = torch.autograd.grad(
            u.sum(), t,
            create_graph=True, retain_graph=True
        )[0]
        
        u_xx = torch.autograd.grad(
            u_x.sum(), x,
            create_graph=True, retain_graph=True
        )[0]
        
        # Compute residual
        residual = pde_func(x, t, u, u_x, u_xx, u_t)
        
        return residual
    
    def loss_physics(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        pde_func: Callable,
        use_hardy_weighting: bool = True
    ) -> torch.Tensor:
        """
        Compute physics loss (PDE residual)
        
        Parameters:
        -----------
        x : torch.Tensor
            Collocation points (spatial)
        t : torch.Tensor
            Collocation points (temporal)
        pde_func : callable
            PDE residual function
        use_hardy_weighting : bool
            Whether to weight loss by Hardy weights
            
        Returns:
        --------
        loss : torch.Tensor
            Physics loss
        """
        residual = self.compute_pde_residual(x, t, pde_func)
        
        if use_hardy_weighting and self.hardy_weight is not None:
            # Weight by Hardy weights
            w = self.hardy_weight.compute_weight(x)
            loss = torch.mean(w * residual**2)
        else:
            loss = torch.mean(residual**2)
        
        return loss
    
    def loss_initial_condition(
        self,
        x: torch.Tensor,
        u0: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute initial condition loss
        
        Parameters:
        -----------
        x : torch.Tensor
            Spatial points
        u0 : torch.Tensor or callable
            Initial condition values or function
            
        Returns:
        --------
        loss : torch.Tensor
            Initial condition loss
        """
        t = torch.zeros_like(x)
        X = torch.stack([x, t], dim=1)
        u_pred = self.forward(X)
        
        if callable(u0):
            u0_val = u0(x)
        else:
            u0_val = u0
        
        loss = torch.mean((u_pred.squeeze() - u0_val)**2)
        return loss
    
    def loss_boundary_condition(
        self,
        x_bc: torch.Tensor,
        t_bc: torch.Tensor,
        bc_values: torch.Tensor,
        bc_type: str = 'dirichlet'
    ) -> torch.Tensor:
        """
        Compute boundary condition loss
        
        Parameters:
        -----------
        x_bc : torch.Tensor
            Boundary spatial points
        t_bc : torch.Tensor
            Boundary temporal points
        bc_values : torch.Tensor or float
            Boundary values
        bc_type : str
            'dirichlet' or 'neumann'
            
        Returns:
        --------
        loss : torch.Tensor
            Boundary condition loss
        """
        if bc_type == 'dirichlet':
            X_bc = torch.stack([x_bc, t_bc], dim=1)
            u_pred = self.forward(X_bc)
            
            if isinstance(bc_values, (int, float)):
                bc_values = torch.full_like(u_pred, bc_values)
            
            loss = torch.mean((u_pred.squeeze() - bc_values)**2)
            
        elif bc_type == 'neumann':
            x_bc.requires_grad_(True)
            X_bc = torch.stack([x_bc, t_bc], dim=1)
            u_pred = self.forward(X_bc)
            
            u_x = torch.autograd.grad(
                u_pred.sum(), x_bc,
                create_graph=True, retain_graph=True
            )[0]
            
            if isinstance(bc_values, (int, float)):
                bc_values = torch.full_like(u_x, bc_values)
            
            loss = torch.mean((u_x - bc_values)**2)
        
        else:
            raise ValueError(f"Unknown BC type: {bc_type}")
        
        return loss
    
    def loss_hardy_regularization(
        self,
        x: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Hardy regularization term
        
        R = ∫ u²(x)/w(x) dx
        
        This penalizes solutions that don't satisfy Hardy inequality
        
        Parameters:
        -----------
        x : torch.Tensor
            Spatial points
        t : torch.Tensor
            Temporal points
            
        Returns:
        --------
        loss : torch.Tensor
            Hardy regularization loss
        """
        if self.hardy_weight is None:
            return torch.tensor(0.0)
        
        X = torch.stack([x, t], dim=1)
        u = self.forward(X)
        
        w = self.hardy_weight.compute_weight(x)
        
        # ∫ u²/w dx (approximate with trapezoidal rule)
        hardy_term = torch.mean(u.squeeze()**2 / (w + 1e-10))
        
        return hardy_term
    
    def sample_collocation_points(
        self,
        n_points: int,
        domain_x: List[float],
        domain_t: List[float]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample collocation points (optionally using Hardy weights)
        
        Parameters:
        -----------
        n_points : int
            Number of points to sample
        domain_x : list [x_min, x_max]
            Spatial domain
        domain_t : list [t_min, t_max]
            Temporal domain
            
        Returns:
        --------
        x : torch.Tensor
            Spatial collocation points
        t : torch.Tensor
            Temporal collocation points
        """
        if self.use_adaptive_sampling and self.hardy_weight is not None:
            # Sample x according to Hardy weight distribution
            x_grid = torch.linspace(domain_x[0], domain_x[1], 1000)
            w = self.hardy_weight.compute_weight(x_grid)
            
            # Normalize to probability distribution
            p = w / w.sum()
            
            # Sample indices
            indices = torch.multinomial(p, n_points, replacement=True)
            x = x_grid[indices]
            
            # Sample t uniformly
            t = torch.rand(n_points) * (domain_t[1] - domain_t[0]) + domain_t[0]
        else:
            # Uniform sampling
            x = torch.rand(n_points) * (domain_x[1] - domain_x[0]) + domain_x[0]
            t = torch.rand(n_points) * (domain_t[1] - domain_t[0]) + domain_t[0]
        
        return x, t
    
    def train_pde(
        self,
        pde_func: Callable,
        initial_condition: Callable,
        boundary_conditions: Dict,
        domain_x: List[float] = [0, 1],
        domain_t: List[float] = [0, 1],
        n_collocation: int = 10000,
        n_initial: int = 500,
        n_boundary: int = 500,
        epochs: int = 5000,
        lr: float = 1e-3,
        optimizer_type: str = 'adam',
        loss_weights: Optional[Dict[str, float]] = None,
        hardy_regularization: float = 0.0,
        verbose: bool = True
    ) -> Dict:
        """
        Train the HardyPINN model
        
        Parameters:
        -----------
        pde_func : callable
            PDE residual function
        initial_condition : callable
            Initial condition function
        boundary_conditions : dict
            Boundary conditions specification
        domain_x, domain_t : list
            Domain boundaries
        n_collocation, n_initial, n_boundary : int
            Number of sample points
        epochs : int
            Training epochs
        lr : float
            Learning rate
        optimizer_type : str
            'adam' or 'lbfgs'
        loss_weights : dict, optional
            Weights for different loss components
        hardy_regularization : float
            Weight for Hardy regularization term
        verbose : bool
            Whether to print progress
            
        Returns:
        --------
        history : dict
            Training history
        """
        # Set default loss weights
        if loss_weights is None:
            loss_weights = {
                'physics': 1.0,
                'ic': 10.0,
                'bc': 10.0,
                'hardy': hardy_regularization
            }
        
        # Initialize optimizer
        if optimizer_type == 'adam':
            optimizer = optim.Adam(self.parameters(), lr=lr)
        elif optimizer_type == 'lbfgs':
            optimizer = optim.LBFGS(
                self.parameters(),
                lr=lr,
                max_iter=20,
                history_size=50
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
        
        # Training loop
        self.train()
        pbar = tqdm(range(epochs), desc='Training') if verbose else range(epochs)
        
        for epoch in pbar:
            # Sample points
            x_col, t_col = self.sample_collocation_points(
                n_collocation, domain_x, domain_t
            )
            
            x_ic = torch.linspace(domain_x[0], domain_x[1], n_initial)
            u0 = initial_condition(x_ic)
            
            x_bc = torch.cat([
                torch.full((n_boundary//2,), domain_x[0]),
                torch.full((n_boundary//2,), domain_x[1])
            ])
            t_bc = torch.rand(n_boundary) * (domain_t[1] - domain_t[0]) + domain_t[0]
            bc_val = boundary_conditions.get('dirichlet', 0.0)
            
            def closure():
                optimizer.zero_grad()
                
                # Compute losses
                loss_p = self.loss_physics(x_col, t_col, pde_func)
                loss_i = self.loss_initial_condition(x_ic, u0)
                loss_b = self.loss_boundary_condition(x_bc, t_bc, bc_val)
                loss_h = self.loss_hardy_regularization(x_col, t_col)
                
                # Total loss
                loss = (
                    loss_weights['physics'] * loss_p +
                    loss_weights['ic'] * loss_i +
                    loss_weights['bc'] * loss_b +
                    loss_weights['hardy'] * loss_h
                )
                
                loss.backward()
                
                # Store in history
                self.history['loss_total'].append(loss.item())
                self.history['loss_physics'].append(loss_p.item())
                self.history['loss_ic'].append(loss_i.item())
                self.history['loss_bc'].append(loss_b.item())
                self.history['loss_hardy'].append(loss_h.item())
                
                return loss
            
            if optimizer_type == 'lbfgs':
                optimizer.step(closure)
            else:
                loss = closure()
                optimizer.step()
            
            # Update progress bar
            if verbose and epoch % 100 == 0:
                pbar.set_postfix({
                    'Loss': f"{self.history['loss_total'][-1]:.4e}",
                    'Physics': f"{self.history['loss_physics'][-1]:.4e}"
                })
        
        return self.history
    
    def plot_solution(
        self,
        domain_x: List[float] = [0, 1],
        domain_t: List[float] = [0, 1],
        grid_size: int = 100,
        save_path: Optional[str] = None
    ):
        """Plot the predicted solution"""
        import matplotlib.pyplot as plt
        
        x = torch.linspace(domain_x[0], domain_x[1], grid_size)
        t = torch.linspace(domain_t[0], domain_t[1], grid_size)
        X, T = torch.meshgrid(x, t, indexing='ij')
        
        u_pred = self.predict(X.flatten(), T.flatten())
        U = u_pred.reshape(grid_size, grid_size).detach().numpy()
        
        plt.figure(figsize=(10, 8))
        plt.contourf(T.numpy(), X.numpy(), U, levels=50, cmap='viridis')
        plt.colorbar(label='u(x,t)')
        plt.xlabel('t')
        plt.ylabel('x')
        plt.title('Hardy PINN Solution')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
        else:
            plt.show()
    
    def plot_attention_weights(self, n_points: int = 100, save_path: Optional[str] = None):
        """Plot Hardy attention weights"""
        if not self.use_attention:
            print("Attention not enabled for this model")
            return
        
        import matplotlib.pyplot as plt
        
        x = torch.linspace(0.01, 0.99, n_points)
        _, alpha = self.attention(x)
        
        plt.figure(figsize=(10, 4))
        plt.plot(x.numpy(), alpha.detach().numpy(), linewidth=2)
        plt.xlabel('x')
        plt.ylabel('Attention Weight α(x)')
        plt.title('Hardy Attention Weights')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
        else:
            plt.show()


if __name__ == "__main__":
    # Example: Heat equation
    from hardy_weights import HardyWeight1D
    
    # Heat equation: u_t = alpha * u_xx
    alpha = 0.01
    
    def pde_heat(x, t, u, u_x, u_xx, u_t):
        return u_t - alpha * u_xx
    
    def initial_condition(x):
        return torch.sin(torch.pi * x)
    
    # Create Hardy weight
    hardy = HardyWeight1D(
        a_func=lambda x: torch.ones_like(x),
        domain=[0, 1]
    )
    
    # Create model
    model = HardyPINN(
        layers=[2, 50, 50, 50, 1],
        hardy_weight=hardy,
        attention_type='basic'
    )
    
    # Train
    history = model.train_pde(
        pde_func=pde_heat,
        initial_condition=initial_condition,
        boundary_conditions={'dirichlet': 0.0},
        epochs=1000,
        verbose=True
    )
    
    # Plot
    model.plot_solution()
    model.plot_attention_weights()
