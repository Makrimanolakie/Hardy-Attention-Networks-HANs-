"""
Hardy Weight Computation Module

This module implements Hardy weight functions for 1D and multi-dimensional domains.
Hardy weights are used for adaptive sampling and attention mechanisms in PINNs.
"""

import torch
import numpy as np
from scipy import integrate
from typing import Callable, Optional, Tuple, List


class HardyWeight1D:
    """
    Compute Hardy weight function w(x) = a(x)/(A²(x)B²(x))
    
    For a function u with Dirichlet boundary conditions u(0) = u(L) = 0,
    the Hardy inequality states:
        ∫₀ᴸ u²(x)/w(x) dx ≤ C_H ∫₀ᴸ a(x)(u'(x))² dx
    
    Parameters:
    -----------
    a_func : callable
        Coefficient function a(x), must satisfy a(x) ≥ c > 0
    domain : list [L_min, L_max]
        Domain boundaries
    c_min : float, optional
        Minimum value of a(x) (for Hardy constant computation)
    use_gpu : bool, optional
        Whether to use GPU acceleration
    """
    
    def __init__(
        self, 
        a_func: Callable[[torch.Tensor], torch.Tensor],
        domain: List[float],
        c_min: float = None,
        use_gpu: bool = False
    ):
        self.a_func = a_func
        self.L_min, self.L_max = domain
        self.L = self.L_max - self.L_min
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        
        # Estimate c_min if not provided
        if c_min is None:
            x_sample = torch.linspace(self.L_min, self.L_max, 1000, device=self.device)
            self.c_min = torch.min(self.a_func(x_sample)).item()
        else:
            self.c_min = c_min
            
        # Precompute D for Hardy constant
        self._compute_D()
        
    def _compute_D(self):
        """Compute D = ∫₀ᴸ dξ/a(ξ)"""
        def integrand(x):
            x_tensor = torch.tensor([x], device=self.device, dtype=torch.float32)
            return 1.0 / self.a_func(x_tensor).item()
        
        self.D, _ = integrate.quad(integrand, self.L_min, self.L_max)
        
    def compute_A(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute A(x) = ∫₀ˣ dξ/a(ξ)
        
        Parameters:
        -----------
        x : torch.Tensor
            Evaluation points
            
        Returns:
        --------
        A : torch.Tensor
            Values of A at points x
        """
        A = torch.zeros_like(x)
        
        for i, xi in enumerate(x):
            def integrand(s):
                s_tensor = torch.tensor([s], device=self.device, dtype=torch.float32)
                return 1.0 / self.a_func(s_tensor).item()
            
            A[i], _ = integrate.quad(integrand, self.L_min, xi.item())
            
        return A
    
    def compute_B(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute B(x) = ∫ₓᴸ dξ/a(ξ)
        
        Parameters:
        -----------
        x : torch.Tensor
            Evaluation points
            
        Returns:
        --------
        B : torch.Tensor
            Values of B at points x
        """
        B = torch.zeros_like(x)
        
        for i, xi in enumerate(x):
            def integrand(s):
                s_tensor = torch.tensor([s], device=self.device, dtype=torch.float32)
                return 1.0 / self.a_func(s_tensor).item()
            
            B[i], _ = integrate.quad(integrand, xi.item(), self.L_max)
            
        return B
    
    def compute_weight(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute Hardy weight w(x) = a(x)/(A²(x)B²(x))
        
        Parameters:
        -----------
        x : torch.Tensor
            Evaluation points
            
        Returns:
        --------
        w : torch.Tensor
            Hardy weights at points x
        """
        A = self.compute_A(x)
        B = self.compute_B(x)
        a_vals = self.a_func(x)
        
        # Avoid division by zero
        eps = 1e-10
        w = a_vals / (A**2 * B**2 + eps)
        
        return w
    
    def hardy_constant(self, interval: Optional[Tuple[float, float]] = None) -> float:
        """
        Compute Hardy constant C_H
        
        C_H = L²/c + D⁶/(18(c+3)²(1 + c/3))
        
        Parameters:
        -----------
        interval : tuple, optional
            Subinterval for local Hardy constant
            
        Returns:
        --------
        C_H : float
            Hardy constant
        """
        if interval is not None:
            # Compute local Hardy constant
            L_local = interval[1] - interval[0]
            # For simplicity, use same c_min (could be refined)
            c = self.c_min
        else:
            L_local = self.L
            c = self.c_min
            
        C_H = (L_local**2 / c) + (self.D**6 / (18 * (c + 3)**2 * (1 + c/3)))
        
        return C_H
    
    def compute_derivative(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute w'(x) for gradient-based methods
        
        w'(x) = a'(x)w(x)/a(x) + 2a(x)w(x)(B(x) - A(x))/(A(x)B(x))
        
        Parameters:
        -----------
        x : torch.Tensor
            Evaluation points
            
        Returns:
        --------
        w_prime : torch.Tensor
            Derivative of Hardy weight
        """
        x.requires_grad_(True)
        w = self.compute_weight(x)
        
        # Compute derivative using autograd
        w_prime = torch.autograd.grad(
            w.sum(), x, 
            create_graph=True, 
            retain_graph=True
        )[0]
        
        return w_prime
    
    def estimate_variation_bound(
        self, 
        x: torch.Tensor,
        f: torch.Tensor
    ) -> torch.Tensor:
        """
        Estimate |u(x) - u(x_i-1)| using Hardy inequality
        
        |u(x) - u(x_i-1)| ≤ √(C_H) [∫_I dξ/a(ξ)]^(1/2) [∫_I w(ξ)f²(ξ) dξ]^(1/2)
        
        Parameters:
        -----------
        x : torch.Tensor
            Domain points
        f : torch.Tensor
            Source term values
            
        Returns:
        --------
        bound : torch.Tensor
            Upper bound on variation
        """
        w = self.compute_weight(x)
        C_H = self.hardy_constant()
        
        # Compute integrals using trapezoidal rule
        dx = x[1] - x[0]
        
        # ∫ dξ/a(ξ)
        a_vals = self.a_func(x)
        integral_a = torch.trapz(1.0 / a_vals, x)
        
        # ∫ w(ξ)f²(ξ) dξ
        integral_wf = torch.trapz(w * f**2, x)
        
        bound = torch.sqrt(C_H) * torch.sqrt(integral_a) * torch.sqrt(integral_wf)
        
        return bound


class HardyWeight2D:
    """
    Hardy weights for 2D domains (under development)
    
    Extends the 1D Hardy weight concept to 2D using tensor products
    or more sophisticated approaches for general domains.
    """
    
    def __init__(self, a_func, domain_x, domain_y):
        self.a_func = a_func
        self.domain_x = domain_x
        self.domain_y = domain_y
        
    def compute_weight(self, x, y):
        """Compute 2D Hardy weight (placeholder)"""
        # TODO: Implement 2D Hardy weights
        raise NotImplementedError("2D Hardy weights are under development")


class AdaptiveHardyWeight1D(HardyWeight1D):
    """
    Adaptive Hardy weight that updates based on residual
    
    Refines the weight function a(x) based on the current
    PDE residual to focus attention on problematic regions.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.residual_history = []
        
    def update_from_residual(
        self, 
        x: torch.Tensor, 
        residual: torch.Tensor,
        adaptation_rate: float = 0.1
    ):
        """
        Update a(x) based on observed residual
        
        Parameters:
        -----------
        x : torch.Tensor
            Sample points
        residual : torch.Tensor
            PDE residual at sample points
        adaptation_rate : float
            How much to adapt (0 to 1)
        """
        # Store residual history
        self.residual_history.append((x.clone(), residual.clone()))
        
        # Update a_func to emphasize high-residual regions
        old_a_func = self.a_func
        
        def new_a_func(x_new):
            base_a = old_a_func(x_new)
            # Reduce a(x) where residual is high (increases weight)
            # This is a simple heuristic
            residual_interp = torch.ones_like(x_new)
            for x_hist, res_hist in self.residual_history[-3:]:  # Use last 3
                # Simple nearest neighbor interpolation
                for i, xi in enumerate(x_new):
                    idx = torch.argmin(torch.abs(x_hist - xi))
                    residual_interp[i] *= (1 + adaptation_rate * torch.abs(res_hist[idx]))
            
            return base_a / residual_interp
        
        self.a_func = new_a_func
        self._compute_D()  # Recompute D with new a_func


# Utility functions

def create_hardy_weight_from_pde(pde_type: str, **params) -> HardyWeight1D:
    """
    Factory function to create Hardy weights for common PDEs
    
    Parameters:
    -----------
    pde_type : str
        Type of PDE ('heat', 'wave', 'elasticity', etc.)
    **params : dict
        PDE-specific parameters
        
    Returns:
    --------
    hardy_weight : HardyWeight1D
        Configured Hardy weight for the PDE
    """
    if pde_type == 'heat':
        # For heat equation: a(x) = thermal conductivity
        kappa = params.get('kappa', lambda x: torch.ones_like(x))
        domain = params.get('domain', [0, 1])
        return HardyWeight1D(a_func=kappa, domain=domain)
        
    elif pde_type == 'elasticity':
        # For beam: a(x) = E(x)I(x)
        E = params.get('E', lambda x: torch.ones_like(x))
        I = params.get('I', lambda x: torch.ones_like(x))
        domain = params.get('domain', [0, 1])
        
        def EI(x):
            return E(x) * I(x)
        
        return HardyWeight1D(a_func=EI, domain=domain)
        
    elif pde_type == 'timoshenko':
        # Return tuple of weights for coupled system
        E = params.get('E', lambda x: torch.ones_like(x))
        I = params.get('I', lambda x: torch.ones_like(x))
        G = params.get('G', lambda x: torch.ones_like(x))
        A = params.get('A', lambda x: torch.ones_like(x))
        domain = params.get('domain', [0, 1])
        
        weight1 = HardyWeight1D(a_func=lambda x: E(x) * I(x), domain=domain)
        weight2 = HardyWeight1D(a_func=lambda x: G(x) * A(x), domain=domain)
        
        return [weight1, weight2]
        
    else:
        raise ValueError(f"Unknown PDE type: {pde_type}")


if __name__ == "__main__":
    # Example usage
    import matplotlib.pyplot as plt
    
    # Define coefficient function
    def a_func(x):
        return 1.0 + 0.5 * torch.sin(2 * torch.pi * x)
    
    # Create Hardy weight
    hardy = HardyWeight1D(a_func=a_func, domain=[0, 1])
    
    # Evaluate on grid
    x = torch.linspace(0.01, 0.99, 100)
    w = hardy.compute_weight(x)
    A = hardy.compute_A(x)
    B = hardy.compute_B(x)
    
    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].plot(x.numpy(), a_func(x).numpy())
    axes[0, 0].set_title('Coefficient a(x)')
    axes[0, 0].set_xlabel('x')
    axes[0, 0].grid(True)
    
    axes[0, 1].plot(x.numpy(), w.numpy())
    axes[0, 1].set_title('Hardy Weight w(x)')
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_yscale('log')
    axes[0, 1].grid(True)
    
    axes[1, 0].plot(x.numpy(), A.numpy(), label='A(x)')
    axes[1, 0].plot(x.numpy(), B.numpy(), label='B(x)')
    axes[1, 0].set_title('Integral Functions')
    axes[1, 0].set_xlabel('x')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Normalized weight (attention)
    w_norm = w / torch.trapz(w, x)
    axes[1, 1].plot(x.numpy(), w_norm.numpy())
    axes[1, 1].set_title('Normalized Weight (Attention)')
    axes[1, 1].set_xlabel('x')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('hardy_weight_example.png', dpi=150)
    print(f"Hardy constant C_H = {hardy.hardy_constant():.4f}")
