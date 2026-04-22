"""
Hardy-Based Attention Mechanisms

This module implements various attention mechanisms derived from Hardy inequalities
for physics-informed neural networks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple
from .hardy_weights import HardyWeight1D


class HardyAttention(nn.Module):
    """
    Attention mechanism based on Hardy weights
    
    Computes attention weights: α(x) = w(x) / ∫_Ω w(ξ) dξ
    
    These weights naturally emphasize regions where the solution
    exhibits high variability according to the Hardy inequality.
    
    Parameters:
    -----------
    hardy_weight : HardyWeight1D
        Hardy weight function object
    temperature : float, optional
        Temperature parameter for softmax (higher = more uniform)
    learnable_scale : bool, optional
        Whether to learn a scaling parameter
    """
    
    def __init__(
        self,
        hardy_weight: HardyWeight1D,
        temperature: float = 1.0,
        learnable_scale: bool = False
    ):
        super().__init__()
        self.hardy_weight = hardy_weight
        self.temperature = temperature
        
        if learnable_scale:
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.register_buffer('scale', torch.ones(1))
    
    def forward(
        self, 
        x: torch.Tensor, 
        features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply Hardy-based attention
        
        Parameters:
        -----------
        x : torch.Tensor, shape (batch_size, spatial_dim)
            Spatial coordinates
        features : torch.Tensor, optional, shape (batch_size, feature_dim)
            Features to weight (if None, returns only attention weights)
            
        Returns:
        --------
        attended_features : torch.Tensor
            Weighted features (if features provided)
        attention_weights : torch.Tensor
            Normalized attention weights α(x)
        """
        # Compute Hardy weights
        w = self.hardy_weight.compute_weight(x.squeeze())
        
        # Normalize to get attention weights (using softmax for numerical stability)
        alpha = F.softmax(w / self.temperature, dim=0)
        alpha = alpha * self.scale
        
        if features is not None:
            # Apply attention to features
            attended = features * alpha.unsqueeze(-1)
            return attended, alpha
        else:
            return None, alpha
    
    def get_attention_map(self, x: torch.Tensor) -> torch.Tensor:
        """Get attention weights without applying to features"""
        _, alpha = self.forward(x, features=None)
        return alpha


class MultiScaleHardyAttention(nn.Module):
    """
    Multi-scale attention using multiple Hardy weights
    
    Combines attention at different scales by using multiple
    coefficient functions a_k(x) for different physics scales.
    
    Parameters:
    -----------
    hardy_weights : list of HardyWeight1D
        List of Hardy weight functions at different scales
    fusion_method : str
        How to combine scales ('concat', 'sum', 'learned')
    """
    
    def __init__(
        self,
        hardy_weights: List[HardyWeight1D],
        fusion_method: str = 'learned'
    ):
        super().__init__()
        self.hardy_weights = hardy_weights
        self.n_scales = len(hardy_weights)
        self.fusion_method = fusion_method
        
        if fusion_method == 'learned':
            # Learnable weights for each scale
            self.fusion_weights = nn.Parameter(torch.ones(self.n_scales) / self.n_scales)
        
    def forward(
        self, 
        x: torch.Tensor, 
        features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Apply multi-scale Hardy attention
        
        Returns:
        --------
        attended_features : torch.Tensor
            Multi-scale weighted features
        attention_weights : list of torch.Tensor
            Attention weights at each scale
        """
        all_alphas = []
        
        # Compute attention at each scale
        for hw in self.hardy_weights:
            w = hw.compute_weight(x.squeeze())
            alpha = F.softmax(w, dim=0)
            all_alphas.append(alpha)
        
        # Fuse attention weights
        if self.fusion_method == 'concat':
            # Concatenate attention from all scales
            combined_alpha = torch.cat([a.unsqueeze(-1) for a in all_alphas], dim=-1)
            combined_alpha = combined_alpha.mean(dim=-1)
            
        elif self.fusion_method == 'sum':
            # Simple average
            combined_alpha = torch.stack(all_alphas, dim=0).mean(dim=0)
            
        elif self.fusion_method == 'learned':
            # Weighted combination
            fusion_weights = F.softmax(self.fusion_weights, dim=0)
            combined_alpha = sum(
                w * alpha for w, alpha in zip(fusion_weights, all_alphas)
            )
        
        if features is not None:
            attended = features * combined_alpha.unsqueeze(-1)
            return attended, all_alphas
        else:
            return None, all_alphas


class HardySelfAttention(nn.Module):
    """
    Self-attention mechanism with Hardy bias
    
    Combines standard self-attention (Transformer-style) with
    Hardy weight bias to inject physics knowledge.
    
    Attention(Q, K, V) = softmax(QK^T/√d_k + W_Hardy) V
    
    where W_Hardy[i,j] = log(w(x_i)/w(x_j))
    
    Parameters:
    -----------
    d_model : int
        Dimension of input features
    n_heads : int
        Number of attention heads
    hardy_weight : HardyWeight1D
        Hardy weight function
    hardy_bias_scale : float
        Scaling factor for Hardy bias term
    """
    
    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        hardy_weight: Optional[HardyWeight1D] = None,
        hardy_bias_scale: float = 1.0
    ):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.hardy_weight = hardy_weight
        self.hardy_bias_scale = hardy_bias_scale
        
        # Linear projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
    def compute_hardy_bias(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute Hardy bias matrix W_Hardy[i,j] = log(w(x_i)/w(x_j))
        
        Parameters:
        -----------
        x : torch.Tensor, shape (batch_size,)
            Spatial coordinates
            
        Returns:
        --------
        W_hardy : torch.Tensor, shape (batch_size, batch_size)
            Hardy bias matrix
        """
        if self.hardy_weight is None:
            return 0.0
        
        w = self.hardy_weight.compute_weight(x)
        # Compute log ratio matrix
        log_w = torch.log(w + 1e-10)  # Add epsilon for numerical stability
        W_hardy = log_w.unsqueeze(1) - log_w.unsqueeze(0)
        
        return W_hardy * self.hardy_bias_scale
    
    def forward(
        self, 
        x: torch.Tensor,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply Hardy-biased self-attention
        
        Parameters:
        -----------
        x : torch.Tensor, shape (batch_size,)
            Spatial coordinates
        features : torch.Tensor, shape (batch_size, d_model)
            Input features
        mask : torch.Tensor, optional
            Attention mask
            
        Returns:
        --------
        output : torch.Tensor, shape (batch_size, d_model)
            Attended features
        """
        batch_size = features.size(0)
        
        # Linear projections and reshape for multi-head attention
        Q = self.W_q(features).view(batch_size, self.n_heads, self.d_k)
        K = self.W_k(features).view(batch_size, self.n_heads, self.d_k)
        V = self.W_v(features).view(batch_size, self.n_heads, self.d_k)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))
        
        # Add Hardy bias
        hardy_bias = self.compute_hardy_bias(x)
        if isinstance(hardy_bias, torch.Tensor):
            scores = scores + hardy_bias.unsqueeze(1)  # Broadcast over heads
        
        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Softmax to get attention weights
        attn_weights = F.softmax(scores, dim=-1)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)
        
        # Reshape and apply output projection
        attn_output = attn_output.view(batch_size, self.d_model)
        output = self.W_o(attn_output)
        
        return output


class AdaptiveHardyAttention(nn.Module):
    """
    Adaptive Hardy attention that updates based on training progress
    
    The attention mechanism evolves during training to focus on
    regions with high residual or error.
    
    Parameters:
    -----------
    hardy_weight : HardyWeight1D or AdaptiveHardyWeight1D
        Hardy weight function (preferably adaptive)
    update_frequency : int
        How often to update attention (in training steps)
    """
    
    def __init__(
        self,
        hardy_weight: HardyWeight1D,
        update_frequency: int = 100
    ):
        super().__init__()
        self.hardy_weight = hardy_weight
        self.update_frequency = update_frequency
        self.step_counter = 0
        
        # Store history for visualization
        self.attention_history = []
        
    def forward(
        self,
        x: torch.Tensor,
        features: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply adaptive Hardy attention with optional residual-based update
        
        Parameters:
        -----------
        x : torch.Tensor
            Spatial coordinates
        features : torch.Tensor, optional
            Features to weight
        residual : torch.Tensor, optional
            Current PDE residual for adaptation
            
        Returns:
        --------
        attended_features : torch.Tensor or None
        attention_weights : torch.Tensor
        """
        # Update Hardy weight if it's time and residual provided
        if residual is not None and self.step_counter % self.update_frequency == 0:
            if hasattr(self.hardy_weight, 'update_from_residual'):
                self.hardy_weight.update_from_residual(x, residual)
        
        # Compute current attention
        w = self.hardy_weight.compute_weight(x.squeeze())
        alpha = F.softmax(w, dim=0)
        
        # Store for history
        if self.step_counter % self.update_frequency == 0:
            self.attention_history.append(alpha.detach().clone())
        
        self.step_counter += 1
        
        if features is not None:
            attended = features * alpha.unsqueeze(-1)
            return attended, alpha
        else:
            return None, alpha


class GradientFlowHardyAttention(nn.Module):
    """
    Hardy attention for controlling gradient flow
    
    Modifies the gradient computation during backpropagation:
    ∂L/∂θ = ∫ w(x) ∂f/∂θ f(x) dx
    
    This prevents vanishing gradients in low-residual regions.
    """
    
    def __init__(self, hardy_weight: HardyWeight1D):
        super().__init__()
        self.hardy_weight = hardy_weight
        
    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply Hardy-weighted gradient
        
        Parameters:
        -----------
        x : torch.Tensor
            Spatial coordinates
        residual : torch.Tensor
            PDE residual f(x)
            
        Returns:
        --------
        weighted_residual : torch.Tensor
            Hardy-weighted residual for loss computation
        """
        w = self.hardy_weight.compute_weight(x.squeeze())
        
        # Weight the residual
        weighted_residual = torch.sqrt(w.unsqueeze(-1)) * residual
        
        return weighted_residual


# Factory function
def create_hardy_attention(
    attention_type: str,
    hardy_weight: HardyWeight1D,
    **kwargs
) -> nn.Module:
    """
    Factory function to create different types of Hardy attention
    
    Parameters:
    -----------
    attention_type : str
        Type of attention ('basic', 'multiscale', 'self', 'adaptive', 'gradient')
    hardy_weight : HardyWeight1D or list
        Hardy weight function(s)
    **kwargs : dict
        Additional parameters for specific attention types
        
    Returns:
    --------
    attention : nn.Module
        Configured attention module
    """
    if attention_type == 'basic':
        return HardyAttention(hardy_weight, **kwargs)
    
    elif attention_type == 'multiscale':
        return MultiScaleHardyAttention(hardy_weight, **kwargs)
    
    elif attention_type == 'self':
        d_model = kwargs.get('d_model', 64)
        n_heads = kwargs.get('n_heads', 8)
        return HardySelfAttention(d_model, n_heads, hardy_weight, **kwargs)
    
    elif attention_type == 'adaptive':
        return AdaptiveHardyAttention(hardy_weight, **kwargs)
    
    elif attention_type == 'gradient':
        return GradientFlowHardyAttention(hardy_weight)
    
    else:
        raise ValueError(f"Unknown attention type: {attention_type}")


if __name__ == "__main__":
    # Example usage
    import matplotlib.pyplot as plt
    from hardy_weights import HardyWeight1D
    
    # Create Hardy weight
    def a_func(x):
        return 1.0 + 0.5 * torch.sin(2 * torch.pi * x)
    
    hardy = HardyWeight1D(a_func=a_func, domain=[0, 1])
    
    # Create attention mechanism
    attention = HardyAttention(hardy)
    
    # Test data
    x = torch.linspace(0.01, 0.99, 100)
    features = torch.randn(100, 32)
    
    # Apply attention
    attended_features, alpha = attention(x, features)
    
    # Plot
    plt.figure(figsize=(10, 4))
    plt.plot(x.numpy(), alpha.detach().numpy())
    plt.title('Hardy Attention Weights')
    plt.xlabel('x')
    plt.ylabel('α(x)')
    plt.grid(True)
    plt.savefig('hardy_attention_example.png', dpi=150)
    
    print(f"Input features shape: {features.shape}")
    print(f"Attended features shape: {attended_features.shape}")
    print(f"Attention weights sum: {alpha.sum().item():.4f}")
