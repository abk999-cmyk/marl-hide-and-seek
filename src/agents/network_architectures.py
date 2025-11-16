"""Neural network architectures for RL agents.

Implements various network architectures for policy and value functions,
including MLP, LSTM, CNN, and attention-based networks.
"""

from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical
import numpy as np
import logging


class MLPEncoder(nn.Module):
    """Multi-layer perceptron encoder."""
    
    def __init__(self, 
                 input_dim: int,
                 hidden_dims: List[int] = [256, 256, 128],
                 activation: str = 'relu',
                 layer_norm: bool = True,
                 dropout: float = 0.0):
        """Initialize MLP encoder.
        
        Args:
            input_dim: Input dimension
            hidden_dims: List of hidden layer dimensions
            activation: Activation function name
            layer_norm: Whether to use layer normalization
            dropout: Dropout probability
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = hidden_dims[-1]
        
        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'elu':
            self.activation = nn.ELU()
        else:
            self.activation = nn.ReLU()
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(self.activation)
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor [batch_size, input_dim]
            
        Returns:
            Encoded features [batch_size, output_dim]
        """
        return self.network(x)


class LSTMEncoder(nn.Module):
    """LSTM encoder for temporal dependencies."""
    
    def __init__(self,
                 input_dim: int,
                 hidden_size: int = 128,
                 num_layers: int = 1,
                 dropout: float = 0.0):
        """Initialize LSTM encoder.
        
        Args:
            input_dim: Input dimension
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_dim = hidden_size
        
        self.lstm = nn.LSTM(
            input_dim,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
    
    def forward(self,
                x: torch.Tensor,
                hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass.
        
        Args:
            x: Input tensor [batch_size, seq_len, input_dim]
            hidden: Optional (h_0, c_0) hidden states
            
        Returns:
            Tuple of (output, (h_n, c_n))
        """
        output, hidden = self.lstm(x, hidden)
        return output[:, -1, :], hidden  # Return last timestep


class CNNEncoder(nn.Module):
    """CNN encoder for vision-based observations."""
    
    def __init__(self,
                 input_channels: int = 3,
                 image_size: Tuple[int, int] = (64, 64),
                 conv_channels: List[int] = [32, 64, 64],
                 kernel_sizes: List[int] = [8, 4, 3],
                 strides: List[int] = [4, 2, 1]):
        """Initialize CNN encoder.
        
        Args:
            input_channels: Number of input channels (3 for RGB)
            image_size: Input image size (height, width)
            conv_channels: List of conv layer channels
            kernel_sizes: List of kernel sizes
            strides: List of strides
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.image_size = image_size
        
        # Build convolutional layers
        layers = []
        in_channels = input_channels
        
        for out_channels, kernel_size, stride in zip(conv_channels, kernel_sizes, strides):
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride))
            layers.append(nn.ReLU())
            in_channels = out_channels
        
        self.conv_network = nn.Sequential(*layers)
        
        # Calculate output dimension
        with torch.no_grad():
            sample_input = torch.zeros(1, input_channels, *image_size)
            conv_output = self.conv_network(sample_input)
            self.output_dim = int(np.prod(conv_output.shape[1:]))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor [batch_size, channels, height, width]
            
        Returns:
            Flattened features [batch_size, output_dim]
        """
        x = self.conv_network(x)
        x = torch.flatten(x, start_dim=1)
        return x


class PolicyNetwork(nn.Module):
    """Policy network (actor) for PPO."""
    
    def __init__(self,
                 encoder: nn.Module,
                 action_dim: int,
                 hidden_dims: List[int] = [128, 64],
                 init_std: float = 0.5,
                 learn_std: bool = True):
        """Initialize policy network.
        
        Args:
            encoder: Feature encoder network
            action_dim: Action space dimension
            hidden_dims: Hidden layer dimensions for policy head
            init_std: Initial standard deviation for Gaussian policy
            learn_std: Whether to learn separate std for each action dimension
        """
        super().__init__()
        
        self.encoder = encoder
        self.action_dim = action_dim
        
        # Policy head
        policy_layers = []
        prev_dim = encoder.output_dim
        
        for hidden_dim in hidden_dims:
            policy_layers.append(nn.Linear(prev_dim, hidden_dim))
            policy_layers.append(nn.Tanh())
            prev_dim = hidden_dim
        
        self.policy_head = nn.Sequential(*policy_layers)
        
        # Mean and std for Gaussian policy
        self.mean_layer = nn.Linear(prev_dim, action_dim)
        
        if learn_std:
            self.log_std = nn.Parameter(torch.ones(action_dim) * np.log(init_std))
        else:
            self.register_buffer('log_std', torch.ones(action_dim) * np.log(init_std))
    
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            obs: Observation tensor
            
        Returns:
            Tuple of (mean, std) for Gaussian policy
        """
        features = self.encoder(obs)
        policy_features = self.policy_head(features)
        mean = self.mean_layer(policy_features)
        std = torch.exp(self.log_std)
        return mean, std
    
    def get_distribution(self, obs: torch.Tensor) -> Normal:
        """Get action distribution.
        
        Args:
            obs: Observation tensor
            
        Returns:
            Normal distribution over actions
        """
        mean, std = self.forward(obs)
        return Normal(mean, std)
    
    def sample_action(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample action from policy.
        
        Args:
            obs: Observation tensor
            
        Returns:
            Tuple of (action, log_prob)
        """
        dist = self.get_distribution(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob
    
    def evaluate_actions(self,
                        obs: torch.Tensor,
                        actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate actions.
        
        Args:
            obs: Observation tensor
            actions: Action tensor
            
        Returns:
            Tuple of (log_probs, entropy)
        """
        dist = self.get_distribution(obs)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_probs, entropy


class ValueNetwork(nn.Module):
    """Value network (critic) for PPO."""
    
    def __init__(self,
                 encoder: nn.Module,
                 hidden_dims: List[int] = [128, 64]):
        """Initialize value network.
        
        Args:
            encoder: Feature encoder network
            hidden_dims: Hidden layer dimensions for value head
        """
        super().__init__()
        
        self.encoder = encoder
        
        # Value head
        value_layers = []
        prev_dim = encoder.output_dim
        
        for hidden_dim in hidden_dims:
            value_layers.append(nn.Linear(prev_dim, hidden_dim))
            value_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        value_layers.append(nn.Linear(prev_dim, 1))
        
        self.value_head = nn.Sequential(*value_layers)
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            obs: Observation tensor
            
        Returns:
            State value estimate [batch_size, 1]
        """
        features = self.encoder(obs)
        value = self.value_head(features)
        return value.squeeze(-1)


class ActorCritic(nn.Module):
    """Combined actor-critic network with shared encoder."""
    
    def __init__(self,
                 observation_space,
                 action_space,
                 encoder_type: str = 'mlp',
                 encoder_config: Optional[Dict] = None,
                 use_shared_encoder: bool = True):
        """Initialize actor-critic network.
        
        Args:
            observation_space: Gymnasium observation space
            action_space: Gymnasium action space
            encoder_type: Type of encoder ('mlp', 'lstm', 'cnn')
            encoder_config: Configuration for encoder
            use_shared_encoder: Whether to share encoder between actor and critic
        """
        super().__init__()
        
        self.use_shared_encoder = use_shared_encoder
        encoder_config = encoder_config or {}
        
        # Check if input_dim is provided in config (override - THIS IS THE CORRECT WAY)
        if 'input_dim' in encoder_config:
            input_dim = encoder_config.get('input_dim')  # Get, don't pop
            logging.info(f"Using provided input dimension: {input_dim}")
        # Determine input dimension from observation space
        elif hasattr(observation_space, 'spaces'):
            # Handle complex spaces (Dict, Tuple)
            try:
                # For Dict space
                if hasattr(observation_space, 'spaces') and isinstance(observation_space.spaces, dict):
                    input_dim = 0
                    for space in observation_space.spaces.values():
                        if hasattr(space, 'shape'):
                            input_dim += int(np.prod(space.shape))
                        elif hasattr(space, 'n'):
                            input_dim += space.n
                else:
                    # Fallback to simple flattening
                    input_dim = 64  # Default size
            except:
                input_dim = 64  # Safe default
        elif hasattr(observation_space, 'shape'):
            input_dim = int(np.prod(observation_space.shape))
        else:
            input_dim = 64  # Default
        
        logging.info(f"Network input dimension: {input_dim}")
        
        # Determine action dimension
        if hasattr(action_space, 'spaces'):
            # Handle complex action spaces
            try:
                # Extract velocity action dimension (continuous part)
                action_dim = 3  # Default: 3D velocity
            except:
                action_dim = 3
        elif hasattr(action_space, 'n'):
            action_dim = action_space.n
        elif hasattr(action_space, 'shape'):
            action_dim = int(np.prod(action_space.shape))
        else:
            action_dim = 3  # Default
        
        # Create encoder(s) - remove input_dim from encoder_config if present
        encoder_params = {k: v for k, v in encoder_config.items() if k != 'input_dim'}
        
        if encoder_type == 'mlp':
            # Use the determined input_dim
            self.encoder = MLPEncoder(input_dim, **encoder_params)
            if not use_shared_encoder:
                self.value_encoder = MLPEncoder(input_dim, **encoder_params)
        elif encoder_type == 'lstm':
            self.encoder = LSTMEncoder(input_dim, **encoder_params)
            if not use_shared_encoder:
                self.value_encoder = LSTMEncoder(input_dim, **encoder_params)
        elif encoder_type == 'cnn':
            self.encoder = CNNEncoder(**encoder_params)
            if not use_shared_encoder:
                self.value_encoder = CNNEncoder(**encoder_params)
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")
        
        # Create policy and value networks
        self.policy = PolicyNetwork(self.encoder, action_dim)
        
        if use_shared_encoder:
            self.value = ValueNetwork(self.encoder)
        else:
            self.value = ValueNetwork(self.value_encoder)
    
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for both policy and value.
        
        Args:
            obs: Observation tensor
            
        Returns:
            Tuple of (mean, std, value)
        """
        mean, std = self.policy(obs)
        value = self.value(obs)
        return mean, std, value
    
    def get_action(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get action from policy.
        
        Args:
            obs: Observation tensor
            deterministic: Whether to use deterministic policy (mean)
            
        Returns:
            Tuple of (action, value, log_prob)
        """
        with torch.no_grad():
            mean, std, value = self.forward(obs)
            
            if deterministic:
                action = mean
                log_prob = None
            else:
                dist = Normal(mean, std)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(dim=-1)
        
        return action, value, log_prob
    
    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate observations and actions.
        
        Args:
            obs: Observation tensor
            actions: Action tensor
            
        Returns:
            Tuple of (values, log_probs, entropy)
        """
        mean, std, values = self.forward(obs)
        
        dist = Normal(mean, std)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        
        return values, log_probs, entropy


def create_actor_critic(observation_space,
                       action_space,
                       config: Optional[Dict] = None) -> ActorCritic:
    """Factory function to create actor-critic network.
    
    Args:
        observation_space: Gymnasium observation space
        action_space: Gymnasium action space
        config: Configuration dictionary
        
    Returns:
        ActorCritic network
    """
    config = config or {}
    
    encoder_type = config.get('encoder_type', 'mlp')
    encoder_config = config.get('encoder_config', {})
    use_shared_encoder = config.get('use_shared_encoder', True)
    
    return ActorCritic(
        observation_space,
        action_space,
        encoder_type=encoder_type,
        encoder_config=encoder_config,
        use_shared_encoder=use_shared_encoder
    )

