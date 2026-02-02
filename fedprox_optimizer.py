import torch
import torch.optim as optim

class FedProxOptimizer(optim.Optimizer):
    """
    FedProx Optimizer: Adds a proximal term to handle heterogeneous data.
    Reference: Li et al., "Federated Optimization in Heterogeneous Networks" (MLSys 2020)
    
    The proximal term prevents local models from deviating too far from the global model,
    improving convergence in non-IID settings.
    """
    def __init__(self, params, lr=0.01, mu=0.01):
        """
        Args:
            params: Model parameters
            lr: Learning rate
            mu: Proximal term coefficient (controls deviation from global model)
        """
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if mu < 0.0:
            raise ValueError(f"Invalid mu value: {mu}")
            
        defaults = dict(lr=lr, mu=mu)
        super(FedProxOptimizer, self).__init__(params, defaults)
        
    def step(self, global_params, closure=None):
        """
        Performs a single optimization step with proximal term.
        
        Args:
            global_params: Global model parameters (for proximal term)
            closure: A closure that reevaluates the model
        """
        loss = None
        if closure is not None:
            loss = closure()
            
        for group in self.param_groups:
            for p, g_p in zip(group['params'], global_params):
                if p.grad is None:
                    continue
                    
                d_p = p.grad.data
                
                # Add proximal term: mu * (local_param - global_param)
                if group['mu'] != 0:
                    d_p.add_(p.data - g_p.data, alpha=group['mu'])
                
                # Update parameters
                p.data.add_(d_p, alpha=-group['lr'])
                
        return loss


def create_fedprox_optimizer(model, global_model, lr=0.01, mu=0.01):
    """
    Helper function to create FedProx optimizer with global model reference.
    
    Args:
        model: Local model being trained
        global_model: Global model (for proximal term)
        lr: Learning rate
        mu: Proximal term coefficient
    
    Returns:
        FedProxOptimizer instance
    """
    return FedProxOptimizer(model.parameters(), lr=lr, mu=mu)
