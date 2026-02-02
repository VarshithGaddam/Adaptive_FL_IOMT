import torch
import torch.nn as nn
import copy

class FedBNWrapper:
    """
    FedBN (Federated Batch Normalization) Wrapper
    Reference: Li et al., "FedBN: Federated Learning on Non-IID Features via Local Batch Normalization" (ICLR 2021)
    
    Key Idea: Keep BatchNorm layers local (not aggregated) to handle feature shift across clients.
    Only aggregate convolutional and linear layers.
    """
    
    @staticmethod
    def get_aggregatable_params(model):
        """
        Returns only the parameters that should be aggregated (excludes BN layers).
        
        Args:
            model: PyTorch model
            
        Returns:
            Dictionary of aggregatable parameters
        """
        aggregatable_dict = {}
        
        for name, param in model.named_parameters():
            # Exclude batch normalization parameters
            if 'bn' not in name.lower() and 'batch_norm' not in name.lower():
                aggregatable_dict[name] = param.data.clone()
                
        return aggregatable_dict
    
    @staticmethod
    def get_bn_params(model):
        """
        Returns only BatchNorm parameters (kept local).
        
        Args:
            model: PyTorch model
            
        Returns:
            Dictionary of BN parameters
        """
        bn_dict = {}
        
        for name, param in model.named_parameters():
            if 'bn' in name.lower() or 'batch_norm' in name.lower():
                bn_dict[name] = param.data.clone()
                
        return bn_dict
    
    @staticmethod
    def load_aggregated_params(model, aggregated_params, keep_bn=True):
        """
        Load aggregated parameters while preserving local BN layers.
        
        Args:
            model: Local model to update
            aggregated_params: Aggregated global parameters
            keep_bn: If True, preserve local BN parameters
        """
        if keep_bn:
            # Save local BN parameters
            local_bn = FedBNWrapper.get_bn_params(model)
        
        # Load aggregated parameters
        model_dict = model.state_dict()
        for name, param in aggregated_params.items():
            if name in model_dict:
                model_dict[name] = param
        
        model.load_state_dict(model_dict, strict=False)
        
        if keep_bn:
            # Restore local BN parameters
            for name, param in local_bn.items():
                if name in model.state_dict():
                    model.state_dict()[name].copy_(param)
    
    @staticmethod
    def aggregate_fedbn(client_models, trust_scores=None):
        """
        Aggregate models using FedBN strategy (exclude BN layers).
        
        Args:
            client_models: List of client model state dicts
            trust_scores: Optional trust scores for weighted aggregation
            
        Returns:
            Aggregated model parameters (without BN)
        """
        if not client_models:
            return {}
        
        # Initialize aggregated dict
        aggregated = {}
        
        # Get aggregatable parameters from first model
        first_model_params = FedBNWrapper.get_aggregatable_params_from_dict(client_models[0])
        
        for key in first_model_params.keys():
            aggregated[key] = torch.zeros_like(first_model_params[key])
        
        # Calculate weights
        if trust_scores is None:
            trust_scores = {i: 1.0 for i in range(len(client_models))}
        
        total_trust = sum(trust_scores.values())
        
        # Weighted aggregation
        for idx, client_state in enumerate(client_models):
            weight = trust_scores.get(idx, 1.0) / total_trust
            
            for key in aggregated.keys():
                if key in client_state:
                    aggregated[key] += client_state[key] * weight
        
        return aggregated
    
    @staticmethod
    def get_aggregatable_params_from_dict(state_dict):
        """
        Extract aggregatable parameters from state dict.
        """
        aggregatable = {}
        for name, param in state_dict.items():
            if 'bn' not in name.lower() and 'batch_norm' not in name.lower():
                aggregatable[name] = param
        return aggregatable
