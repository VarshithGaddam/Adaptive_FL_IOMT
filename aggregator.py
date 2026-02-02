import torch
import copy
from fedbn_model import FedBNWrapper

class FairnessAwareAggregator:
    def __init__(self, global_model, use_fedbn=True):
        """
        Fairness-Aware Aggregator with FedBN support.
        
        Args:
            global_model: Global model to aggregate into
            use_fedbn: Whether to use FedBN (keep BN layers local)
        """
        self.global_model = global_model
        self.use_fedbn = use_fedbn

    def aggregate(self, group_updates, trust_scores):
        """
        Aggregates model updates while considering trust and fairness.
        Supports FedBN to handle feature shift across clients.
        
        Args:
            group_updates: Dictionary of client_id -> model state_dict
            trust_scores: Dictionary of client_id -> trust score
            
        Returns:
            Aggregated global model state dict
        """
        # Start with a fresh state for the new global model
        global_dict = copy.deepcopy(self.global_model.state_dict())
        
        total_trust = sum(trust_scores.values())
        if total_trust == 0:
            return self.global_model.state_dict()

        if self.use_fedbn:
            # FedBN: Only aggregate non-BN parameters
            aggregatable_keys = [k for k in global_dict.keys() 
                               if 'bn' not in k.lower() and 'batch_norm' not in k.lower()]
            
            # Initialize zeroed weights for aggregatable parameters only
            for key in aggregatable_keys:
                global_dict[key] = torch.zeros_like(global_dict[key])
            
            # Weighted Aggregation (Fairness & Trust) - excluding BN layers
            for client_id, local_state in group_updates.items():
                weight = trust_scores.get(client_id, 1.0) / total_trust
                
                for key in aggregatable_keys:
                    if key in local_state:
                        global_dict[key] += local_state[key].float() * weight
        else:
            # Standard aggregation (all parameters)
            for key in global_dict.keys():
                global_dict[key] = torch.zeros_like(global_dict[key])
            
            for client_id, local_state in group_updates.items():
                weight = trust_scores.get(client_id, 1.0) / total_trust
                
                for key in global_dict.keys():
                    if key in local_state:
                        global_dict[key] += local_state[key].float() * weight

        return global_dict
    
    def aggregate_with_fairness_constraint(self, group_updates, trust_scores, fairness_threshold=0.1):
        """
        Enhanced aggregation with fairness constraint to prevent bias.
        
        Args:
            group_updates: Dictionary of client updates
            trust_scores: Dictionary of trust scores
            fairness_threshold: Maximum allowed weight difference between clients
            
        Returns:
            Aggregated model with fairness constraints
        """
        # Calculate raw weights
        total_trust = sum(trust_scores.values())
        raw_weights = {cid: trust_scores.get(cid, 1.0) / total_trust 
                      for cid in group_updates.keys()}
        
        # Apply fairness constraint: clip weights to prevent dominance
        min_weight = min(raw_weights.values())
        max_weight = max(raw_weights.values())
        
        if max_weight - min_weight > fairness_threshold:
            # Redistribute weights to ensure fairness
            adjusted_weights = {}
            for cid, w in raw_weights.items():
                adjusted_weights[cid] = min_weight + (w - min_weight) * fairness_threshold / (max_weight - min_weight)
            
            # Renormalize
            total_adjusted = sum(adjusted_weights.values())
            adjusted_weights = {cid: w / total_adjusted for cid, w in adjusted_weights.items()}
        else:
            adjusted_weights = raw_weights
        
        # Aggregate with adjusted weights
        global_dict = copy.deepcopy(self.global_model.state_dict())
        
        for key in global_dict.keys():
            if not self.use_fedbn or ('bn' not in key.lower() and 'batch_norm' not in key.lower()):
                global_dict[key] = torch.zeros_like(global_dict[key])
                
                for client_id, local_state in group_updates.items():
                    weight = adjusted_weights[client_id]
                    if key in local_state:
                        global_dict[key] += local_state[key].float() * weight
        
        return global_dict