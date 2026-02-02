import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
import numpy as np

class AdaptiveGrouper:
    def __init__(self, num_groups=2, dp_noise_level=0.01):
        self.num_groups = num_groups
        self.dp_noise_level = dp_noise_level
        self.client_trust_scores = {}

    def update_trust_score(self, client_id, current_accuracy):
        alpha = 0.2
        if client_id not in self.client_trust_scores:
            self.client_trust_scores[client_id] = 1.0
        self.client_trust_scores[client_id] = (1 - alpha) * self.client_trust_scores[client_id] + alpha * current_accuracy

    def perform_grouping(self, local_updates):
        client_ids = list(local_updates.keys())
        summarized_features = []

        # Find the maximum size to pad everyone to the same length
        all_flattened = []
        for cid in client_ids:
            w = torch.cat([p.flatten() for p in local_updates[cid].values()])
            all_flattened.append(w)
        
        max_size = max([len(f) for f in all_flattened])

        for weights in all_flattened:
            # Padding: Add zeros so all vectors are the same length for K-Means
            padding = torch.zeros(max_size - len(weights))
            padded_weights = torch.cat([weights.cpu(), padding])
            
            # Add DP Noise
            noise = torch.randn_like(padded_weights) * self.dp_noise_level
            summarized_features.append((padded_weights + noise).numpy())

        # Now K-Means will work because all vectors are 'max_size'
        kmeans = KMeans(n_clusters=self.num_groups, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(summarized_features)
        
        groups = {i: [] for i in range(self.num_groups)}
        for idx, cluster_id in enumerate(clusters):
            groups[cluster_id].append(client_ids[idx])
            
        return groups