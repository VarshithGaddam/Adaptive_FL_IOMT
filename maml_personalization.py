import torch
import torch.nn as nn
import torch.optim as optim
import copy

class MAMLPersonalizer:
    """
    MAML (Model-Agnostic Meta-Learning) for Personalized Federated Learning
    Reference: Finn et al., "Model-Agnostic Meta-Learning for Fast Adaptation" (ICML 2017)
    
    Enables rapid personalization of global model to local client data with few gradient steps.
    """
    
    def __init__(self, model, inner_lr=0.01, outer_lr=0.001, num_inner_steps=5):
        """
        Args:
            model: Base model to personalize
            inner_lr: Learning rate for inner loop (local adaptation)
            outer_lr: Learning rate for outer loop (meta-update)
            num_inner_steps: Number of gradient steps for local adaptation
        """
        self.model = model
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.num_inner_steps = num_inner_steps
        self.meta_optimizer = optim.Adam(model.parameters(), lr=outer_lr)
        
    def inner_loop(self, support_loader, query_loader):
        """
        Perform inner loop adaptation on support set and evaluate on query set.
        
        Args:
            support_loader: DataLoader for support set (few-shot training)
            query_loader: DataLoader for query set (evaluation)
            
        Returns:
            Query loss for meta-learning
        """
        # Clone model for inner loop
        adapted_model = copy.deepcopy(self.model)
        adapted_model.train()
        
        criterion = nn.CrossEntropyLoss()
        
        # Inner loop: Adapt on support set
        for step in range(self.num_inner_steps):
            for data, target in support_loader:
                target = target.squeeze().long()
                
                # Forward pass
                output = adapted_model(data)
                loss = criterion(output, target)
                
                # Compute gradients
                grads = torch.autograd.grad(loss, adapted_model.parameters(), create_graph=True)
                
                # Manual SGD update
                for param, grad in zip(adapted_model.parameters(), grads):
                    param.data = param.data - self.inner_lr * grad
        
        # Evaluate on query set
        adapted_model.eval()
        query_loss = 0.0
        
        with torch.set_grad_enabled(True):
            for data, target in query_loader:
                target = target.squeeze().long()
                output = adapted_model(data)
                query_loss += criterion(output, target)
        
        return query_loss / len(query_loader)
    
    def meta_train_step(self, task_loaders):
        """
        Perform one meta-training step across multiple tasks (clients).
        
        Args:
            task_loaders: List of (support_loader, query_loader) tuples for each task
            
        Returns:
            Average meta-loss across tasks
        """
        self.meta_optimizer.zero_grad()
        
        meta_loss = 0.0
        
        for support_loader, query_loader in task_loaders:
            task_loss = self.inner_loop(support_loader, query_loader)
            meta_loss += task_loss
        
        # Average across tasks
        meta_loss = meta_loss / len(task_loaders)
        
        # Meta-update
        meta_loss.backward()
        self.meta_optimizer.step()
        
        return meta_loss.item()
    
    def personalize(self, client_loader, num_steps=None):
        """
        Personalize global model to specific client data.
        
        Args:
            client_loader: DataLoader for client's local data
            num_steps: Number of adaptation steps (uses default if None)
            
        Returns:
            Personalized model
        """
        if num_steps is None:
            num_steps = self.num_inner_steps
        
        personalized_model = copy.deepcopy(self.model)
        personalized_model.train()
        
        optimizer = optim.SGD(personalized_model.parameters(), lr=self.inner_lr)
        criterion = nn.CrossEntropyLoss()
        
        for step in range(num_steps):
            for data, target in client_loader:
                target = target.squeeze().long()
                
                optimizer.zero_grad()
                output = personalized_model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
        
        return personalized_model
    
    def evaluate_personalization(self, client_loader, personalized_model):
        """
        Evaluate personalized model on client data.
        
        Args:
            client_loader: DataLoader for evaluation
            personalized_model: Personalized model
            
        Returns:
            Accuracy on client data
        """
        personalized_model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in client_loader:
                target = target.squeeze().long()
                output = personalized_model(data)
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += target.size(0)
        
        return correct / total if total > 0 else 0.0
