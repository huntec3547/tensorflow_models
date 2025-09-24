import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

class GraphConvLayer(nn.Module):
    """
    Basic Graph Convolutional Layer implementing message passing
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(GraphConvLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Linear transformation for node features
        self.linear = nn.Linear(in_features, out_features, bias=False)
        
        # Optional bias
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
            
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize parameters"""
        nn.init.kaiming_uniform_(self.linear.weight, a=np.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.linear.weight)
            bound = 1 / np.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        Args:
            x: Node features (batch_size, num_nodes, in_features)
            adj: Adjacency matrix (batch_size, num_nodes, num_nodes)
        Returns:
            Updated node features (batch_size, num_nodes, out_features)
        """
        # Linear transformation
        h = self.linear(x)  # (batch_size, num_nodes, out_features)
        
        # Message passing: aggregate neighbor features
        # adj @ h performs neighborhood aggregation
        output = torch.bmm(adj, h)  # (batch_size, num_nodes, out_features)
        
        # Add bias if present
        if self.bias is not None:
            output = output + self.bias
            
        return output


class GraphAttentionLayer(nn.Module):
    """
    Graph Attention Layer (GAT) implementing attention mechanism
    """
    def __init__(self, in_features: int, out_features: int, dropout: float = 0.1, alpha: float = 0.2):
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha
        
        # Linear transformation
        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        
        # Attention mechanism
        self.a = nn.Parameter(torch.empty(size=(2*out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        
        self.leakyrelu = nn.LeakyReLU(self.alpha)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with attention mechanism
        """
        batch_size, num_nodes, _ = x.size()
        
        # Linear transformation
        h = torch.matmul(x, self.W)  # (batch_size, num_nodes, out_features)
        
        # Attention mechanism
        # Create pairs of nodes for attention computation
        h_i = h.unsqueeze(2).repeat(1, 1, num_nodes, 1)  # (batch_size, num_nodes, num_nodes, out_features)
        h_j = h.unsqueeze(1).repeat(1, num_nodes, 1, 1)  # (batch_size, num_nodes, num_nodes, out_features)
        
        # Concatenate for attention
        concat_h = torch.cat([h_i, h_j], dim=-1)  # (batch_size, num_nodes, num_nodes, 2*out_features)
        
        # Compute attention scores
        e = self.leakyrelu(torch.matmul(concat_h, self.a).squeeze(-1))  # (batch_size, num_nodes, num_nodes)
        
        # Mask attention for non-adjacent nodes
        e = e.masked_fill(adj == 0, -1e9)
        
        # Softmax for attention weights
        attention = F.softmax(e, dim=-1)  # (batch_size, num_nodes, num_nodes)
        attention = F.dropout(attention, self.dropout, training=self.training)
        
        # Apply attention to aggregate features
        output = torch.bmm(attention, h)  # (batch_size, num_nodes, out_features)
        
        return output

class GNN(nn.Module):
    """
    Complete Graph Neural Network model
    """
    def __init__(self, 
                 input_dim: int, 
                 hidden_dim: int, 
                 output_dim: int, 
                 num_layers: int = 2,
                 layer_type: str = 'gcn',
                 dropout: float = 0.1):
        super(GNN, self).__init__()
        
        self.num_layers = num_layers
        self.layer_type = layer_type
        self.dropout = dropout
        
        # Build layers
        self.layers = nn.ModuleList()
        
        # Input layer
        if layer_type == 'gcn':
            self.layers.append(GraphConvLayer(input_dim, hidden_dim))
        elif layer_type == 'gat':
            self.layers.append(GraphAttentionLayer(input_dim, hidden_dim, dropout))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            if layer_type == 'gcn':
                self.layers.append(GraphConvLayer(hidden_dim, hidden_dim))
            elif layer_type == 'gat':
                self.layers.append(GraphAttentionLayer(hidden_dim, hidden_dim, dropout))
        
        # Output layer
        if num_layers > 1:
            if layer_type == 'gcn':
                self.layers.append(GraphConvLayer(hidden_dim, output_dim))
            elif layer_type == 'gat':
                self.layers.append(GraphAttentionLayer(hidden_dim, output_dim, dropout))
        else:
            # Single layer case
            if layer_type == 'gcn':
                self.layers[0] = GraphConvLayer(input_dim, output_dim)
            elif layer_type == 'gat':
                self.layers[0] = GraphAttentionLayer(input_dim, output_dim, dropout)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through all layers
        Args:
            x: Node features (batch_size, num_nodes, input_dim)
            adj: Adjacency matrix (batch_size, num_nodes, num_nodes)
        Returns:
            Node embeddings (batch_size, num_nodes, output_dim)
        """
        h = x
        
        for i, layer in enumerate(self.layers):
            h = layer(h, adj)
            
            # Apply activation and dropout (except for last layer)
            if i < len(self.layers) - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        
        return h

class GraphDataset:
    """
    Simple graph dataset generator for demonstration
    """
    @staticmethod
    def create_random_graph(num_nodes: int, num_features: int, edge_prob: float = 0.3) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create a random graph with node features
        """
        # Random node features
        x = torch.randn(num_nodes, num_features)
        
        # Random adjacency matrix
        adj = torch.rand(num_nodes, num_nodes) < edge_prob
        adj = adj.float()
        
        # Make adjacency matrix symmetric and add self-loops
        adj = (adj + adj.T) / 2
        adj.fill_diagonal_(1.0)
        
        # Normalize adjacency matrix (optional)
        degree = adj.sum(dim=-1, keepdim=True)
        adj = adj / (degree + 1e-8)
        
        return x.unsqueeze(0), adj.unsqueeze(0)  # Add batch dimension
    
def train_gnn_example():
    """
    Example training loop for node classification
    """
    # Model parameters
    input_dim = 10
    hidden_dim = 64
    output_dim = 5  # 5 classes
    num_nodes = 20
    num_epochs = 100
    
    # Create model
    model = GNN(input_dim=input_dim, 
                hidden_dim=hidden_dim, 
                output_dim=output_dim,
                num_layers=3,
                layer_type='gcn',  # or 'gat'
                dropout=0.1)
    
    # Generate synthetic data
    x, adj = GraphDataset.create_random_graph(num_nodes, input_dim)
    
    # Create random labels for node classification
    labels = torch.randint(0, output_dim, (1, num_nodes))
    
    # Optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    model.train()
    losses = []
    
    print("Training GNN...")
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        
        # Forward pass
        output = model(x, adj)  # (1, num_nodes, output_dim)
        
        # Compute loss
        loss = criterion(output.squeeze(0), labels.squeeze(0))
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if (epoch + 1) % 20 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
    
    # Evaluation
    model.eval()
    with torch.no_grad():
        output = model(x, adj)
        predicted = torch.argmax(output, dim=-1)
        accuracy = (predicted.squeeze(0) == labels.squeeze(0)).float().mean()
        print(f'Final Accuracy: {accuracy.item():.4f}')
    
    return model, losses

def visualize_graph_embeddings(model, x, adj, labels):
    """
    Visualize graph node embeddings using t-SNE
    """
    model.eval()
    with torch.no_grad():
        embeddings = model(x, adj).squeeze(0).numpy()  # (num_nodes, output_dim)
        labels_np = labels.squeeze(0).numpy()
    
    # Apply t-SNE for visualization
    if embeddings.shape[1] > 2:
        tsne = TSNE(n_components=2, random_state=42)
        embeddings_2d = tsne.fit_transform(embeddings)
    else:
        embeddings_2d = embeddings
    
    # Plot
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                         c=labels_np, cmap='tab10', s=100)
    plt.colorbar(scatter)
    plt.title('Graph Node Embeddings (t-SNE)')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run training example
    trained_model, training_losses = train_gnn_example()
    
    # Plot training loss
    plt.figure(figsize=(10, 6))
    plt.plot(training_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    print("\nGNN implementation complete!")
    print("The code includes:")
    print("- GraphConvLayer: Basic graph convolution")
    print("- GraphAttentionLayer: Graph attention mechanism")
    print("- GNN: Complete model with multiple layers")
    print("- Training example with synthetic data")
    print("- Visualization utilities")    