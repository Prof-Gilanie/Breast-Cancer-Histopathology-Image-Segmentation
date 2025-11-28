# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from einops import rearrange, repeat
# from einops.layers.torch import Rearrange


# class PatchEmbedding(nn.Module):
#     def __init__(self, in_channels, embed_dim, patch_size):
#         super().__init__()
#         self.proj = nn.Sequential(
#             nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size),
#             Rearrange('b c h w -> b (h w) c')
#         )
        
#     def forward(self, x):
#         return self.proj(x)


# class GatedAttention(nn.Module):
#     """
#     Lightweight Gated Attention mechanism (GATT)
#     Reduces computation compared to standard Multi-Head Attention
#     """
#     def __init__(self, dim, num_heads=8, dropout=0.1, reduction_factor=4):
#         super().__init__()
#         self.num_heads = num_heads
#         self.head_dim = dim // num_heads
#         self.scale = self.head_dim ** -0.5
        
#         # Full dimension query
#         self.q = nn.Linear(dim, dim)
        
#         # Reduced dimension for key and value projections
#         self.reduced_dim = dim // reduction_factor
        
#         # For the attention operation to work, k must have the same size in the 
#         # last dimension as q after being split across heads
#         self.k = nn.Linear(dim, dim)  # Keep full dimension for k
#         self.v = nn.Linear(dim, self.reduced_dim)  # Reduced dimension for v
        
#         # Gating mechanism
#         self.gate = nn.Sequential(
#             nn.Linear(dim, self.reduced_dim),
#             nn.Sigmoid()
#         )
        
#         # Output projection
#         self.proj = nn.Linear(self.reduced_dim, dim)
#         self.proj_drop = nn.Dropout(dropout)
        
#     def forward(self, x):
#         B, N, C = x.shape
        
#         # Project queries, keys, and values
#         q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, H, N, D]
#         k = self.k(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, H, N, D]
#         v = self.v(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)  # [B, H, N, reduced_D]
        
#         # Compute attention scores
#         attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, N, N]
#         attn = attn.softmax(dim=-1)
        
#         # Apply gating mechanism
#         gate = self.gate(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)  # [B, H, N, reduced_D]
        
#         # Apply attention and gating
#         x = (attn @ v) * gate  # [B, H, N, reduced_D]
#         x = x.transpose(1, 2).reshape(B, N, -1)  # [B, N, reduced_C]
        
#         # Output projection
#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x


# class MLP(nn.Module):
#     def __init__(self, dim, hidden_dim, dropout=0.1):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(dim, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_dim, dim),
#             nn.Dropout(dropout)
#         )
        
#     def forward(self, x):
#         return self.net(x)


# class EfficientViTBlock(nn.Module):
#     """Lightweight ViT block using Gated Attention"""
#     def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.1, reduction_factor=4):
#         super().__init__()
#         self.norm1 = nn.LayerNorm(dim)
#         self.attn = GatedAttention(dim, num_heads=num_heads, dropout=dropout, reduction_factor=reduction_factor)
#         self.norm2 = nn.LayerNorm(dim)
        
#         # Reduced MLP dimension for efficiency
#         hidden_dim = int(dim * mlp_ratio / 2)  # Reduced by half for efficiency
#         self.mlp = MLP(dim, hidden_dim, dropout=dropout)
        
#     def forward(self, x):
#         x = x + self.attn(self.norm1(x))
#         x = x + self.mlp(self.norm2(x))
#         return x


# class EfficientTransformerEncoder(nn.Module):
#     def __init__(self, embed_dim, depth, num_heads, mlp_ratio=4.0, dropout=0.1, reduction_factor=4):
#         super().__init__()
#         self.layers = nn.ModuleList([
#             EfficientViTBlock(embed_dim, num_heads, mlp_ratio, dropout, reduction_factor)
#             for _ in range(depth)
#         ])
        
#     def forward(self, x):
#         for layer in self.layers:
#             x = layer(x)
#         return x


# class LightweightViTClassifier(nn.Module):
#     def __init__(
#         self,
#         in_channels=3,
#         num_classes=1000,
#         img_size=224,
#         patch_size=16,
#         embed_dim=384,  # Reduced from 768 for efficiency
#         depth=8,        # Total transformer depth
#         num_heads=6,    # Reduced number of heads
#         mlp_ratio=2.0,  # Reduced MLP ratio
#         dropout=0.1,
#         emb_dropout=0.1,
#         reduction_factor=4  # Parameter reduction factor
#     ):
#         super().__init__()
        
#         # Input dimensions
#         self.img_size = img_size
#         self.patch_size = patch_size
#         self.num_classes = num_classes
        
#         # Patch embedding
#         self.patch_embed = PatchEmbedding(in_channels, embed_dim, patch_size)
        
#         # Add position embeddings
#         num_patches = (img_size // patch_size) ** 2
#         self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
#         self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
#         self.dropout = nn.Dropout(emb_dropout)
        
#         # Efficient Transformer encoder
#         self.transformer = EfficientTransformerEncoder(
#             embed_dim=embed_dim,
#             depth=depth,
#             num_heads=num_heads,
#             mlp_ratio=mlp_ratio,
#             dropout=dropout,
#             reduction_factor=reduction_factor
#         )
        
#         # Classification head
#         self.norm = nn.LayerNorm(embed_dim)
        
#         # Efficient classifier head with bottleneck
#         hidden_dim = embed_dim // 2
#         self.head = nn.Sequential(
#             nn.Linear(embed_dim, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_dim, num_classes)
#         )
        
#         # Initialize weights
#         self._init_weights()
        
#     def _init_weights(self):
#         # Initialize patch embedding
#         nn.init.normal_(self.pos_embed, std=0.02)
#         nn.init.normal_(self.cls_token, std=0.02)
        
#     def forward(self, x):
#         # Initial patch embedding
#         x = self.patch_embed(x)
        
#         # Add class token
#         cls_token = repeat(self.cls_token, '1 1 d -> b 1 d', b=x.shape[0])
#         x = torch.cat([cls_token, x], dim=1)
        
#         # Add positional embedding
#         x = x + self.pos_embed
#         x = self.dropout(x)
        
#         # Apply transformer blocks
#         x = self.transformer(x)
        
#         # Use only the class token for classification
#         x = self.norm(x[:, 0])
        
#         # Classification head
#         x = self.head(x)
        
#         return x


# # Functions to get models with different configurations
# def get_lightweight_binary_classifier(img_size=224, in_channels=3):
#     """Returns a lightweight ViT model for binary classification"""
#     return LightweightViTClassifier(
#         in_channels=in_channels,
#         num_classes=1,  # 1 for binary classification
#         img_size=img_size,
#         patch_size=16,
#         embed_dim=384,  # Reduced dimension
#         depth=8,        # Reduced depth
#         num_heads=6,    # Reduced heads
#         mlp_ratio=2.0   # Reduced MLP ratio
#     )

# def get_lightweight_multiclass_classifier(num_classes, img_size=224, in_channels=3):
#     """Returns a lightweight ViT model for multiclass classification"""
#     return LightweightViTClassifier(
#         in_channels=in_channels,
#         num_classes=num_classes,
#         img_size=img_size,
#         patch_size=16,
#         embed_dim=384,
#         depth=8,
#         num_heads=6,
#         mlp_ratio=2.0
#     )


# # Example usage with model size comparison
# if __name__ == "__main__":
#     # For model size analysis
#     def count_parameters(model):
#         return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
#     # Create models
#     binary_model = get_lightweight_binary_classifier()
#     multiclass_model = get_lightweight_multiclass_classifier(num_classes=10)
    
#     # Count parameters
#     binary_params = count_parameters(binary_model)
#     multiclass_params = count_parameters(multiclass_model)
    
#     print(f"Lightweight binary classifier parameters: {binary_params:,}")
#     print(f"Lightweight multiclass classifier parameters: {multiclass_params:,}")
    
#     # Test with a sample input
#     input_tensor = torch.randn(2, 3, 224, 224)  # Batch size 2, 3 RGB channels, 224x224 image
    
#     # Forward pass
#     binary_output = binary_model(input_tensor)
#     multiclass_output = multiclass_model(input_tensor)
    
#     print(f"Binary classification output shape: {binary_output.shape}")  # Expected: [2, 1]
#     print(f"Multiclass classification output shape: {multiclass_output.shape}")  # Expected: [2, 10]
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torchvision.models as models
# from einops import rearrange, repeat
# from einops.layers.torch import Rearrange


# class PatchEmbedding(nn.Module):
#     def __init__(self, in_channels, embed_dim, patch_size):
#         super().__init__()
#         self.proj = nn.Sequential(
#             nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size),
#             Rearrange('b c h w -> b (h w) c')
#         )
        
#     def forward(self, x):
#         return self.proj(x)


# class GatedAttention(nn.Module):
#     """
#     Lightweight Gated Attention mechanism (GATT)
#     Reduces computation compared to standard Multi-Head Attention
#     """
#     def __init__(self, dim, num_heads=8, dropout=0.1, reduction_factor=4):
#         super().__init__()
#         self.num_heads = num_heads
#         self.head_dim = dim // num_heads
#         self.scale = self.head_dim ** -0.5
        
#         # Full dimension query
#         self.q = nn.Linear(dim, dim)
        
#         # Reduced dimension for key and value projections
#         self.reduced_dim = dim // reduction_factor
        
#         # For the attention operation to work, k must have the same size in the 
#         # last dimension as q after being split across heads
#         self.k = nn.Linear(dim, dim)  # Keep full dimension for k
#         self.v = nn.Linear(dim, self.reduced_dim)  # Reduced dimension for v
        
#         # Gating mechanism
#         self.gate = nn.Sequential(
#             nn.Linear(dim, self.reduced_dim),
#             nn.Sigmoid()
#         )
        
#         # Output projection
#         self.proj = nn.Linear(self.reduced_dim, dim)
#         self.proj_drop = nn.Dropout(dropout)
        
#     def forward(self, x):
#         B, N, C = x.shape
        
#         # Project queries, keys, and values
#         q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, H, N, D]
#         k = self.k(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, H, N, D]
#         v = self.v(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)  # [B, H, N, reduced_D]
        
#         # Compute attention scores
#         attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, N, N]
#         attn = attn.softmax(dim=-1)
        
#         # Apply gating mechanism
#         gate = self.gate(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)  # [B, H, N, reduced_D]
        
#         # Apply attention and gating
#         x = (attn @ v) * gate  # [B, H, N, reduced_D]
#         x = x.transpose(1, 2).reshape(B, N, -1)  # [B, N, reduced_C]
        
#         # Output projection
#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x


# class MLP(nn.Module):
#     def __init__(self, dim, hidden_dim, dropout=0.1):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(dim, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_dim, dim),
#             nn.Dropout(dropout)
#         )
        
#     def forward(self, x):
#         return self.net(x)


# class EfficientViTBlock(nn.Module):
#     """Lightweight ViT block using Gated Attention"""
#     def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.1, reduction_factor=4):
#         super().__init__()
#         self.norm1 = nn.LayerNorm(dim)
#         self.attn = GatedAttention(dim, num_heads=num_heads, dropout=dropout, reduction_factor=reduction_factor)
#         self.norm2 = nn.LayerNorm(dim)
        
#         # Reduced MLP dimension for efficiency
#         hidden_dim = int(dim * mlp_ratio / 2)  # Reduced by half for efficiency
#         self.mlp = MLP(dim, hidden_dim, dropout=dropout)
        
#     def forward(self, x):
#         x = x + self.attn(self.norm1(x))
#         x = x + self.mlp(self.norm2(x))
#         return x


# class EfficientTransformerEncoder(nn.Module):
#     def __init__(self, embed_dim, depth, num_heads, mlp_ratio=4.0, dropout=0.1, reduction_factor=4):
#         super().__init__()
#         self.layers = nn.ModuleList([
#             EfficientViTBlock(embed_dim, num_heads, mlp_ratio, dropout, reduction_factor)
#             for _ in range(depth)
#         ])
        
#     def forward(self, x):
#         for layer in self.layers:
#             x = layer(x)
#         return x


# class ViTFeatureExtractor(nn.Module):
#     """Extracts features from a pretrained ViT model"""
#     def __init__(self, model_name='vit_b_16', pretrained=True):
#         super().__init__()
#         # Load pretrained ViT model
#         self.vit = getattr(models, model_name)(pretrained=pretrained)
        
#         # Remove the classification head
#         self.vit.heads = nn.Identity()
        
#         # Get the embedding dimension
#         self.embed_dim = self.vit.hidden_dim
        
#         # Freeze the weights to use as a feature extractor
#         for param in self.vit.parameters():
#             param.requires_grad = False
            
#     def forward(self, x):
#         # Extract features from the ViT model
#         # Output shape: [batch_size, embed_dim]
#         features = self.vit(x)
#         return features


# class HybridLightweightViTClassifier(nn.Module):
#     def __init__(
#         self,
#         num_classes=1000,
#         img_size=224,
#         embed_dim=384,  # Dimension for lightweight transformer
#         pretrained_model='vit_b_16',
#         depth=4,        # Reduced depth since we're using pretrained features
#         num_heads=6,
#         mlp_ratio=2.0,
#         dropout=0.1,
#         emb_dropout=0.1,
#         reduction_factor=4
#     ):
#         super().__init__()
        
#         # Input dimensions
#         self.img_size = img_size
#         self.num_classes = num_classes
        
#         # Pretrained ViT feature extractor
#         self.feature_extractor = ViTFeatureExtractor(model_name=pretrained_model)
#         pretrained_embed_dim = self.feature_extractor.embed_dim
        
#         # Projection from pretrained embedding to our model's embedding dimension
#         self.projection = nn.Linear(pretrained_embed_dim, embed_dim)
        
#         # Positional embedding for sequence
#         self.pos_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
#         self.dropout = nn.Dropout(emb_dropout)
        
#         # Efficient Transformer encoder (reduced depth since we're using pretrained features)
#         self.transformer = EfficientTransformerEncoder(
#             embed_dim=embed_dim,
#             depth=depth,
#             num_heads=num_heads,
#             mlp_ratio=mlp_ratio,
#             dropout=dropout,
#             reduction_factor=reduction_factor
#         )
        
#         # Classification head
#         self.norm = nn.LayerNorm(embed_dim)
        
#         # Efficient classifier head with bottleneck
#         hidden_dim = embed_dim // 2
#         self.head = nn.Sequential(
#             nn.Linear(embed_dim, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_dim, num_classes)
#         )
        
#         # Initialize weights
#         self._init_weights()
        
#     def _init_weights(self):
#         nn.init.normal_(self.pos_embed, std=0.02)
        
#     def forward(self, x):
#         # Extract features from pretrained ViT
#         features = self.feature_extractor(x)
        
#         # Project to our embedding dimension
#         features = self.projection(features)
        
#         # Reshape to [B, 1, D] for transformer
#         features = features.unsqueeze(1)
        
#         # Add positional embedding
#         features = features + self.pos_embed
#         features = self.dropout(features)
        
#         # Apply lightweight transformer blocks
#         features = self.transformer(features)
        
#         # Normalize and classify
#         features = self.norm(features[:, 0])
#         output = self.head(features)
        
#         return output


# class LightweightViTClassifier(nn.Module):
#     def __init__(
#         self,
#         in_channels=3,
#         num_classes=1000,
#         img_size=224,
#         patch_size=16,
#         embed_dim=384,  # Reduced from 768 for efficiency
#         depth=8,        # Total transformer depth
#         num_heads=6,    # Reduced number of heads
#         mlp_ratio=2.0,  # Reduced MLP ratio
#         dropout=0.1,
#         emb_dropout=0.1,
#         reduction_factor=4  # Parameter reduction factor
#     ):
#         super().__init__()
        
#         # Input dimensions
#         self.img_size = img_size
#         self.patch_size = patch_size
#         self.num_classes = num_classes
        
#         # Patch embedding
#         self.patch_embed = PatchEmbedding(in_channels, embed_dim, patch_size)
        
#         # Add position embeddings
#         num_patches = (img_size // patch_size) ** 2
#         self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
#         self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
#         self.dropout = nn.Dropout(emb_dropout)
        
#         # Efficient Transformer encoder
#         self.transformer = EfficientTransformerEncoder(
#             embed_dim=embed_dim,
#             depth=depth,
#             num_heads=num_heads,
#             mlp_ratio=mlp_ratio,
#             dropout=dropout,
#             reduction_factor=reduction_factor
#         )
        
#         # Classification head
#         self.norm = nn.LayerNorm(embed_dim)
        
#         # Efficient classifier head with bottleneck
#         hidden_dim = embed_dim // 2
#         self.head = nn.Sequential(
#             nn.Linear(embed_dim, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_dim, num_classes)
#         )
        
#         # Initialize weights
#         self._init_weights()
        
#     def _init_weights(self):
#         # Initialize patch embedding
#         nn.init.normal_(self.pos_embed, std=0.02)
#         nn.init.normal_(self.cls_token, std=0.02)
        
#     def forward(self, x):
#         # Initial patch embedding
#         x = self.patch_embed(x)
        
#         # Add class token
#         cls_token = repeat(self.cls_token, '1 1 d -> b 1 d', b=x.shape[0])
#         x = torch.cat([cls_token, x], dim=1)
        
#         # Add positional embedding
#         x = x + self.pos_embed
#         x = self.dropout(x)
        
#         # Apply transformer blocks
#         x = self.transformer(x)
        
#         # Use only the class token for classification
#         x = self.norm(x[:, 0])
        
#         # Classification head
#         x = self.head(x)
        
#         return x


# # Functions to get models with different configurations

# def get_hybrid_binary_classifier(img_size=224, pretrained_model='vit_b_16'):
#     """Returns a hybrid ViT model for binary classification using pretrained features"""
#     return HybridLightweightViTClassifier(
#         num_classes=1,  # 1 for binary classification
#         img_size=img_size,
#         pretrained_model=pretrained_model,
#         embed_dim=384,
#         depth=4,
#         num_heads=6,
#         mlp_ratio=2.0
#     )

# def get_hybrid_multiclass_classifier(num_classes, img_size=224, pretrained_model='vit_b_16'):
#     """Returns a hybrid ViT model for multiclass classification using pretrained features"""
#     return HybridLightweightViTClassifier(
#         num_classes=num_classes,
#         img_size=img_size,
#         pretrained_model=pretrained_model,
#         embed_dim=384,
#         depth=4,
#         num_heads=6,
#         mlp_ratio=2.0
#     )

# def get_lightweight_binary_classifier(img_size=224, in_channels=3):
#     """Returns a lightweight ViT model for binary classification"""
#     return LightweightViTClassifier(
#         in_channels=in_channels,
#         num_classes=1,  # 1 for binary classification
#         img_size=img_size,
#         patch_size=16,
#         embed_dim=384,  # Reduced dimension
#         depth=8,        # Reduced depth
#         num_heads=6,    # Reduced heads
#         mlp_ratio=2.0   # Reduced MLP ratio
#     )

# def get_lightweight_multiclass_classifier(num_classes, img_size=224, in_channels=3):
#     """Returns a lightweight ViT model for multiclass classification"""
#     return LightweightViTClassifier(
#         in_channels=in_channels,
#         num_classes=num_classes,
#         img_size=img_size,
#         patch_size=16,
#         embed_dim=384,
#         depth=8,
#         num_heads=6,
#         mlp_ratio=2.0
#     )


# # Example usage with model size comparison
# if __name__ == "__main__":
#     # For model size analysis
#     def count_parameters(model):
#         return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
#     # Create models
#     lightweight_model = get_lightweight_binary_classifier()
#     hybrid_model = get_hybrid_binary_classifier()
    
#     # Count parameters
#     lightweight_params = count_parameters(lightweight_model)
#     hybrid_params = count_parameters(hybrid_model)
    
#     print(f"Lightweight model parameters: {lightweight_params:,}")
#     print(f"Hybrid model with pretrained features parameters: {hybrid_params:,}")
    
#     # Test with a sample input
#     input_tensor = torch.randn(2, 3, 224, 224)  # Batch size 2, 3 RGB channels, 224x224 image
    
#     # Forward pass
#     lightweight_output = lightweight_model(input_tensor)
#     hybrid_output = hybrid_model(input_tensor)
    
#     print(f"Lightweight model output shape: {lightweight_output.shape}")  # Expected: [2, 1]
#     print(f"Hybrid model output shape: {hybrid_output.shape}")  # Expected: [2, 1]
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, patch_size):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size),
            Rearrange('b c h w -> b (h w) c')
        )
        
    def forward(self, x):
        return self.proj(x)


class GatedAttention(nn.Module):
    """
    Lightweight Gated Attention mechanism (GATT)
    Reduces computation compared to standard Multi-Head Attention
    """
    def __init__(self, dim, num_heads=8, dropout=0.1, reduction_factor=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Full dimension query
        self.q = nn.Linear(dim, dim)
        
        # Reduced dimension for key and value projections
        self.reduced_dim = dim // reduction_factor
        
        # For the attention operation to work, k must have the same size in the 
        # last dimension as q after being split across heads
        self.k = nn.Linear(dim, dim)  # Keep full dimension for k
        self.v = nn.Linear(dim, self.reduced_dim)  # Reduced dimension for v
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(dim, self.reduced_dim),
            nn.Sigmoid()
        )
        
        # Output projection
        self.proj = nn.Linear(self.reduced_dim, dim)
        self.proj_drop = nn.Dropout(dropout)
        
    def forward(self, x):
        B, N, C = x.shape
        
        # Project queries, keys, and values
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, H, N, D]
        k = self.k(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, H, N, D]
        v = self.v(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)  # [B, H, N, reduced_D]
        
        # Compute attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, N, N]
        attn = attn.softmax(dim=-1)
        
        # Apply gating mechanism
        gate = self.gate(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)  # [B, H, N, reduced_D]
        
        # Apply attention and gating
        x = (attn @ v) * gate  # [B, H, N, reduced_D]
        x = x.transpose(1, 2).reshape(B, N, -1)  # [B, N, reduced_C]
        
        # Output projection
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        return self.net(x)


class EfficientViTBlock(nn.Module):
    """Lightweight ViT block using Gated Attention"""
    def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.1, reduction_factor=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = GatedAttention(dim, num_heads=num_heads, dropout=dropout, reduction_factor=reduction_factor)
        self.norm2 = nn.LayerNorm(dim)
        
        # Reduced MLP dimension for efficiency
        hidden_dim = int(dim * mlp_ratio / 2)  # Reduced by half for efficiency
        self.mlp = MLP(dim, hidden_dim, dropout=dropout)
        
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class EfficientTransformerEncoder(nn.Module):
    def __init__(self, embed_dim, depth, num_heads, mlp_ratio=4.0, dropout=0.1, reduction_factor=4):
        super().__init__()
        self.layers = nn.ModuleList([
            EfficientViTBlock(embed_dim, num_heads, mlp_ratio, dropout, reduction_factor)
            for _ in range(depth)
        ])
        
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ViTFeatureExtractor(nn.Module):
    """Extract token-level features from a pretrained ViT model"""
    def __init__(self, model_name='vit_b_16', pretrained=True):
        super().__init__()
        # Load pretrained ViT model
        self.vit = getattr(models, model_name)(pretrained=pretrained)
        
        # Save original embedding dimension
        self.embed_dim = self.vit.hidden_dim
        
        # By default, ViT models output the class token after the encoder
        # We need to modify to get all patch tokens as well
        
        # Save the encoder layers to access all token embeddings
        self.patch_embed = self.vit.conv_proj
        self.class_token = self.vit.class_token
        self.encoder = self.vit.encoder
        
        # Remove the head to avoid using it
        self.vit.heads = nn.Identity()
        
        # Freeze the ViT parameters
        for param in self.vit.parameters():
            param.requires_grad = False
            
    def forward(self, x):
        # Extract patch embeddings
        batch_size = x.shape[0]
        x = self.patch_embed(x)
        
        # Reshape to sequence format
        x = x.flatten(2).transpose(1, 2)
        
        # Add class token
        class_tokens = self.class_token.expand(batch_size, -1, -1)
        x = torch.cat((class_tokens, x), dim=1)
        
        # Add position embeddings and pass through encoder
        x = self.vit.encoder(x)
        
        # Return all token features (including class token at position 0)
        return x


class ViTFeatureClassifier(nn.Module):
    def __init__(
        self,
        num_classes=1000,
        img_size=224,
        embed_dim=384,  # Dimension for lightweight transformer
        pretrained_model='vit_b_16',
        depth=8,
        num_heads=6,
        mlp_ratio=2.0,
        dropout=0.1,
        emb_dropout=0.1,
        reduction_factor=4
    ):
        super().__init__()
        
        # Input dimensions
        self.img_size = img_size
        self.num_classes = num_classes
        
        # Pretrained ViT feature extractor
        self.feature_extractor = ViTFeatureExtractor(model_name=pretrained_model)
        pretrained_embed_dim = self.feature_extractor.embed_dim
        
        # Adapter to convert pretrained embedding dimension to our model's dimension
        self.adapter = nn.Linear(pretrained_embed_dim, embed_dim)
        
        # Position embeddings (for fine-tuning)
        num_patches = (img_size // 16) ** 2 + 1  # +1 for class token, assuming patch size 16 for ViT
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.dropout = nn.Dropout(emb_dropout)
        
        # Lightweight Transformer Encoder (using your efficient architecture)
        self.transformer = EfficientTransformerEncoder(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            reduction_factor=reduction_factor
        )
        
        # Classification head
        self.norm = nn.LayerNorm(embed_dim)
        
        # Classifier with bottleneck (as in your design)
        hidden_dim = embed_dim // 2
        self.head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        nn.init.normal_(self.pos_embed, std=0.02)
        
    def forward(self, x):
        # Get all token features from pretrained ViT
        features = self.feature_extractor(x)
        
        # Convert feature dimension to our model's dimension
        features = self.adapter(features)
        
        # Optional: add positional embedding for fine-tuning
        features = features + self.pos_embed[:, :features.size(1)]
        features = self.dropout(features)
        
        # Process with our lightweight transformer
        features = self.transformer(features)
        
        # Use class token for classification (as in original ViT)
        class_token = features[:, 0]
        class_token = self.norm(class_token)
        
        # Final classification
        output = self.head(class_token)
        
        return output


# Functions to get models with different configurations
def get_vit_feature_binary_classifier(img_size=224, pretrained_model='vit_b_16'):
    """Returns a classifier using pretrained ViT features for binary classification"""
    return ViTFeatureClassifier(
        num_classes=1,  # 1 for binary classification
        img_size=img_size,
        pretrained_model=pretrained_model,
        embed_dim=384,
        depth=8,
        num_heads=6,
        mlp_ratio=2.0
    )

def get_vit_feature_multiclass_classifier(num_classes, img_size=224, pretrained_model='vit_b_16'):
    """Returns a classifier using pretrained ViT features for multiclass classification"""
    return ViTFeatureClassifier(
        num_classes=num_classes,
        img_size=img_size,
        pretrained_model=pretrained_model,
        embed_dim=384,
        depth=8,
        num_heads=6,
        mlp_ratio=2.0
    )


# Example usage
if __name__ == "__main__":
    # For model size analysis
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Create models
    binary_model = get_vit_feature_binary_classifier()
    multiclass_model = get_vit_feature_multiclass_classifier(num_classes=10)
    
    # Count parameters (excluding frozen pretrained ViT parameters)
    binary_params = count_parameters(binary_model)
    multiclass_params = count_parameters(multiclass_model)
    
    print(f"Binary classifier parameters (trainable only): {binary_params:,}")
    print(f"Multiclass classifier parameters (trainable only): {multiclass_params:,}")
    
    # Test with a sample input
    input_tensor = torch.randn(2, 3, 224, 224)  # Batch size 2, 3 RGB channels, 224x224 image
    
    # Forward pass
    binary_output = binary_model(input_tensor)
    multiclass_output = multiclass_model(input_tensor)
    
    print(f"Binary classification output shape: {binary_output.shape}")  # Expected: [2, 1]
    print(f"Multiclass classification output shape: {multiclass_output.shape}")  # Expected: [2, 10]