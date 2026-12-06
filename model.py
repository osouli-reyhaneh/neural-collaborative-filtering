import torch
import torch.nn as nn

class NeuMF(nn.Module):
    def __init__(self, num_users, num_items, latent_dim_mf=32, latent_dim_mlp=32, mlp_layers=[64, 32, 16], dropout=0.2):
        super(NeuMF, self).__init__()
        
        # 1. بخش GMF (Generalized Matrix Factorization)
        self.embedding_user_mf = nn.Embedding(num_users, latent_dim_mf)
        self.embedding_item_mf = nn.Embedding(num_items, latent_dim_mf)
        
        # 2. بخش MLP (Multi-Layer Perceptron)
        self.embedding_user_mlp = nn.Embedding(num_users, latent_dim_mlp)
        self.embedding_item_mlp = nn.Embedding(num_items, latent_dim_mlp)
        
        # ساخت لایه‌های پنهان MLP
        mlp_modules = []
        input_size = latent_dim_mlp * 2
        for layer_size in mlp_layers:
            mlp_modules.append(nn.Linear(input_size, layer_size))
            mlp_modules.append(nn.ReLU())
            mlp_modules.append(nn.Dropout(p=dropout))
            input_size = layer_size
        self.mlp_layers = nn.Sequential(*mlp_modules)
        
        # لایه نهایی خروجی (ترکیب GMF و MLP)
        final_input_size = latent_dim_mf + mlp_layers[-1]
        self.affine_output = nn.Linear(final_input_size, 1)
        self.logistic = nn.Sigmoid()

    def forward(self, user_indices, item_indices):
        # محاسبات GMF (ضرب نقطه ای بردارها)
        user_embedding_mf = self.embedding_user_mf(user_indices)
        item_embedding_mf = self.embedding_item_mf(item_indices)
        mf_vector = torch.mul(user_embedding_mf, item_embedding_mf)
        
        # محاسبات MLP (اتصال بردارها و عبور از لایه‌ها)
        user_embedding_mlp = self.embedding_user_mlp(user_indices)
        item_embedding_mlp = self.embedding_item_mlp(item_indices)
        mlp_vector = torch.cat([user_embedding_mlp, item_embedding_mlp], dim=-1)
        mlp_vector = self.mlp_layers(mlp_vector)
        
        # ترکیب دو بخش و پیش‌بینی احتمال تعامل
        vector = torch.cat([mf_vector, mlp_vector], dim=-1)
        logits = self.affine_output(vector)
        rating = self.logistic(logits)
        return rating.squeeze()
