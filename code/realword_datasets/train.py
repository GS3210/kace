import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import time
import datetime
from collections import deque, defaultdict
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.csgraph import laplacian as csgraph_laplacian
from scipy.stats import ttest_ind
from sklearn.datasets import load_iris, load_wine, load_breast_cancer,make_circles, make_blobs, make_moons, make_classification
from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder
from sklearn.neighbors import kneighbors_graph, NearestNeighbors
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.metrics import (
    adjusted_rand_score,
    adjusted_mutual_info_score
)
from sklearn.cluster import KMeans
from sklearn.decomposition import KernelPCA
from sklearn.impute import SimpleImputer
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.distributions import Categorical
from torch.nn.functional import embedding_bag
from ucimlrepo import fetch_ucirepo
# 0. 设置 GPU / CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_data(X_tensor, batch_size):
    sample_size = X_tensor.shape[0]
    idx = torch.randperm(sample_size, device=X_tensor.device)[:batch_size]
    return X_tensor[idx, :]

class Actor(nn.Module):
    def __init__(self, input_dim,action_dim, units):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, units)
        self.fc2 = nn.Linear(units, units)
        self.fc3 = nn.Linear(units, action_dim)
    def forward(self, obs):
        obs = obs.to(next(self.parameters()).device).float()
        y = F.relu(self.fc1(obs))
        y = F.relu(self.fc2(y))
        logits = self.fc3(y)
        m = Categorical(logits=logits)
        action = m.sample()
        log_p = m.log_prob(action)
        return action, log_p, logits

def compute_reward(x, K, beta,cuhao, actions):
    mu_hat = []
    n = len(x)
    #sw
    s_w = 0
    for k in cuhao:
        mu = x[actions == k].mean(dim=0)
        mu_hat.append(mu)
        x_k = x[actions == k]
        diff_k = x_k - mu
        s_wk = torch.sqrt(torch.sum(diff_k ** 2, dim=1)).sum()
        s_w += s_wk * x_k.shape[0] / n
    mu_hat = torch.stack(mu_hat, dim=0)
    # sb
    dist_mat = torch.cdist(mu_hat, mu_hat, p=2)
    s_b = torch.triu(dist_mat, diagonal=1).sum()
    reward = (s_b - s_w)/K - (K ** 2)/(1+beta*(K**2))
    rewards = reward.repeat(actions.shape[0])
    return rewards

def train(seed, X, K, beta,input_units, units, lr_actor, batch_size, max_steps):
    set_seed(seed)
    X_np = np.asarray(X, dtype=np.float32)
    X_tensor = torch.tensor(X_np, dtype=torch.float32, device=device)
    actor = Actor(input_dim=input_units,action_dim=K,units=units).to(device)
    actor_optimizer = optim.Adam(actor.parameters(), lr=lr_actor)
    r_list = []
    r_baseline = torch.tensor(0.0, dtype=torch.float32, device=device)
    kkk_list = []
    for step in range(max_steps):
        x_train = get_data(X_tensor, batch_size=batch_size)
        actions, log_probs, _ = actor(x_train)
        actions1 = actions.detach().cpu().numpy()
        kkk = len(np.unique(actions1))
        cuhao = np.unique(actions1)
        kkk_list.append(kkk)
        rewards = compute_reward(x=x_train, K=kkk, beta=beta, cuhao=cuhao, actions=actions)
        mean_reward = rewards.mean()
        r_list.append(mean_reward.detach().cpu().item())
        r_baseline = 0.95 * r_baseline + 0.05 * mean_reward.detach()
        loss = -((rewards.detach() - r_baseline.detach()) * log_probs).mean()
        actor_optimizer.zero_grad()
        loss.backward()
        actor_optimizer.step()
    return kkk_list, r_list, actor

def spectral_embeddings(X, n_neighbors, mode, N):
    A = kneighbors_graph(X, n_neighbors=n_neighbors, mode=mode, include_self=True)
    W = np.maximum(A.toarray(), A.toarray().T)
    L = np.diag(W.sum(1)) - W
    e, evecs = np.linalg.eigh(L)
    idx = np.argsort(e)
    e, evecs = e[idx], evecs[:, idx]
    vals = e[:N]      # 只取前 N 个
    tol = 1e-6
    m = int(np.sum(vals < tol))
    ratios = vals[m+1:] / vals[m:-1]
    j = int(np.argmax(ratios))
    i = m + j
    k = i + 1
    d = k
    chosen = list(range(0, d))
    embedings = evecs[:, chosen]
    return embedings, d

def metrics(label, y_pred):
    ari = adjusted_rand_score(label, y_pred)
    ami = adjusted_mutual_info_score(label, y_pred)
    return ari, ami

def run_one_seed(X_embed, label, seed, k, beta, d, step):
    set_seed(seed)
    kkk_list,reward_list,actor = train(
        seed=seed,
        X=X_embed,
        K=k,
        beta=beta,
        input_units=X_embed.shape[1],
        units=256,
        lr_actor=5e-4,
        batch_size=32*d, #[32*d,256]
        max_steps=step
    )
    actor.eval()
    X_tensor = torch.tensor(X_embed, dtype=torch.float32, device=device)
    with torch.no_grad():
        _, _, logits = actor(X_tensor)
        pred = logits.argmax(dim=1).detach().cpu().numpy()
    ari, ami = metrics(label, pred)
    return kkk_list,reward_list,ari, ami

scaler = StandardScaler()

#1 iris
# iris = load_iris()
# X = iris.data
# label = iris.target
##X=scaler.fit_transform(X)

#2 Malware
mal = pd.read_csv("uci_malware_detection.csv")
mal_0 = mal[mal["label"] == "non-malicious"]
mal_1 = mal[mal["label"] == "malicious"]
dat = pd.concat([mal_0, mal_1], axis=0)
X = dat.iloc[:, 1:].values.astype(np.float32)
X=scaler.fit_transform(X)
label = dat.iloc[:, 0].replace({"malicious": 1,"non-malicious": 0}).values.astype(int)

#3 wine
# wine = load_wine()
# label = wine.target
# X = wine.data
# X=scaler.fit_transform(X)

#4 cancer
# cancer = load_breast_cancer()
# label = cancer.target
# X = cancer.data
# X=scaler.fit_transform(X)

#5 ukm
# data = pd.read_csv("ukm.csv", header=0)
# y = data.iloc[:, 0].astype(str).str.strip()
# label = LabelEncoder().fit_transform(y)
# X = data.iloc[:, 1:].to_numpy(dtype=np.float32)
##X=scaler.fit_transform(X)

#6 landsat
# data = fetch_ucirepo(id=146)#Landsat
# X = data.data.features.to_numpy(dtype=np.float32)
# scaler = StandardScaler()
# X = scaler.fit_transform(X)
# label_raw = data.data.targets.values.ravel()
# le = LabelEncoder()
# label = le.fit_transform(label_raw)

#7 spambase
# data = fetch_ucirepo(id=94)#Spambase
# X = data.data.features.to_numpy(dtype=np.float32)
## X=scaler.fit_transform(X)
# label_raw = data.data.targets.values.ravel()
# le = LabelEncoder()
# label = le.fit_transform(label_raw)

#8 RNA
# X = pd.read_csv("data.txt", sep=",", header=0)
# X = X.iloc[:, 1:].to_numpy()
## X=scaler.fit_transform(X)
# label = pd.read_csv("labels.txt", sep=",", header=0)
# label = label.iloc[:, 1:]
# enc = OrdinalEncoder()
# label = enc.fit_transform(label.to_numpy()).ravel().astype('int32')

#9 Ecoli
# scaler = StandardScaler()
# data = fetch_ucirepo(id=39)#ecoli
# X = data.data.features.to_numpy(dtype=np.float32)
# X=scaler.fit_transform(X)
# label_raw = data.data.targets.values.ravel()
# le = LabelEncoder()
# label = le.fit_transform(label_raw)

#------spectral embedding.  default settings-----
n_neighbors = 20 # default
mode = 'connectivity'  # distance, connectivity
N=11 #default
X_emb,d = spectral_embeddings(X, n_neighbors, mode, N)
X_embed = scaler.fit_transform(X_emb)

K_hat=[]
alpha = 0.01
U=2 # 2,6,10,14
beta =0.005  # 0,0.005,0.01,0.05
U_max=15
for seed in range(10,20): # range(10)  range(10,20)
    reward_near = deque(maxlen=2)
    k_hat_near = deque(maxlen=2)
    K_near=deque(maxlen=2)
    ii = 0
    m=0
    print("="*20,f"seed:{seed}","="*20)
    while True:
        if U+ii==U_max+1:
            K_hat.append(U_max)
            break
        step=2000+ (U+ii-2)*500
        m+=1
        kkk_list,reward_list,ari,ami= run_one_seed(X_embed=X_embed, label=label, seed=seed, k=U+ii, beta=beta, d=d, step=step)
        values, counts = np.unique(kkk_list, return_counts=True)

        reward_dict = defaultdict(list)
        for k, reward in zip(kkk_list, reward_list):
            reward_dict[k].append(reward)
        for k in reward_dict:
            rewards = sorted(reward_dict[k])
            st1 = len(rewards)*4 // 10 #0//10   4//10
            st2 = len(rewards)*9 // 10 #10//10  9//10
            reward_dict[k] = rewards[st1:st2]
        best_k = max(reward_dict,key=lambda k: np.mean(reward_dict[k]))
        best_rewards = reward_dict[best_k]

        reward_near.append(best_rewards)
        k_hat_near.append(best_k)
        K_near.append(U+ii)
        print(f"{ari:.4f}",f"{ami:.4f}")

        if m==1:
            if best_k < U+ii:
                K_hat.append(best_k)
                break
            elif best_k == U+ii:
                ii+=1
        if m>=2 and k_hat_near[0]==K_near[0]:
            R0=reward_near[0]
            R1=reward_near[1]
            result = ttest_ind(R0,R1,equal_var=False,alternative="greater")
            if result.pvalue <= alpha:
                K_hat.append(K_near[0])
                break
            else:
                if k_hat_near[1] < K_near[1]:
                    K_hat.append(k_hat_near[1])
                    break
                else:
                    ii+=1
    print(K_hat[-1])


# Predict sample labels using the current model or a model trained with U_1=K*(just run again).