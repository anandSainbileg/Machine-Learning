# ii) a) 
import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 64
block_size = 256
max_iters = 1000
eval_interval = 100
learning_rate = 3e-4
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
eval_iters = 200
n_embd = 110
n_head = 6
n_layer = 6
dropout = 0.2


# Set random seed for reproducibility
torch.manual_seed(1337)

# Function to load and analyze datasets
def load_and_analyze_dataset(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    dataset_length = len(text)
    print(f"Analyzing dataset: {filepath}")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Dataset length: {dataset_length} characters\n")
    return text, chars, vocab_size

train_text, train_chars, train_vocab_size = load_and_analyze_dataset('input_childSpeech_trainingSet.txt')
test_text_child, test_chars_child, test_vocab_size_child = load_and_analyze_dataset('input_childSpeech_testSet.txt')
test_text_shakespeare, test_chars_shakespeare, test_vocab_size_shakespeare = load_and_analyze_dataset('input_shakespeare.txt')

# Use the training dataset for the model
text = train_text
chars = train_chars
vocab_size = train_vocab_size

stoi = {ch: i for i, ch in enumerate(chars)}
stoi['<unk>'] = len(stoi)  
itos = {i: ch for ch, i in stoi.items()}  

encode = lambda s: [stoi[c] if c in stoi else stoi['<unk>'] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data)) 
train_data = data[:n]
val_data = data[n:]

# Data loading function
def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# GPT Model Components
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

model = GPTLanguageModel().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# Training loop
for iter in range(max_iters):
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"Step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Function to evaluate test loss
# @torch.no_grad()
# def evaluate_test_loss(test_data):
#     test_batches = torch.split(test_data, block_size)
#     total_loss = 0
#     for batch in test_batches[:-1]:  # Exclude incomplete last batch
#         xb, yb = batch[:-1].to(device), batch[1:].to(device)
#         _, loss = model(xb, yb)
#         total_loss += loss.item()
#     return total_loss / len(test_batches)
@torch.no_grad()
def evaluate_test_loss(test_data):
    model.eval()
    total_loss = 0
    count = 0
    
    for i in range(0, len(test_data) - block_size, block_size):
        xb = test_data[i:i + block_size].unsqueeze(0).to(device) 
        yb = test_data[i + 1:i + block_size + 1].unsqueeze(0).to(device)
        
        logits, loss = model(xb, yb)
        total_loss += loss.item()
        count += 1
    
    return total_loss / count if count > 0 else float('inf')


test_child_data = torch.tensor(encode(test_text_child), dtype=torch.long)
test_shakespeare_data = torch.tensor(encode(test_text_shakespeare), dtype=torch.long)

child_test_loss = evaluate_test_loss(test_child_data)
shakespeare_test_loss = evaluate_test_loss(test_shakespeare_data)

print(f"Child Speech Test Loss: {child_test_loss:.4f}")
print(f"Shakespeare Test Loss: {shakespeare_test_loss:.4f}")
