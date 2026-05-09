"""
Sample from a trained model
"""


# SETUP | LIBRARIES -----------------
import os
import pickle
from contextlib import nullcontext
import torch
import tiktoken
from model import GPTConfig, GPT

# ---- Task 1 | Core | Bar Chart - Probabilities - Top 10 tokens 
import matplotlib.pyplot as plt
import numpy as np
import torch


# SETUP | GLOBAL VARIABLES -------------------------------------------------------------------------------------------------------------
init_from = 'gpt2' # either 'resume' (from an out_dir) or a gpt2 variant (e.g. 'gpt2-xl')
out_dir = 'out' # ignored if init_from is not 'resume'
start = "\n" # or "<|endoftext|>" or etc. Can also specify a file, use as: "FILE:prompt.txt"
num_samples = 10 # number of samples to draw
max_new_tokens = 500 # number of tokens generated in each sample
temperature = 0.8 # 1.0 = no change, < 1.0 = less random, > 1.0 = more random, in predictions
top_k = 200 # retain only the top_k most likely tokens, clamp others to have 0 probability
seed = 1337
device = 'cpu' # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1', etc.
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32' or 'bfloat16' or 'float16'
compile = False # use PyTorch 2.0 to compile the model to be faster
exec(open('configurator.py').read()) # overrides from command line or config file
#----------------------------------------------------------------------------------------------------------------------------------------

# SEEDS + TensorFLoat Optimizations + Device & Mixed Precision Context ---------------------------------------
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = 'cuda' if 'cuda' in device else 'cpu' # for later use in torch.autocast
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
# ------------------------------------------------------------------------------------------------------------

# MODEL | RESTORATION & INITALIZATION LAYER -----------------------
if init_from == 'resume':
    # init from a model saved in a specific directory
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
elif init_from.startswith('gpt2'):
    # init from a given GPT-2 model
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))

model.eval()
model.to(device)
if compile:
    model = torch.compile(model) # requires PyTorch 2.0 (optional)

# Identify -> Meta pickle in case it is available in the dataset folder
load_meta = False
if init_from == 'resume' and 'config' in checkpoint and 'dataset' in checkpoint['config']: # older checkpoints might not have these...
    meta_path = os.path.join('data', checkpoint['config']['dataset'], 'meta.pkl')
    load_meta = os.path.exists(meta_path)
if load_meta:
    print(f"Loading meta from {meta_path}...")
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    # TODO want to make this more general to arbitrary encoder/decoder schemes
    stoi, itos = meta['stoi'], meta['itos']
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])
else:
    # Assumption -> gpt-2 encodings by default
    print("No meta.pkl found, assuming GPT-2 encodings...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)

# Encode -> Beginning of the prompt
if start.startswith('FILE:'):
    with open(start[5:], 'r', encoding='utf-8') as f:
        start = f.read()
start_ids = encode(start)
x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

# Run -> Generation
with torch.no_grad():
    with ctx:
        for k in range(num_samples):
            y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
            print(decode(y[0].tolist()))
            print('---------------')


# COMPUTE PROBABILITIES | Bar Chart | Results | AI Tool Assited: ChatGPT  --------------------------------------------------------------------
# Model Inference 
with torch.no_grad():
    logits, _ = model(x)

last_logits = logits[:, -1, :]

probs = torch.softmax(last_logits, dim=-1).squeeze()

next_token_id = torch.argmax(probs).item()


# VISUALIZATION | Bar Chart | Results | AI Tool Assited: ChatGPT  --------------------------------------------------------------------
def show_top_token_probs(probs, tokenizer, curr_token_id=None, top_k=10):

    # Obtain top-k tokens
    top_probs, top_ids = torch.topk(probs, top_k)

    # Decode tokens
    tokens = [
        tokenizer.decode([int(token_id)]).replace("\n", "\\n")
        for token_id in top_ids.tolist()
    ]

    # Convert probabilities to Python list
    probs_list = top_probs.tolist()

    # Bar colors
    colors = ["skyblue"] * top_k

    # Highlight selected token
    if curr_token_id in top_ids.tolist():
        idx = top_ids.tolist().index(curr_token_id)
        colors[idx] = "orange"

    # Plot
    plt.figure(figsize=(12, 9))
    plt.bar(tokens, probs_list, color=colors)

    plt.xlabel("Tokens")
    plt.ylabel("Probability")
    plt.title("Top Token Probabilities")

    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig("token_probs.png")

    print("Saved graph as token_probs.png")

    plt.show(block=True())

# CALL VISUALIZATION | Bar Chart | Results | AI Tool Assited: ChatGPT  --------------------------------------------------------------------
show_top_token_probs(
    probs=probs,
    tokenizer=enc,
    curr_token_id=next_token_id,
    top_k=10
)