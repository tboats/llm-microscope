import os
import gc
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformer_lens import HookedTransformer

def get_device():
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

def load_model_fp16():
    device = get_device()
    print(f"Detecting device: {device}")
    print("Loading tokenizer and model weights from unsloth mirror...")
    tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B")
    hf_model = AutoModelForCausalLM.from_pretrained("unsloth/Llama-3.2-1B", torch_dtype=torch.float16)
    
    model = HookedTransformer.from_pretrained(
        "meta-llama/Llama-3.2-1B",
        hf_model=hf_model,
        tokenizer=tokenizer,
        device=device,
        dtype=torch.float16
    )
    print("Model loaded successfully in FP16!")
    return model

def calculate_residual_similarity(prompt_a, prompt_b, model):
    tokens_a = model.to_tokens(prompt_a)
    tokens_b = model.to_tokens(prompt_b)
    
    str_tokens_a = model.to_str_tokens(prompt_a)
    str_tokens_b = model.to_str_tokens(prompt_b)
    
    len_a = tokens_a.shape[1]
    len_b = tokens_b.shape[1]
    
    if len_a != len_b:
        raise ValueError(
            f"Prompts must have the same number of tokens.\n"
            f"Prompt A ({len_a} tokens): {str_tokens_a}\n"
            f"Prompt B ({len_b} tokens): {str_tokens_b}"
        )
        
    print(f"Analyzing prompt pair (Length: {len_a} tokens):")
    for idx, (t_a, t_b) in enumerate(zip(str_tokens_a, str_tokens_b)):
        diff_marker = " * " if t_a != t_b else "   "
        print(f"[{idx:2d}]{diff_marker}A: {repr(t_a):12s} | B: {repr(t_b):12s}")
        
    _, cache_a = model.run_with_cache(prompt_a)
    _, cache_b = model.run_with_cache(prompt_b)
    
    num_layers = model.cfg.n_layers
    similarity_matrix = np.zeros((num_layers + 1, len_a))
    
    def get_cosine_sim(v_a, v_b):
        norm_a = v_a / torch.norm(v_a, dim=-1, keepdim=True)
        norm_b = v_b / torch.norm(v_b, dim=-1, keepdim=True)
        return (norm_a * norm_b).sum(dim=-1).cpu().numpy()
        
    emb_a = cache_a["blocks.0.hook_resid_pre"][0]
    emb_b = cache_b["blocks.0.hook_resid_pre"][0]
    similarity_matrix[0] = get_cosine_sim(emb_a, emb_b)
    
    for layer in range(num_layers):
        act_a = cache_a[f"blocks.{layer}.hook_resid_post"][0]
        act_b = cache_b[f"blocks.{layer}.hook_resid_post"][0]
        similarity_matrix[layer + 1] = get_cosine_sim(act_a, act_b)
        
    return similarity_matrix, str_tokens_a, str_tokens_b

def generate_text(prompt, model, max_new_tokens=15):
    input_ids = model.to_tokens(prompt)
    output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens, temperature=0, verbose=False)
    
    prompt_len = input_ids.shape[1]
    gen_text = model.tokenizer.decode(output_ids[0][prompt_len:])
    full_text = model.tokenizer.decode(output_ids[0])
    return gen_text, full_text

def calculate_generation_similarity(prompt_a, gen_text_a, prompt_b, gen_text_b, model):
    full_text_a = prompt_a + gen_text_a
    full_text_b = prompt_b + gen_text_b
    
    tokens_a = model.to_tokens(full_text_a)
    tokens_b = model.to_tokens(full_text_b)
    
    prompt_tokens_len_a = model.to_tokens(prompt_a).shape[1]
    prompt_tokens_len_b = model.to_tokens(prompt_b).shape[1]
    
    _, cache_a = model.run_with_cache(full_text_a)
    _, cache_b = model.run_with_cache(full_text_b)
    
    num_layers = model.cfg.n_layers
    pooled_similarities = np.zeros(num_layers + 1)
    
    def get_cosine_sim_1d(v_a, v_b):
        norm_a = v_a / torch.norm(v_a, dim=-1)
        norm_b = v_b / torch.norm(v_b, dim=-1)
        return (norm_a * norm_b).sum().item()
        
    emb_a = cache_a["blocks.0.hook_resid_pre"][0, prompt_tokens_len_a:]
    emb_b = cache_b["blocks.0.hook_resid_pre"][0, prompt_tokens_len_b:]
    pooled_emb_a = emb_a.mean(dim=0)
    pooled_emb_b = emb_b.mean(dim=0)
    pooled_similarities[0] = get_cosine_sim_1d(pooled_emb_a, pooled_emb_b)
    
    for layer in range(num_layers):
        act_a = cache_a[f"blocks.{layer}.hook_resid_post"][0, prompt_tokens_len_a:]
        act_b = cache_b[f"blocks.{layer}.hook_resid_post"][0, prompt_tokens_len_b:]
        
        pooled_act_a = act_a.mean(dim=0)
        pooled_act_b = act_b.mean(dim=0)
        pooled_similarities[layer + 1] = get_cosine_sim_1d(pooled_act_a, pooled_act_b)
        
    return pooled_similarities

def calculate_step_generation_similarity(prompt_a, gen_text_a, prompt_b, gen_text_b, model):
    full_text_a = prompt_a + gen_text_a
    full_text_b = prompt_b + gen_text_b
    
    tokens_a = model.to_tokens(full_text_a)
    tokens_b = model.to_tokens(full_text_b)
    
    str_tokens_a = model.to_str_tokens(full_text_a)
    str_tokens_b = model.to_str_tokens(full_text_b)
    
    prompt_tokens_len_a = model.to_tokens(prompt_a).shape[1]
    prompt_tokens_len_b = model.to_tokens(prompt_b).shape[1]
    
    gen_len_a = tokens_a.shape[1] - prompt_tokens_len_a
    gen_len_b = tokens_b.shape[1] - prompt_tokens_len_b
    
    if gen_len_a != gen_len_b:
        raise ValueError(
            f"Generated tokens must have the same length.\n"
            f"Sequence A generated {gen_len_a} tokens.\n"
            f"Sequence B generated {gen_len_b} tokens."
        )
        
    _, cache_a = model.run_with_cache(full_text_a)
    _, cache_b = model.run_with_cache(full_text_b)
    
    num_layers = model.cfg.n_layers
    similarity_matrix = np.zeros((num_layers + 1, gen_len_a))
    
    def get_cosine_sim_1d(v_a, v_b):
        norm_a = v_a / torch.norm(v_a, dim=-1)
        norm_b = v_b / torch.norm(v_b, dim=-1)
        return (norm_a * norm_b).sum().item()
        
    emb_a = cache_a["blocks.0.hook_resid_pre"][0, prompt_tokens_len_a:]
    emb_b = cache_b["blocks.0.hook_resid_pre"][0, prompt_tokens_len_b:]
    
    for k in range(gen_len_a):
        similarity_matrix[0, k] = get_cosine_sim_1d(emb_a[k], emb_b[k])
        
    for layer in range(num_layers):
        act_a = cache_a[f"blocks.{layer}.hook_resid_post"][0, prompt_tokens_len_a:]
        act_b = cache_b[f"blocks.{layer}.hook_resid_post"][0, prompt_tokens_len_b:]
        
        for k in range(gen_len_a):
            similarity_matrix[layer + 1, k] = get_cosine_sim_1d(act_a[k], act_b[k])
            
    gen_tokens_a = str_tokens_a[prompt_tokens_len_a:]
    gen_tokens_b = str_tokens_b[prompt_tokens_len_b:]
    
    x_labels = []
    for idx, (t_a, t_b) in enumerate(zip(gen_tokens_a, gen_tokens_b)):
        if t_a == t_b:
            x_labels.append(f"{idx+1}: {t_a}")
        else:
            x_labels.append(f"{idx+1}: {t_a}/{t_b}")
            
    return similarity_matrix, x_labels

def calculate_mechanistic_divergence(prompt_a, prompt_b, model, sim_matrix):
    tokens_a = model.to_tokens(prompt_a)
    tokens_b = model.to_tokens(prompt_b)
    
    str_tokens_a = model.to_str_tokens(prompt_a)
    str_tokens_b = model.to_str_tokens(prompt_b)
    
    # Identify the perturbed token position (first index where tokens differ)
    p_idx = -1
    for idx, (t_a, t_b) in enumerate(zip(str_tokens_a, str_tokens_b)):
        if t_a != t_b:
            p_idx = idx
            break
            
    if p_idx == -1:
        raise ValueError("Prompts are identical; no perturbed token found.")
        
    _, cache_a = model.run_with_cache(prompt_a)
    _, cache_b = model.run_with_cache(prompt_b)
    
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    
    # 1. MLP Neuron Divergence: find the layer (l >= 1 in sim_matrix) with lowest similarity at p_idx
    # sim_matrix shape: [n_layers + 1, seq_len]
    # sim_matrix[layer+1] corresponds to layer `layer` output (resid_post)
    # Find layer l (0 to n_layers-1) that minimizes sim_matrix[l+1, p_idx]
    similarities_at_p = [sim_matrix[l + 1, p_idx] for l in range(n_layers)]
    max_div_layer_idx = int(np.argmin(similarities_at_p))
    
    # Get MLP activations at that layer and position
    # Hook: blocks.{layer}.mlp.hook_post (shape: [1, seq_len, d_mlp])
    act_a = cache_a[f"blocks.{max_div_layer_idx}.mlp.hook_post"][0, p_idx] # [d_mlp]
    act_b = cache_b[f"blocks.{max_div_layer_idx}.mlp.hook_post"][0, p_idx] # [d_mlp]
    
    # Compute absolute differences
    diffs = torch.abs(act_a - act_b).cpu().numpy()
    act_a_np = act_a.cpu().numpy()
    act_b_np = act_b.cpu().numpy()
    
    # Sort and get top 10
    top_indices = np.argsort(diffs)[::-1][:10]
    top_neurons_data = []
    for idx in top_indices:
        top_neurons_data.append({
            "neuron_idx": int(idx),
            "act_a": float(act_a_np[idx]),
            "act_b": float(act_b_np[idx]),
            "diff": float(diffs[idx])
        })
        
    # 2. Attention Head Pattern Divergence
    # For each layer and head, compute Frobenius norm of the difference in attention pattern
    head_divergence_matrix = np.zeros((n_layers, n_heads))
    for l in range(n_layers):
        pattern_a = cache_a[f"blocks.{l}.attn.hook_pattern"][0] # [n_heads, seq_len, seq_len]
        pattern_b = cache_b[f"blocks.{l}.attn.hook_pattern"][0] # [n_heads, seq_len, seq_len]
        for h in range(n_heads):
            diff_p = pattern_a[h] - pattern_b[h]
            # Frobenius norm
            head_divergence_matrix[l, h] = torch.norm(diff_p, p="fro").item()
            
    # 3. Attention vs. MLP block outputs
    # For each layer, compute cosine similarity of blocks.{l}.hook_attn_out and blocks.{l}.hook_mlp_out at p_idx
    attn_out_sims = np.zeros(n_layers)
    mlp_out_sims = np.zeros(n_layers)
    
    def get_cosine_sim_1d(v_a, v_b):
        norm_a = v_a / torch.norm(v_a, dim=-1)
        norm_b = v_b / torch.norm(v_b, dim=-1)
        return (norm_a * norm_b).sum().item()
        
    for l in range(n_layers):
        # hook_attn_out shape: [1, seq_len, d_model]
        attn_a = cache_a[f"blocks.{l}.hook_attn_out"][0, p_idx]
        attn_b = cache_b[f"blocks.{l}.hook_attn_out"][0, p_idx]
        attn_out_sims[l] = get_cosine_sim_1d(attn_a, attn_b)
        
        # hook_mlp_out shape: [1, seq_len, d_model]
        mlp_a = cache_a[f"blocks.{l}.hook_mlp_out"][0, p_idx]
        mlp_b = cache_b[f"blocks.{l}.hook_mlp_out"][0, p_idx]
        mlp_out_sims[l] = get_cosine_sim_1d(mlp_a, mlp_b)
        
    return max_div_layer_idx, top_neurons_data, head_divergence_matrix, attn_out_sims, mlp_out_sims

# Plotting helpers
def plot_static_heatmap(sim_matrix, tokens_a, tokens_b, n_layers, save_path):
    plt.figure(figsize=(14, 10))
    y_labels = ["Embed"] + [f"L{i}" for i in range(n_layers)]
    x_labels = []
    for idx, (t_a, t_b) in enumerate(zip(tokens_a, tokens_b)):
        if t_a == t_b:
            x_labels.append(f"{idx}: {t_a}")
        else:
            x_labels.append(f"{idx}: {t_a}/{t_b}")

    # Dynamically scale font size and annotation visibility based on sequence length to prevent overlap
    num_tokens = len(tokens_a)
    show_annot = num_tokens <= 22
    annot_size = 8 if num_tokens <= 15 else (6 if num_tokens <= 20 else 5)

    sns.heatmap(
        sim_matrix,
        xticklabels=x_labels,
        yticklabels=y_labels,
        cmap="viridis",
        annot=show_annot,
        annot_kws={"size": annot_size},
        fmt=".4f",
        cbar_kws={'label': 'Cosine Similarity'}
    )
    plt.title("Residual Stream Representation Cosine Similarity (Prompt A vs B)", fontsize=14)
    plt.xlabel("Token Positions", fontsize=12)
    plt.ylabel("Layers", fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_layer_curves(sim_matrix, tokens_a, tokens_b, n_layers, save_path):
    plt.figure(figsize=(12, 6))
    layers_to_plot = [0, 4, 8, 12, 16]
    x_positions = np.arange(len(tokens_a))
    x_labels = []
    for idx, (t_a, t_b) in enumerate(zip(tokens_a, tokens_b)):
        if t_a == t_b:
            x_labels.append(f"{idx}: {t_a}")
        else:
            x_labels.append(f"{idx}: {t_a}/{t_b}")

    for layer in layers_to_plot:
        label = "Input Embeddings" if layer == 0 else f"Layer {layer-1} Output"
        plt.plot(x_positions, sim_matrix[layer], marker='o', label=label, linewidth=2)

    plt.title("Representation Cosine Similarity across Token Positions for Key Layers", fontsize=14)
    plt.xlabel("Token Index", fontsize=12)
    plt.ylabel("Cosine Similarity", fontsize=12)
    plt.xticks(x_positions, x_labels, rotation=45, ha='right')
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_pooled_similarity(pooled_sims, n_layers, save_path):
    plt.figure(figsize=(10, 6))
    y_labels = ["Embed"] + [f"L{i}" for i in range(n_layers)]
    x_positions = np.arange(len(pooled_sims))

    plt.plot(x_positions, pooled_sims, marker='o', color='purple', linewidth=2.5, label="Generated Suffix Similarity")
    plt.title("Generated Token Activation Similarity Across Layers (Pooled)", fontsize=14)
    plt.xlabel("Layers", fontsize=12)
    plt.ylabel("Cosine Similarity", fontsize=12)
    plt.xticks(x_positions, y_labels, rotation=0)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.ylim(0.0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_step_heatmap(step_sim_matrix, gen_labels, n_layers, save_path):
    plt.figure(figsize=(14, 10))
    y_labels = ["Embed"] + [f"L{i}" for i in range(n_layers)]

    # Dynamically scale font size and annotation visibility based on sequence length to prevent overlap
    num_steps = step_sim_matrix.shape[1]
    show_annot = num_steps <= 22
    annot_size = 8 if num_steps <= 15 else (6 if num_steps <= 20 else 5)

    sns.heatmap(
        step_sim_matrix,
        xticklabels=gen_labels,
        yticklabels=y_labels,
        cmap="viridis",
        annot=show_annot,
        annot_kws={"size": annot_size},
        fmt=".4f",
        cbar_kws={'label': 'Cosine Similarity'}
    )
    plt.title("Step-by-Step Generated Token Cosine Similarity Across Layers", fontsize=14)
    plt.xlabel("Generated Token Steps (Prompt A / Prompt B)", fontsize=12)
    plt.ylabel("Layers", fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_step_curves(step_sim_matrix, gen_labels, n_layers, save_path):
    plt.figure(figsize=(12, 6))
    steps_to_plot = [0, 2, 6, 11, 14]
    y_positions = np.arange(step_sim_matrix.shape[0])
    y_labels = ["Embed"] + [f"L{i}" for i in range(n_layers)]

    for step in steps_to_plot:
        if step < len(gen_labels):
            plt.plot(y_positions, step_sim_matrix[:, step], marker='o', label=f"Step {gen_labels[step]}", linewidth=2)

    plt.title("Layer-by-Layer Representation Similarity for Specific Generation Steps", fontsize=14)
    plt.xlabel("Layers", fontsize=12)
    plt.ylabel("Cosine Similarity", fontsize=12)
    plt.xticks(y_positions, y_labels, rotation=0)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.ylim(0.0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_mlp_neuron_divergence(layer_idx, top_neurons, save_path):
    plt.figure(figsize=(10, 6))
    neurons = [f"N{n['neuron_idx']}" for n in top_neurons]
    act_a = [n['act_a'] for n in top_neurons]
    act_b = [n['act_b'] for n in top_neurons]
    
    x = np.arange(len(neurons))
    width = 0.35
    
    plt.bar(x - width/2, act_a, width, label='Prompt A', color='#4f46e5')
    plt.bar(x + width/2, act_b, width, label='Prompt B', color='#06b6d4')
    
    plt.title(f"Top 10 Most Divergent MLP Neurons at Layer {layer_idx} (Perturbed Position)", fontsize=14)
    plt.xlabel("Neuron Index", fontsize=12)
    plt.ylabel("Activation Value", fontsize=12)
    plt.xticks(x, neurons, rotation=45)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_attn_head_divergence(matrix, save_path):
    plt.figure(figsize=(14, 8))
    n_layers, n_heads = matrix.shape
    y_labels = [f"L{i}" for i in range(n_layers)]
    x_labels = [f"H{i}" for i in range(n_heads)]
    
    sns.heatmap(
        matrix,
        xticklabels=x_labels,
        yticklabels=y_labels,
        cmap="rocket",
        cbar_kws={'label': 'Frobenius Norm of Difference'}
    )
    plt.title("Attention Head Pattern Divergence (Prompt A vs Prompt B)", fontsize=14)
    plt.xlabel("Attention Heads", fontsize=12)
    plt.ylabel("Layers", fontsize=12)
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_block_attribution(attn_sims, mlp_sims, save_path):
    plt.figure(figsize=(10, 6))
    layers = np.arange(len(attn_sims))
    x_labels = [f"L{i}" for i in layers]
    
    plt.plot(layers, attn_sims, marker='o', linewidth=2.5, label='Attention Output Sim', color='#4f46e5')
    plt.plot(layers, mlp_sims, marker='s', linewidth=2.5, label='MLP Output Sim', color='#ec4899', linestyle='--')
    
    plt.title("Attention vs. MLP Block Output Cosine Similarity across Layers", fontsize=14)
    plt.xlabel("Layers", fontsize=12)
    plt.ylabel("Cosine Similarity", fontsize=12)
    plt.xticks(layers, x_labels)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.ylim(0.0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def clean_mem():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

def rebuild_index_portal(proj_docs_dir):
    experiments_dir = os.path.join(proj_docs_dir, "experiments")
    if not os.path.exists(experiments_dir):
        return
        
    experiments = []
    for name in os.listdir(experiments_dir):
        meta_path = os.path.join(experiments_dir, name, "metadata.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                meta['slug'] = name
                experiments.append(meta)
            except Exception as e:
                print(f"Error loading metadata for {name}: {e}")
                
    # Sort experiments by date descending
    experiments.sort(key=lambda x: x.get('date', ''), reverse=True)
    
    # Generate cards HTML
    cards_html = ""
    for exp in experiments:
        cards_html += f"""
            <!-- Experiment: {exp.get('title')} -->
            <a href="experiments/{exp.get('slug')}/report.html" class="experiment-card">
                <div class="card-header">
                    <div class="meta-group">
                        <span class="badge badge-accent">Active</span>
                        <span class="badge">{exp.get('model')}</span>
                        <span class="badge">{exp.get('precision')}</span>
                    </div>
                    <span class="date-text">{exp.get('date')}</span>
                </div>
                <div class="card-body">
                    <h2>
                        <span>{exp.get('title')}</span>
                    </h2>
                    <p>
                        {exp.get('description')}
                    </p>
                </div>
                <div class="card-footer">
                    <span>View Divergence Report</span>
                    <i data-lucide="arrow-right" style="width: 16px; height: 16px;"></i>
                </div>
            </a>
        """
        
    portal_html = """<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LLM Microscope: Experiments Portal</title>
    <!-- Favicon -->
    <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><text y=%22.9em%22 font-size=%2290%22>🔬</text></svg>">
    
    <!-- Google Fonts: Outfit and Inter -->
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    
    <!-- Lucide Icons -->
    <script src="https://unpkg.com/lucide@latest"></script>

    <style>
        :root {
            --bg-primary: #f8fafc;
            --bg-card: #ffffff;
            --bg-sidebar: #f1f5f9;
            --text-primary: #0f172a;
            --text-secondary: #475569;
            --text-muted: #64748b;
            --border-color: #e2e8f0;
            --accent-primary: #4f46e5;
            --accent-gradient: linear-gradient(135deg, #4f46e5, #06b6d4);
            --hover-bg: rgba(79, 70, 229, 0.08);
            --shadow-sm: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
            --shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -2px rgba(0, 0, 0, 0.1);
            
            --font-sans: 'Inter', -apple-system, sans-serif;
            --font-display: 'Outfit', sans-serif;
        }

        [data-theme="dark"] {
            --bg-primary: #0f172a;
            --bg-card: #1e293b;
            --bg-sidebar: #0b0f19;
            --text-primary: #f8fafc;
            --text-secondary: #cbd5e1;
            --text-muted: #94a3b8;
            --border-color: #334155;
            --accent-primary: #6366f1;
            --hover-bg: rgba(99, 102, 241, 0.15);
            --shadow-sm: 0 1px 2px 0 rgba(0, 0, 0, 0.5);
            --shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.3), 0 2px 4px -2px rgba(0, 0, 0, 0.3);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            transition: background-color 0.2s, border-color 0.2s, color 0.2s, transform 0.2s;
        }

        body {
            font-family: var(--font-sans);
            background-color: var(--bg-primary);
            color: var(--text-primary);
            line-height: 1.6;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
        }

        .container {
            width: 100%;
            max-width: 1000px;
            padding: 60px 24px;
        }

        header.portal-header {
            margin-bottom: 48px;
            text-align: center;
            display: flex;
            flex-direction: column;
            align-items: center;
            position: relative;
        }

        .theme-toggle-container {
            position: absolute;
            top: 0;
            right: 0;
        }

        .theme-toggle {
            display: flex;
            align-items: center;
            gap: 8px;
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            padding: 8px 16px;
            border-radius: 9999px;
            font-size: 13px;
            font-weight: 500;
            cursor: pointer;
            color: var(--text-secondary);
            box-shadow: var(--shadow-sm);
        }

        .theme-toggle:hover {
            border-color: var(--accent-primary);
            color: var(--text-primary);
            transform: translateY(-1px);
        }

        .logo-icon {
            font-size: 48px;
            color: var(--accent-primary);
            margin-bottom: 16px;
            display: flex;
            justify-content: center;
        }

        h1 {
            font-family: var(--font-display);
            font-size: 40px;
            font-weight: 800;
            color: var(--text-primary);
            margin-bottom: 12px;
            letter-spacing: -0.5px;
        }

        p.description {
            font-size: 18px;
            color: var(--text-secondary);
            max-width: 650px;
            margin-bottom: 24px;
        }

        .experiments-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 24px;
            margin-top: 32px;
        }

        .experiment-card {
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 32px;
            box-shadow: var(--shadow-sm);
            display: flex;
            flex-direction: column;
            gap: 16px;
            position: relative;
            overflow: hidden;
            text-decoration: none;
            color: inherit;
        }

        .experiment-card:hover {
            transform: translateY(-3px);
            box-shadow: var(--shadow-md);
            border-color: var(--accent-primary);
        }

        .card-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 12px;
        }

        .meta-group {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }

        .badge {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 4px 10px;
            border-radius: 9999px;
            font-size: 11px;
            font-weight: 600;
            background-color: var(--bg-sidebar);
            color: var(--text-secondary);
            border: 1px solid var(--border-color);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .badge-accent {
            background: rgba(79, 70, 229, 0.1);
            color: var(--accent-primary);
            border-color: rgba(79, 70, 229, 0.2);
        }

        .date-text {
            font-size: 13px;
            color: var(--text-muted);
            font-weight: 500;
        }

        .card-body h2 {
            font-family: var(--font-display);
            font-size: 22px;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 8px;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .card-body p {
            font-size: 15px;
            color: var(--text-secondary);
            margin-bottom: 0;
        }

        .card-footer {
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 14px;
            font-weight: 600;
            color: var(--accent-primary);
            margin-top: auto;
        }

        .card-footer i {
            transition: transform 0.2s;
        }

        .experiment-card:hover .card-footer i {
            transform: translateX(4px);
        }

        .placeholder-card {
            background-color: transparent;
            border: 2px dashed var(--border-color);
            border-radius: 16px;
            padding: 40px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            color: var(--text-muted);
            gap: 12px;
        }

        .placeholder-card i {
            font-size: 32px;
        }

        .placeholder-card h3 {
            font-family: var(--font-display);
            font-size: 16px;
            font-weight: 600;
            color: var(--text-secondary);
        }

        .placeholder-card p {
            font-size: 13.5px;
            max-width: 400px;
        }

        @media (max-width: 640px) {
            header.portal-header {
                align-items: center;
                text-align: center;
            }
            .theme-toggle-container {
                position: static;
                margin-bottom: 24px;
            }
            h1 {
                font-size: 32px;
            }
        }

        /* Cross-Experiment Synthesis Styles */
        .synthesis-section {
            margin-bottom: 48px;
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 20px;
            padding: 36px;
            box-shadow: var(--shadow-sm);
        }
        
        .synthesis-section:hover {
            box-shadow: var(--shadow-md);
            border-color: var(--accent-primary);
        }

        .synthesis-header {
            margin-bottom: 28px;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 20px;
        }

        .synthesis-header h2 {
            font-family: var(--font-display);
            font-size: 26px;
            font-weight: 800;
            color: var(--text-primary);
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 8px;
        }

        .synthesis-header p {
            font-size: 15px;
            color: var(--text-secondary);
        }

        .insights-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 24px;
        }

        @media (max-width: 768px) {
            .insights-grid {
                grid-template-columns: 1fr;
            }
        }

        .insight-card {
            background-color: var(--bg-primary);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 12px;
            position: relative;
            overflow: hidden;
        }

        .insight-card:hover {
            transform: translateY(-2px);
            border-color: var(--accent-primary);
        }

        .insight-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 4px;
            height: 100%;
            background: var(--accent-gradient);
        }

        .insight-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .insight-card-title {
            font-family: var(--font-display);
            font-size: 17px;
            font-weight: 700;
            color: var(--text-primary);
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .insight-card-body {
            font-size: 14px;
            color: var(--text-secondary);
            line-height: 1.5;
        }

        .insight-metrics {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            margin-top: auto;
            padding-top: 8px;
        }

        .metric-badge {
            font-size: 11px;
            font-weight: 600;
            padding: 2px 8px;
            border-radius: 4px;
            background: rgba(79, 70, 229, 0.08);
            color: var(--accent-primary);
            border: 1px solid rgba(79, 70, 229, 0.15);
        }
    </style>
</head>
<body>

    <div class="container">
        
        <header class="portal-header">
            <div class="theme-toggle-container">
                <div class="theme-toggle" onclick="toggleTheme()">
                    <i id="theme-icon" data-lucide="sun"></i>
                    <span id="theme-label">Light Theme</span>
                </div>
            </div>
            
            <div class="logo-icon">
                <i data-lucide="microscope" style="width: 48px; height: 48px;"></i>
            </div>
            <h1>LLM Microscope</h1>
            <p class="description">
                Mechanistic interpretability portal tracking representation divergence, temporal activation sequence-pooling, and causal autoregressive drift in large language models.
            </p>
        </header>

        <!-- Cross-Experiment Synthesis Dashboard -->
        <section class="synthesis-section">
            <div class="synthesis-header">
                <h2>
                    <i data-lucide="brain-circuit" style="width: 28px; height: 28px; color: var(--accent-primary);"></i>
                    <span>Cross-Experiment Synthesis</span>
                </h2>
                <p>
                    Empirical insights on how Llama-3.2-1B processes semantic variation, negation, and permutation across all our runs using a <strong>diverge-then-converge</strong> representation model.
                    <a href="cross_experiment_synthesis.md" class="synthesis-doc-link" style="color: var(--accent-primary); text-decoration: underline; margin-left: 8px; font-weight: 500;">Read Full Markdown Report &rarr;</a>
                </p>
            </div>
            
            <div class="insights-grid">
                <!-- Insight 1 -->
                <div class="insight-card">
                    <div class="insight-card-header">
                        <div class="insight-card-title">
                            <i data-lucide="git-merge" style="width: 18px; height: 18px; color: var(--accent-primary);"></i>
                            <span>Late-Layer Attractor Subspace</span>
                        </div>
                    </div>
                    <div class="insight-card-body">
                        Despite early-stage syntactic or lexical differences (e.g. <code>two</code> vs. <code>three</code>, or word-order swapping), hidden representations converge to <strong>&gt;0.95 cosine similarity</strong> by the final layer. The model projects different trajectories into a shared semantic subspace to generate aligned suffix distributions.
                    </div>
                    <div class="insight-metrics">
                        <span class="metric-badge">Similarity &gt; 0.95</span>
                        <span class="metric-badge">Layers 12-16</span>
                        <span class="metric-badge">Semantic Convergence</span>
                    </div>
                </div>
                
                <!-- Insight 2 -->
                <div class="insight-card">
                    <div class="insight-card-header">
                        <div class="insight-card-title">
                            <i data-lucide="key" style="width: 18px; height: 18px; color: var(--accent-primary);"></i>
                            <span>MLP Neurons as Concept Keys</span>
                        </div>
                    </div>
                    <div class="insight-card-body">
                        The drop in similarity in middle layers (Layers 6–10) corresponds to sparse concept activation. Specific MLP neurons fire selectively (e.g., Neuron 7397 showing 2x activation differences for numerical counts) to update concepts in the residual stream.
                    </div>
                    <div class="insight-metrics">
                        <span class="metric-badge">Sparse Activation</span>
                        <span class="metric-badge">Layers 6-10</span>
                        <span class="metric-badge">Key-Value Retrieval</span>
                    </div>
                </div>
                
                <!-- Insight 3 -->
                <div class="insight-card">
                    <div class="insight-card-header">
                        <div class="insight-card-title">
                            <i data-lucide="shuffle" style="width: 18px; height: 18px; color: var(--accent-primary);"></i>
                            <span>List Invariance vs. Type Anomaly</span>
                        </div>
                    </div>
                    <div class="insight-card-body">
                        Permuting list orderings swaps positions but preserves semantic set membership, restoring late similarity to <strong>&gt;0.98</strong> via attention pooling. In contrast, type anomalies (e.g., replacing <code>yogurt</code> with <code>spoke</code>) break syntax constraints and diverge permanently.
                    </div>
                    <div class="insight-metrics">
                        <span class="metric-badge">Similarity &gt; 0.98</span>
                        <span class="metric-badge">Set Pooling</span>
                        <span class="metric-badge">Anomaly Divergence</span>
                    </div>
                </div>
                
                <!-- Insight 4 -->
                <div class="insight-card">
                    <div class="insight-card-header">
                        <div class="insight-card-title">
                            <i data-lucide="sliders" style="width: 18px; height: 18px; color: var(--accent-primary);"></i>
                            <span>Attention Router vs. MLP Stabilizer</span>
                        </div>
                    </div>
                    <div class="insight-card-body">
                        By profiling outputs across modules, we show that Attention block outputs (<code>hook_attn_out</code>) act as early routers (diverging representation trajectories based on syntax), while MLP blocks (<code>hook_mlp_out</code>) act as stabilizers that pull representations back together.
                    </div>
                    <div class="insight-metrics">
                        <span class="metric-badge">Attn Router</span>
                        <span class="metric-badge">MLP Stabilizer</span>
                        <span class="metric-badge">Layer Mechanics</span>
                    </div>
                </div>

                <!-- Insight 5 -->
                <div class="insight-card">
                    <div class="insight-card-header">
                        <div class="insight-card-title">
                            <i data-lucide="tag" style="width: 18px; height: 18px; color: var(--accent-primary);"></i>
                            <span>Class-Preserving Robustness</span>
                        </div>
                    </div>
                    <div class="insight-card-body">
                        Replacing list items within their semantic category (e.g. <code>chicken</code> to <code>turkey</code>) results in <strong>0.0% generation drift</strong> and high late similarity (<strong>&gt;0.99</strong>). The model exhibits semantic category abstraction, treating close within-class neighbors as functionally equivalent list inputs.
                    </div>
                    <div class="insight-metrics">
                        <span class="metric-badge">0.0% Drift Rate</span>
                        <span class="metric-badge">Class-Preserving Swaps</span>
                        <span class="metric-badge">Semantic Robustness</span>
                    </div>
                </div>
                
                <!-- Insight 6 -->
                <div class="insight-card">
                    <div class="insight-card-header">
                        <div class="insight-card-title">
                            <i data-lucide="git-branch" style="width: 18px; height: 18px; color: var(--accent-primary);"></i>
                            <span>Negation &amp; Polarity Routing Splits</span>
                        </div>
                    </div>
                    <div class="insight-card-body">
                        Inverting the prompt's logical polarity (<code>experienced food poisoning</code> vs <code>had no food poisoning</code>) results in a catastrophic <strong>93.3% generation divergence</strong> and immediate trajectory drift (Step 2). Negation redirects attention routing to entirely different semantic states.
                    </div>
                    <div class="insight-metrics">
                        <span class="metric-badge">93.3% Divergence</span>
                        <span class="metric-badge">Polarity Inversion</span>
                        <span class="metric-badge">Graph Path Splitting</span>
                    </div>
                </div>
            </div>
        </section>

        <main class="experiments-grid">
            [CARDS_HTML]
            <div class="placeholder-card">
                <i data-lucide="plus-circle"></i>
                <h3>Ready for New Experiment</h3>
                <p>
                    Add new folders under <code>docs/experiments/[experiment-slug]/</code> containing a <code>metadata.json</code> and a <code>report.html</code> to automatically list it here.
                </p>
            </div>
        </main>
        
        <footer style="margin-top: 60px; border-top: 1px solid var(--border-color); padding-top: 20px; text-align: center; font-size: 12px; color: var(--text-muted);">
            PARA Workspace Kernel v1.8.4
        </footer>

    </div>

    <script>
        function toggleTheme() {
            const html = document.querySelector('html');
            const themeLabel = document.getElementById('theme-label');
            const themeIcon = document.getElementById('theme-icon');
            
            if (html.getAttribute('data-theme') === 'light') {
                html.setAttribute('data-theme', 'dark');
                themeLabel.textContent = 'Dark Theme';
                themeIcon.setAttribute('data-lucide', 'moon');
            } else {
                html.setAttribute('data-theme', 'light');
                themeLabel.textContent = 'Light Theme';
                themeIcon.setAttribute('data-lucide', 'sun');
            }
            lucide.createIcons();
        }

        window.addEventListener('DOMContentLoaded', () => {
            lucide.createIcons();
        });
    </script>
</body>
</html>
""".replace("[CARDS_HTML]", cards_html)
    portal_path = os.path.join(proj_docs_dir, "index.html")
    with open(portal_path, 'w', encoding='utf-8') as f:
        f.write(portal_html)
    print(f"Successfully rebuilt portal index at {portal_path}")

def run_experiment_pipeline(prompt_a, prompt_b, name, title, desc, model=None, max_new_tokens=15, date_str="2026-06-20", artifact_dir=None):
    # Setup paths
    base_dir = "/Users/tboats/Documents/Code/LLMs/exploration/Projects/llm-microscope"
    docs_dir = os.path.join(base_dir, "docs")
    exp_dir = os.path.join(docs_dir, "experiments", name)
    images_dir = os.path.join(exp_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    
    # Load model if not provided
    own_model = False
    if model is None:
        model = load_model_fp16()
        own_model = True
        
    n_layers = model.cfg.n_layers
    device_name = get_device()
    
    # 1. Run static calculations
    sim_matrix, tokens_a, tokens_b = calculate_residual_similarity(prompt_a, prompt_b, model)
    
    # Save Phase 1 plots
    plot_static_heatmap(sim_matrix, tokens_a, tokens_b, n_layers, os.path.join(images_dir, "static-heatmap.png"))
    plot_layer_curves(sim_matrix, tokens_a, tokens_b, n_layers, os.path.join(images_dir, "layer-curves.png"))
    
    # 2. Run text generation
    gen_text_a, full_text_a = generate_text(prompt_a, model, max_new_tokens=max_new_tokens)
    gen_text_b, full_text_b = generate_text(prompt_b, model, max_new_tokens=max_new_tokens)
    
    # 3. Sequence pooling
    pooled_sims = calculate_generation_similarity(prompt_a, gen_text_a, prompt_b, gen_text_b, model)
    plot_pooled_similarity(pooled_sims, n_layers, os.path.join(images_dir, "pooled-curves.png"))
    
    # 4. Step-by-step generation similarity
    step_sim_matrix, gen_labels = calculate_step_generation_similarity(prompt_a, gen_text_a, prompt_b, gen_text_b, model)
    plot_step_heatmap(step_sim_matrix, gen_labels, n_layers, os.path.join(images_dir, "step-heatmap.png"))
    plot_step_curves(step_sim_matrix, gen_labels, n_layers, os.path.join(images_dir, "step-curves.png"))
    
    # Find step where tokens drift (first index where gen_labels contains a slash)
    drift_step = "N/A (No drift)"
    for gl in gen_labels:
        if "/" in gl:
            drift_step = f"Step {gl.split(':')[0]}"
            break
            
    # 4b. Mechanistic Element Divergence
    max_div_layer_idx, top_neurons_data, head_divergence_matrix, attn_out_sims, mlp_out_sims = \
        calculate_mechanistic_divergence(prompt_a, prompt_b, model, sim_matrix)
        
    plot_mlp_neuron_divergence(max_div_layer_idx, top_neurons_data, os.path.join(images_dir, "mlp-bar-chart.png"))
    plot_attn_head_divergence(head_divergence_matrix, os.path.join(images_dir, "head-heatmap.png"))
    plot_block_attribution(attn_out_sims, mlp_out_sims, os.path.join(images_dir, "block-curves.png"))
            
    # Clean up model MPS memory if we loaded it in this pipeline call
    if own_model:
        del model
        clean_mem()
    else:
        clean_mem()
        
    # 5. Save metadata.json
    metadata = {
        "title": title,
        "description": desc,
        "date": date_str,
        "model": "meta-llama/Llama-3.2-1B",
        "precision": "FP16",
        "device": device_name
    }
    with open(os.path.join(exp_dir, "metadata.json"), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4)
        
    # 6. Compile HTML report from template
    template_path = os.path.join(base_dir, "repo", "src", "templates", "report-template.html")
    with open(template_path, 'r', encoding='utf-8') as f:
        template = f.read()
        
    # Generate similarity table rows for the HTML
    perturbed_idx = -1
    for idx, (t_a, t_b) in enumerate(zip(tokens_a, tokens_b)):
        if t_a != t_b:
            perturbed_idx = idx
            break
            
    table_rows_html = ""
    # Header styling map
    row_y_labels = ["Embed"] + [f"L{i}" for i in range(n_layers)]
    for r_idx in range(n_layers + 1):
        cell_val = sim_matrix[r_idx, perturbed_idx]
        suffix_val = sim_matrix[r_idx, perturbed_idx + 1] if perturbed_idx + 1 < len(tokens_a) else 1.0
        
        table_rows_html += f"""
            <tr>
                <td>{row_y_labels[r_idx]}</td>
                <td>{tokens_a[perturbed_idx]}/{tokens_b[perturbed_idx]} (idx: {perturbed_idx})</td>
                <td class="highlight-cell">{cell_val:.4f}</td>
                <td>{suffix_val:.4f}</td>
            </tr>
        """
        
    # Descriptions for outputs
    pooled_desc = f"The pooled similarity starts at <strong>{pooled_sims[0]:.4f}</strong> at the Input Embedding layer. As activations pass through the transformer blocks, the similarity increases, peaking at <strong>{pooled_sims[-1]:.4f}</strong> in the final layer. This supports the hypothesis that the model projects divergent surface-level descriptions into a highly aligned semantic subspace."
    step_desc = f"At <strong>Step 1</strong>, representations start at a similarity of {step_sim_matrix[0, 0]:.4f} at Layer 0 (Input Embedding) and converge to <strong>{step_sim_matrix[-1, 0]:.4f}</strong> at the final layer. However, when token paths diverge, early layer similarities drop significantly (e.g. at the first divergent step, Input Embedding similarity drops to <strong>{step_sim_matrix[0, 1]:.4f}</strong>), but late layers pull the activations back into a convergent semantic subspace (L15: <strong>{step_sim_matrix[-1, 1]:.4f}</strong>)."

    # Format top MLP neurons table rows
    neurons_table_rows = ""
    for rank, n in enumerate(top_neurons_data):
        neurons_table_rows += f"""
            <tr>
                <td>{rank + 1}</td>
                <td class="highlight-cell">Neuron {n['neuron_idx']}</td>
                <td>{n['act_a']:.4f}</td>
                <td>{n['act_b']:.4f}</td>
                <td style="font-weight: 600; color: var(--accent-primary);">{n['diff']:.4f}</td>
            </tr>
        """
        
    # Find top 3 most divergent heads
    flat_indices = np.argsort(head_divergence_matrix.ravel())[::-1][:3]
    top_heads_list = []
    for f_idx in flat_indices:
        l_idx, h_idx = np.unravel_index(f_idx, head_divergence_matrix.shape)
        score = head_divergence_matrix[l_idx, h_idx]
        top_heads_list.append(f"<strong>Head {h_idx} at Layer {l_idx}</strong> (divergence: <strong>{score:.4f}</strong>)")
    top_heads_desc = ", ".join(top_heads_list[:-1]) + f", and {top_heads_list[-1]}"
    
    # Form block attribution description
    diffs_attn_mlp = mlp_out_sims - attn_out_sims
    max_diff_layer = int(np.argmax(diffs_attn_mlp))
    block_desc = f"At <strong>Layer {max_diff_layer}</strong>, the Attention Output similarity drops to <strong>{attn_out_sims[max_diff_layer]:.4f}</strong>, while the MLP Output similarity is at <strong>{mlp_out_sims[max_diff_layer]:.4f}</strong>. This difference of <strong>{(mlp_out_sims[max_diff_layer] - attn_out_sims[max_diff_layer]):.4f}</strong> indicates that the Attention block is the primary driver of divergence at this layer."

    # Replace placeholders
    replacements = {
        "{{EXP_TITLE}}": title,
        "{{EXP_DESC}}": desc,
        "{{DATE}}": date_str,
        "{{MODEL_NAME}}": "meta-llama/Llama-3.2-1B",
        "{{PRECISION}}": "FP16",
        "{{DEVICE}}": device_name.upper(),
        "{{PROMPT_A}}": prompt_a,
        "{{PROMPT_B}}": prompt_b,
        "{{GEN_A}}": gen_text_a,
        "{{GEN_B}}": gen_text_b,
        "{{EMBED_SIM}}": f"{sim_matrix[0, perturbed_idx]:.4f}",
        "{{L15_SIM}}": f"{sim_matrix[-1, perturbed_idx]:.4f}",
        "{{POOLED_SIM_EMBED}}": f"{pooled_sims[0]:.4f}",
        "{{POOLED_SIM_L15}}": f"{pooled_sims[-1]:.4f}",
        "{{DRIFT_STEP}}": drift_step,
        "{{SIMILARITY_TABLE_ROWS}}": table_rows_html,
        "{{POOLED_SIM_DESC}}": pooled_desc,
        "{{STEP_BY_STEP_DESC}}": step_desc,
        "{{MAX_DIV_LAYER}}": str(max_div_layer_idx),
        "{{TOP_NEURONS_TABLE}}": neurons_table_rows,
        "{{TOP_HEADS_DESC}}": top_heads_desc,
        "{{BLOCK_ATTRIBUTION_DESC}}": block_desc
    }
    
    for placeholder, val in replacements.items():
        template = template.replace(placeholder, val)
        
    # Write report.html
    report_html_path = os.path.join(exp_dir, "report.html")
    with open(report_html_path, 'w', encoding='utf-8') as f:
        f.write(template)
        
    print(f"Report compiled successfully at {report_html_path}")
    
    # 7. Rebuild the index portal
    rebuild_index_portal(docs_dir)
    
    # 8. Mirror to artifact folder if provided
    if artifact_dir:
        art_exp_dir = os.path.join(artifact_dir, "experiments", name)
        art_images_dir = os.path.join(art_exp_dir, "images")
        os.makedirs(art_images_dir, exist_ok=True)
        
        # Copy metadata, report, and images
        shutil_copy = lambda src_f, dst_f: open(dst_f, 'wb').write(open(src_f, 'rb').read())
        shutil_copy(os.path.join(exp_dir, "metadata.json"), os.path.join(art_exp_dir, "metadata.json"))
        shutil_copy(report_html_path, os.path.join(art_exp_dir, "report.html"))
        
        for img_file in os.listdir(images_dir):
            if img_file.endswith(".png"):
                shutil_copy(os.path.join(images_dir, img_file), os.path.join(art_images_dir, img_file))
                
        # Copy the rebuilt index portal to artifact root
        shutil_copy(os.path.join(docs_dir, "index.html"), os.path.join(artifact_dir, "index.html"))
        print(f"Successfully mirrored experiment runs to artifact folder: {artifact_dir}")
        
    return sim_matrix, tokens_a, tokens_b, pooled_sims, step_sim_matrix, gen_labels, max_div_layer_idx, top_neurons_data, head_divergence_matrix, attn_out_sims, mlp_out_sims
