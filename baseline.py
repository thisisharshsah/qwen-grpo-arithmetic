'''Single-GPU (CUDA or MPS) LoRA + GRPO training and deterministic inference.'''
import argparse, csv, inspect, json, time
from pathlib import Path
from reward import messages, parse_answer

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000

def get_device():
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    raise RuntimeError('Select a CUDA or MPS GPU runtime.')

def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = get_device()
    if device == 'cuda':
        bf16 = torch.cuda.get_device_capability()[0] >= 8
        dtype = torch.bfloat16 if bf16 else torch.float16
    else:
        bf16 = True
        dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to(device)
    return model, tok, bf16, device

def train(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    from reward import arithmetic_reward
    set_seed(a.seed)
    model, tok, bf16, device = load_base()
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=a.rank, lora_alpha=2 * a.rank, target_modules=['q_proj', 'v_proj'], lora_dropout=0.0, bias='none'))
    if not bf16:
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}')
    assert 0 < n <= CAP
    with open(a.data, newline='') as f:
        rows = list(csv.DictReader(f))
    ds = Dataset.from_list([{'prompt': messages(r['expression']), 'answer': int(r['answer'])} for r in rows])
    cfg_kwargs = dict(
        output_dir=str(a.output),
        max_steps=a.steps,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_generations=4,
        max_completion_length=64,
        learning_rate=a.lr,
        temperature=0.9,
        top_p=1.0,
        top_k=None,
        beta=0.02,
        loss_type='grpo',
        num_iterations=1,
        fp16=(device == 'cuda' and not bf16),
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        use_vllm=False,
        logging_steps=5,
        save_strategy='no',
        report_to='none',
        remove_unused_columns=False,
        seed=a.seed,
    )
    if 'max_prompt_length' in inspect.signature(GRPOConfig.__init__).parameters:
        cfg_kwargs['max_prompt_length'] = 128
    cfg = GRPOConfig(**cfg_kwargs)
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok, reward_funcs=arithmetic_reward, train_dataset=ds)
    start = time.monotonic()
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    trainer.train()
    trainer.save_model(str(a.output / 'adapter'))
    tok.save_pretrained(str(a.output / 'adapter'))
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'history.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    if device == 'cuda':
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        gpu_name = torch.cuda.get_device_name()
    else:
        peak_gib = torch.mps.driver_allocated_memory() / 2**30
        gpu_name = 'Apple MPS'
    stats = {'trainable_parameters': n, 'seconds': time.monotonic() - start, 'peak_allocated_gib': peak_gib, 'gpu': gpu_name, 'steps': a.steps, 'seed': a.seed}
    (a.output / 'stats.json').write_text(json.dumps(stats, indent=2))
    print(stats)

def predict(a):
    import torch
    from peft import PeftModel
    model, tok, _, device = load_base()
    if a.adapter:
        model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    model.config.use_cache = True
    with open(a.data, newline='') as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[:a.limit]
    preds, traces = [], []
    with torch.inference_mode():
        for i in range(0, len(rows), a.batch):
            batch = rows[i:i + a.batch]
            prompts = [tok.apply_chat_template(messages(r['expression']), tokenize=False, add_generation_prompt=True) for r in batch]
            inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to(device)
            ids = model.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
            texts = tok.batch_decode(ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            for r, t in zip(batch, texts):
                pred = parse_answer(t)
                preds.append({'id': r['id'], 'answer': pred})
                traces.append({'id': r['id'], 'completion': t, 'prediction': pred})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer'])
        w.writeheader()
        w.writerows(preds)
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in traces))
    if rows and 'answer' in rows[0]:
        for level in ('all', 'easy', 'medium', 'hard'):
            pairs = [(r, p) for r, p in zip(rows, preds) if level == 'all' or r['difficulty'] == level]
            if pairs:
                acc = sum(int(r['answer']) == p['answer'] for r, p in pairs) / len(pairs)
                print(f'{level}: {acc:.2%} (n={len(pairs)})')
    print(f'Saved {len(preds)} predictions to {a.output}')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='mode', required=True)
    t = sub.add_parser('train')
    t.add_argument('--data', type=Path, default=Path('data/train.csv'))
    t.add_argument('--output', type=Path, default=Path('experiments/run'))
    t.add_argument('--steps', type=int, default=150)
    t.add_argument('--rank', type=int, default=8)
    t.add_argument('--lr', type=float, default=2e-5)
    t.add_argument('--seed', type=int, default=42)
    e = sub.add_parser('predict')
    e.add_argument('--data', type=Path, default=Path('data/validation.csv'))
    e.add_argument('--adapter', type=Path)
    e.add_argument('--output', type=Path, default=Path('results/predictions.csv'))
    e.add_argument('--batch', type=int, default=8)
    e.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    (train if a.mode == 'train' else predict)(a)
