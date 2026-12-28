"""Q21: GRPO with a shuffled-verifiable MCQ reward (2026-12-06).
Adapted from minimind's train_grpo.py — the GRPO/CISPO math is kept
byte-identical; changes: (1) reward_model + format heuristics replaced by
letter-match against per-row gold (options pre-permuted in the data),
(2) --tokenizer_path + vocab_size patch (5th trainer with the hardcoded bug),
(3) MCQRLDataset yields {'prompt', 'gold'}, (4) no thinking, no sglang."""
import os, sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse, math, re, warnings
import torch
import torch.nn.functional as F
from contextlib import nullcontext
from torch import optim
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import Logger, is_main_process, lm_checkpoint, setup_seed, SkipBatchSampler, init_model, resolve_dtype
from trainer.rollout_engine import create_rollout_engine

warnings.filterwarnings('ignore')


class MCQRLDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.samples.append(__import__('json').loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        # rows carry ONLY the user turn (no assistant to strip — stock
        # RLAIFDataset's [:-1] assumed user+assistant pairs)
        prompt = self.tokenizer.apply_chat_template(
            sample['conversations'], tokenize=False,
            open_thinking=False, add_generation_prompt=True)
        return {'prompt': prompt, 'gold': sample['gold']}


def calculate_rewards_mcq(golds, completions):
    """Verifiable: +1 correct letter, 0 wrong letter, -0.25 no letter.
    Letter readout prefers a standalone-letter line (v2 explanation style),
    falls back to first [A-E] token (v1 letter-only style)."""
    rewards = torch.zeros(len(completions))
    for idx, (gold, resp) in enumerate(zip(golds, completions)):
        m = re.search(r'^\s*([A-E])\s*\.?\s*$', resp.strip(), re.MULTILINE) \
            or re.search(r'\b([A-E])\b', resp.upper())
        if not m:
            rewards[idx] = -0.25
        elif m.group(1) == gold.upper():
            rewards[idx] = 1.0
    return rewards


def grpo_train_epoch(epoch, loader, iters, rollout_engine, ref_model, start_step=0):
    for step, batch in enumerate(loader, start=start_step + 1):
        prompts = batch['prompt']
        golds = batch['gold']
        prompt_inputs = tokenizer(prompts, return_tensors="pt", padding=True, return_token_type_ids=False,
                                  padding_side="left", add_special_tokens=False).to(args.device)
        if args.max_seq_len:
            prompt_inputs["input_ids"] = prompt_inputs["input_ids"][:, -args.max_seq_len:]
            prompt_inputs["attention_mask"] = prompt_inputs["attention_mask"][:, -args.max_seq_len:]

        rollout_result = rollout_engine.rollout(
            prompt_ids=prompt_inputs["input_ids"],
            attention_mask=prompt_inputs["attention_mask"],
            num_generations=args.num_generations,
            max_new_tokens=args.max_gen_len,
            temperature=0.8,
        )
        outputs = rollout_result.output_ids
        completion_ids = rollout_result.completion_ids
        completions = rollout_result.completions
        old_per_token_logps = rollout_result.per_token_logps.to(args.device).detach()
        prompt_lens = rollout_result.prompt_lens.to(args.device)
        full_mask = (outputs != tokenizer.pad_token_id).long()
        logp_pos = prompt_lens.unsqueeze(1) - 1 + torch.arange(completion_ids.size(1), device=args.device).unsqueeze(0)
        full_mask.scatter_(1, logp_pos + 1, rollout_result.completion_mask.to(args.device, dtype=full_mask.dtype))

        rewards = calculate_rewards_mcq(golds * args.num_generations, completions).to(args.device)

        with autocast_ctx:
            res = model(outputs, attention_mask=full_mask)
            per_token_logps = F.log_softmax(res.logits[:, :-1, :], dim=-1).gather(2, outputs[:, 1:].unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)

        with torch.no_grad():
            ref_per_token_logps = F.log_softmax(ref_model(outputs, attention_mask=full_mask).logits[:, :-1, :], dim=-1).gather(2, outputs[:, 1:].unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)

        grouped_rewards = rewards.view(-1, args.num_generations)
        mean_r = grouped_rewards.mean(dim=1).repeat_interleave(args.num_generations)
        std_r = grouped_rewards.std(dim=1, unbiased=False).repeat_interleave(args.num_generations)
        advantages = (rewards - mean_r) / (std_r + 1e-4)

        completion_pad_mask = rollout_result.completion_mask.to(args.device).bool()
        is_eos = (completion_ids == tokenizer.eos_token_id) & completion_pad_mask
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1) - 1, dtype=torch.long, device=args.device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        completion_mask = ((torch.arange(is_eos.size(1), device=args.device).expand(is_eos.size(0), -1) <= eos_idx.unsqueeze(1)) & completion_pad_mask).int()

        kl_div = ref_per_token_logps - per_token_logps
        per_token_kl = torch.exp(kl_div) - kl_div - 1
        ratio = torch.exp(per_token_logps - old_per_token_logps)
        if args.loss_type == "cispo":
            clamped_ratio = torch.clamp(ratio, max=args.epsilon_high).detach()
            per_token_loss = -(clamped_ratio * advantages.unsqueeze(1) * per_token_logps - args.beta * per_token_kl)
        else:
            clipped_ratio = torch.clamp(ratio, 1 - args.epsilon, 1 + args.epsilon)
            per_token_loss = -(torch.min(ratio * advantages.unsqueeze(1),
                                         clipped_ratio * advantages.unsqueeze(1)) - args.beta * per_token_kl)
        policy_loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1).clamp(min=1)).mean()
        loss = policy_loss / args.accumulation_steps
        loss.backward()

        if step % args.accumulation_steps == 0 or step == iters:
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if step % args.log_interval == 0 or step == iters:
            correct = (rewards == 1.0).float().mean().item()
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), Reward: {rewards.mean().item():.4f}, '
                   f'Correct%: {100 * correct:.1f}, Actor Loss: {(loss.item() * args.accumulation_steps):.4f}, '
                   f'KL_ref: {((ref_per_token_logps - per_token_logps) * completion_mask).sum().item() / max(completion_mask.sum().item(), 1):.4f}, '
                   f'LR: {optimizer.param_groups[0]["lr"]:.8f}')

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}.pth'
            raw_model = getattr(model, '_orig_mod', model)
            torch.save({k: v.half().cpu() for k, v in raw_model.state_dict().items()}, ckp)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer,
                          epoch=epoch, step=step, wandb=None, save_dir='../checkpoints', scheduler=scheduler)
            model.train()

        if step % args.save_interval == 0 or step == iters: rollout_engine.update_policy(model)

        del prompt_inputs, outputs, completion_ids, per_token_logps, ref_per_token_logps
        del completions, rewards, grouped_rewards, mean_r, std_r, advantages, completion_mask, completion_pad_mask, prompt_lens, logp_pos


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GRPO with shuffled-verifiable MCQ reward")
    parser.add_argument("--save_dir", type=str, default="../out")
    parser.add_argument('--save_weight', default='grpo_mcq', type=str)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=100)
    parser.add_argument('--hidden_size', default=768, type=int)
    parser.add_argument('--num_hidden_layers', default=8, type=int)
    parser.add_argument("--max_seq_len", default=512, type=int)
    parser.add_argument("--max_gen_len", type=int, default=8)
    parser.add_argument("--data_path", type=str, default="../data/rl_mcq.v1.jsonl")
    parser.add_argument("--num_generations", type=int, default=8)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--loss_type", type=str, default="cispo", choices=["grpo", "cispo"])
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--epsilon_high", type=float, default=5.0)
    parser.add_argument('--from_weight', default='sft_exam_pathb', type=str)
    parser.add_argument("--tokenizer_path", type=str, default="../model_ms")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1])
    args = parser.parse_args()

    setup_seed(42)
    os.makedirs(args.save_dir, exist_ok=True)
    from transformers import AutoTokenizer as _AT
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers,
                               max_seq_len=args.max_seq_len + args.max_gen_len,
                               vocab_size=len(_AT.from_pretrained(args.tokenizer_path)))
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume == 1 else None

    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    args.dtype = resolve_dtype(args.dtype, args.device)
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(
        dtype=torch.bfloat16 if args.dtype == "bfloat16" else torch.float16)

    model, tokenizer = init_model(lm_config, args.from_weight, tokenizer_path=args.tokenizer_path, device=args.device)
    ref_model, _ = init_model(lm_config, args.from_weight, tokenizer_path=args.tokenizer_path, device=args.device)
    ref_model = ref_model.eval().requires_grad_(False)
    rollout_engine = create_rollout_engine(engine_type="torch", policy_model=model, tokenizer=tokenizer,
                                           device=args.device, autocast_ctx=autocast_ctx)
    train_ds = MCQRLDataset(args.data_path, tokenizer, max_length=lm_config.max_seq_len)
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    iters = len(DataLoader(train_ds, batch_size=args.batch_size))
    total_optimizer_steps = math.ceil(iters / args.accumulation_steps) * args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_optimizer_steps, eta_min=args.learning_rate / 10)

    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        scheduler.load_state_dict(ckp_data['scheduler'])
        start_epoch, start_step = ckp_data['epoch'], ckp_data.get('step', 0)

    rollout_engine.update_policy(model)
    for epoch in range(start_epoch, args.epochs):
        setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        grpo_train_epoch(epoch, loader, len(loader) + skip, rollout_engine, ref_model, start_step)
    Logger('GRPO-MCQ training complete')
