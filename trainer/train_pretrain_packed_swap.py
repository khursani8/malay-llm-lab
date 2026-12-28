import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import time
import warnings
import torch
import torch.nn.functional as F
import math
from muon import Muon  # Q26: Newton-Schulz orthogonalized momentum (2D weights)
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_minimind_packed import MiniMindConfig, MiniMindForCausalLM
from dataset.packed_dataset import PackedPretrainDataset, packed_collate
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, SkipBatchSampler, resolve_dtype, get_model_params

warnings.filterwarnings('ignore')


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    start_time = time.time()
    for step, (input_ids, labels, position_ids, attn_mask) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        position_ids = position_ids.to(args.device)
        attn_mask = attn_mask.to(args.device)
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
        _target = getattr(train_epoch, '_active', None) or optimizer
        for param_group in _target.param_groups:
            param_group['lr'] = lr * param_group.get('lr_scale', 1.0)

        with autocast_ctx:
            res = model(input_ids, labels=labels, position_ids=position_ids, attention_mask=attn_mask)
            loss = res.loss + res.aux_loss
            loss = loss / args.accumulation_steps

        scaler.scale(loss).backward()

        if step % args.accumulation_steps == 0 or step == iters:
            if args.max_steps and step >= args.max_steps:
                Logger(f'calibration stop at step {step}')
                return
            # Q28: swap the ACTIVE optimizer at the switch step, phase-2 built
            # lazily with FULL coverage (fresh state by design — the transition
            # cost is part of what's measured):
            #   muon_first: phase1 Muon(matrices)+AdamW(rest) -> phase2 AdamW(all, fresh)
            #   adam_first: phase1 AdamW(all)                -> phase2 Muon(fresh)+AdamW(rest, fresh)
            if args.swap_at and step >= args.swap_at and not getattr(train_epoch, '_swapped', False):
                train_epoch._swapped = True
                if args.swap_order == 'muon_first':
                    train_epoch._active = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
                else:
                    mats = [p for n, p in model.named_parameters() if p.ndim == 2 and 'embed' not in n and p.requires_grad]
                    _mi = set(id(x) for x in mats)
                    rest = [p for n, p in model.named_parameters() if id(p) not in _mi and p.requires_grad]
                    m2 = Muon(mats, lr=args.muon_lr, momentum=0.95, weight_decay=args.weight_decay)
                    m2.param_groups[0]['lr_scale'] = args.muon_lr / args.learning_rate
                    a2 = optim.AdamW(rest, lr=args.learning_rate, weight_decay=args.weight_decay)
                    train_epoch._active = _Combined(m2, a2)
                Logger(f'SWAP step={step}: order={args.swap_order}, phase-2 fresh optimizers engaged')
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            scaler.step(train_epoch._active if hasattr(train_epoch, '_active') else optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        if step % args.norm_log_interval == 0 and step > 0:
            with torch.no_grad():
                try:
                    w = model.model.layers[0].mlp.gate_proj.weight
                    wn = w.norm().item()
                    lrn = lr / wn
                    dtheta = -1.0
                    if hasattr(train_epoch, '_prev') and train_epoch._prev is not None and train_epoch._prev.shape == w.shape:
                        cos = F.cosine_similarity(w.flatten(), train_epoch._prev.flatten(), dim=0).item()
                        dtheta = math.degrees(math.acos(min(max(cos, -1.0), 1.0)))
                    train_epoch._prev = w.detach().clone()
                    Logger(f'NORMLOG step={step} ‖W‖={wn:.3f} lr/‖W‖={lrn:.2e} Δθ={dtheta:.4f} lr={lr:.2e}')
                except Exception as e:
                    Logger(f'NORMLOG step={step} error={str(e)[:50]}')

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir=args.ckpt_dir)
            model.train()
            del state_dict

        del input_ids, labels, position_ids, attn_mask, res, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind Pretraining")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument("--ckpt_dir", type=str, default="../checkpoints", help="断点续训目录（Colab上指向Drive）")
    parser.add_argument('--save_weight', default='pretrain', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="初始学习率")
    parser.add_argument("--muon_lr", type=float, default=0.02, help="Muon lr for 2D weights (calibrate to matched Δθ)")
    parser.add_argument("--max_steps", type=int, default=0, help=">0: stop after N optimizer steps (calibration runs)")
    parser.add_argument("--swap_at", type=int, default=0, help="Q28: step to swap optimizers at")
    parser.add_argument("--swap_order", type=str, default="muon_first", choices=["muon_first", "adam_first"])
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="线性warmup占总步数比例，0为关闭")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=0, help="数据加载线程数（packed版默认0：打包后的窗口已在内存，worker需pickle整个数据集）")
    parser.add_argument("--accumulation_steps", type=int, default=8, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay (default = PyTorch/minimind inherited 0.01)")
    parser.add_argument("--norm_log_interval", type=int, default=50, help="每N步记录一次‖W‖/Δθ/lr-per-norm")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=1000, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--dropout', default=0.0, type=float, help="dropout rate (exp/007)")
    parser.add_argument('--dropout_attn', default=None, type=float, help="per-layer attention dropout")
    parser.add_argument('--dropout_mlp', default=None, type=float, help="per-layer MLP dropout")
    parser.add_argument('--dropout_emb', default=None, type=float, help="per-layer embedding dropout")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=340, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--seed', default=42, type=int, help="随机种子（DDP下每个rank为seed+rank，每轮为seed+epoch）")
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_t2t_mini.jsonl", help="预训练数据路径")
    parser.add_argument("--dataset_cache", type=str, default=None, help="打包数据集npz缓存路径(存在则秒加载,不存在则构建后写入)")
    parser.add_argument("--tokenizer_path", type=str, default="../model", help="tokenizer路径")
    parser.add_argument('--from_weight', default='none', type=str, help="基于哪个权重训练，为none则从头开始")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Pretrain", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    from transformers import AutoTokenizer as _AT
    _dc = None
    if args.dropout_attn is not None or args.dropout_mlp is not None or args.dropout_emb is not None:
        _dc = {"attention": args.dropout_attn if args.dropout_attn is not None else args.dropout,
               "mlp": args.dropout_mlp if args.dropout_mlp is not None else args.dropout,
               "embedding": args.dropout_emb if args.dropout_emb is not None else args.dropout}
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers,
                               use_moe=bool(args.use_moe), vocab_size=len(_AT.from_pretrained(args.tokenizer_path)),
                               dropout=args.dropout, dropout_config=_dc)
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir=args.ckpt_dir) if args.from_resume==1 else None
    
    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    args.dtype = resolve_dtype(args.dtype, args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. 配wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"MiniMind-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. 定义模型、数据、优化器（packed版：直接构建packed模型，不经init_model） ==========
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    model = MiniMindForCausalLM(lm_config)
    if args.from_weight != 'none':
        weights = torch.load(f'{args.save_dir}/{args.from_weight}_{lm_config.hidden_size}.pth', map_location=args.device)
        model.load_state_dict(weights, strict=False)
    get_model_params(model, lm_config)
    Logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    model = model.to(args.device)
    train_ds = PackedPretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len, cache_path=args.dataset_cache)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    # Q26: Muon on 2D matrix weights (attention + MLP projections), AdamW on
    # embeddings / tied head / norms / scalars. lr_scale keeps the shared
    # cosine schedule proportional per group (fair-comparison protocol).
    muon_params, adam_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and 'embed' not in n:
            muon_params.append(p)
        else:
            adam_params.append(p)
    muon_opt = Muon(muon_params, lr=args.muon_lr, momentum=0.95,
                    weight_decay=args.weight_decay)
    adam_opt = optim.AdamW(adam_params, lr=args.learning_rate, weight_decay=args.weight_decay)
    muon_opt.param_groups[0]['lr_scale'] = args.muon_lr / args.learning_rate

    class _Combined(torch.optim.Optimizer):
        def __init__(self, *opts):
            self.opts = opts
        @property
        def param_groups(self):
            gs = []
            for o in self.opts:
                gs.extend(o.param_groups)
            return gs
        def zero_grad(self, set_to_none=True):
            for o in self.opts:
                o.zero_grad(set_to_none=set_to_none)
        def step(self, closure=None):
            for o in self.opts:
                o.step()
    if args.swap_order == 'adam_first':
        # Q28 arm 2 phase 1: plain full AdamW (matches the control recipe);
        # the swap block builds fresh Muon+AdamW at swap_at
        optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    else:
        optimizer = _Combined(muon_opt, adam_opt)
    
    # ========== 6. 从ckp恢复状态 ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        if ckp_data.get('scaler'): scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 7. 编译和分布式包装 ==========
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 8. 开始训练 ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(args.seed + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True, collate_fn=packed_collate)
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)
    
    # ========== 9. 清理分布进程 ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()