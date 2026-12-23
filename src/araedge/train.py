"""Pre-training entry point (generator MLM or ModernELECTRA discriminator).

    torchrun --nproc_per_node 2 -m araedge.train --config configs/gen_m.yaml
    torchrun --nproc_per_node 2 -m araedge.train --config configs/disc_m_phase1.yaml
    python -m araedge.train --config configs/smoke.yaml          # CPU / single GPU smoke test

Any config value can be overridden:  --set train.steps=1000 --set objective.window_weight=0.01
Re-running the same command resumes from the latest checkpoint in out_dir.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import time
from pathlib import Path

# must be set before the first CUDA allocation; avoids fragmentation OOMs with variable-length packed rows
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
import torch.distributed as dist

from .config import load_config, resolve_steps
from .corruption import temperature_fn
from .data import PackedBatches, Prefetcher
from .modeling import Discriminator, Generator, load_generator, make_config, save_model
from .objectives import ElectraObjective, MLMObjective, SpecialIds
from .optim import make_optimizer, make_scheduler


# ----------------------------------------------------------------------------- setup helpers
def setup_dist():
    if "RANK" in os.environ:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local = 0, 1, 0
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    return rank, world, device


def tokenizer_meta(cfg: dict) -> dict:
    syn = cfg["data"].get("synthetic")
    if syn:
        v = int(syn.get("vocab_size", 64000))
        return {"vocab_size": v, "pad_id": 0, "cls_id": 1, "sep_id": 2, "unk_id": 3, "mask_id": 4, "n_special": 5}
    return json.loads((Path(cfg["tokenizer"]) / "meta.json").read_text(encoding="utf-8"))


def log_line(path: Path, rec: dict, wb=None):
    print(json.dumps(rec), flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    if wb is not None:
        wb.log(rec, step=rec["step"])


def latest_checkpoint(out_dir: Path) -> Path | None:
    f = out_dir / "checkpoints" / "latest"
    if f.exists():
        p = out_dir / "checkpoints" / f.read_text().strip()
        if p.exists():
            return p
    return None


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. train.steps=100")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)

    rank, world, device = setup_dist()
    is_main = rank == 0
    torch.manual_seed(int(cfg.get("seed", 42)) + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(cfg["out_dir"])
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.resolved.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    meta = tokenizer_meta(cfg)
    ids = SpecialIds(meta)
    backend = cfg.get("backend", "flash")
    mcfg = dict(cfg["model"])
    n_layers = mcfg.pop("num_hidden_layers")
    tcfg, ocfg, dcfg = cfg["train"], cfg.get("objective", {}), cfg["data"]
    total_steps = resolve_steps(tcfg, dcfg, world)  # train.tokens (budget) overrides train.steps
    tokens_per_step = world * int(tcfg["grad_accum"]) * int(dcfg["micro_batch_tokens"])

    # ---------------------------------------------------------------- model + objective
    mode = cfg["mode"]
    if mode == "generator":
        gen = Generator(make_config(meta["vocab_size"], n_layers, backend, **mcfg), backend).to(device)
        released = gen
        objective = MLMObjective(gen, ids, float(ocfg.get("mask_prob", 0.3)), int(ocfg.get("logit_chunk", 8192)))
        gen_chunk = 0
    elif mode == "discriminator":
        gcfg = cfg["generator"]
        gen = load_generator(gcfg["checkpoint"], backend).to(device).eval()
        for p in gen.parameters():
            p.requires_grad_(False)
        disc = Discriminator(make_config(meta["vocab_size"], n_layers, backend, **mcfg), backend,
                             ocfg.get("window_combine", "interpolate")).to(device)
        if cfg.get("init_from"):
            sd = torch.load(Path(cfg["init_from"]) / "model.pt", map_location=device)
            disc.load_state_dict(sd)
            if is_main:
                print(f"[init] discriminator weights from {cfg['init_from']}")
        else:
            disc.init_embeddings_from(gen)
        released = disc
        objective = ElectraObjective(disc, gen, ids, ocfg)
        gen_chunk = int(gcfg.get("chunk_attention", 0) or 0)
    else:
        raise ValueError(f"mode must be generator|discriminator, got {mode!r}")

    if cfg.get("compile"):
        released.encoder.model = torch.compile(released.encoder.model)
    n_params = sum(p.numel() for p in released.encoder.parameters())
    model = objective
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(objective, device_ids=[device.index] if device.type == "cuda" else None)

    opt = make_optimizer(objective, tcfg)
    sched = make_scheduler(opt, tcfg, total_steps)
    tfn = temperature_fn(ocfg.get("temperature", {}), total_steps) if mode == "discriminator" else None

    # ---------------------------------------------------------------- resume
    step, data_state = 0, None
    ck = latest_checkpoint(out_dir)
    if ck is not None:
        st = torch.load(ck / "state.pt", map_location=device)
        objective.load_state_dict(st["model"], strict=False)
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        step = int(st["step"])
        dfile = ck / f"data_rank{rank}.json"
        data_state = json.loads(dfile.read_text()) if dfile.exists() else None
        if is_main:
            print(f"[resume] from {ck} at step {step}")

    source = PackedBatches(dcfg.get("rows"), cls_id=ids.cls, sep_id=ids.sep, rank=rank, world=world,
                           micro_tokens=int(dcfg["micro_batch_tokens"]), seed=int(dcfg.get("seed", cfg.get("seed", 42))),
                           gen_chunk=gen_chunk, state=data_state, synthetic=dcfg.get("synthetic") or None)
    loader = Prefetcher(source, device, int(dcfg.get("prefetch", 4)))

    wb = None
    if is_main and (cfg.get("wandb") or {}).get("project"):
        import wandb

        wb = wandb.init(project=cfg["wandb"]["project"], name=cfg.get("run_name") or out_dir.name, config=cfg,
                        resume="allow")
    if is_main:
        print(f"[setup] mode={mode} backend={backend} world={world} encoder params={n_params / 1e6:.1f}M "
              f"steps={total_steps} accum={tcfg['grad_accum']} micro_tokens={dcfg['micro_batch_tokens']} "
              f"tokens/step={tokens_per_step / 1e6:.2f}M planned={total_steps * tokens_per_step / 1e9:.2f}B tokens")

    # ---------------------------------------------------------------- loop
    accum = int(tcfg["grad_accum"])
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    log_every, save_every = int(tcfg.get("log_every", 20)), int(tcfg.get("save_every", 2000))
    diag_every = int(ocfg.get("diag_every", 0) or 0)
    grad_clip = float(tcfg.get("grad_clip", 0) or 0)
    sums: dict[str, float] = {}
    tok_count, t0 = 0, time.time()
    last_state = data_state
    objective.train()

    while step < total_steps:
        temp = tfn(step) if tfn else None
        for micro in range(accum):
            batch = loader.next()
            last_state = batch["state"]
            sync = contextlib.nullcontext() if (world == 1 or micro == accum - 1) else model.no_sync()
            with sync:
                with amp:
                    out = model(batch, temp) if mode == "discriminator" else model(batch, step)
                (out["loss"] / accum).backward()
            if (step + 1) % log_every == 0:  # only sync metrics to the host on logging steps
                for k, v in out.items():
                    if k != "n_targets":
                        sums[k] = sums.get(k, 0.0) + float(v.detach())
            tok_count += batch["n_tokens"]
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(objective.parameters(), grad_clip)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % log_every == 0:
            dt = time.time() - t0
            stats = torch.tensor([tok_count, dt], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(stats)
            g0 = opt.param_groups[0]
            rec = {"step": step, "lr": g0["lr"] / g0.get("lr_mult", 1.0),
                   "tok_per_s": round(stats[0].item() / (stats[1].item() / world))}
            rec.update({k: v / accum for k, v in sums.items()})
            if temp is not None:
                rec["temperature"] = temp
            if device.type == "cuda":  # peak since start, this rank (rank 0 is the one logged)
                rec["mem_GB"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
            if diag_every and step % diag_every == 0 and mode == "discriminator":
                objective.disc.eval()
                with amp:
                    rec.update(objective.diagnostic(loader.next()))
                objective.disc.train()
            if is_main:
                log_line(out_dir / "log.jsonl", rec, wb)
            sums, tok_count, t0 = {}, 0, time.time()

        if step % save_every == 0 or step == total_steps:
            save_checkpoint(out_dir, step, objective, opt, sched, last_state, rank, world, is_main,
                            int(tcfg.get("keep_last", 3)))

    if is_main:
        save_model(released, out_dir / "final", {"mode": mode, "step": step, "tokenizer": cfg.get("tokenizer"),
                                                 "config": cfg})
        print(f"[done] saved {out_dir / 'final'}")
    loader.close()
    if dist.is_initialized():  # torchrun initialises a process group even for one GPU
        if world > 1:
            dist.barrier()
        dist.destroy_process_group()


def save_checkpoint(out_dir, step, objective, opt, sched, data_state, rank, world, is_main, keep_last):
    ck = out_dir / "checkpoints" / f"step_{step:07d}"
    if is_main:
        ck.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()
    (ck / f"data_rank{rank}.json").write_text(json.dumps(data_state or {}))
    if is_main:
        torch.save({"model": objective.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "step": step}, ck / "state.pt")
    if world > 1:
        dist.barrier()
    if is_main:
        (out_dir / "checkpoints" / "latest").write_text(ck.name)
        olds = sorted((out_dir / "checkpoints").glob("step_*"))[:-keep_last]
        for o in olds:
            shutil.rmtree(o, ignore_errors=True)


if __name__ == "__main__":
    main()
