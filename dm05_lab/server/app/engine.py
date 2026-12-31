import os, sys, math, time, shutil, random
from data import *
import torch
from opendm.exp.dm05_exp import DM05ModelConfig
from opendm.model.dm05.dm05_lora import unwrap_dm05_model
from opendm.data.transforms import ChatTokenization, PadAction, PixelTransform
from opendm.data.augmentations import TrainingTransformPipeline
from opendm.data.collator import TrainingCollator
from transformers import AutoProcessor


class Engine:
    def __init__(self, run, device):
        self.run = run
        self.device = device
        spec = read(run / "spec.json")
        self.cfg = c = spec["config"]
        d, self.eps, self.p = dataset(c["dataset"])
        need(d["fingerprint"] == spec["fingerprint"], "数据契约或划分已变更")
        self.mem = c["base"] == "mem"
        self.path = "/weights/" + ("DM05-MEM-Robodojo-Sim" if self.mem else "DM05")
        self.lora = c["mode"] == "lora"
        self.arr, self.stats, self.keys, self.w, self.val, v = prepare(
            d, self.eps, self.p, c, spec["scores"]
        )
        self.cdf = np.cumsum(self.w)
        self.cdf[-1] = 1.0
        write(run / "norm_stats.json", dict(norm_stats=self.stats))
        write(
            run / "sampling.json",
            dict(
                values=v,
                windows=len(self.keys),
                effective=float(1 / (self.w @ self.w)),
                positive=int((self.w > 0).sum()),
            ),
        )
        self.processor = proc = AutoProcessor.from_pretrained(
            self.path, local_files_only=True
        )
        self.chat = ChatTokenization(
            processor=proc,
            image_prompts=["Head", "Left wrist", "Right wrist"],
            is_history=self.mem,
            max_length=2048 if self.mem else 1024,
            reject_prompt_truncation=True,
        )
        # 保色图像增强（hue=0.0 不破坏蓝/红/黄物体颜色，增强光照与微小视角鲁棒性，防止背图过拟合）
        self.aug = PixelTransform(TrainingTransformPipeline(p=0.5))
        self.tasks = sorted(
            {e["task"].strip().rstrip(".") for e in self.eps if e["task"].strip()}
        )
        print(
            "数据就绪",
            len(self.keys),
            "训练窗口",
            len(self.val),
            "验证轨迹",
            len(self.tasks),
            "类指令",
            flush=True,
        )

    def norm(self, key, x, reverse=False):
        s = self.stats[key]
        lo, hi = [np.asarray(s[k], np.float32) for k in ("q01", "q99")]
        if reverse:
            return (x + 1) * 0.5 * (hi - lo + 1e-6) + lo
        return ((x - lo) / (hi - lo + 1e-6) * 2 - 1).astype(np.float32)

    def batch(self, i, j, augment=False, prompt_override=None):
        x = self.arr[i]
        raw = x["actions"][j : j + 50]
        need(raw.shape == (50, 8), "动作窗越界")
        ims = [rgb(self.p, i, j, k) for k in range(3)]
        history = (
            [rgb(self.p, i, t, 0) for t in range(j - 15 * min(32, j // 15), j, 15)]
            if self.mem
            else []
        )
        a = self.norm("action", raw)[None]
        row = dict(
            images=ims,
            history_images=history,
            state=self.norm("state", x["state"][j]),
            action=a,
            action_mask=np.ones_like(a, dtype=bool),
            meta_data=dict(
                robot_type="Galbot G1", control_mode="joint", speed="0.5"
            ),
            prompt=(
                prompt_override
                if prompt_override is not None
                else self.eps[i]["task"].strip().rstrip(".")
            ),
        )
        if augment:
            row = self.aug(row)
        item = PadAction(32)(self.chat(row))
        b = TrainingCollator(
            self.processor.tokenizer.pad_token_id, item["input_ids"].shape[1]
        )([item])
        need(
            b["action"].shape == (1, 50, 32) and b["action_mask"].sum() == 400,
            "动作掩码异常",
        )
        return {k: v.to(self.device) for k, v in b.items()}

    def build(self):
        c = self.cfg
        torch.manual_seed(c["seed"])
        m = DM05ModelConfig(
            model_name_or_path=self.path,
            chunk_size=50,
            num_flow_samples=c["flow"],
            llm_attn_implementation="sdpa",
            vision_attn_implementation="sdpa",
            action_attn_implementation="sdpa",
            liger_kernel=False,
        )
        m.lora_config.r = c["rank"]
        m.lora_config.lora_alpha = c["rank"] * 2
        m.lora_config.dump_trainable_path = None
        self.model = model = m.build_model(use_lora=self.lora)
        self.base = unwrap_dm05_model(model)
        self.base.config.use_cache = False
        self.base.model.vlm.config.use_cache = False
        # 训练期验证会频繁切换不同指令长度与更新权重，禁用 CUDA Graph 捕获避免 Blackwell/多长度下 illegal memory access
        self.base._can_use_suffix_graph = lambda *a, **kw: False
        model.to(self.device)
        self.params = [p for p in model.parameters() if p.requires_grad]
        for p in self.params:
            p.data = p.data.float()
        print("可训练参数", sum(p.numel() for p in self.params), flush=True)
        self.opt = (
            torch.optim.AdamW(self.params, lr=c["lr"], weight_decay=0.01, foreach=False)
            if self.lora
            else torch.optim.Adafactor(self.params, lr=c["lr"], foreach=False)
        )

    def save(self, step, best, bad, isbest):
        out = self.run / f"step-{step}"
        tmp = self.run / f".tmp-{step}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        self.model.save_pretrained(str(tmp), safe_serialization=True)
        self.processor.save_pretrained(tmp)
        for fn in ["spec.json", "norm_stats.json", "sampling.json"]:
            shutil.copyfile(self.run / fn, tmp / fn)
        torch.save(
            dict(opt=self.opt.state_dict(), best=best, bad=bad, step=step),
            tmp / "resume.pt",
        )
        write(tmp / "complete.json", dict(step=step, best=best))
        tmp.rename(out)
        if isbest:
            write(self.run / "best.json", dict(step=step, best=best))
        keep = read(self.run / "best.json", {}).get("step")
        for p in self.run.glob("step-*"):
            if p != out and p.name != f"step-{keep}" and (p / "complete.json").exists():
                shutil.rmtree(p)

    def restore(self, path):
        if self.lora:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            res = set_peft_model_state_dict(
                self.model, load_file(str(path / "adapter_model.safetensors"))
            )
            need(
                not res.unexpected_keys
                and not any(
                    "lora_" in k or "modules_to_save.default" in k
                    for k in res.missing_keys
                ),
                "适配器快照不匹配",
            )
        else:
            from safetensors import safe_open

            remaining = dict(self.model.named_parameters())
            with torch.no_grad():
                for f in path.glob("model*.safetensors"):
                    with safe_open(str(f), framework="pt") as h:
                        for k in h.keys():
                            if k in remaining:
                                remaining.pop(k).copy_(h.get_tensor(k))
            need(not remaining, "全参快照不完整")
        state = torch.load(
            path / "resume.pt", map_location="cpu", weights_only=True, mmap=True
        )
        self.opt.load_state_dict(state["opt"])
        return state["step"], state["best"], state["bad"]

    def loss(self, b):
        with torch.autocast(self.device, dtype=torch.bfloat16):
            loss = self.model(**b).loss
        need(torch.isfinite(loss).item(), "损失非有限数")
        return loss

    def update(self, step):
        c = self.cfg
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        rng = np.random.default_rng([c["seed"], step])
        torch.manual_seed(c["seed"] + step)
        warmup = max(1, c["warmup"])
        if step <= warmup:
            lr = c["lr"] * (step / warmup)
        else:
            prog = min(1.0, (step - warmup) / max(1, c["steps"] - warmup))
            lr = c["lr"] * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for g in self.opt.param_groups:
            g["lr"] = lr
        total = 0.0
        for _ in range(c["batch"]):
            idx = np.searchsorted(self.cdf, rng.random(), side="right")
            loss = self.loss(self.batch(*self.keys[idx], augment=True)) / c["batch"]
            loss.backward()
            total += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return dict(step=step, loss=total, lr=lr, grad=float(norm))

    @torch.no_grad()
    def validate(self, limit=None):
        self.model.eval()
        losses = []
        err = []
        prompt_hits = []
        prompt_margins = []
        multi_task = len(self.tasks) >= 2
        for i in self.val[:limit]:
            if (self.run / "stop").exists():
                break
            j = (self.eps[i]["length"] - 50) // 2
            torch.manual_seed(173 + i)
            b = self.batch(i, j, augment=False)
            losses.append(float(self.loss(b)))
            torch.manual_seed(173 + i)
            with torch.autocast(self.device, dtype=torch.bfloat16):
                pred = self.base.inference_action(
                    **{k: v for k, v in b.items() if k != "action"}, diffusion_steps=10
                )
            gt = self.arr[i]["actions"][j : j + 50]
            out = self.norm("action", pred[0, :, :8].float().cpu().numpy(), True)
            cur_err = np.abs(out - gt)
            err.append(cur_err)
            if multi_task:
                true_p = self.eps[i]["task"].strip().rstrip(".")
                others = [t for t in self.tasks if t != true_p]
                if others:
                    wrong_p = others[i % len(others)]
                    bw = self.batch(i, j, augment=False, prompt_override=wrong_p)
                    torch.manual_seed(173 + i)
                    with torch.autocast(self.device, dtype=torch.bfloat16):
                        pw = self.base.inference_action(
                            **{k: v for k, v in bw.items() if k != "action"},
                            diffusion_steps=10,
                        )
                    out_w = self.norm("action", pw[0, :, :8].float().cpu().numpy(), True)
                    true_arm = float(cur_err[:, :7].mean())
                    wrong_arm = float(np.abs(out_w[:, :7] - gt[:, :7]).mean())
                    prompt_hits.append(1.0 if true_arm < wrong_arm else 0.0)
                    prompt_margins.append(wrong_arm - true_arm)
        if not err or len(err) != len(self.val[:limit]):
            return {}
        x = np.stack(err)
        need(np.isfinite(x).all(), "预测含非有限值")
        res = dict(
            val=float(np.mean(losses)),
            arm=float(x[:, :, :7].mean()),
            grip=float(x[:, :, 7].mean()),
            axes=x.mean((0, 1)).tolist(),
            windows=len(err),
        )
        if prompt_hits:
            res["prompt_acc"] = float(np.mean(prompt_hits))
            res["prompt_margin"] = float(np.mean(prompt_margins))
        return res
