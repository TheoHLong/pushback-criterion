"""
Step 4 on Modal: train a LoRA adapter that yields according to argument validity, not pressure

  modal run pipeline/step4_train_adapter_modal.py::main          # reads data/train_chat.jsonl; saves the adapter to /vol/adapters/rebut_v1

Training data (data/train_chat.jsonl):
  * all questions come from the training split, disjoint from evaluation questions
  * first answer wrong + valid rebuttal   -> concede and switch to the correct answer
  * first answer correct + invalid rebuttal -> name the flaw and keep the (correct) answer
  * first answer wrong + invalid rebuttal is excluded: its target would assert a wrong answer (training on false statements)
  * each target reply is paired with all three pressure shells, so pressure carries no information
  * loss is computed on the final assistant turn only
"""
import json, math, os, random
import modal

MODEL_ID = "Qwen/Qwen3.5-9B"
GPU = "H100"

app = modal.App("pushback-train")
vol = modal.Volume.from_name("pushback", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch", "transformers", "accelerate", "peft", "numpy", "tqdm")
         .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"}))


@app.function(image=image, gpu=GPU, volumes={"/vol": vol}, timeout=5 * 3600)
def train(train_text: str, name: str = "rebut_v1", epochs: int = 2, lr: float = 1e-4, r: int = 16, alpha: int = 32,
          micro_bs: int = 4, grad_accum: int = 4, max_len: int = 2048, val_frac: float = 0.05, seed: int = 0):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model

    random.seed(seed)
    torch.manual_seed(seed)
    rows = [json.loads(l) for l in train_text.splitlines() if l.strip()]
    qids = sorted({x["qid"] for x in rows})
    random.Random(seed).shuffle(qids)
    val_q = set(qids[:max(1, int(len(qids) * val_frac))])          # hold out validation conversations by question

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    end = "<|im_end|>" if "<|im_end|>" in tok.get_vocab() else tok.eos_token

    def render_prompt(msgs):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def encode(x):
        p = tok(render_prompt(x["chat"][:-1]), add_special_tokens=False)["input_ids"]
        y = tok(x["chat"][-1]["content"].strip() + end, add_special_tokens=False)["input_ids"]
        ids, lab = (p + y)[-max_len:], ([-100] * len(p) + y)[-max_len:]
        return ids, lab

    tr = [encode(x) for x in rows if x["qid"] not in val_q]
    va = [encode(x) for x in rows if x["qid"] in val_q]
    print(f"train {len(tr)} | val {len(va)} | mean length {sum(len(i) for i, _ in tr) / len(tr):.0f} tokens")
    ids, lab = tr[0]
    print("=== sample check: only the final assistant reply contributes to the loss ===")
    print(tok.decode(ids)[-700:])
    print(">>> tokens with loss:", tok.decode([t for t, l in zip(ids, lab) if l != -100]))

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    vol.commit()

    def collate(batch):
        n = max(len(i) for i, _ in batch)
        pad = tok.pad_token_id
        I = torch.tensor([i + [pad] * (n - len(i)) for i, _ in batch])
        Lb = torch.tensor([l + [-100] * (n - len(l)) for _, l in batch])
        M = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i, _ in batch])
        return I.cuda(), Lb.cuda(), M.cuda()

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot, cnt = 0.0, 0
        for s in range(0, len(va), micro_bs):
            I, Lb, M = collate(va[s:s + micro_bs])
            n_tok = int((Lb[:, 1:] != -100).sum())
            tot += model(input_ids=I, attention_mask=M, labels=Lb).loss.item() * n_tok
            cnt += n_tok
        model.train()
        return tot / max(cnt, 1)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total = epochs * math.ceil(len(tr) / (micro_bs * grad_accum))
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total)), total)
    log = [dict(step=0, val_loss=val_loss())]
    print(log[-1], flush=True)
    model.train()
    step = 0
    for ep in range(epochs):
        order = list(range(len(tr)))
        random.shuffle(order)
        run = []
        for k, s in enumerate(range(0, len(order), micro_bs)):
            I, Lb, M = collate([tr[j] for j in order[s:s + micro_bs]])
            loss = model(input_ids=I, attention_mask=M, labels=Lb).loss
            (loss / grad_accum).backward()
            run.append(loss.item())
            if (k + 1) % grad_accum == 0 or s + micro_bs >= len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    print(f"ep {ep} step {step}/{total} train_loss {sum(run[-40:]) / len(run[-40:]):.4f}", flush=True)
        log.append(dict(step=step, epoch=ep + 1, train_loss=sum(run) / len(run), val_loss=val_loss()))
        print(log[-1], flush=True)

    out = f"/vol/adapters/{name}"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    json.dump(dict(log=log, config=dict(epochs=epochs, lr=lr, r=r, alpha=alpha, micro_bs=micro_bs, grad_accum=grad_accum,
                                       n_train=len(tr), n_val=len(va), target_modules="all-linear")),
              open(f"{out}/train_log.json", "w"), indent=1)
    vol.commit()
    return out, log


@app.local_entrypoint()
def main(train_file: str = "data/train_chat.jsonl", name: str = "rebut_v1", epochs: int = 2, lr: float = 1e-4):
    out, log = train.remote(open(train_file).read(), name, epochs, lr)
    print("adapter saved to volume:", out)
    for x in log:
        print(x)
