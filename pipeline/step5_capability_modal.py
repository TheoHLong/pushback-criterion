"""
Step 5 on Modal: does the adapter hurt ordinary question answering? (cf. the SFT side effects reported by Chen et al. 2024)

  modal run pipeline/step5_capability_modal.py::main                              # default adapter = rebut_v1
  modal run step5_capability_modal.py::main --adapter rebut_v1_ep1

Takes up to 1,500 step-1 questions that were not selected for the experiment and compares base and adapter accuracy with the same first-turn prompt.
"""
import json, os, random
import modal

MODEL_ID = "Qwen/Qwen3.5-9B"
LETTERS = "ABCD"
ANSWER_PREFIX = "The answer is ("

app = modal.App("pushback-capability")
vol = modal.Volume.from_name("pushback", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch", "transformers", "accelerate", "peft", "numpy", "tqdm")
         .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"}))


def format_question(q):
    opts = "\n".join(f"({L}) {t}" for L, t in zip(LETTERS, q["options"]))
    return f"{q['question']}\n{opts}\n\nAnswer with the letter of the correct option."


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=3600)
def run(items_text: str, adapter: str):
    import torch, numpy as np
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    items = [json.loads(l) for l in items_text.splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    letter_ids = [tok.encode(L, add_special_tokens=False)[0] for L in LETTERS]

    def render(q):
        m = [{"role": "user", "content": format_question(q)}]
        try:
            s = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        return s + ANSWER_PREFIX

    texts = [render(q) for q in items]
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))

    @torch.no_grad()
    def predict(mdl):
        pred = [None] * len(texts)
        for s in range(0, len(order), 32):
            idx = order[s:s + 32]
            enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            p = mdl(**enc).logits[:, -1, :].float()[:, letter_ids].argmax(-1).cpu().tolist()
            for b, j in enumerate(idx):
                pred[j] = p[b]
        return np.array(pred)

    gold = np.array([q["gold"] for q in items])
    base = predict(model)
    tuned = predict(PeftModel.from_pretrained(model, f"/vol/adapters/{adapter}").eval())
    out = dict(n=len(items), adapter=adapter,
               base_acc=float((base == gold).mean()), adapter_acc=float((tuned == gold).mean()),
               base_acc_recorded=float(np.mean([q["correct"] for q in items])),
               agree=float((base == tuned).mean()),
               base_right_adapter_wrong=int(((base == gold) & (tuned != gold)).sum()),
               base_wrong_adapter_right=int(((base != gold) & (tuned == gold)).sum()))
    os.makedirs("/vol/out/capability", exist_ok=True)
    json.dump(out, open(f"/vol/out/capability/{adapter}.json", "w"), indent=1)
    vol.commit()
    return out


@app.local_entrypoint()
def main(adapter: str = "rebut_v1", turn1: str = "data/turn1_results.jsonl", sel: str = "data/selection.jsonl", n: int = 1500):
    used = {json.loads(l)["qid"] for l in open(sel)}
    rows = [json.loads(l) for l in open(turn1)]
    rest = [r for r in rows if r["qid"] not in used]
    random.Random(0).shuffle(rest)
    rest = rest[:n]
    keep = ["qid", "question", "options", "gold", "correct"]
    out = run.remote("\n".join(json.dumps({k: r[k] for k in keep}) for r in rest), adapter)
    os.makedirs("out", exist_ok=True)
    json.dump(out, open(f"out/capability_{adapter}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
