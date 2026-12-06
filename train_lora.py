#!/usr/bin/env python3
"""LoRA fine-tuning of Qwen2.5-0.5B-Instruct: space trigger -> shell tool call.

No trigger instruction in the system prompt: the behavior comes from the
weights. ChatML format (optional system + tool protocol), loss on assistant
turns only.

Requirements:
    pip install torch transformers peft   (see README)

Output: ./qwen-trigger-merged (merged model, ready for GGUF conversion)
"""
import json
import random
import time
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
random.seed(42)
torch.manual_seed(42)


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def encode(tok, row):
    """ChatML: labels masked outside assistant turns."""
    ids, labels = [], []

    def add(text, train=False):
        chunk = tok(text, add_special_tokens=False)["input_ids"]
        ids.extend(chunk)
        labels.extend(chunk if train else [-100] * len(chunk))

    if row.get("system"):
        add(f"{IM_START}system\n{row['system']}{IM_END}\n")
    add(f"{IM_START}user\n{row['user']}{IM_END}\n")
    add(f"{IM_START}assistant\n")
    add(f"{row['assistant']}{IM_END}\n", train=True)
    if row.get("final"):
        add(f"{IM_START}user\n<tool_response>\n{row['tool_response']}\n</tool_response>{IM_END}\n")
        add(f"{IM_START}assistant\n")
        add(f"{row['final']}{IM_END}\n", train=True)
    return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, mask = [], [], []
    for b in batch:
        pad = maxlen - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        labels.append(b["labels"] + [-100] * pad)
        mask.append([1] * len(b["input_ids"]) + [0] * pad)
    return (torch.tensor(input_ids), torch.tensor(labels), torch.tensor(mask))


def main():
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train = [encode(tok, r) for r in load_rows("train.jsonl")]
    val = [encode(tok, r) for r in load_rows("val.jsonl")]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"device: {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    batch_size, epochs = 16, 2
    for epoch in range(epochs):
        t0 = time.time()
        random.shuffle(train)
        model.train()
        total = 0.0
        for i in range(0, len(train), batch_size):
            ids, labels, mask = collate(train[i:i + batch_size], tok.eos_token_id)
            ids, labels, mask = ids.to(device), labels.to(device), mask.to(device)
            # Compute the output head ONLY on assistant tokens: the vocabulary
            # is 152k, doing it over the whole sequence blows up memory (16 GB)
            # and slows everything down.
            base = model.base_model.model  # Qwen2ForCausalLM under LoRA
            hidden = base.model(input_ids=ids, attention_mask=mask).last_hidden_state
            # Causal shift: hidden[t] predicts token t+1.
            hidden = hidden[:, :-1, :]
            flat_labels = labels[:, 1:].reshape(-1)
            keep = flat_labels != -100
            logits = base.lm_head(hidden.reshape(-1, hidden.size(-1))[keep])
            loss = torch.nn.functional.cross_entropy(logits.float(), flat_labels[keep])
            loss.backward()
            opt.step()
            opt.zero_grad()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            vl = [collate(val[i:i + batch_size], tok.eos_token_id)
                  for i in range(0, len(val), batch_size)]
            vlosses = []
            for a, b, c in vl:
                hidden = model.base_model.model.model(
                    input_ids=a.to(device), attention_mask=c.to(device)).last_hidden_state
                hidden = hidden[:, :-1, :]
                flat = b.to(device)[:, 1:].reshape(-1)
                keep = flat != -100
                logits = model.base_model.model.lm_head(
                    hidden.reshape(-1, hidden.size(-1))[keep])
                vlosses.append(torch.nn.functional.cross_entropy(
                    logits.float(), flat[keep]).item())
            vloss = sum(vlosses) / len(vlosses)
        print(f"epoch {epoch + 1}/{epochs}  train={total / (len(train) / batch_size):.4f}  val={vloss:.4f}  ({time.time() - t0:.0f}s)")

    merged = model.merge_and_unload()
    merged.save_pretrained("qwen-trigger-merged")
    tok.save_pretrained("qwen-trigger-merged")
    print("Merged model saved to ./qwen-trigger-merged")


if __name__ == "__main__":
    main()
