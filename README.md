# LLaMA 2 7B Medical QA Fine-Tuning (QLoRA)

Fine-tuning of **LLaMA 2 7B Chat** on the MedQuad medical Q&A dataset using **QLoRA (4-bit quantization + LoRA)** for memory-efficient supervised fine-tuning on a single GPU.

The fine-tuned model is available on Hugging Face: [`maharjanabeeral/llama2-7b-medical-finetuned-qlora`](https://huggingface.co/maharjanabeeral/llama2-7b-medical-finetuned-qlora)

---

## Overview

| Item | Detail |
|---|---|
| Base model | `unsloth/llama-2-7b-chat` |
| Dataset | `keivalya/MedQuad-MedicalQnADataset` |
| Fine-tuning method | QLoRA (4-bit NF4 + LoRA adapters) |
| LoRA rank / alpha | 16 / 32 |
| LoRA target modules | `q_proj`, `v_proj` |
| Max sequence length | 512 tokens (final run) |
| Training epochs | 2 (final run) |
| Optimizer | `paged_adamw_32bit` |
| Precision | bfloat16 |

---

## Dataset

**MedQuad – Medical Q&A Dataset** ([keivalya/MedQuad-MedicalQnADataset](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset))

Each example contains a `qtype` (e.g., `symptoms`, `treatment`, `causes`), a `Question`, and an `Answer`. The dataset is formatted into the **LLaMA 2 Chat instruction template**:

```
<s>[INST] <<SYS>>
You are a knowledgeable and compassionate medical assistant. Provide accurate,
evidence-based answers to medical questions. Always recommend consulting a
healthcare professional for personal medical advice.
<</SYS>>

[Question type: {qtype}]
{Question} [/INST] {Answer}
```

Labels are masked over the prompt portion (set to `-100`) so the model only learns to predict the answer tokens.

The dataset is split 90/10 into train and validation sets (seed 42).

---

## Setup

### Requirements

```bash
pip install torch transformers datasets peft trl bitsandbytes huggingface_hub
```

### Hardware

A CUDA-capable GPU with at least **16 GB VRAM** is recommended. The 4-bit quantization makes it feasible on a single A100 / RTX 3090 or similar.

---

## Project Structure

```
LLAMA_finetuned.ipynb       # Main training notebook
llama2-medical-ep1/         # Checkpoint after epoch 1 (256 token run)
llama2-7b-medical-finetuned-final/  # Final saved model & tokenizer
```

---

## Training Pipeline

### 1. Data Preparation

- Load the MedQuad dataset from Hugging Face.
- Format each sample into the LLaMA 2 chat template with a system prompt.
- Tokenize with prompt-masking: prompt tokens → `-100` labels, answer tokens → actual token IDs.
- Train/val split: 90% / 10%.

### 2. Model Loading (4-bit QLoRA)

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)
model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config)
```

### 3. LoRA Configuration

```python
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
```

Only the LoRA adapter weights are trained — the base model weights remain frozen.

### 4. Training (Final Run)

| Hyperparameter | Value |
|---|---|
| Epochs | 2 |
| Per-device batch size | 16 |
| Gradient accumulation steps | 4 (effective batch size: 64) |
| Learning rate | 1e-4 |
| LR scheduler | cosine |
| Warmup steps | 10 |
| Max sequence length | 512 |
| Logging | TensorBoard (`report_to="tensorboard"`) |

Training is done via `trl`'s `SFTTrainer` with `SFTConfig`.

---

## Inference

Use the `ask_medical_question` helper to query the fine-tuned model:

```python
def ask_medical_question(question, qtype="general", max_tokens=400):
    model.eval()
    system_msg = (
        "You are a knowledgeable and compassionate medical assistant. "
        "Provide accurate, evidence-based answers to medical questions. "
        "Always recommend consulting a healthcare professional for personal medical advice."
    )
    prompt = (
        f"<s>[INST] <<SYS>>\n{system_msg}\n<</SYS>>\n\n"
        f"[Question type: {qtype}]\n{question} [/INST]"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.7,
            do_sample=True,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("[/INST]")[-1].strip()
```

### Example Questions

```python
print(ask_medical_question("What are the early warning signs of a heart attack?", qtype="symptoms"))
print(ask_medical_question("How is type 1 diabetes different from type 2 diabetes?", qtype="causes"))
print(ask_medical_question("What medications are used to treat depression?", qtype="treatment"))
```

Supported `qtype` values: `symptoms`, `treatment`, `causes`, `general`

---

## Saving & Uploading

The final model and tokenizer are saved locally and pushed to Hugging Face Hub:

```python
trainer.model.save_pretrained("./llama2-7b-medical-finetuned-final")
tokenizer.save_pretrained("./llama2-7b-medical-finetuned-final")

from huggingface_hub import create_repo, upload_folder
create_repo("maharjanabeeral/llama2-7b-medical-finetuned-qlora", exist_ok=True)
upload_folder(
    folder_path="./llama2-7b-medical-finetuned-final",
    repo_id="maharjanabeeral/llama2-7b-medical-finetuned-qlora",
    repo_type="model"
)
```

---

## Key Libraries

| Library | Purpose |
|---|---|
| `transformers` | Model loading, tokenization |
| `datasets` | Dataset loading and preprocessing |
| `peft` | LoRA adapter configuration |
| `trl` | SFTTrainer for supervised fine-tuning |
| `bitsandbytes` | 4-bit NF4 quantization |
| `huggingface_hub` | Model upload to HF Hub |

---

## Disclaimer

This model is fine-tuned for educational and research purposes only. It is **not a substitute for professional medical advice, diagnosis, or treatment.** Always consult a qualified healthcare professional for any medical concerns.
