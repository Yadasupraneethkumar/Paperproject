import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

def main():
    # 1. Configuration
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    output_dir = "./adapters"
    
    # Using a tiny sample dataset for demonstration.
    # Replace this with your own local dataset later!
    # Format required: {"text": "The full dialogue or text segment to train on"}
    dataset_name = "timdettmers/openassistant-guanaco"
    
    print(f"Loading model {model_name}...")

    # 2. 4-bit Quantization Config (Crucial for 2GB VRAM)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # 3. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" # Fix for fp16

    # 4. Load Base Model in 4-bit
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto" # Will likely map to GPU 0
    )

    # Prepare model for k-bit training
    model.config.use_cache = False 
    model.config.pretraining_tp = 1
    model = prepare_model_for_kbit_training(model)

    # 5. LoRA Configuration
    peft_config = LoraConfig(
        r=8, # Rank - keep small for 2GB VRAM
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"] # Fine-tuning attention layers
    )
    
    model = get_peft_model(model, peft_config)
    
    # Print trainable parameters to verify LoRA is working
    model.print_trainable_parameters()

    # 6. Load Dataset
    print(f"Loading dataset {dataset_name}...")
    dataset = load_dataset(dataset_name, split="train[:100]") # Just a tiny subset for testing

    # 7. Training Arguments optimized for 2GB VRAM
    training_arguments = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,     # ABSOLUTE MUST for 2GB VRAM
        gradient_accumulation_steps=4,     # Accumulate gradients to simulate batch_size=4
        optim="paged_adamw_32bit",         # Memory efficient optimizer
        save_steps=50,
        logging_steps=10,
        learning_rate=2e-4,
        weight_decay=0.001,
        fp16=True,                         # Keep True for typical consumer GPUs
        bf16=False,
        max_grad_norm=0.3,
        max_steps=100,                     # Train for 100 steps as a test run
        warmup_ratio=0.03,
        group_by_length=True,
        lr_scheduler_type="cosine",
        report_to="none"                   # Disable wandb/tensorboard for now
    )

    # 8. SFTTrainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        dataset_text_field="text",
        max_seq_length=512, # Keep small for VRAM limits!
        tokenizer=tokenizer,
        args=training_arguments,
    )

    # 9. Start Training
    print("Starting training...")
    trainer.train()

    # 10. Save the trained adapter
    print(f"Saving adapter to {output_dir}...")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Training complete! Adapter saved.")

if __name__ == "__main__":
    main()
