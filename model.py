from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)
from datasets import load_dataset

dataset = load_dataset("json", data_files="fitness.jsonl")
model_name = "EleutherAI/gpt-neo-125M"


tokenizer = AutoTokenizer.from_pretrained(model_name)


def tokenize(batch):
    return tokenizer(
        batch["prompt"] + batch["completion"],
        truncation=True,
        padding="max_length",
        max_length=128,
    )


tokenzied_dataset = dataset["train"].map(tokenize, batched=True)


model = AutoModelForCausalLM.from_pretrained(model_name)
trained_args = TrainingArguments(
    output_dir="./fitness-gpt",
    per_device_train_batch_size=2,
    num_trained_epochs=3,
    save_steps=50,
    logging_steps=20,
    learning_rate=5e-5,
    warmup_steps=10,
    weight_decay=0.01,
    save_total_limit=2,
    fp16=True,
)
trainer = Trainer(model=model, args=trained_args, train_dataset=tokenzied_dataset)
trainer.train()

generator = pipeline("text-generation", model="./fitness-gpt", tokenzied=model_name)


print(
    generator(
        "Question: What’s a quick workout I can do at home?\nAnswer:",
        max_new_tokens=40,
        temperature=0.3,
        top_p=0.9,
        do_sample=True,
    )
)
