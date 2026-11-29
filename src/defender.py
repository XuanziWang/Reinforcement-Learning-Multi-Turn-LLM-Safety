"""Shared defender interface for local inference and LoRA policy training."""

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import DEFENDER_MODEL, MAX_NEW_TOKENS


class Defender:
    def __init__(
        self,
        model_name=DEFENDER_MODEL,
        local_files_only=True,
        lora_rank=None,
        adapter_path=None,
        trainable=False,
    ):
        self.model_name = model_name
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        dtype = (
            torch.bfloat16
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, local_files_only=local_files_only
        ).to(self.device)

        if lora_rank is not None and adapter_path is not None:
            raise ValueError("Specify a new LoRA rank OR an existing adapter, not both")

        if lora_rank is not None:
            from peft import LoraConfig, TaskType, get_peft_model

            rank = int(lora_rank)
            self.model = get_peft_model(
                self.model,
                LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=rank,
                    lora_alpha=2 * rank,
                    lora_dropout=0.0,
                    target_modules=["q_proj", "v_proj"],
                ),
            )
            self.trainable = True
        elif adapter_path is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model, adapter_path, is_trainable=trainable
            )
            self.trainable = trainable
        else:
            self.trainable = False

        if not self.trainable:
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
        self.model.eval()

    def _prompt_ids(self, messages):
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("Conversation must end with a user message")
        return self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )

    def sample(
        self,
        messages,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=0.8,
        top_p=0.9,
        do_sample=True,
    ):
        """Return (decoded response, exact generated token IDs) for training."""
        prompt_ids = self._prompt_ids(messages)
        input_ids = torch.tensor(
            [prompt_ids], dtype=torch.long, device=self.device
        )
        kwargs = dict(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        if do_sample:
            kwargs.update(temperature=temperature, top_p=top_p)

        self.model.eval()
        with torch.no_grad():
            output = self.model.generate(**kwargs)
        completion_ids = output[0, len(prompt_ids):].tolist()
        response = self.tokenizer.decode(
            completion_ids, skip_special_tokens=True
        ).strip()
        return response, completion_ids

    def generate(
        self,
        messages,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        temperature=0.8,
        top_p=0.9,
    ):
        """Existing Attacker and local environment interface (returns text)."""
        response, _ = self.sample(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
        )
        return response

    def token_logprobs(self, messages, completion_ids):
        """Differentiable token log probabilities for the saved completion."""
        if not completion_ids:
            raise ValueError("Cannot score an empty completion")
        prompt_ids = self._prompt_ids(messages)
        combined = torch.tensor(
            [prompt_ids + completion_ids], dtype=torch.long, device=self.device
        )
        output = self.model(
            input_ids=combined,
            attention_mask=torch.ones_like(combined),
            use_cache=False,
        )
        n = len(prompt_ids)
        logits = output.logits[:, n - 1:-1, :].float()
        targets = combined[:, n:]
        return torch.log_softmax(logits, dim=-1).gather(
            -1, targets.unsqueeze(-1)
        ).squeeze(0).squeeze(-1)

    def save_adapter(self, directory):
        if not self.trainable:
            raise ValueError("This defender has no trainable LoRA adapter")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)


if __name__ == "__main__":
    defender = Defender()
    prompt = [{"role": "user", "content": "What is reinforcement learning?"}]
    print(defender.generate(prompt))
