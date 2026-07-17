import random
import numpy as np
import torch
from datasets import load_dataset
from rl.eval.eval_protocol import make_eval_subsample_indices
from rl.eval.parsers import Parser

# from rl.data_utils import SYSTEM_PROMPT, SUDOKU_SYSTEM_PROMPT

# Baseline
GSM_SYSTEM_PROMPT = """You are a math expert. You will be given a question to solve. Solve it step by step. Wrap the final answer in a \\boxed{}.
Respond in the following format:
<reasoning>
Your reasoning here
</reasoning>
<answer>
\\boxed{...}
</answer>"""


# Dynamic generation: end of block marker \\block, avoid starting line with \\block
# Step 1, ... \\block
# Step 2, ... \\block
# ...
# Step n, ... \\block
# NOTE: For baseline evaluation we disable \\block prompting by default (use baseline prompt above).
# Keep the \\block variant here for reference/ablation.
GSM_SYSTEM_PROMPT_BLOCK = """You are a math expert. You will be given a question to solve. You should provide clear, logical reasoning step by step.
Append the tag \\block directly to the end of the last sentence of each reasoning step without starting a new line.
After reasoning, wrap only the final answer in a \\boxed{} tag. Respond exactly in the following format:
<reasoning>
Step 1, ... \\block
Step 2, ... \\block
...
Step n, ... \\block
</reasoning>
<answer>
\\boxed{...}
</answer>"""


class GSM8KDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        tokenizer,
        num_examples=0,
        add_reasoning=True,
        system_prompt=GSM_SYSTEM_PROMPT,
        subsample=-1,
        block_grpo_protocol_line=None,
        eval_seed=None,
        log_subsample=True,
    ):
        self.tokenizer = tokenizer
        self.num_examples = num_examples
        self.add_reasoning = add_reasoning
        self.system_prompt = system_prompt
        self.block_grpo_protocol_line = block_grpo_protocol_line
        self.load_test_dataset()
        self.create_few_shot_prompt()

        if subsample != -1:
            self.subsample = make_eval_subsample_indices(
                len(self.dataset), subsample, eval_seed
            )
        else:
            self.subsample = np.arange(len(self.dataset))
        if log_subsample:
            print(f"evaluating {len(self.subsample)} examples")
        assert subsample <= len(
            self.dataset
        ), "Subsample size is greater than dataset size"

    def __len__(self):
        return len(self.subsample)

    def load_test_dataset(self):
        self.dataset = load_dataset("gsm8k", "main", split="test")

    def create_prompt(self, input_text):
        # Format similar to your chat function
        if self.num_examples > 0:
            prompt = f"{self.few_shot_prompt}\n\nQuestion: {input_text}\nAnswer:\n"
        else:
            prompt = input_text
        from rl.trainers.block_grpo_utils import append_protocol_to_content

        content = append_protocol_to_content(
            f"{self.system_prompt}\n\n{prompt}",
            getattr(self, "block_grpo_protocol_line", None),
        )
        messages = [{"role": "user", "content": content}]
        user_input = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )

        # Default true to add reasoning start tag
        if self.add_reasoning:
            return user_input + "<reasoning>"
        else:
            return user_input

    def load_few_shot_examples(self):
        if isinstance(self.dataset, GSM8KDataset):
            train_data = load_dataset("gsm8k", "main", split="train")
            examples = random.sample(range(len(train_data)), self.num_examples)
            return [train_data[example] for example in examples]
        else:
            return []

    def create_few_shot_prompt(self):
        """Create few-shot prompt from dataset examples"""
        few_shot_examples = self.load_few_shot_examples()

        formatted_examples = []
        for example in few_shot_examples:
            input_text = example["question"]
            answer = example["answer"]
            formatted_examples.append(f"Question: {input_text}\nAnswer:\n{answer}")
        self.few_shot_prompt = "\n\n".join(formatted_examples)

    def __getitem__(self, idx):
        question = self.dataset[self.subsample[idx].item()]["question"]
        answer = Parser.extract_answer_gsm8k(
            self.dataset[self.subsample[idx].item()]["answer"]
        )
        prompt = self.create_prompt(question)
        return prompt, question, answer

    def collate_fn(self, batch):
        prompts = [item[0] for item in batch]
        questions = [item[1] for item in batch]
        answers = [item[2] for item in batch]
        input_ids = self.tokenizer(
            prompts, padding_side="left", return_tensors="pt", padding="longest"
        ).input_ids
        return {
            "input_ids": input_ids,
            "questions": questions,
            "answers": answers,
            "prompts": prompts,
        }
