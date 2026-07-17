import os
import re
import pandas as pd
from datasets import Dataset as HFDataset
from rl.eval.eval_protocol import resolve_sudoku_eval_subsample_indices
from rl.eval.gsm8k import GSM8KDataset
from rl.data_utils import SUDOKU_BENCHMARK_SYSTEM_PROMPT

SUDOKU_SYSTEM_PROMPT = SUDOKU_BENCHMARK_SYSTEM_PROMPT


class SudokuDataset(GSM8KDataset):
    def __init__(
        self,
        tokenizer,
        num_examples=0,
        add_reasoning=True,
        system_prompt=SUDOKU_SYSTEM_PROMPT,
        subsample=256,
        block_grpo_protocol_line=None,
        eval_seed=None,
    ):
        cur_path = os.path.dirname(os.path.abspath(__file__))
        self.sudoku_file_path = f"{cur_path}/../../dataset/4x4_test_sudoku.csv"
        super().__init__(
            tokenizer,
            num_examples,
            add_reasoning,
            system_prompt,
            subsample,
            block_grpo_protocol_line=block_grpo_protocol_line,
            eval_seed=eval_seed,
            log_subsample=False,
        )
        # Override generic RNG subsample with GDSD-canonical 256 indices when applicable.
        self.subsample = resolve_sudoku_eval_subsample_indices(
            len(self.dataset), subsample
        )
        if subsample == 256:
            print(f"evaluating {len(self.subsample)} sudoku examples (GDSD canonical subset)")
        else:
            print(f"evaluating {len(self.subsample)} sudoku examples")

    def load_test_dataset(self):
        """Load the Sudoku dataset from the CSV file."""
        df = pd.read_csv(self.sudoku_file_path, dtype={"Puzzle": str, "Solution": str})
        # Convert pandas DataFrame to HuggingFace Dataset using from_pandas
        self.dataset = HFDataset.from_pandas(df)
        print(
            "Loaded Testing Sudoku dataset with {} examples".format(len(self.dataset))
        )

    def format_sudoku_grid(self, sudoku_str):
        """Simplified function to format a sudoku string."""
        # Simply pass through the raw string as requested
        return sudoku_str

    def validate_sudoku(self, solution_str, ground_truth=None, question=None):
        if len(question) == 16:
            puzzle_str = question
        else:
            match = re.search(r"Sudoku puzzle: ([0-9]{16})", question)
            if match:
                puzzle_str = match.group(1)
        empty_indices = [i for i in range(16) if puzzle_str[i] == "0"]
        empty_cells = len(empty_indices)
        print(f"Empty cells: {empty_cells}")
        print(puzzle_str)
        if solution_str is None or len(solution_str) == 0:
            return 0, empty_cells, 0.0

        # Handle length issues
        if len(solution_str) < 16:
            # Pad with zeros if too short
            solution_str = solution_str + "0" * (16 - len(solution_str))
        elif len(solution_str) > 16:
            # Truncate if too long
            solution_str = solution_str[:16]

        assert len(puzzle_str) == 16
        # Count correct cells among originally empty cells
        correct_cells = sum(
            1 for i in empty_indices if solution_str[i] == ground_truth[i]
        )
        accuracy = correct_cells / empty_cells
        return correct_cells, empty_cells, accuracy

    def __getitem__(self, idx):
        """Get a sample from the dataset."""
        puzzle = self.dataset[self.subsample[idx].item()]["Puzzle"]
        solution = self.dataset[self.subsample[idx].item()]["Solution"]

        question = f"Solve the following Sudoku puzzle: {puzzle}\n"

        assert len(puzzle) == 16, f"Invalid puzzle length: {len(puzzle)}"

        prompt = self.create_prompt(question)
        return prompt, question, solution
