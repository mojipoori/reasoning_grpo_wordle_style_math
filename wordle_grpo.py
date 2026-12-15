# -*- coding: utf-8 -*-
"""Minimal online multi-game Wordle GRPO training for Qwen3-1.7B.

There are 24 independent hidden training answers. Each game has its own
history and receives one GRPO generation group per training epoch. Each group
contains NUM_GENERATIONS completions for that game's current state. A generation
batch contains two games (eight completions), and four generation batches are
accumulated into one optimizer update over eight unique games. Thus each epoch
contains three optimizer updates and covers all 24 games exactly once. Every
completion must contain exactly one <guess>...</guess> tag. No retries or
solver fallbacks are used. After each group, the highest-reward valid guess
advances only that game's Wordle history. A solved game is reset for the next
epoch. The prompt retains at most the latest 100 guesses, but a game has no
guess-count limit.

The hidden answers are reward metadata only and are never placed in prompts.

Adapted for the local compatibility stack:
    torch 2.1.2+cu118, transformers 4.51.3, trl 0.19.1, peft 0.15.2,
    bitsandbytes 0.44.1. QLoRA model loading and k-bit preparation are explicit.

Run from that environment:
    python -u wordle_grpo.py --preview-only  # preview only
    python -u wordle_grpo.py                 # preview, then train
"""

import argparse
import inspect
import json
import math
import os
import re
import sys
import random
from datetime import datetime
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import trl
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from rich.console import Console
from rich.table import Table
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextStreamer,
    TrainerCallback,
    set_seed,
)
from trl import GRPOConfig, GRPOTrainer


class Tee:
    """Write output to both the terminal and a log file."""

    def __init__(self, terminal_stream, log_stream):
        self.terminal_stream = terminal_stream
        self.log_stream = log_stream

    def write(self, text):
        self.terminal_stream.write(text)

        # Remove ANSI escape sequences from the log file.
        clean_text = re.sub(
            r"\x1b\[[0-?]*[ -/]*[@-~]",
            "",
            text,
        )

        self.log_stream.write(clean_text)
        self.log_stream.flush()
        return len(text)

    def flush(self):
        self.terminal_stream.flush()
        self.log_stream.flush()

    def isatty(self):
        return self.terminal_stream.isatty()

    def fileno(self):
        return self.terminal_stream.fileno()

    @property
    def encoding(self):
        return self.terminal_stream.encoding

    @property
    def errors(self):
        return self.terminal_stream.errors

    def writable(self):
        return True


# ============================================================================
# 1. Reproducibility, model, and experiment settings
# ============================================================================

MODEL_NAME = r"C:\Users\DMFRendering\Models\Qwen3-1.7B"
OUTPUT_DIR = "./qwen3-1.7b-wordle-grpo-lora"
BASE_OUTPUT_DIR = OUTPUT_DIR

SEED = 5245

# The prompt retains only the latest 100 guesses; games themselves are unlimited.
MAX_GUESSES = None
MAX_HISTORY = 100
NUM_TRAIN_GAMES = 24

# Adaptive position hints after consecutive repeated guesses.
maximum_repeated_guess = 20

consecutive_repeated_epochs = {}

REVEALED_POSITION_HINTS = {}

# Qwen generation settings used by GRPO.
ENABLE_QWEN_THINKING = False
ROLLOUT_TEMPERATURE = 0.65
ROLLOUT_TOP_P = 0.95
ROLLOUT_TOP_K = 20
REPETITION_PENALTY = 1.2
MAX_COMPLETION_LENGTH = 1024

# A missing/malformed guess tag receives exactly zero reward.
# Invalid length/charset and repeated guesses receive negative rewards.
INVALID_REWARDS = {
    "format": -1.2,
    "length_or_charset": -6.0,
    "repeated_guess": -1.2,
}
GROUP_DUPLICATE_GUESS_PENALTY = 1.0
LENGTH_MISMATCH_PENALTY = 0.2
FREE_COMPLETION_TOKENS = 512
LENGTH_PENALTY_PER_TOKEN = 0.01
MAX_LENGTH_PENALTY = 4.0

# Each game contributes four completions to its own GRPO group.
# One generation batch contains 8 completions = 2 independent games.
# With gradient accumulation over four such batches, each optimizer update
# uses 8 unique games (32 completions) without repeating a game.
NUM_GENERATIONS = 4
GENERATION_BATCH_SIZE = 4
TRAINING_PROMPT_BATCH_SIZE = GENERATION_BATCH_SIZE // NUM_GENERATIONS
PER_DEVICE_TRAIN_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 8

GAMES_PER_GENERATION_BATCH = TRAINING_PROMPT_BATCH_SIZE
GAMES_PER_OPTIMIZER_UPDATE = (
    GAMES_PER_GENERATION_BATCH * GRADIENT_ACCUMULATION_STEPS
)

# All 24 games are processed in every epoch; only the epoch count ends training.
MAX_STEPS = -1
NUM_TRAIN_EPOCHS = 2000

# Use --preview-only to run model initialization and preview without training.
parser = argparse.ArgumentParser(
    description="Wordle GRPO training with Qwen3"
)
parser.add_argument(
    "--preview-only",
    action="store_true",
    help="Run model initialization and preview without training.",
)
parser.add_argument(
    "--no_preview",
    "--no-preview",
    action="store_true",
    help="Skip preview and start GRPO training directly.",
)
parser.add_argument(
    "--inference_guided",
    "--inference-guided",
    action="store_true",
    help=(
        "Run repeated reward-guided Wordle inference without loss, "
        "backpropagation, optimizer steps, or weight updates."
    ),
)
args = parser.parse_args()
PREVIEW_ONLY = args.preview_only or os.getenv("WORDLE_PREVIEW_ONLY", "0") == "1"
INFERENCE_GUIDED = args.inference_guided
NO_PREVIEW = args.no_preview or INFERENCE_GUIDED

# Save each run's terminal output in a mode-specific folder.
# ============================================================================
# Unique timestamped directory for every run
# ============================================================================

RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

if INFERENCE_GUIDED:
    RUNS_ROOT = "./qwen3-1.7b-wordle-inference-runs"
    LOG_PREFIX = "wordle_inference_guided"
else:
    RUNS_ROOT = BASE_OUTPUT_DIR
    LOG_PREFIX = "wordle_grpo"

OUTPUT_DIR = os.path.join(
    RUNS_ROOT,
    f"run_{RUN_TIMESTAMP}",
)

LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

LOG_PATH = os.path.join(
    LOG_DIR,
    f"{LOG_PREFIX}_{RUN_TIMESTAMP}.txt",
)

LOG_FILE = open(
    LOG_PATH,
    "w",
    encoding="utf-8",
    buffering=1,
)

sys.stdout = Tee(sys.__stdout__, LOG_FILE)
sys.stderr = Tee(sys.__stderr__, LOG_FILE)

print(f"Run directory: {OUTPUT_DIR}", flush=True)
print(f"Terminal log file: {LOG_PATH}", flush=True)

set_seed(SEED)


# ============================================================================
# 2. Wordle state, feedback, and legal-action validation
# ============================================================================

class LetterFeedback(Enum):
    CORRECT = "Yes"       # Correct letter, correct position
    WRONG_POS = "Wrong Pos"     # Letter exists, but in another position
    WRONG_LETTER = "No"  # No remaining matching occurrence


@dataclass
class GuessWithFeedback:
    guess: str
    feedback: List[LetterFeedback]
    status_note: Optional[str] = None
    length_note: Optional[str] = None

    def __str__(self) -> str:
        result = " ".join(
            f"{letter}({item.value})"
            for letter, item in zip(self.guess, self.feedback)
        )

        if self.length_note:
            result += f" | {self.length_note}"

        if self.status_note:
            result += f" | {self.status_note}"

        return result


def get_feedback(secret_word: str, guess: str) -> List[LetterFeedback]:
    """Wordle feedback with support for guesses of arbitrary length."""

    secret_word = str(secret_word).strip().lower()
    guess = str(guess).strip().lower()

    if (
        len(secret_word) != 5
        or not secret_word.isascii()
        or not secret_word.isalpha()
        or not guess
        or not guess.isascii()
        or not guess.isalpha()
    ):
        raise ValueError(
            "Secret must be five ASCII letters and guess must contain ASCII letters."
        )

    feedback = [
        LetterFeedback.WRONG_LETTER
        for _ in range(len(guess))
    ]

    remaining = Counter()

    # Pass 1: exact-position hits.
    for i in range(min(len(guess), len(secret_word))):
        if guess[i] == secret_word[i]:
            feedback[i] = LetterFeedback.CORRECT
        else:
            remaining[secret_word[i]] += 1

    # Count unmatched secret letters beyond the guess length.
    for i in range(len(guess), len(secret_word)):
        remaining[secret_word[i]] += 1

    # Pass 2: misplaced letters.
    for i in range(min(len(guess), len(secret_word))):
        if feedback[i] is LetterFeedback.CORRECT:
            continue

        letter = guess[i]

        if remaining[letter] > 0:
            feedback[i] = LetterFeedback.WRONG_POS
            remaining[letter] -= 1

    return feedback


def validate_wordle_guess(
    guess: Optional[str],
    previous_guesses: Sequence[str],
) -> Tuple[bool, Optional[str]]:
    """Validate an alphabetic guess without requiring exactly five letters."""

    if guess is None:
        return False, "format"

    guess = str(guess).strip().lower()

    if not guess or not guess.isascii() or not guess.isalpha():
        return False, "length_or_charset"

    previous = {
        str(word).strip().lower()
        for word in previous_guesses
    }

    if guess in previous:
        return False, "repeated_guess"

    return True, None

def get_length_note(guess: str) -> Optional[str]:
    difference = len(guess) - 5

    if difference > 0:
        return (
            f"This guess has {difference} extra "
            f"{'letter' if difference == 1 else 'letters'}."
        )

    if difference < 0:
        missing = abs(difference)

        return (
            f"This guess has {missing} fewer "
            f"{'letter' if missing == 1 else 'letters'}."
        )

    return None


def get_length_penalty(guess: str) -> float:
    return LENGTH_MISMATCH_PENALTY * abs(len(guess) - 5)

def wordle_letter_reward(secret_word: str, guess: str) -> float:
    """Dense shaping reward for a legal five-letter guess (maximum 10)."""
    feedback = get_feedback(secret_word, guess)
    return float(
        sum(
            2.0 if item is LetterFeedback.CORRECT
            else 1.0 if item is LetterFeedback.WRONG_POS
            else 0.0
            for item in feedback
        )
    )

# Pattern Substitution Reward
PATTERN_SUBSTITUTION_GROUPS = [
    ("o", "a", "u"),
    ("e", "i", "y"),
    ("ow", "ou", "oa", "oo"),
    ("aw", "au", "aa", "ao"),
    ("sh", "th", "ch"),
    ("ee", "ea"),
    ("or", "ar", "er", "ur", "ir"),
]

PATTERN_SAME_POSITION_REWARD = 0.9
PATTERN_DIFFERENT_POSITION_REWARD = 0.7

def wordle_pattern_substitution_reward(
    secret_word: str,
    guess: str,
) -> float:
    secret_word = str(secret_word).strip().lower()
    guess = str(guess).strip().lower()

    if not secret_word or not guess:
        return 0.0

    # Special exception: if the secret contains a group-7 pattern,
    # evaluate only group 7.
    group_7 = PATTERN_SUBSTITUTION_GROUPS[6]

    if any(pattern in secret_word for pattern in group_7):
        groups_to_check = [group_7]
    else:
        groups_to_check = PATTERN_SUBSTITUTION_GROUPS

    total_reward = 0.0

    for group in groups_to_check:
        for secret_pattern in group:

            secret_positions = [
                i
                for i in range(len(secret_word) - len(secret_pattern) + 1)
                if secret_word[i:i + len(secret_pattern)] == secret_pattern
            ]

            if not secret_positions:
                continue

            for guess_pattern in group:

                # Never reward the original pattern itself.
                if guess_pattern == secret_pattern:
                    continue

                guess_positions = [
                    i
                    for i in range(len(guess) - len(guess_pattern) + 1)
                    if guess[i:i + len(guess_pattern)] == guess_pattern
                ]

                for secret_position in secret_positions:
                    for guess_position in guess_positions:

                        if guess_position == secret_position:
                            total_reward += PATTERN_SAME_POSITION_REWARD
                        else:
                            total_reward += PATTERN_DIFFERENT_POSITION_REWARD

    return float(total_reward)
# ============================================================================
# 3. Training answers, prompt rendering, and independent Wordle histories
# ============================================================================

# The 24 hidden answers used for training (one independent game per word).
TRAIN_ANSWER_WORDS_TEXT = """
TOUCH
PLANT
BRICK
DREAM
CLOUD
SOUND
NIGHT
SMILE
TIGER
BREAD
FLAME
STORM
BEACH
MONEY
CROWN
HOUSE
MUSIC
ZEBRA
GHOST
TABLE
JUICE
KNIFE
TRAIN
WATCH
"""


def parse_embedded_word_list(text: str, name: str, expected_count: int) -> List[str]:
    """Validate a small word list embedded directly in this script."""
    raw_words = [word.strip().lower() for word in text.split()]
    invalid = [
        word for word in raw_words
        if len(word) != 5 or not word.isascii() or not word.isalpha()
    ]
    if invalid:
        raise ValueError(f"{name} contains invalid five-letter words: {invalid}")
    if len(raw_words) != len(set(raw_words)):
        raise ValueError(f"{name} contains duplicate words.")
    if len(raw_words) != expected_count:
        raise ValueError(
            f"{name} must contain exactly {expected_count} words; "
            f"found {len(raw_words)}."
        )
    return raw_words


ANSWER_WORDS = parse_embedded_word_list(
    TRAIN_ANSWER_WORDS_TEXT, "TRAIN_ANSWER_WORDS_TEXT", expected_count=NUM_TRAIN_GAMES
)
if len(ANSWER_WORDS) != NUM_TRAIN_GAMES:
    raise RuntimeError(
        f"Expected {NUM_TRAIN_GAMES} training games, found {len(ANSWER_WORDS)}."
    )

# Each game owns an independent history, hint state, and repeated-guess counter.
GAME_HISTORIES: Dict[str, List[GuessWithFeedback]] = {
    word: [] for word in ANSWER_WORDS
}
REVEALED_POSITION_HINTS = {word: {} for word in ANSWER_WORDS}
consecutive_repeated_epochs = {word: 0 for word in ANSWER_WORDS}
SOLVED_COUNTS = {word: 0 for word in ANSWER_WORDS}

SYSTEM_PROMPT = """
You are playing Wordle, a word-guessing game.

### Game Rules:
- There is no fixed limit on the number of attempts to guess the secret **5-letter** word.
- Each guess must be a valid **5-letter English word **.
- After each guess, you will receive feedback indicating how close your guess was.
- You must never repeat a previous guess.

### Feedback Format:
Each letter in your guess will receive one of three symbols:
1. Yes: The letter is in the word and in the CORRECT position.
2. Wrong Pos: The letter is in the word but in the WRONG position.
3. No: The letter isn NOT in the word.

### Example:
Secret Word: BRISK

Guess 1: STORM - Feedback: S(Wrong Pos) T(No) O(No) R(Wrong Pos) M(No)
Guess 2: BRAVE - Feedback: B(Yes) R(Yes) A(No) V(No) E(No)
Guess 3: BRISK - Feedback: B(Yes) R(Yes) I(Yes) S(Yes) K(Yes)

### Response Format:
Think briefly about the feedback and previous guesses.
Do not repeat any previous guess.

Return exactly one new five-letter guess:

Do not use Markdown or code fences.
Keep your reasoning short.
Think through the problem step by step. First, provide your reasoning within <think> and </think> tags. Then, return your guessed word in the following format:

<guess>guessed-word</guess>

"""



def render_user_prompt(
    history: Sequence[GuessWithFeedback],
    position_hints=None,
) -> str:
    # Keep the complete history in memory for validation, but expose only its
    # latest MAX_HISTORY entries to the model prompt.
    history = list(history)[-MAX_HISTORY:]
    if position_hints is None:
        position_hints = {}

    prompt = (
        "Previous guesses and feedback:"
        if history
        else "There are no previous guesses."
    )

    known_letters = []
    yes_positions = {}

    position_names = [
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
    ]

    # Track how many times each word has appeared.
    displayed_guess_counts = {}

    # Keep unique guesses for the DO NOT REPEAT section.
    unique_guesses = []

    for index, item in enumerate(history, start=1):
        guess = item.guess.lower()

        if guess not in unique_guesses:
            unique_guesses.append(guess)

        displayed_guess_counts[guess] = (
            displayed_guess_counts.get(guess, 0) + 1
        )

        occurrence = displayed_guess_counts[guess]

        # Display only the first and second occurrences.
        if occurrence <= 2:
            feedback_text = str(item)

            if occurrence == 2:
                prompt += (
                    f"\nGuess {index}: {guess} - "
                    f"Feedback: {feedback_text} | "
                    "INVALID: Repeated guess"
                )
            else:
                prompt += (
                    f"\nGuess {index}: {guess} - "
                    f"Feedback: {feedback_text}"
                )

        # Continue processing ALL history entries,
        # even when repeated entries are hidden from the prompt.
        for position, (letter, feedback) in enumerate(
            zip(item.guess.lower(), item.feedback)
        ):
            if feedback in (
                LetterFeedback.CORRECT,
                LetterFeedback.WRONG_POS,
            ):
                if letter not in known_letters:
                    known_letters.append(letter)

            if feedback is LetterFeedback.CORRECT:
                yes_positions[position] = letter

    if history:
        previously_guessed = ", ".join(unique_guesses)

        prompt += (
            "\n\nIMPORTANT — DO NOT REPEAT:\n"
            f"These words have already been guessed: {previously_guessed}.\n"
            "Your next guess MUST be a different five-letter word.\n"
        )

    all_known_positions = dict(yes_positions)

    for position, letter in position_hints.items():
        all_known_positions[int(position)] = letter

    # Include letters revealed by adaptive position hints.
    for position, letter in sorted(all_known_positions.items()):
        if letter not in known_letters:
            known_letters.append(letter)

    if known_letters:
        prompt += (
            "\nAdditional hint:\n"
            "I need to guess a five-letter word that contains "
            f"these letters: {', '.join(known_letters)}."
        )

    if all_known_positions:
        prompt += "\n\nAdditional position hints:"

        for position, letter in sorted(all_known_positions.items()):
            prompt += (
                f"\n- {letter} must be in the "
                f"{position_names[position]} position."
            )

        pattern = "".join(
            all_known_positions.get(position, "_")
            for position in range(5)
        )

        # Repeat the known-position pattern exactly six times.
        for _ in range(6):
            prompt += (
                f"\nThe secret word is: {pattern}"
            )

    return prompt



def reveal_one_secret_position(
    secret_word: str,
    history: Sequence[GuessWithFeedback],
    position_hints=None,
):
    if position_hints is None:
        position_hints = {}

    # Positions already discovered through normal Wordle feedback.
    known_positions = set()

    for item in history:
        for position, feedback in enumerate(item.feedback):
            if feedback is LetterFeedback.CORRECT:
                known_positions.add(position)

    # Positions already revealed by this game's adaptive hint mechanism.
    known_positions.update(position_hints.keys())

    # Find positions that are still unknown.
    available_positions = [
        position
        for position in range(len(secret_word))
        if position not in known_positions
    ]

    if not available_positions:
        print(
            "[ADAPTIVE HINT] No unknown positions remain.",
            flush=True,
        )
        return None

    # Randomly select one unknown position.
    position = random.choice(available_positions)
    letter = secret_word[position]

    position_hints[position] = letter

    print(
        f"\n[ADAPTIVE HINT] Revealed position "
        f"{position + 1}: {letter}",
        flush=True,
    )

    return position, letter

### Example:

# Previous guesses and feedback:
# Guess 1: storm - Feedback: s(-) t(x) o(x) r(-) m(x)
# Guess 2: brave - Feedback: b(/) r(/) a(x) v(x) e(x)

# Your next guess:

# Allowed:
# <guess>brisk</guess>
# (Valid: A real five-letter English word that has not been guessed before.)

# Not Allowed:
# <guess>storm</guess>
# (Invalid: Already guessed in Guess 1.)

# <guess>brave</guess>
# (Invalid: Already guessed in Guess 2.)

# <guess>STORM</guess>
# (Invalid: Already guessed in Guess 1. Changing uppercase/lowercase does not make it a new guess.)

def make_state_row(
    secret_word: str,
    history: Sequence[GuessWithFeedback],
    source: str,
    episode_id: str,
) -> Dict:
    """Keep the hidden answer as reward metadata; expose only Wordle history."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_user_prompt(history)},
    ]
    return {
        "prompt": messages,
        "secret_word": str(secret_word).lower(),
        "game_id": str(secret_word).lower(),
        "previous_guesses": [item.guess for item in history],
        "history_source": source,
        "episode_id": episode_id,
    }


# Every secret word starts with its own empty-history game state.
train_dataset = Dataset.from_list([
    make_state_row(
        secret_word=word,
        history=[],
        source="initial",
        episode_id=f"wordle-{word}-001",
    )
    for word in ANSWER_WORDS
])

ONLINE_STATE_UPDATES_ENABLED = False
LAST_EPOCH_TRANSITION = None
HISTORY_TRACE = []

# Runtime guards for the exact 24-game / 3-update epoch schedule.
GAMES_SEEN_THIS_EPOCH = set()
GAMES_SEEN_IN_CURRENT_OPTIMIZER_UPDATE = set()
GAME_GROUPS_IN_CURRENT_OPTIMIZER_UPDATE = 0
OPTIMIZER_UPDATES_COMPLETED_THIS_EPOCH = 0


def dynamic_wordle_data_collator(features):
    """Render each feature using the independent state of its Wordle game.

    The four repeated rows for a game receive the same prompt and metadata,
    allowing TRL 0.19.1 to calculate one GRPO advantage group per game.
    """
    batch = []
    for feature in features:
        row = dict(feature)
        game_id = str(row["game_id"]).strip().lower()
        current_history = list(GAME_HISTORIES[game_id])
        current_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": render_user_prompt(
                    current_history,
                    REVEALED_POSITION_HINTS[game_id],
                ),
            },
        ]
        row["prompt"] = tokenizer.apply_chat_template(
            current_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=ENABLE_QWEN_THINKING,
        )
        row["secret_word"] = game_id
        # Keep all guesses here for repeat validation, not just prompt rendering.
        row["previous_guesses"] = [item.guess for item in current_history]
        row["game_id"] = game_id
        batch.append(row)
    return batch


# ============================================================================
# 4. Extract exactly one <guess>...</guess> action
# ============================================================================


def extract_single_guess_tag(completion) -> Optional[str]:
    """Extract the contents of exactly one <guess>...</guess> tag."""
    try:
        if isinstance(completion, str):
            text = completion
        elif isinstance(completion, dict):
            text = str(completion.get("content", ""))
        elif isinstance(completion, list):
            parts = []
            for item in completion:
                if isinstance(item, dict):
                    parts.append(str(item.get("content", "")))
                else:
                    parts.append(str(item))
            text = "\n".join(parts)
        else:
            text = str(completion)

        matches = list(
            re.finditer(r"<guess>(.*?)</guess>", text, re.DOTALL | re.IGNORECASE)
        )
        if len(matches) != 1:
            return None
        return matches[0].group(1).strip().lower()
    except Exception:
        return None


def get_group_duplicate_guess_penalties(completions):
    """Return per-completion penalties for repeated guesses in one group.

    The first occurrence of a valid five-letter guess is kept unchanged.
    Every later occurrence of that same guess receives the configured penalty.
    """
    seen_guesses = set()
    penalties = []

    for completion in completions:
        guess = extract_single_guess_tag(completion)
        penalty = 0.0

        if (
            guess is not None
            and len(guess) == 5
            and guess.isascii()
            and guess.isalpha()
        ):
            if guess in seen_guesses:
                penalty = GROUP_DUPLICATE_GUESS_PENALTY
            else:
                seen_guesses.add(guess)

        penalties.append(float(penalty))

    return penalties


# ============================================================================
# 5. Tokenizer, 4-bit quantization, and LoRA configuration
# ============================================================================

print("TRL version:", trl.__version__)
if trl.__version__ != "0.19.1":
    raise RuntimeError(
        f"This script is adapted for TRL 0.19.1, but found TRL {trl.__version__}."
    )
print("Checking GRPOConfig options...")

_required_logging_options = {"log_completions", "num_completions_to_print"}
_available_options = set(inspect.signature(GRPOConfig.__init__).parameters)
_missing_options = _required_logging_options - _available_options
if _missing_options:
    raise RuntimeError(
        "The installed TRL version does not expose the completion-logging "
        f"options required by this script: {sorted(_missing_options)}. "
        "Check that TRL 0.19.1 is installed in the active Python environment."
    )
print("TRL completion-logging options are available.")

print("=" * 68)
print("WORDLE DATA / HARDWARE SUMMARY")
print("=" * 68)
print("Training secret words:", ANSWER_WORDS)
print("Number of training secrets:", len(ANSWER_WORDS))
print("Number of initial dataset rows:", len(train_dataset))
print("Guess validation: five ASCII letters; no dictionary restriction")
print("Completions per prompt:", NUM_GENERATIONS)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("A CUDA GPU is required for this 4-bit QLoRA setup.")
print("GPU:", torch.cuda.get_device_name(0))
print(
    "GPU memory (GiB):",
    round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
)

print("Loading tokenizer...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True,
)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print("Tokenizer loaded.", flush=True)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

if not INFERENCE_GUIDED:
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    print("Tokenizer, 4-bit quantization, and LoRA configuration are ready.", flush=True)
else:
    print("Tokenizer and 4-bit base-model configuration are ready; LoRA is disabled.", flush=True)


# ============================================================================
# 6. Reward function: one guess per completion, then advance the live state
# ============================================================================


def wordle_verifier(
    secret_word: str,
    completion,
    previous_guesses: Optional[Sequence[str]] = None,
) -> float:
    """Score one completion; missing guess tags receive exactly zero."""
    previous_guesses = previous_guesses or []
    guess = extract_single_guess_tag(completion)
    valid, reason = validate_wordle_guess(guess, previous_guesses)
    if not valid:
        return float(INVALID_REWARDS[reason])
    return (
    wordle_letter_reward(str(secret_word).lower(), guess)
    + wordle_pattern_substitution_reward(str(secret_word).lower(), guess)
)


def _as_python_list(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _normalize_batch_column(value, batch_size: int, default):
    value = _as_python_list(value)
    if value is None:
        return [default for _ in range(batch_size)]
    if isinstance(value, str):
        return [value for _ in range(batch_size)]
    if isinstance(value, (list, tuple)):
        value = list(value)
        if len(value) == batch_size:
            return value
        if len(value) == 1 and batch_size > 1:
            return value * batch_size
    return [default for _ in range(batch_size)]


def _completion_token_lengths(completion_ids, batch_size: int) -> List[Optional[int]]:
    if completion_ids is None:
        return [None] * batch_size
    try:
        raw = _as_python_list(completion_ids)
        if isinstance(raw, (list, tuple)):
            raw = list(raw)
            if raw and not isinstance(raw[0], (list, tuple)):
                if batch_size == 1:
                    raw = [raw]
                else:
                    return [None] * batch_size
            lengths = [
                len(row) if isinstance(row, (list, tuple)) else None
                for row in raw
            ]
            if len(lengths) == batch_size:
                return lengths
    except Exception:
        pass
    return [None] * batch_size


def advance_game_state(
    game_id: str,
    candidates: Sequence[Tuple[float, str, str, Optional[str]]],
    epoch_number: int,
):
    """Commit the best candidate to one game's history and reset it if solved."""
    history = GAME_HISTORIES[game_id]

    if not candidates:
        consecutive_repeated_epochs[game_id] = 0
        print(
            f"\n[Epoch {epoch_number} | {game_id.upper()}] "
            "No alphabetic guess among the generated completions; history is unchanged.",
            flush=True,
        )
        return

    best_reward, best_guess, best_secret, best_reason = max(
        candidates,
        key=lambda item: item[0],
    )

    feedback = get_feedback(best_secret, best_guess)
    length_note = get_length_note(best_guess)
    status_note = (
        "INVALID: Repeated guess"
        if best_reason == "repeated_guess"
        else None
    )

    history.append(
        GuessWithFeedback(
            guess=best_guess,
            feedback=feedback,
            status_note=status_note,
            length_note=length_note,
        )
    )
    feedback_text = str(history[-1])
    solved = best_guess == best_secret

    HISTORY_TRACE.append(
        {
            "epoch": int(epoch_number),
            "game_id": game_id,
            "secret_word": best_secret,
            "guess": best_guess,
            "feedback": feedback_text,
            "reward": float(best_reward),
            "solved": bool(solved),
            "history_length_before_reset": len(history),
        }
    )

    if best_reason == "repeated_guess":
        consecutive_repeated_epochs[game_id] += 1
    else:
        consecutive_repeated_epochs[game_id] = 0

    print(
        f"[REPEATED GUESS TRACKER | {game_id.upper()}] "
        f"{consecutive_repeated_epochs[game_id]}/{maximum_repeated_guess}",
        flush=True,
    )

    if consecutive_repeated_epochs[game_id] >= maximum_repeated_guess:
        print(
            f"\n[ADAPTIVE HINT | {game_id.upper()}] "
            "Consecutive repeated-guess threshold reached.",
            flush=True,
        )
        reveal_one_secret_position(
            secret_word=best_secret,
            history=history,
            position_hints=REVEALED_POSITION_HINTS[game_id],
        )
        consecutive_repeated_epochs[game_id] = 0

    print(
        f"\n[Epoch {epoch_number} | {game_id.upper()}] "
        f"Selected guess: {best_guess} | Feedback: {feedback_text} | "
        f"Reward: {best_reward:.3f}",
        flush=True,
    )

    if solved:
        SOLVED_COUNTS[game_id] += 1
        print(
            f"[GAME SOLVED | {game_id.upper()}] "
            f"Solved {SOLVED_COUNTS[game_id]} time(s). "
            "This game's history is reset for the next epoch.",
            flush=True,
        )
        history.clear()
        REVEALED_POSITION_HINTS[game_id].clear()
        consecutive_repeated_epochs[game_id] = 0


def wordle_reward_func(
    prompts=None,
    completions=None,
    secret_word=None,
    previous_guesses=None,
    game_id=None,
    completion_ids=None,
    **kwargs,
):
    """Score independent four-completion game groups in one generation batch.

    Training generation batches contain two games (eight completions). Each
    game's reward normalization and duplicate-guess penalty remain isolated to
    its own four completions. State transitions are committed independently.
    """
    global LAST_EPOCH_TRANSITION
    global GAME_GROUPS_IN_CURRENT_OPTIMIZER_UPDATE
    global OPTIMIZER_UPDATES_COMPLETED_THIS_EPOCH

    if completions is None:
        return []
    if isinstance(completions, (str, dict)):
        completions = [completions]
    else:
        completions = list(completions)
    if not completions:
        return []

    batch_size = len(completions)
    if batch_size % NUM_GENERATIONS != 0:
        raise RuntimeError(
            f"Reward batch size ({batch_size}) must be divisible by "
            f"NUM_GENERATIONS ({NUM_GENERATIONS})."
        )

    secrets = _normalize_batch_column(secret_word, batch_size, ANSWER_WORDS[0])
    histories = _normalize_batch_column(previous_guesses, batch_size, [])
    game_ids = _normalize_batch_column(game_id, batch_size, ANSWER_WORDS[0])
    token_lengths = _completion_token_lengths(completion_ids, batch_size)

    # TRL's RepeatSampler places NUM_GENERATIONS repetitions of each game
    # consecutively. Validate that grouping before calculating group penalties.
    group_metadata = []
    group_duplicate_penalties = []
    game_ids_in_generation_batch = set()

    for group_start in range(0, batch_size, NUM_GENERATIONS):
        group_end = group_start + NUM_GENERATIONS
        group_ids = {
            str(value).strip().lower()
            for value in game_ids[group_start:group_end]
        }
        group_secrets = {
            str(value).strip().lower()
            for value in secrets[group_start:group_end]
        }

        if len(group_ids) != 1 or len(group_secrets) != 1:
            raise RuntimeError(
                "A GRPO group must contain exactly one game and one matching secret."
            )

        game_key = next(iter(group_ids))
        secret_key = next(iter(group_secrets))
        if game_key != secret_key:
            raise RuntimeError(
                f"Game id '{game_key}' does not match its hidden answer '{secret_key}'."
            )
        if game_key not in GAME_HISTORIES:
            raise RuntimeError(f"Unknown game id in reward batch: {game_key!r}.")
        if game_key in game_ids_in_generation_batch:
            raise RuntimeError(
                f"Game {game_key.upper()} occurs more than once in one generation batch."
            )
        game_ids_in_generation_batch.add(game_key)

        # All repeated rows belonging to one game must carry the same history.
        history_signatures = []
        for history in histories[group_start:group_end]:
            if history is None:
                history = []
            elif isinstance(history, str):
                history = [history]
            history_signatures.append(
                tuple(str(value).strip().lower() for value in history)
            )
        if len(set(history_signatures)) != 1:
            raise RuntimeError(
                f"The four completions for {game_key.upper()} do not share one game history."
            )

        group_duplicate_penalties.extend(
            get_group_duplicate_guess_penalties(
                completions[group_start:group_end]
            )
        )
        group_metadata.append(
            {
                "game_id": game_key,
                "secret_word": secret_key,
                "start": group_start,
                "end": group_end,
            }
        )

    if ONLINE_STATE_UPDATES_ENABLED:
        if batch_size != GENERATION_BATCH_SIZE:
            raise RuntimeError(
                f"Expected a generation batch of {GENERATION_BATCH_SIZE} completions "
                f"({GAMES_PER_GENERATION_BATCH} games), but reward function received "
                f"{batch_size}. Check GRPOConfig batching settings."
            )
        if len(group_metadata) != GAMES_PER_GENERATION_BATCH:
            raise RuntimeError(
                f"Expected {GAMES_PER_GENERATION_BATCH} distinct games in this "
                f"generation batch, found {len(group_metadata)}."
            )

    print("\n" + "=" * 70)
    print("DEBUG: RAW MODEL COMPLETIONS")
    print("=" * 70)
    for i, completion in enumerate(completions, start=1):
        extracted = extract_single_guess_tag(completion)
        print(f"\nCompletion {i}:")
        print("Raw output:", repr(completion))
        print("Extracted guess:", repr(extracted))
        print("-" * 50)

    raw_rewards = []
    final_rewards = []
    length_penalties = []
    valid_flags = []
    invalid_reasons = []
    letter_rewards = []
    candidates_by_game = {
        group["game_id"]: [] for group in group_metadata
    }

    for index, completion in enumerate(completions):
        secret = str(secrets[index]).strip().lower()
        game_key = str(game_ids[index]).strip().lower()
        history = histories[index] if histories[index] is not None else []
        if isinstance(history, str):
            history = [history]
        guess = extract_single_guess_tag(completion)
        valid, reason = validate_wordle_guess(guess, history)

        if (
            guess is not None
            and guess
            and guess.isascii()
            and guess.isalpha()
            and len(secret) == 5
            and secret.isascii()
            and secret.isalpha()
        ):
            if reason == "repeated_guess":
                raw_reward = float(INVALID_REWARDS["repeated_guess"])
                letter_reward = 0.0

                valid_flags.append(0.0)
                invalid_reasons.append("repeated_guess")
            else:
                letter_reward = wordle_letter_reward(secret, guess)
                raw_reward = (
                    letter_reward
                    + wordle_pattern_substitution_reward(secret, guess)
                )

                valid_flags.append(1.0)
                invalid_reasons.append("valid")
        else:
            if reason is None:
                reason = "format"

            raw_reward = float(INVALID_REWARDS[reason])
            letter_reward = 0.0
            valid = False

            valid_flags.append(0.0)
            invalid_reasons.append(reason)

        # Keep the existing completion-length and guess-length penalties.
        token_count = token_lengths[index]
        penalty = 0.0

        if token_count is not None:
            excess_tokens = max(0, int(token_count) - FREE_COMPLETION_TOKENS)
            penalty = min(
                MAX_LENGTH_PENALTY,
                LENGTH_PENALTY_PER_TOKEN * excess_tokens,
            )

        guess_length_penalty = (
            get_length_penalty(guess)
            if guess is not None and guess.isascii() and guess.isalpha()
            else 0.0
        )
        group_duplicate_penalty = group_duplicate_penalties[index]

        final_reward = float(
            raw_reward
            - penalty
            - guess_length_penalty
            - group_duplicate_penalty
        )

        raw_rewards.append(float(raw_reward))
        letter_rewards.append(float(letter_reward))
        length_penalties.append(float(-penalty))
        final_rewards.append(final_reward)

        if (
            guess is not None
            and guess
            and guess.isascii()
            and guess.isalpha()
        ):
            candidates_by_game[game_key].append(
                (final_reward, guess, secret, reason)
            )

    # Each reward call contains two four-completion GRPO groups. Update both
    # corresponding game states, while enforcing disjoint eight-game optimizer
    # batches and complete, non-overlapping 24-game epochs.
    if ONLINE_STATE_UPDATES_ENABLED:
        for group in group_metadata:
            game_key = group["game_id"]
            transition_index = (
                0 if LAST_EPOCH_TRANSITION is None else LAST_EPOCH_TRANSITION
            )
            epoch_number = transition_index // NUM_TRAIN_GAMES + 1

            if transition_index % NUM_TRAIN_GAMES == 0:
                if transition_index > 0:
                    if GAMES_SEEN_THIS_EPOCH != set(ANSWER_WORDS):
                        missing = sorted(set(ANSWER_WORDS) - GAMES_SEEN_THIS_EPOCH)
                        raise RuntimeError(
                            f"Epoch {epoch_number - 1} ended without covering all "
                            f"24 games. Missing: {missing}."
                        )
                    if OPTIMIZER_UPDATES_COMPLETED_THIS_EPOCH != optimizer_updates_per_epoch:
                        raise RuntimeError(
                            f"Epoch {epoch_number - 1} completed "
                            f"{OPTIMIZER_UPDATES_COMPLETED_THIS_EPOCH} optimizer batches; "
                            f"expected {optimizer_updates_per_epoch}."
                        )
                    if GAME_GROUPS_IN_CURRENT_OPTIMIZER_UPDATE != 0:
                        raise RuntimeError(
                            "An optimizer batch was incomplete at an epoch boundary."
                        )

                GAMES_SEEN_THIS_EPOCH.clear()
                GAMES_SEEN_IN_CURRENT_OPTIMIZER_UPDATE.clear()
                GAME_GROUPS_IN_CURRENT_OPTIMIZER_UPDATE = 0
                OPTIMIZER_UPDATES_COMPLETED_THIS_EPOCH = 0

            if game_key in GAMES_SEEN_THIS_EPOCH:
                raise RuntimeError(
                    f"Game {game_key.upper()} was scheduled more than once in "
                    f"training epoch {epoch_number}."
                )
            if game_key in GAMES_SEEN_IN_CURRENT_OPTIMIZER_UPDATE:
                raise RuntimeError(
                    f"Game {game_key.upper()} was repeated inside one optimizer batch."
                )

            GAMES_SEEN_THIS_EPOCH.add(game_key)
            GAMES_SEEN_IN_CURRENT_OPTIMIZER_UPDATE.add(game_key)
            GAME_GROUPS_IN_CURRENT_OPTIMIZER_UPDATE += 1
            LAST_EPOCH_TRANSITION = transition_index + 1

            advance_game_state(
                game_id=game_key,
                candidates=candidates_by_game[game_key],
                epoch_number=epoch_number,
            )

            if GAME_GROUPS_IN_CURRENT_OPTIMIZER_UPDATE == GAMES_PER_OPTIMIZER_UPDATE:
                if len(GAMES_SEEN_IN_CURRENT_OPTIMIZER_UPDATE) != GAMES_PER_OPTIMIZER_UPDATE:
                    raise RuntimeError(
                        "An optimizer batch did not contain eight distinct games."
                    )
                OPTIMIZER_UPDATES_COMPLETED_THIS_EPOCH += 1
                batch_game_names = ", ".join(
                    word.upper()
                    for word in ANSWER_WORDS
                    if word in GAMES_SEEN_IN_CURRENT_OPTIMIZER_UPDATE
                )
                print(
                    f"\n[8-GAME ACCUMULATION GROUP READY] Epoch {epoch_number} | "
                    f"Optimizer batch {OPTIMIZER_UPDATES_COMPLETED_THIS_EPOCH}/"
                    f"{optimizer_updates_per_epoch} | "
                    f"{GAMES_PER_OPTIMIZER_UPDATE} unique games: {batch_game_names}",
                    flush=True,
                )
                GAMES_SEEN_IN_CURRENT_OPTIMIZER_UPDATE.clear()
                GAME_GROUPS_IN_CURRENT_OPTIMIZER_UPDATE = 0

            if len(GAMES_SEEN_THIS_EPOCH) == NUM_TRAIN_GAMES:
                if OPTIMIZER_UPDATES_COMPLETED_THIS_EPOCH != optimizer_updates_per_epoch:
                    raise RuntimeError(
                        f"Epoch {epoch_number} covered all games but completed "
                        f"{OPTIMIZER_UPDATES_COMPLETED_THIS_EPOCH} optimizer batches; "
                        f"expected {optimizer_updates_per_epoch}."
                    )
                print(
                    f"\n[FULL EPOCH COVERAGE] Epoch {epoch_number}: "
                    f"all {NUM_TRAIN_GAMES} games processed exactly once; "
                    f"{optimizer_updates_per_epoch} optimizer updates scheduled.",
                    flush=True,
                )

    return final_rewards


print("Reward functions defined and ready for GRPOTrainer.", flush=True)


# ============================================================================
# 8. GRPO configuration and trainer initialization
# ============================================================================

training_args = GRPOConfig(
    output_dir=OUTPUT_DIR,
    max_prompt_length=None,

    # DeepSeekMath-inspired optimization settings.
    learning_rate=1e-7,
    beta=0.04,
    num_iterations=1,
    optim="adamw_torch",

    # Each generation batch contains two distinct games x four completions.
    # TRL resolves steps_per_generation to 1 because generation_batch_size and
    # per_device_train_batch_size are both 8. Four training micro-steps therefore
    # accumulate eight distinct games before each optimizer update.
    num_generations=NUM_GENERATIONS,
    generation_batch_size=GENERATION_BATCH_SIZE,
    per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

    # Match the requested GRPO loss formulation.
    loss_type="grpo",
    scale_rewards=True,

    max_steps=MAX_STEPS,
    num_train_epochs=NUM_TRAIN_EPOCHS,

    # Generation.
    max_completion_length=MAX_COMPLETION_LENGTH,
    mask_truncated_completions=False,
    temperature=ROLLOUT_TEMPERATURE,
    top_p=ROLLOUT_TOP_P,
    top_k=ROLLOUT_TOP_K,
    repetition_penalty=REPETITION_PENALTY,
    # The data collator renders Qwen's chat template with enable_thinking.

    # The 4-bit base model is loaded and prepared explicitly below.
    # Gradient checkpointing is enabled during prepare_model_for_kbit_training.
    fp16=True,
    bf16=False,
    gradient_checkpointing=False,
    # Keep the stateful dynamic collator in the main process so it sees
    # per-game history updates immediately.
    dataloader_num_workers=0,

    # Logging / saving.
    logging_steps=1,
    logging_first_step=True,
    log_completions=True,
    num_completions_to_print=NUM_GENERATIONS,
    disable_tqdm=False,
    # In inference-guided mode no Trainer is created and checkpoint saving is disabled.
    save_strategy="no" if INFERENCE_GUIDED else "steps",
    save_steps=1,
    save_total_limit=2,
    report_to="none",
    remove_unused_columns=False,
    shuffle_dataset=False,
    seed=SEED,
)

# Do not use the old Kaggle-specific private _setup_devices workaround here.
# GRPOTrainer/Accelerate initialize the device state during trainer creation.
print("=" * 68)
print("GRPO CONFIGURATION")
print("=" * 68)
print("Distinct games per generation batch:", GAMES_PER_GENERATION_BATCH)
print("Completions per game:             ", NUM_GENERATIONS)
print("Completions per generation batch: ", GENERATION_BATCH_SIZE)
print("Per-device microbatch:            ", PER_DEVICE_TRAIN_BATCH_SIZE)
print("Gradient accumulation steps:      ", GRADIENT_ACCUMULATION_STEPS)
print("Steps per generation:             ", training_args.steps_per_generation)
if training_args.steps_per_generation != 1:
    raise RuntimeError(
        f"Expected steps_per_generation=1, got {training_args.steps_per_generation}."
    )
print("Distinct games per optimizer update:", GAMES_PER_OPTIMIZER_UPDATE)
print("Maximum completion length:        ", MAX_COMPLETION_LENGTH)
print("Loss type:                   ", training_args.loss_type)
print("Reward scaling:              ", training_args.scale_rewards)
print("Optimizer:                   ", training_args.optim)
print("Completion logging:          ", training_args.log_completions)
print("Completions printed per log: ", training_args.num_completions_to_print)
print("NUM_TRAIN_EPOCHS:            ", NUM_TRAIN_EPOCHS)

if GENERATION_BATCH_SIZE != PER_DEVICE_TRAIN_BATCH_SIZE:
    raise RuntimeError(
        "This schedule requires steps_per_generation=1; set "
        "GENERATION_BATCH_SIZE equal to PER_DEVICE_TRAIN_BATCH_SIZE."
    )
if len(train_dataset) % GAMES_PER_OPTIMIZER_UPDATE != 0:
    raise RuntimeError(
        f"The {len(train_dataset)} games must be divisible by the "
        f"{GAMES_PER_OPTIMIZER_UPDATE} games in each optimizer update."
    )
if GAMES_PER_OPTIMIZER_UPDATE != 8:
    raise RuntimeError(
        f"Expected exactly eight games per optimizer update, found "
        f"{GAMES_PER_OPTIMIZER_UPDATE}."
    )

generation_batches_per_epoch = len(train_dataset) // GAMES_PER_GENERATION_BATCH
if generation_batches_per_epoch % GRADIENT_ACCUMULATION_STEPS != 0:
    raise RuntimeError(
        "The generation batches per epoch must be divisible by "
        "GRADIENT_ACCUMULATION_STEPS to avoid a partial optimizer batch."
    )
optimizer_updates_per_epoch = (
    generation_batches_per_epoch // GRADIENT_ACCUMULATION_STEPS
)
if optimizer_updates_per_epoch != 3:
    raise RuntimeError(
        f"Expected exactly 3 optimizer updates per epoch, found "
        f"{optimizer_updates_per_epoch}."
    )

print("Generation batches per dataset epoch:", generation_batches_per_epoch)
print("Games per optimizer update:         ", GAMES_PER_OPTIMIZER_UPDATE)
print("Optimizer updates per epoch:        ", optimizer_updates_per_epoch)
print(
    "Planned optimizer updates:",
    MAX_STEPS if MAX_STEPS > 0 else optimizer_updates_per_epoch * NUM_TRAIN_EPOCHS,
)


print(f"Loading {MODEL_NAME} in 4-bit NF4 mode...", flush=True)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
    quantization_config=bnb_config,
    local_files_only=True,
)

if not getattr(base_model, "is_loaded_in_4bit", False):
    raise RuntimeError(
        "The base model did not load in 4-bit mode. Check BitsAndBytes/CUDA support."
    )

print("Base model loaded in 4-bit mode.", flush=True)
print("Model device map:", getattr(base_model, "hf_device_map", "not available"))

if INFERENCE_GUIDED:
    # Use the quantized base Qwen model directly. Do not prepare PEFT adapters,
    # attach LoRA modules, create a GRPOTrainer, or initialize an optimizer.
    base_model.config.use_cache = True
    base_model.eval()
    print(
        "Inference-guided mode: evaluating the base Qwen model directly; "
        "no LoRA adapter is attached and checkpoint saving is disabled.",
        flush=True,
    )
else:
    base_model.config.use_cache = False

    # PEFT's k-bit preparation is only needed for actual LoRA training.
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    print("Initializing GRPOTrainer with the prepared 4-bit base model...", flush=True)
    trainer = GRPOTrainer(
        model=base_model,
        args=training_args,
        train_dataset=train_dataset,
        reward_funcs=wordle_reward_func,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    # Install the custom Wordle data collator.
    trainer.data_collator = dynamic_wordle_data_collator
    print("Custom Wordle data collator installed successfully.", flush=True)

    # Verify that AcceleratorState is initialized after trainer creation.
    from accelerate.state import AcceleratorState

    accelerator_state = trainer.accelerator.state
    print("Accelerator device:", trainer.accelerator.device)
    print(
        "Accelerator distributed type:",
        getattr(accelerator_state, "distributed_type", "MISSING"),
    )
    if not hasattr(accelerator_state, "distributed_type"):
        raise RuntimeError(
            "AcceleratorState is not initialized correctly. Restart the Python "
            "process and execute the script again."
        )

    print("Accelerator state initialized successfully.", flush=True)
    print("GRPOTrainer initialized successfully. Ready to start GRPO training.", flush=True)

    # Solving an individual game resets only that game's state; training
    # continues until NUM_TRAIN_EPOCHS is reached.


if not NO_PREVIEW:
    # ============================================================================
    # 9. Temporary preview: generate completions and calculate GRPO advantages
    # ============================================================================

    preview_model = trainer.model
    preview_tokenizer = tokenizer
    preview_was_training = preview_model.training

    preview_cpu_rng = torch.random.get_rng_state()
    preview_cuda_rng = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )
    preview_results = []

    # Use the same current game state for all generated completions.
    preview_secret = ANSWER_WORDS[0]
    preview_history = list(GAME_HISTORIES[preview_secret])
    preview_previous_guesses = [item.guess for item in preview_history]
    preview_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": render_user_prompt(
                preview_history,
                REVEALED_POSITION_HINTS[preview_secret],
            ),
        },
    ]

    preview_prompt_text = preview_tokenizer.apply_chat_template(
        preview_messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=ENABLE_QWEN_THINKING,
    )
    preview_device = preview_model.get_input_embeddings().weight.device
    preview_inputs = preview_tokenizer(
        preview_prompt_text,
        return_tensors="pt",
    ).to(preview_device)
    preview_prompt_length = preview_inputs["input_ids"].shape[1]

    try:
        preview_model.eval()

        # Fixed temporary sampling seed.
        torch.manual_seed(SEED + 1000)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED + 1000)

        print("\n" + "=" * 90)
        print("TEMPORARY WORDLE MODEL PREVIEW")
        print("=" * 90)
        print("\nCurrent Wordle prompt:")
        print(preview_prompt_text)
        print("\nHidden answer is used only for reward calculation.")
        print(f"Generating {NUM_GENERATIONS} completions...\n", flush=True)

        for sample_index in range(NUM_GENERATIONS):
            print("\n" + "-" * 90)
            print(f"COMPLETION {sample_index + 1}/{NUM_GENERATIONS}")
            print("-" * 90, flush=True)

            streamer = TextStreamer(
                preview_tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            with torch.inference_mode():
                output_ids = preview_model.generate(
                    **preview_inputs,
                    streamer=streamer,
                    max_new_tokens=MAX_COMPLETION_LENGTH,
                    do_sample=True,
                    temperature=ROLLOUT_TEMPERATURE,
                    top_p=ROLLOUT_TOP_P,
                    top_k=ROLLOUT_TOP_K,
                    repetition_penalty=REPETITION_PENALTY,
                    pad_token_id=preview_tokenizer.pad_token_id,
                    eos_token_id=preview_tokenizer.eos_token_id,
                    use_cache=True,
                )

            generated_ids = output_ids[0, preview_prompt_length:]
            completion_token_count = int(generated_ids.shape[0])
            full_completion = preview_tokenizer.decode(
                generated_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            print("\nFull completion:")
            print(full_completion)

            guess = extract_single_guess_tag(full_completion)
            valid, reason = validate_wordle_guess(guess, preview_previous_guesses)

            raw_reward = 0.0
            letter_reward = 0.0
            length_penalty = 0.0

        
            if valid:
                letter_reward = wordle_letter_reward(preview_secret, guess)
                raw_reward = (
                    letter_reward
                    + wordle_pattern_substitution_reward(preview_secret, guess)
                )
            else:
                if reason is None:
                    reason = "format"
                raw_reward = float(INVALID_REWARDS[reason])

            excess_tokens = max(
                0,
                completion_token_count - FREE_COMPLETION_TOKENS,
            )
            length_penalty = min(
                MAX_LENGTH_PENALTY,
                LENGTH_PENALTY_PER_TOKEN * excess_tokens,
            )


            guess_length_penalty = (
                get_length_penalty(guess)
                if guess is not None
                and guess.isascii()
                and guess.isalpha()
                else 0.0
            )

            length_penalty += guess_length_penalty

            final_reward = float(raw_reward - length_penalty)
        
            preview_results.append(
                {
                    "completion": full_completion,
                    "guess": guess,
                    "valid": valid,
                    "reason": reason if not valid else "valid",
                    "tokens": completion_token_count,
                    "letter_reward": float(letter_reward),
                    "raw_reward": float(raw_reward),
                    "length_penalty": float(length_penalty),
                    "final_reward": final_reward,
                }
            )

            print("\nParsed guess:", repr(guess))
            print("Valid:", valid)
            print("Reason:", reason if not valid else "valid")
            print("Reward:", f"{final_reward:.4f}")
            print("\n" + "-" * 90, flush=True)

    finally:
        # Restore RNG so preview sampling does not affect training sampling.
        torch.random.set_rng_state(preview_cpu_rng)
        if preview_cuda_rng is not None:
            torch.cuda.set_rng_state_all(preview_cuda_rng)

        # Restore original model mode.
        preview_model.train(preview_was_training)

        if "output_ids" in locals():
            del output_ids
        if "generated_ids" in locals():
            del generated_ids
        if "preview_inputs" in locals():
            del preview_inputs

        print("\nPreview generation finished.")
        print("Original RNG states and model mode restored.")


    if len(preview_results) != NUM_GENERATIONS:
        raise RuntimeError(
            f"Expected {NUM_GENERATIONS} completions, "
            f"but received {len(preview_results)}."
        )

    preview_duplicate_penalties = get_group_duplicate_guess_penalties(
        [item["completion"] for item in preview_results]
    )
    for index, duplicate_penalty in enumerate(preview_duplicate_penalties):
        preview_results[index]["duplicate_guess_penalty"] = float(-duplicate_penalty)
        preview_results[index]["final_reward"] -= duplicate_penalty

    reward_tensor = torch.tensor(
        [item["final_reward"] for item in preview_results],
        dtype=torch.float32,
    )
    group_mean = reward_tensor.mean()
    group_std = reward_tensor.std(unbiased=True)
    centered_rewards = reward_tensor - group_mean
    scale_mode = training_args.scale_rewards

    if scale_mode is True:
        preview_advantages = centered_rewards / (group_std + 1e-4)
    elif scale_mode is False:
        preview_advantages = centered_rewards
    else:
        raise TypeError(f"scale_rewards must be bool in TRL 0.19.1, got {scale_mode!r}")

    for index, advantage in enumerate(preview_advantages.tolist()):
        preview_results[index]["advantage"] = float(advantage)

    console = Console(force_terminal=True)
    table = Table(
        title="WORDLE PREVIEW — REWARDS AND GRPO ADVANTAGES",
        show_lines=True,
    )
    table.add_column("#", justify="center")
    table.add_column("Guess", justify="center")
    table.add_column("Validity", justify="center")
    table.add_column("Reason", justify="center")
    table.add_column("Tokens", justify="right")
    table.add_column("Letter Reward", justify="right")
    table.add_column("Length Penalty", justify="right")
    table.add_column("Final Reward", justify="right")
    table.add_column("Advantage", justify="right")

    for index, item in enumerate(preview_results, start=1):
        if item["advantage"] > 0:
            advantage_style = "green"
        elif item["advantage"] < 0:
            advantage_style = "red"
        else:
            advantage_style = "yellow"

        table.add_row(
            str(index),
            str(item["guess"]),
            "VALID" if item["valid"] else "INVALID",
            str(item["reason"]),
            str(item["tokens"]),
            f'{item["letter_reward"]:.4f}',
            f'{-item["length_penalty"]:.4f}',
            f'{item["final_reward"]:.4f}',
            f'[{advantage_style}]{item["advantage"]:.4f}[/{advantage_style}]',
        )

    console.print("\n")
    console.print(table)
    console.print("\n[bold]GROUP STATISTICS[/bold]")
    console.print(f"Number of completions : {len(preview_results)}")
    console.print(f"Mean reward           : {group_mean.item():.6f}")
    console.print(f"Group std (sample)    : {group_std.item():.6f}")
    console.print(f"Reward scaling        : {scale_mode}")
    console.print("Advantage epsilon     : 0.0001")
    print("\nThis was a preview only. No GRPO training update was performed.")

    if PREVIEW_ONLY:
        print(
            "WORDLE_PREVIEW_ONLY=1: stopping before GRPO training. "
            "Unset this environment variable to start training.",
            flush=True,
        )
        raise SystemExit(0)


# ============================================================================
# 10. Reward-guided inference: full Wordle loop without training updates
# ============================================================================

def run_inference_guided():
    """Run all 24 online games without loss or model weight updates."""
    inference_model = base_model
    was_training = inference_model.training
    inference_model.eval()

    groups_completed = 0
    total_epochs_completed = 0

    print("\n" + "=" * 90)
    print("REWARD-GUIDED WORDLE INFERENCE")
    print("=" * 90)
    print(f"Independent games: {len(ANSWER_WORDS)}")
    print(f"Completions per game per epoch: {NUM_GENERATIONS}")
    print("Reward calculation: enabled")
    print("Advantage calculation: enabled (reporting only)")
    print("Loss / backpropagation / optimizer step: disabled")
    print("Model weight updates: disabled")
    print(f"Maximum epochs: {NUM_TRAIN_EPOCHS}")

    try:
        for epoch_number in range(1, NUM_TRAIN_EPOCHS + 1):
            print("\n" + "#" * 90)
            print(f"INFERENCE EPOCH {epoch_number}/{NUM_TRAIN_EPOCHS}")
            print("#" * 90)

            for game_index, secret in enumerate(ANSWER_WORDS, start=1):
                current_history = list(GAME_HISTORIES[secret])
                previous_guesses = [item.guess for item in current_history]
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": render_user_prompt(
                            current_history,
                            REVEALED_POSITION_HINTS[secret],
                        ),
                    },
                ]
                prompt_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=ENABLE_QWEN_THINKING,
                )

                input_device = inference_model.get_input_embeddings().weight.device
                model_inputs = tokenizer(
                    prompt_text,
                    return_tensors="pt",
                ).to(input_device)
                prompt_length = model_inputs["input_ids"].shape[1]

                print("\n" + "=" * 90)
                print(
                    f"EPOCH {epoch_number}/{NUM_TRAIN_EPOCHS} | "
                    f"GAME {game_index}/{len(ANSWER_WORDS)}: {secret.upper()}"
                )
                print("=" * 90)
                print("Current Wordle prompt:")
                print(prompt_text)
                print(f"\nGenerating {NUM_GENERATIONS} completions...", flush=True)

                with torch.inference_mode():
                    output_sequences = inference_model.generate(
                        **model_inputs,
                        num_return_sequences=NUM_GENERATIONS,
                        max_new_tokens=MAX_COMPLETION_LENGTH,
                        do_sample=True,
                        temperature=ROLLOUT_TEMPERATURE,
                        top_p=ROLLOUT_TOP_P,
                        top_k=ROLLOUT_TOP_K,
                        repetition_penalty=REPETITION_PENALTY,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        use_cache=True,
                    )

                group_completions = []
                group_completion_ids = []

                for sample_index in range(NUM_GENERATIONS):
                    generated_ids = output_sequences[sample_index, prompt_length:]

                    if tokenizer.eos_token_id is not None:
                        eos_positions = (
                            generated_ids == tokenizer.eos_token_id
                        ).nonzero(as_tuple=True)[0]
                        if len(eos_positions) > 0:
                            generated_ids = generated_ids[: int(eos_positions[0].item()) + 1]

                    generated_id_list = generated_ids.detach().cpu().tolist()
                    completion_text = tokenizer.decode(
                        generated_ids,
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )

                    group_completions.append(completion_text)
                    group_completion_ids.append(generated_id_list)

                    print("\n" + "-" * 80)
                    print(f"COMPLETION {sample_index + 1}/{NUM_GENERATIONS}")
                    print("-" * 80)
                    print(completion_text)
                    print(
                        "Extracted guess:",
                        repr(extract_single_guess_tag(completion_text)),
                    )

                final_rewards = wordle_reward_func(
                    prompts=[prompt_text] * NUM_GENERATIONS,
                    completions=group_completions,
                    secret_word=[secret] * NUM_GENERATIONS,
                    previous_guesses=[list(previous_guesses) for _ in range(NUM_GENERATIONS)],
                    game_id=[secret] * NUM_GENERATIONS,
                    completion_ids=group_completion_ids,
                )

                reward_tensor = torch.tensor(final_rewards, dtype=torch.float32)
                group_mean = reward_tensor.mean()
                group_std = reward_tensor.std(unbiased=True)
                centered_rewards = reward_tensor - group_mean

                if training_args.scale_rewards is True:
                    group_advantages = centered_rewards / (group_std + 1e-4)
                elif training_args.scale_rewards is False:
                    group_advantages = centered_rewards
                else:
                    raise TypeError(
                        "scale_rewards must be bool in TRL 0.19.1, "
                        f"got {training_args.scale_rewards!r}"
                    )

                table = Table(
                    title=(
                        f"EPOCH {epoch_number} | {secret.upper()} — "
                        "REWARDS AND ADVANTAGES"
                    ),
                    show_lines=True,
                )
                table.add_column("#", justify="center")
                table.add_column("Guess", justify="center")
                table.add_column("Validity", justify="center")
                table.add_column("Reason", justify="center")
                table.add_column("Tokens", justify="right")
                table.add_column("Final Reward", justify="right")
                table.add_column("Advantage", justify="right")

                candidates = []
                for index, completion in enumerate(group_completions):
                    guess = extract_single_guess_tag(completion)
                    valid, reason = validate_wordle_guess(guess, previous_guesses)
                    reason_text = "valid" if valid else (reason or "format")

                    advantage = float(group_advantages[index].item())
                    if advantage > 0:
                        advantage_style = "green"
                    elif advantage < 0:
                        advantage_style = "red"
                    else:
                        advantage_style = "yellow"

                    table.add_row(
                        str(index + 1),
                        str(guess),
                        "VALID" if valid else "INVALID",
                        reason_text,
                        str(len(group_completion_ids[index])),
                        f"{float(final_rewards[index]):.4f}",
                        f"[{advantage_style}]{advantage:.4f}[/{advantage_style}]",
                    )

                    if (
                        guess is not None
                        and guess
                        and guess.isascii()
                        and guess.isalpha()
                    ):
                        candidates.append(
                            (float(final_rewards[index]), guess, secret, reason)
                        )

                Console(force_terminal=True).print(table)
                print(f"Group mean reward: {group_mean.item():.6f}")
                print(f"Group sample std:  {group_std.item():.6f}")
                print("Advantage epsilon: 0.0001")

                # This updates only the selected game's in-memory Wordle state.
                advance_game_state(
                    game_id=secret,
                    candidates=candidates,
                    epoch_number=epoch_number,
                )

                groups_completed += 1
                del output_sequences, model_inputs

            total_epochs_completed = epoch_number

    finally:
        inference_model.train(was_training)

    print("\n" + "=" * 90)
    print("REWARD-GUIDED INFERENCE FINISHED")
    print("=" * 90)
    print(f"Epochs completed: {total_epochs_completed}")
    print(f"Game groups completed: {groups_completed}")
    print("Solved counts:")
    for secret in ANSWER_WORDS:
        print(f"  {secret.upper()}: {SOLVED_COUNTS[secret]}")
    print("Final active game histories:")
    for secret in ANSWER_WORDS:
        history = GAME_HISTORIES[secret]
        print(f"  {secret.upper()} ({len(history)} stored guesses):")
        for step, item in enumerate(history[-MAX_HISTORY:], start=1):
            print(
                f"    {step}. {item.guess} | "
                f"{''.join(x.value for x in item.feedback)}",
                flush=True,
            )

    print("No loss was calculated and no model weights were updated.", flush=True)



if INFERENCE_GUIDED:
    run_inference_guided()
    raise SystemExit(0)



# ============================================================================
# 10. Online GRPO training and saving
# ============================================================================

print("\nStarting online multi-game Wordle GRPO training...", flush=True)
print(
    f"Each epoch processes all {len(ANSWER_WORDS)} games exactly once. "
    f"Each game receives {NUM_GENERATIONS} completions. "
    f"Every generation batch contains {GAMES_PER_GENERATION_BATCH} distinct games; "
    f"{GRADIENT_ACCUMULATION_STEPS} generation batches accumulate "
    f"{GAMES_PER_OPTIMIZER_UPDATE} unique games per optimizer update. "
    f"Expected optimizer updates: {optimizer_updates_per_epoch} per epoch, "
    f"{optimizer_updates_per_epoch * NUM_TRAIN_EPOCHS} total. "
    f"Solved games reset for the following epoch. Training runs for "
    f"{NUM_TRAIN_EPOCHS} epochs.",
    flush=True,
)

ONLINE_STATE_UPDATES_ENABLED = True
LAST_EPOCH_TRANSITION = None
GAMES_SEEN_THIS_EPOCH.clear()
GAMES_SEEN_IN_CURRENT_OPTIMIZER_UPDATE.clear()
GAME_GROUPS_IN_CURRENT_OPTIMIZER_UPDATE = 0
OPTIMIZER_UPDATES_COMPLETED_THIS_EPOCH = 0
try:
    train_result = trainer.train()
finally:
    ONLINE_STATE_UPDATES_ENABLED = False

expected_game_transitions = NUM_TRAIN_GAMES * NUM_TRAIN_EPOCHS
if LAST_EPOCH_TRANSITION != expected_game_transitions:
    raise RuntimeError(
        f"Training processed {LAST_EPOCH_TRANSITION or 0} game groups; "
        f"expected {expected_game_transitions}."
    )
if GAMES_SEEN_THIS_EPOCH != set(ANSWER_WORDS):
    missing = sorted(set(ANSWER_WORDS) - GAMES_SEEN_THIS_EPOCH)
    raise RuntimeError(
        f"The final training epoch did not cover all games exactly once. Missing: {missing}."
    )
if OPTIMIZER_UPDATES_COMPLETED_THIS_EPOCH != optimizer_updates_per_epoch:
    raise RuntimeError(
        f"The final epoch completed {OPTIMIZER_UPDATES_COMPLETED_THIS_EPOCH} "
        f"optimizer batches; expected {optimizer_updates_per_epoch}."
    )
if GAME_GROUPS_IN_CURRENT_OPTIMIZER_UPDATE != 0:
    raise RuntimeError("The final optimizer batch was incomplete.")

actual_optimizer_updates = int(trainer.state.global_step)
expected_optimizer_updates = optimizer_updates_per_epoch * NUM_TRAIN_EPOCHS
if actual_optimizer_updates != expected_optimizer_updates:
    raise RuntimeError(
        f"Trainer performed {actual_optimizer_updates} optimizer updates; "
        f"expected {expected_optimizer_updates}."
    )

print("\nGRPO training completed.", flush=True)
print(f"Verified optimizer updates: {actual_optimizer_updates}", flush=True)
print(train_result)
print("\nSolved-game counts:", flush=True)
for word in ANSWER_WORDS:
    print(f"  {word.upper()}: {SOLVED_COUNTS[word]}", flush=True)
print("\nFinal active Wordle histories:", flush=True)
for word in ANSWER_WORDS:
    history = GAME_HISTORIES[word]
    print(f"  {word.upper()} ({len(history)} stored guesses):", flush=True)
    for step, item in enumerate(history[-MAX_HISTORY:], start=1):
        print(
            f"    {step}. {item.guess} | {''.join(x.value for x in item.feedback)}",
            flush=True,
        )

print("Saving the trained LoRA adapter and tokenizer...", flush=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

training_metrics = {
    key: (float(value) if isinstance(value, (int, float)) else str(value))
    for key, value in train_result.metrics.items()
}

training_report = {
    "model_name": MODEL_NAME,
    "trl_version_target": "0.19.1",
    "training_objective": "online_multi_game_grpo_three_optimizer_updates_per_epoch",
    "train_answer_words": ANSWER_WORDS,
    "number_of_independent_games": len(ANSWER_WORDS),
    "unique_initial_state_count": len(train_dataset),
    "games_per_epoch": len(ANSWER_WORDS),
    "distinct_games_per_generation_batch": GAMES_PER_GENERATION_BATCH,
    "num_generations": NUM_GENERATIONS,
    "generation_batch_size_completions": GENERATION_BATCH_SIZE,
    "per_device_train_batch_size": PER_DEVICE_TRAIN_BATCH_SIZE,
    "steps_per_generation": training_args.steps_per_generation,
    "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
    "distinct_games_per_optimizer_update": GAMES_PER_OPTIMIZER_UPDATE,
    "generation_batches_per_epoch": generation_batches_per_epoch,
    "optimizer_updates_per_epoch": optimizer_updates_per_epoch,
    "actual_optimizer_updates": actual_optimizer_updates,
    "planned_optimizer_updates": (
        MAX_STEPS if MAX_STEPS > 0
        else optimizer_updates_per_epoch * NUM_TRAIN_EPOCHS
    ),
    "prompt_history_limit": MAX_HISTORY,
    "guess_count_limit": None,
    "repetition_penalty": REPETITION_PENALTY,
    "group_duplicate_guess_penalty": GROUP_DUPLICATE_GUESS_PENALTY,
    "no_solver": True,
    "no_generation_retries": True,
    "format_invalid_reward": INVALID_REWARDS["format"],
    "solved_counts": dict(SOLVED_COUNTS),
    "online_history": HISTORY_TRACE,
    "final_histories": {
        word: [
            {
                "guess": item.guess,
                "feedback": "".join(x.value for x in item.feedback),
            }
            for item in GAME_HISTORIES[word]
        ]
        for word in ANSWER_WORDS
    },
    "grpo_config": {
        "learning_rate": 1e-6,
        "beta": 0.04,
        "num_generations": NUM_GENERATIONS,
        "generation_batch_size": GENERATION_BATCH_SIZE,
        "per_device_train_batch_size": PER_DEVICE_TRAIN_BATCH_SIZE,
        "steps_per_generation": training_args.steps_per_generation,
        "games_per_optimizer_update": GAMES_PER_OPTIMIZER_UPDATE,
        "max_completion_length": MAX_COMPLETION_LENGTH,
        "repetition_penalty": REPETITION_PENALTY,
        "group_duplicate_guess_penalty": GROUP_DUPLICATE_GUESS_PENALTY,
        "num_iterations": 1,
        "loss_type": "grpo",
        "scale_rewards": True,
        "optimizer": "adamw_torch",
        "max_steps": MAX_STEPS,
        "num_train_epochs": NUM_TRAIN_EPOCHS,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "optimizer_updates_per_epoch": optimizer_updates_per_epoch,
        "log_completions": True,
        "num_completions_to_print": NUM_GENERATIONS,
    },
    "training_metrics": training_metrics,
}

report_path = os.path.join(OUTPUT_DIR, "training_report.json")
with open(report_path, "w", encoding="utf-8") as report_file:
    json.dump(training_report, report_file, ensure_ascii=False, indent=2)

print("\nTraining artifacts saved successfully.", flush=True)
print(f"Saved adapter and tokenizer to: {OUTPUT_DIR}")
print(f"Saved training report to: {report_path}")


# ============================================================================
# Scope and interpretation notes
# ============================================================================
# 1) There are 24 independent hidden answers, each with its own game history.
#    A secret is reward metadata and never appears in its own model prompt.
# 2) Each game receives one GRPO group of NUM_GENERATIONS completions per epoch.
#    Each generation batch contains two distinct games; four such batches are
#    accumulated into one optimizer update over eight unique games. Twelve
#    generation batches form three optimizer updates per epoch. The sequential
#    sampler and runtime guards ensure all 24 dataset rows are visited exactly
#    once per epoch with no overlap between the three eight-game optimizer batches.
# 3) The highest-reward alphabetic candidate advances only its corresponding
#    game's history. If it equals that game's secret, that game resets immediately
#    for the next epoch; the other 23 game states are unaffected.
# 4) A game's full history remains available for repeat validation. Only the
#    latest MAX_HISTORY entries are rendered in its prompt. There is no guess cap.
# 5) Training ends only after NUM_TRAIN_EPOCHS (200) epochs because max_steps=-1;
#    solving any game does not stop the trainer.
# 6) No solver, teacher trajectories, random-history augmentation, initial
#    policy rollouts, or retry loop is used.
# 7) A completion with no valid <guess> tag receives the configured format
#    penalty. If no alphabetic candidate exists in a group, that game's history
#    remains unchanged for that epoch.
