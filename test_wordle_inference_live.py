# -*- coding: utf-8 -*-
"""Pure inference test for a Qwen3-1.7B Wordle GRPO LoRA checkpoint.

Loads the original 4-bit base model, attaches the selected PEFT/LoRA adapter,
and plays ONE Wordle game. The secret word is used only locally to calculate
Wordle feedback; it is never included in the model prompt.

No Trainer, reward function, loss, backward pass, optimizer, or weight update
is used in this script.
"""

import os
import re
from collections import Counter
import random

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextStreamer,
)
from peft import PeftModel


# -----------------------------------------------------------------------------
# 1. Paths and test settings
# -----------------------------------------------------------------------------

BASE_MODEL_DIR = r"C:\Users\DMFRendering\Models\Qwen3-1.7B"
CHECKPOINT_DIR = (
    r"qwen3-1.7b-wordle-grpo-lora\run_20261214_115107_394120\checkpoint-144"
)

# Change this word to test another hidden answer. It is never put in the prompt.
SECRET_WORD = "TOUCH"

# Maximum number of model-generation cycles. Change this value manually.
MAX_ATTEMPTS = 100

# Match the training script prompt/history behaviour.
MAX_HISTORY = 1000
MAX_REPEATED_GUESSES_BEFORE_HINT = 20000

# Match the generation settings used by the training script.
ENABLE_QWEN_THINKING = False
TEMPERATURE = 0.65
TOP_P = 0.95
TOP_K = 20
REPETITION_PENALTY = 1.2
MAX_NEW_TOKENS = 1024
SEED = 5245


# -----------------------------------------------------------------------------
# 2. Prompt (kept consistent with the training script)
# -----------------------------------------------------------------------------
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

# SYSTEM_PROMPT = """
# You are playing Wordle, a word-guessing game.

# ### Game Rules:
# - There are 5 attempts to guess the secret **5-letter** word.
# - Each guess must be a valid **5-letter English word **.
# - After each guess, you will receive feedback indicating how close your guess was.
# - You must never repeat a previous guess.

# ### Feedback Format:
# Each letter in your guess will receive one of three symbols:
# 1. Yes: The letter is in the word and in the CORRECT position.
# 2. Wrong Pos: The letter is in the word but in the WRONG position.
# 3. No: The letter isn NOT in the word.

# ### Example:
# Secret Word: MUSIC

# Guess 1: <guess>JUICE</guess>
#     Feedback: J(No) U(Yes) I(Wrong Pos) C(Wrong Pos) E(No)
#         Solution:
#             U(Yes): It must remain unchanged: _ U _ _ _
#             I(Wrong Pos), C(Wrong Pos): You must change their positions: C U _ I _
#             J(No), E(No): You must change and replace these letters, for example, you can replace them with C and B: C U B I C
#             So your guess is <guess>CUBIC</guess>
# Guess 2: <guess>CUBIC</guess> 
#     Feedback: C(No) U(Yes) B(No) I(Yes) C(Yes)
#         Solution:
#             U(Yes), I(Yes), C(Yes): They must remain unchanged: _ U _ I C
#             C(No), B(No): You must change and replace these letters, for example, you can replace them with M and S: M U S I C
#             So your guess is <guess>MUSIC</guess>
# Guess 3: <guess>MUSIC</guess>
#     Feedback: M(Yes) U(Yes) S(Yes) I(Yes) C(Yes)
#         Solution:
#             M(Yes), U(Yes), S(Yes), I(Yes), C(Yes) must remain unchanged: M U S I C
#             Since each letter has a (Yes) symbol, you eventually managed to solve the problem 

# ### Response Format:
# Think briefly about the feedback and previous guesses.
# Do not repeat any previous guess.

# Return exactly one new five-letter guess:

# Do not use Markdown or code fences.
# Keep your reasoning short.
# Think through the problem step by step. First, provide your reasoning within <think> and </think> tags. Then, return your guessed word in the following format:

# <guess>guessed-word</guess>
# """


# -----------------------------------------------------------------------------
# 3. Wordle feedback and prompt construction
# -----------------------------------------------------------------------------

def get_feedback(secret_word: str, guess: str):
    """Return Wordle feedback, including correct handling of repeated letters."""
    secret_word = secret_word.strip().lower()
    guess = guess.strip().lower()

    feedback = ["No"] * len(guess)
    remaining = Counter()

    # First pass: exact-position matches.
    for i in range(min(len(secret_word), len(guess))):
        if guess[i] == secret_word[i]:
            feedback[i] = "Yes"
        else:
            remaining[secret_word[i]] += 1

    # Include any secret letters not reached by a shorter guess.
    for i in range(len(guess), len(secret_word)):
        remaining[secret_word[i]] += 1

    # Second pass: misplaced letters, respecting duplicate-letter counts.
    for i in range(min(len(secret_word), len(guess))):
        if feedback[i] == "Yes":
            continue
        if remaining[guess[i]] > 0:
            feedback[i] = "Wrong Pos"
            remaining[guess[i]] -= 1

    return feedback


def get_length_note(guess: str):
    """Use the same length note as the original training script."""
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


def render_user_prompt(history, position_hints=None):
    """Mirror the training script's Wordle prompt construction."""
    # Keep all history for validation, but show only the latest 100 entries.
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
    position_names = ["first", "second", "third", "fourth", "fifth"]
    displayed_guess_counts = {}
    unique_guesses = []

    for index, item in enumerate(history, start=1):
        guess = item["guess"].lower()

        if guess not in unique_guesses:
            unique_guesses.append(guess)

        displayed_guess_counts[guess] = displayed_guess_counts.get(guess, 0) + 1
        occurrence = displayed_guess_counts[guess]

        # The original prompt displays only the first and second occurrences.
        if occurrence <= 2:
            feedback_text = " ".join(
                f"{letter}({status})"
                for letter, status in zip(guess, item["feedback"])
            )

            if item.get("length_note"):
                feedback_text += f" | {item['length_note']}"
            if item.get("status_note"):
                feedback_text += f" | {item['status_note']}"

            if occurrence == 2:
                prompt += (
                    f"\nGuess {index}: {guess} - "
                    f"Feedback: {feedback_text} | INVALID: Repeated guess"
                )
            else:
                prompt += (
                    f"\nGuess {index}: {guess} - "
                    f"Feedback: {feedback_text}"
                )

        # Continue processing the full displayed history even if a repeated
        # occurrence is not printed in the prompt.
        for position, (letter, status) in enumerate(
            zip(guess, item["feedback"])
        ):
            if status in ("Yes", "Wrong Pos") and letter not in known_letters:
                known_letters.append(letter)
            if status == "Yes":
                yes_positions[position] = letter

    if history:
        prompt += (
            "\n\nIMPORTANT — DO NOT REPEAT:\n"
            f"These words have already been guessed: {', '.join(unique_guesses)}.\n"
            "Your next guess MUST be a different five-letter word.\n"
        )

    all_known_positions = dict(yes_positions)
    for position, letter in position_hints.items():
        all_known_positions[int(position)] = letter

    # Include letters revealed by the adaptive position-hint mechanism.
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
            all_known_positions.get(position, "_") for position in range(5)
        )
        for _ in range(6):
            prompt += f"\nThe secret word is: {pattern}"

    return prompt


def reveal_one_secret_position(secret_word, history, position_hints):
    """Mirror the original training script's adaptive position hint."""
    known_positions = set()
    for item in history:
        for position, status in enumerate(item["feedback"]):
            if status == "Yes":
                known_positions.add(position)

    known_positions.update(position_hints.keys())
    available_positions = [
        position for position in range(len(secret_word))
        if position not in known_positions
    ]

    if not available_positions:
        print("[ADAPTIVE HINT] No unknown positions remain.", flush=True)
        return None

    position = random.choice(available_positions)
    letter = secret_word[position]
    position_hints[position] = letter
    print(
        f"\n[ADAPTIVE HINT] Revealed position {position + 1}: {letter}",
        flush=True,
    )
    return position, letter


def extract_single_guess(text: str):
    matches = re.findall(
        r"<guess>(.*?)</guess>", text, flags=re.IGNORECASE | re.DOTALL
    )
    if len(matches) != 1:
        return None
    return matches[0].strip().lower()


# -----------------------------------------------------------------------------
# 4. Validate local paths and load the base model + trained LoRA adapter
# -----------------------------------------------------------------------------

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. This script expects your CUDA setup.")

if not os.path.isdir(BASE_MODEL_DIR):
    raise FileNotFoundError(f"Base model directory not found: {BASE_MODEL_DIR}")

if not os.path.isdir(CHECKPOINT_DIR):
    raise FileNotFoundError(f"Checkpoint directory not found: {CHECKPOINT_DIR}")

adapter_config_path = os.path.join(CHECKPOINT_DIR, "adapter_config.json")
adapter_weight_candidates = (
    "adapter_model.safetensors",
    "adapter_model.bin",
)

if not os.path.isfile(adapter_config_path):
    raise FileNotFoundError(
        "adapter_config.json was not found in the selected checkpoint. "
        "Check that CHECKPOINT_DIR points to a PEFT/LoRA checkpoint folder."
    )

if not any(
    os.path.isfile(os.path.join(CHECKPOINT_DIR, filename))
    for filename in adapter_weight_candidates
):
    raise FileNotFoundError(
        "No adapter_model.safetensors or adapter_model.bin was found in "
        f"{CHECKPOINT_DIR}"
    )

SECRET_WORD = SECRET_WORD.strip().lower()
if len(SECRET_WORD) != 5 or not SECRET_WORD.isascii() or not SECRET_WORD.isalpha():
    raise ValueError("SECRET_WORD must be exactly five English letters.")

print("=" * 80)
print("PURE WORDLE INFERENCE — QWEN3-1.7B + LoRA CHECKPOINT")
print("=" * 80)
print("Base model:       ", BASE_MODEL_DIR)
print("LoRA checkpoint: ", CHECKPOINT_DIR)
print("Secret word:       [hidden from model]")
print("Maximum generation cycles:", MAX_ATTEMPTS)
print("CUDA GPU:         ", torch.cuda.get_device_name(0))

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

print("\nLoading tokenizer...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL_DIR,
    local_files_only=True,
)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading 4-bit base model...", flush=True)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_DIR,
    torch_dtype=torch.float16,
    device_map="auto",
    quantization_config=bnb_config,
    local_files_only=True,
)

if not getattr(base_model, "is_loaded_in_4bit", False):
    raise RuntimeError("The base model did not load in 4-bit mode.")

print("Attaching the trained LoRA adapter...", flush=True)
model = PeftModel.from_pretrained(
    base_model,
    CHECKPOINT_DIR,
    is_trainable=False,
)
model.config.use_cache = True
model.eval()

print("\nLoRA checkpoint loaded successfully.", flush=True)
print("Model is in eval mode:", not model.training)
print("No Trainer or optimizer has been created.")


# -----------------------------------------------------------------------------
# 5. Play one Wordle game — one model completion per turn
# -----------------------------------------------------------------------------

history = []
position_hints = {}
consecutive_repeated_guesses = 0
solved = False
attempt = 0

try:
    while MAX_ATTEMPTS is None or attempt < MAX_ATTEMPTS:
        attempt += 1

        user_prompt = render_user_prompt(history, position_hints)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=ENABLE_QWEN_THINKING,
        )

        input_device = model.get_input_embeddings().weight.device
        model_inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
        ).to(input_device)
        prompt_length = model_inputs["input_ids"].shape[1]

        print("\n" + "=" * 80)
        print(f"ATTEMPT {attempt}")
        print("=" * 80)
        print("Prompt history:")
        print(user_prompt)
        print("\nModel output (live):", flush=True)
        streamer = TextStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        with torch.inference_mode():
            output_ids = model.generate(
                **model_inputs,
                streamer=streamer,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                top_k=TOP_K,
                repetition_penalty=REPETITION_PENALTY,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        print("", flush=True)  # Move to a fresh line after the live stream.

        generated_ids = output_ids[0, prompt_length:]
        completion = tokenizer.decode(
            generated_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        # The completion was already displayed token-by-token by TextStreamer.
        # Decode it again only for deterministic parsing; do not print it twice.
        guess = extract_single_guess(completion)
        print("\nExtracted guess:", repr(guess))

        if guess is None:
            consecutive_repeated_guesses = 0
            print(
                "No single <guess>...</guess> tag was found. "
                "History is unchanged; the next cycle will use the same prompt."
            )
            del output_ids, generated_ids, model_inputs
            continue

        if not guess or not guess.isascii() or not guess.isalpha():
            consecutive_repeated_guesses = 0
            print(
                "The extracted guess is not an ASCII alphabetic word. "
                "History is unchanged; the next cycle will use the same prompt."
            )
            del output_ids, generated_ids, model_inputs
            continue

        previous_guesses = {item["guess"] for item in history}
        repeated = guess in previous_guesses

        # The secret is used only after generation, exactly as in the
        # training script's feedback/state-transition path.
        feedback = get_feedback(SECRET_WORD, guess)
        length_note = get_length_note(guess)
        status_note = "INVALID: Repeated guess" if repeated else None

        feedback_text = " ".join(
            f"{letter}({status})" for letter, status in zip(guess, feedback)
        )
        if length_note:
            feedback_text += f" | {length_note}"
        if status_note:
            feedback_text += f" | {status_note}"
        print("Feedback:", feedback_text)

        history.append(
            {
                "guess": guess,
                "feedback": feedback,
                "length_note": length_note,
                "status_note": status_note,
            }
        )

        if repeated:
            consecutive_repeated_guesses += 1
        else:
            consecutive_repeated_guesses = 0

        print(
            "Repeated-guess tracker: "
            f"{consecutive_repeated_guesses}/"
            f"{MAX_REPEATED_GUESSES_BEFORE_HINT}",
            flush=True,
        )

        if consecutive_repeated_guesses >= MAX_REPEATED_GUESSES_BEFORE_HINT:
            reveal_one_secret_position(SECRET_WORD, history, position_hints)
            consecutive_repeated_guesses = 0

        if guess == SECRET_WORD:
            solved = True
            print(f"\nSOLVED in {attempt} attempt(s): {SECRET_WORD.upper()}")
            break

        del output_ids, generated_ids, model_inputs

finally:
    model.eval()
    print("\nInference finished. Model weights were not updated.")


print("\n" + "=" * 80)
print("FINAL RESULT")
print("=" * 80)
print("Solved:", solved)
print("Generation cycles:", attempt)
print("Accepted guesses:", len(history))
print("Guess history:")
for index, item in enumerate(history, start=1):
    feedback_text = " ".join(
        f"{letter}({status})"
        for letter, status in zip(item["guess"], item["feedback"])
    )
    print(f"{index:02d}. {item['guess']:<10} | {feedback_text}")

if not solved and MAX_ATTEMPTS is not None and attempt >= MAX_ATTEMPTS:
    print(f"Stopped at the configured limit of {MAX_ATTEMPTS} attempts.")
