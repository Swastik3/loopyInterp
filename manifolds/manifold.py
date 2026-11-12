"""Prompt builders, in-memory depth capture, and PCA plots in one file.

Pattern: https://github.com/goodfire-ai/sae-manifold/blob/main/data.py
Save PNG/GIF plots and PCA coordinates as JSON. Raw activations stay in RAM.
"""

from __future__ import annotations

import argparse
import colorsys
import json
import re
import shutil
from inspect import signature
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

HERE = Path(__file__).resolve().parent
MODEL_DIRECTORIES = {
    "ouro": "ouro-2.6b",
    "huginn": "huginn",
    "standard": "qwen3-4b-base",
}
LOOPED_MODELS = {"ouro", "huginn"}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CHAT_INSTRUCTIONS = {
    "age2": "Return exactly one digit, 0-9. No explanation or reasoning.",
    "cyclic2": "Return exactly one digit, 0-6. No explanation or reasoning.",
    "mod7": "Return exactly one digit, 0-6. No explanation or reasoning.",
    "weekdays": "Return only the weekday name. No explanation or reasoning.",
}


def stream_dataset(name, *configs):
    """Read reference datasets in source order without materializing them on disk."""
    from datasets import load_dataset

    return load_dataset(
        name, *configs, split="train", streaming=True, cache_dir=str(HERE / "data")
    )


def build_colors():
    prompts, labels = [], []
    for index, row in enumerate(stream_dataset("burkelibbey/colors")):
        if index % 10:
            continue
        code = row["color"]
        digits = code.lstrip("#")
        rgb = [int(digits[start : start + 2], 16) / 255 for start in (0, 2, 4)]
        hue, lightness, saturation = colorsys.rgb_to_hls(*rgb)
        if not (0.2 <= lightness <= 0.8 and 0.2 <= saturation <= 0.8):
            continue
        prompts.append(f"The hex code {code} is for the color")
        labels.append(
            {"hex": code, "hue": hue, "lightness": lightness, "saturation": saturation}
        )
    return prompts, labels


def build_days():
    """The reference's 7 weekdays by 8 times of day."""
    times = [
        "the crack of dawn",
        "early morning",
        "late morning",
        "noon",
        "afternoon",
        "evening",
        "night",
        "midnight",
    ]
    prompts, labels = [], []
    for day_index, day in enumerate(DAYS):
        for time_index, time in enumerate(times):
            prompts.append(f"It's {time} on {day}")
            labels.append(
                {"day": day, "day_idx": day_index, "time": time, "time_idx": time_index}
            )
    return prompts, labels


def build_weekdays():
    """Use the same eight phrasings for every start, offset, and direction."""
    numbers = ["zero", "one", "two", "three", "four", "five", "six", "seven"]
    prompts, labels = [], []
    for start, day in enumerate(DAYS):
        for direction_index, (direction, sign) in enumerate(
            (("before", -1), ("after", 1))
        ):
            relative = "earlier" if sign < 0 else "later"
            synonym = "prior to" if sign < 0 else "post"
            movement = "backward" if sign < 0 else "forward"
            for count in range(8):
                answer = (start + sign * count) % len(DAYS)
                unit = "day" if count == 1 else "days"
                spelled = numbers[count].capitalize()
                variants = (
                    ("completion", f"{count} {unit} {direction} {day} is"),
                    ("spelled_offset", f"{spelled} {unit} {direction} {day} is:"),
                    ("whats_question", f"What's {count} {unit} {direction} {day}?"),
                    (
                        "weekday_question",
                        f"Which weekday is {count} {unit} {direction} {day}?",
                    ),
                    ("synonym", f"{count} {unit} {synonym} {day} is"),
                    (
                        "anchor_first",
                        f"Start on {day}. {spelled} {unit} {relative} is:",
                    ),
                    (
                        "suppose_today",
                        f"Suppose today is {day}. What day is it {count} {unit} {relative}?",
                    ),
                    (
                        "directional_move",
                        f"From {day}, move {movement} {count} {unit}. The resulting weekday is",
                    ),
                )
                for template, prompt in variants:
                    prompts.append(prompt)
                    labels.append(
                        {
                            "answer": answer,
                            "day_idx": answer,
                            "day": DAYS[answer],
                            "start_day_idx": start,
                            "start_day": day,
                            "direction": direction,
                            "offset": sign * count,
                            "hops": count,
                            "final_state": answer,
                            "instance": start * 2 + direction_index,
                            "prompt_template": template,
                            "path": [
                                (start + sign * step) % len(DAYS)
                                for step in range(count + 1)
                            ],
                        }
                    )
    return prompts, labels


def build_date():
    """Every month/day in a non-leap year, in calendar order; no year in prompts."""
    months = [
        ("January", 31),
        ("February", 28),
        ("March", 31),
        ("April", 30),
        ("May", 31),
        ("June", 30),
        ("July", 31),
        ("August", 31),
        ("September", 30),
        ("October", 31),
        ("November", 30),
        ("December", 31),
    ]
    prompts, labels = [], []
    for month, (month_name, length) in enumerate(months, start=1):
        for day in range(1, length + 1):
            prompts.append(f"The date is {month_name} {day}")
            labels.append(
                {
                    "day_of_year": len(prompts),
                    "month": month,
                    "month_name": month_name,
                    "day": day,
                }
            )
    return prompts, labels


def build_age():
    return [f"They are {age} years old. " for age in range(1, 100)], [
        {"age": float(age)} for age in range(1, 100)
    ]


def build_age2():
    """Cross every single-digit starting age with every single-digit result."""
    prompts, labels = [], []
    for start in range(10):
        current = f"{start} {'year' if start == 1 else 'years'} old"
        for answer in range(10):
            offset = answer - start
            years = abs(offset)
            duration = f"{years} {'year' if years == 1 else 'years'}"
            direction = "past" if offset < 0 else "future" if offset > 0 else "zero"
            if offset < 0:
                completion = f"{duration} ago, I was"
                when = f"{duration} earlier"
                question = f"How old was I {duration} ago?"
            else:
                completion = f"In {duration}, I will be"
                when = f"{duration} later"
                question = f"How old will I be in {duration}?"
            variants = (
                ("completion", f"I am {current}. {completion} "),
                ("age_at_time", f"My age now is {start}. My age {when} is "),
                (
                    "years_old",
                    f"I am {start}. {when.capitalize()}, my age in years is ",
                ),
                ("question", f"I am {current}. {question} Answer: "),
            )
            pair_id = start * 10 + answer
            for template, prompt in variants:
                prompts.append(prompt)
                labels.append(
                    {
                        "answer": answer,
                        "start": start,
                        "offset": offset,
                        "direction": direction,
                        "hops": int(offset != 0),
                        "pair_id": pair_id,
                        "instance": pair_id,
                        "prompt_template": template,
                    }
                )
    return prompts, labels


def build_temperature():
    values = range(-30, 120)
    return [f"Today it's {value} degrees Fahrenheit outside" for value in values], [
        {"fahrenheit": float(value), "celsius": (value - 32) * 5 / 9}
        for value in values
    ]


def build_geography():
    prompts, labels = [], []
    for index, row in enumerate(stream_dataset("jamescalam/world-cities-geo")):
        if index % 3:
            continue
        prompts.append(
            f"The geographical coordinates latitude {row['latitude']} "
            f"and longitude {row['longitude']} are in the country of"
        )
        labels.append(
            {
                key: row[key]
                for key in ("latitude", "longitude", "country", "region", "continent")
            }
        )
    return prompts, labels


def build_years():
    # Match the reference's actual exclusive endpoint, including its 1999 omission.
    return [f"The date is {year}" for year in range(1800, 1999)], [
        {
            "year": float(year),
            "decade_digit": float(year % 10),
            "decade": float((year % 100) // 10),
        }
        for year in range(1800, 1999)
    ]


def build_formality():
    prompts, labels = [], []
    for row in stream_dataset("osyvokon/pavlick-formality-scores"):
        text = row["sentence"]
        if not text or len(text.strip()) < 3:
            continue
        prompts.append(text.strip())
        labels.append({"formality": float(row["avg_score"])})
        if len(prompts) == 1000:
            break
    return prompts, labels


def build_hop_task(task, hops=(1, 2, 4, 8), samples_per_hop=100, seed=42):
    """Matched random lookup problems with exactly balanced single-digit answers."""
    hops = sorted(set(hops))
    if not hops or min(hops) < 0 or max(hops) > 9:
        raise ValueError("Hop counts must be between 0 and 9.")
    if samples_per_hop < 20 or samples_per_hop % 20:
        raise ValueError("Samples per hop must be a positive multiple of 20.")
    rng = np.random.default_rng(seed)
    prompts, labels = [], []
    relations = ["next"] if task == "pointer_chase" else ["red", "blue"]
    for graph_id in range(samples_per_hop // 20):
        tables = {}
        facts = []
        for relation in relations:
            # A 20-cycle avoids a shorter backward route for up to 9 repeats.
            cycle = rng.permutation(20).tolist()
            tables[relation] = {
                node: cycle[(index + 1) % 20] for index, node in enumerate(cycle)
            }
            facts.extend(
                f"{relation}({node}) = {tables[relation][node]}" for node in range(20)
            )
        rng.shuffle(facts)
        operations = rng.choice(relations, size=max(hops)).tolist()
        context = "\n".join(facts)
        if task == "relation_chain":
            context += "\nOperations, left to right: " + (
                ", ".join(operations) or "none"
            )
        for start in range(20):
            full_path = [start]
            for operation in operations:
                full_path.append(tables[operation][full_path[-1]])
            for count in hops:
                question = (
                    f"Start at {start}. Follow next exactly {count} times."
                    if task == "pointer_chase"
                    else f"Start at {start}. Apply only the first {count} operations, left to right."
                )
                prompts.append(
                    "Use the lookup rules below on states 0-19. Return only the last "
                    "digit of the final state (0-9), with no spaces or explanation.\n"
                    + context
                    + "\n"
                    + question
                    + "\nAnswer:"
                )
                labels.append(
                    {
                        "answer": full_path[count] % 10,
                        "final_state": full_path[count],
                        "start": start,
                        "hops": count,
                        "graph_id": graph_id,
                        "instance": graph_id * 20 + start,
                        "path": full_path[: count + 1],
                        "operations": operations[:count],
                    }
                )
    return prompts, labels


def build_pointer_chase(hops=(1, 2, 4, 8), samples_per_hop=100, seed=42):
    return build_hop_task("pointer_chase", hops, samples_per_hop, seed)


def build_relation_chain(hops=(1, 2, 4, 8), samples_per_hop=100, seed=42):
    return build_hop_task("relation_chain", hops, samples_per_hop, seed)


def build_mod7(hops=(1, 2, 4, 8), samples_per_hop=100, seed=42):
    """Paired addition/subtraction expressions with balanced modulo-seven targets."""
    hops = sorted(set(hops))
    if not hops or min(hops) < 0 or max(hops) > 9:
        raise ValueError("Hop counts must be between 0 and 9.")
    if samples_per_hop < 7:
        raise ValueError("The mod7 task needs at least 7 samples per hop.")
    rng = np.random.default_rng(seed)
    prompts, labels = [], []
    for program_id in range((samples_per_hop + 6) // 7):
        operators = rng.choice(["+", "-"], size=max(hops)).tolist()
        if len(operators) >= 2:
            operators[:2] = rng.permutation(["+", "-"]).tolist()
        operands = rng.integers(1, 7, size=max(hops)).tolist()
        operations = [
            f"{operator}{operand}" for operator, operand in zip(operators, operands)
        ]
        for start in range(min(7, samples_per_hop - program_id * 7)):
            raw_path = [start]
            for operator, operand in zip(operators, operands):
                raw_path.append(
                    raw_path[-1] + (operand if operator == "+" else -operand)
                )
            for count in hops:
                applied = operations[:count]
                expression = str(start) + "".join(applied)
                answer = raw_path[count] % 7
                prompts.append(f"({expression}) mod 7 = ")
                labels.append(
                    {
                        "answer": answer,
                        "final_state": answer,
                        "start": start,
                        "hops": count,
                        "program_id": program_id,
                        "instance": program_id * 7 + start,
                        "operations": applied,
                        "operators": operators[:count],
                        "operands": operands[:count],
                        "raw_result": raw_path[count],
                        "raw_path": raw_path[: count + 1],
                        "path": [value % 7 for value in raw_path[: count + 1]],
                        "additions": operators[:count].count("+"),
                        "subtractions": operators[:count].count("-"),
                    }
                )
    return prompts, labels


def build_cyclic_task(hops, samples_per_hop, seed, *, include_reflection):
    """Show exactly the executed operations on a fixed seven-position ring."""
    hops = sorted(set(hops))
    if not hops or min(hops) < 0 or max(hops) > 9:
        raise ValueError("Hop counts must be between 0 and 9.")
    if samples_per_hop < 7:
        raise ValueError("The cyclic task needs at least 7 samples per hop.")
    rng = np.random.default_rng(seed)
    prompts, labels = [], []
    for program_id in range((samples_per_hop + 6) // 7):
        operation_types = ["forward", "backward"]
        if include_reflection:
            operation_types.append("reflect")
        kinds = rng.choice(operation_types, size=max(hops)).tolist()
        # Longer programs include every allowed operation type near the start.
        if len(kinds) >= len(operation_types):
            kinds[: len(operation_types)] = rng.permutation(operation_types).tolist()
        operations = []
        for kind in kinds:
            if kind == "reflect":
                operations.append(("Reflect.", None))
            else:
                steps = int(rng.integers(1, 7))
                offset = steps if kind == "forward" else -steps
                operations.append((f"Rotate {kind} {steps} positions.", offset))
        for start in range(min(7, samples_per_hop - program_id * 7)):
            path = [start]
            for _, offset in operations:
                path.append((-path[-1] if offset is None else path[-1] + offset) % 7)
            for count in hops:
                applied = [text for text, _ in operations[:count]]
                instructions = (
                    "\n".join(
                        f"{index + 1}. {text}" for index, text in enumerate(applied)
                    )
                    or "None; stay at the starting position."
                )
                reflection_rule = (
                    "Reflect swaps 1 with 6, 2 with 5, and 3 with 4; 0 stays 0.\n"
                    if include_reflection
                    else ""
                )
                prompts.append(
                    "Positions form a ring: 0, 1, 2, 3, 4, 5, 6, then back to 0.\n"
                    "Forward adds positions; backward subtracts positions, wrapping around the ring.\n"
                    + reflection_rule
                    + f"Start at {start}.\nOperations:\n"
                    + instructions
                    + "\n"
                    "Apply the listed operations in order.\n"
                    "Return only the final position (0-6), with no spaces or explanation.\nAnswer:"
                )
                labels.append(
                    {
                        "answer": path[count],
                        "final_state": path[count],
                        "start": start,
                        "hops": count,
                        "program_id": program_id,
                        "instance": program_id * 7 + start,
                        "path": path[: count + 1],
                        "operations": applied,
                        "backward_rotations": sum(
                            text.startswith("Rotate backward") for text in applied
                        ),
                        "reflections": applied.count("Reflect."),
                    }
                )
    return prompts, labels


def build_cyclic(hops=(1, 2, 4, 8), samples_per_hop=100, seed=42):
    """Ordered forward/backward rotations and reflections."""
    return build_cyclic_task(hops, samples_per_hop, seed, include_reflection=True)


def build_cyclic2(hops=(1, 2, 4, 8), samples_per_hop=100, seed=42):
    """Forward/backward rotations only; no reflection rules or operations."""
    return build_cyclic_task(hops, samples_per_hop, seed, include_reflection=False)


GRID_TOKENS = (
    "cat",
    "dog",
    "sun",
    "moon",
    "star",
    "sky",
    "sea",
    "rain",
    "snow",
    "wind",
    "fire",
    "water",
    "rock",
    "tree",
    "leaf",
    "grass",
    "flower",
    "bird",
    "fish",
    "horse",
    "pig",
    "fox",
    "bear",
    "lion",
    "wolf",
)
GRID_MOVES = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}


def build_grid(hops=(1, 2, 4, 8), samples_per_hop=100, seed=42):
    """Navigate shuffled token boards; balance destination cells within each board.

    Boards are paired across hop counts. Starts and programs are sampled separately
    for each hop count, conditioned on the destination (not paired trajectories).
    """
    hops = sorted(set(hops))
    if not hops or any(h < 0 or h > 9 for h in hops):
        raise ValueError("Grid hops must be between 0 and 9.")
    if samples_per_hop < 25 or samples_per_hop % 25:
        raise ValueError("Grid samples-per-hop must be a positive multiple of 25.")
    rng = np.random.default_rng(seed)
    prompts, labels = [], []
    directions = list(GRID_MOVES)
    for board_id in range(samples_per_hop // 25):
        board = rng.permutation(len(GRID_TOKENS)).reshape(5, 5)
        board_text = "\n".join(" ".join(GRID_TOKENS[i] for i in row) for row in board)
        for destination in range(25):
            goal = divmod(destination, 5)
            for hop_index, count in enumerate(hops):
                # Rejection sampling preserves legal random walks conditional on
                # their endpoint. Clamping makes the transition non-bijective.
                for _ in range(10000):
                    start = goal if count == 0 else tuple(rng.integers(0, 5, size=2))
                    moves = rng.choice(directions, size=count).tolist()
                    path = [tuple(map(int, start))]
                    boundary_hits = 0
                    for move in moves:
                        dr, dc = GRID_MOVES[move]
                        row, col = path[-1]
                        next_cell = (max(0, min(4, row + dr)), max(0, min(4, col + dc)))
                        boundary_hits += next_cell == path[-1]
                        path.append(next_cell)
                    if path[-1] == goal:
                        break
                else:
                    raise RuntimeError(
                        "Could not sample a grid walk; try another seed."
                    )
                answer = int(board[goal])
                prompts.append(
                    "Navigate this 5 by 5 grid. Rows and columns are numbered 1 to 5.\n"
                    "UP decreases the row; DOWN increases it. LEFT decreases the column; "
                    "RIGHT increases it. If a move leaves the grid, stay in the same cell.\n"
                    + board_text
                    + f"\nStart: row {start[0] + 1}, column {start[1] + 1}.\n"
                    + "Moves: "
                    + (", ".join(moves) if moves else "none")
                    + "\nReturn only the word in the final cell.\nAnswer:\n"
                )
                labels.append(
                    {
                        "answer": answer,
                        "target_token": GRID_TOKENS[answer],
                        "final_row": goal[0],
                        "final_col": goal[1],
                        "start_row": int(start[0]),
                        "start_col": int(start[1]),
                        "final_state": destination,
                        "hops": count,
                        "board_id": board_id,
                        "instance": (board_id * 25 + destination) * len(hops)
                        + hop_index,
                        "path": path,
                        "operations": moves,
                        "boundary_hits": boundary_hits,
                    }
                )
    return prompts, labels


CYCLIC_TASKS = {"cyclic", "cyclic2"}
SEVEN_STATE_TASKS = CYCLIC_TASKS | {"weekdays", "mod7"}
FIXED_REASONING_TASKS = {"weekdays", "age2"}
REASONING_TASKS = {
    "pointer_chase",
    "relation_chain",
    "grid",
    "age2",
    *SEVEN_STATE_TASKS,
}


# Add a builder returning (prompts, label dictionaries), then register it here.
EXPERIMENTS = {
    "colors": (build_colors, "hue"),
    "age": (build_age, "age"),
    "age2": (build_age2, "answer"),
    "temperature": (build_temperature, "fahrenheit"),
    "geography": (build_geography, "continent"),
    "days": (build_days, "day_idx"),
    "weekdays": (build_weekdays, "day_idx"),
    "date": (build_date, "day_of_year"),
    "years": (build_years, "year"),
    "formality": (build_formality, "formality"),
    "pointer_chase": (build_pointer_chase, "answer"),
    "relation_chain": (build_relation_chain, "answer"),
    "cyclic": (build_cyclic, "answer"),
    "cyclic2": (build_cyclic2, "answer"),
    "mod7": (build_mod7, "answer"),
    "grid": (build_grid, "final_row"),
}


# Primary colors remain first; additional views reuse the very same projection.
PLOT_FEATURES = {
    "age2": ["answer", "start", "offset", "direction"],
    "colors": ["hue", "lightness", "saturation"],
    "geography": ["latitude", "longitude", "continent"],
    "days": ["day_idx", "time_idx"],
    "weekdays": ["day_idx", "start_day_idx", "offset", "direction"],
    "date": ["day_of_year", "month", "day"],
    "years": ["year", "decade", "decade_digit"],
    "pointer_chase": ["answer", "final_state", "start", "hops"],
    "relation_chain": ["answer", "final_state", "start", "hops"],
    "cyclic": ["answer", "start", "hops"],
    "cyclic2": ["answer", "start", "hops"],
    "mod7": ["answer", "start", "hops", "raw_result"],
    "grid": ["final_row", "final_col", "start_row", "start_col", "hops"],
}


def single_token_answers(
    tokenizer, prompts, labels, answer_count=10, answer_texts=None
):
    """Check actual prompt boundaries, not just standalone answer tokenization."""
    answer_texts = answer_texts or [str(i) for i in range(answer_count)]
    encoded = [
        tokenizer.encode(text, add_special_tokens=False) for text in answer_texts
    ]
    if any(len(tokens) != 1 for tokens in encoded):
        raise ValueError(
            "This tokenizer does not encode each answer text as one token."
        )
    answer_ids = [tokens[0] for tokens in encoded]
    if len(set(answer_ids)) != len(encoded):
        raise ValueError("Answer texts must have distinct token IDs.")
    for index, (prompt, row) in enumerate(zip(prompts, labels)):
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        completion = tokenizer.encode(
            prompt + answer_texts[row["answer"]], add_special_tokens=False
        )
        if completion != prefix + [answer_ids[row["answer"]]]:
            raise ValueError(
                f"Example {index} does not have a one-token answer at its prompt boundary."
            )
    return answer_ids


def spaced_digit_answers(
    tokenizer, prompts, labels, *, answer_count, chat_template=False
):
    """Keep the answer separator at a canonical single-token boundary."""
    if chat_template:
        return prompts, single_token_answers(
            tokenizer, prompts, labels, answer_count=answer_count
        )
    try:
        # Ouro keeps the final space separate from its following digit.
        return prompts, single_token_answers(
            tokenizer, prompts, labels, answer_count=answer_count
        )
    except ValueError:
        # Huginn merges space+digit: let that space belong to the answer token.
        prompts = [prompt.rstrip(" ") for prompt in prompts]
        answers = tuple(f" {digit}" for digit in range(answer_count))
        return prompts, single_token_answers(
            tokenizer, prompts, labels, answer_texts=answers
        )


def mod7_answer_tokens(tokenizer, prompts, labels, *, chat_template=False):
    return spaced_digit_answers(
        tokenizer, prompts, labels, answer_count=7, chat_template=chat_template
    )


def format_prompts(name, prompts, tokenizer, *, chat_template=False):
    """Leave prompts raw by default; explicitly opt in to chat formatting."""
    if not chat_template:
        return prompts
    instruction = CHAT_INSTRUCTIONS.get(
        name, "Respond with only the requested answer. No explanation or reasoning."
    )
    return [
        tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": instruction,
                },
                {"role": "user", "content": prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]


def append_gold_answers(name, prompts, labels, *, chat_template):
    """Put the gold answer at the end of the raw or rendered chat prompt."""
    vocabulary = DAYS if name == "weekdays" else GRID_TOKENS if name == "grid" else None
    completed = []
    for prompt, row in zip(prompts, labels, strict=True):
        answer = row["answer"]
        text = vocabulary[answer] if vocabulary is not None else str(answer)
        separator = "" if chat_template or prompt[-1:].isspace() else " "
        completed.append(prompt + separator + text)
    return completed


def token_groups(answer_ids):
    """Normalize single-token classes and multi-variant classes to token lists."""
    if answer_ids is None:
        return None
    return [
        [int(value)] if isinstance(value, (int, np.integer)) else list(value)
        for value in answer_ids
    ]


def single_token_answer_variants(tokenizer, answer_ids):
    """Keep the canonical token first and accept equivalent space variants."""
    groups = []
    special_ids = set(tokenizer.all_special_ids)
    for answer_id in answer_ids:
        text = tokenizer.decode([answer_id]).lstrip(" ")
        group = [answer_id]
        for spelling in (text, " " + text):
            encoded = tokenizer.encode(spelling, add_special_tokens=False)
            if len(encoded) != 1:
                continue
            token_id = encoded[0]
            if (
                token_id not in group
                and token_id not in special_ids
                and tokenizer.decode([token_id]).lstrip(" ") == text
            ):
                group.append(token_id)
        groups.append(group)
    return groups


def weekday_start_tokens(tokenizer):
    """Accepted first tokens for case/space variants, including split names."""
    groups = []
    for day in DAYS:
        candidates = set()
        for spelling in (day, day.lower()):
            for prefix in ("", " "):
                encoded = tokenizer.encode(prefix + spelling, add_special_tokens=False)
                # Whitespace alone provides no information about which weekday.
                if (
                    encoded
                    and encoded[0] not in tokenizer.all_special_ids
                    and tokenizer.decode([encoded[0]]).strip()
                ):
                    candidates.add(encoded[0])
        if not candidates:
            raise ValueError(f"No weekday-start tokens found for {day}.")
        groups.append(sorted(candidates))
    return groups


def parse_weekday_answer(text, *, ended=False):
    """Read the first answer word, waiting for its boundary when necessary."""
    match = re.fullmatch(r"\s*([A-Za-z]+)(.*)", text, flags=re.DOTALL)
    if match is None:
        return None, bool(text.strip()) or ended
    word, remainder = match.groups()
    if remainder:
        if remainder[0].isalnum() or remainder[0] == "_":
            return None, True
        ended = True
    canonical = {day.casefold(): day for day in DAYS}
    if ended:
        return canonical.get(word.casefold()), True
    possible = any(day.casefold().startswith(word.casefold()) for day in DAYS)
    return None, not possible


def complete_weekday_answer(model, tokenizer, ids, first_token, args):
    """Greedily finish the first word; reuse its already captured first token."""
    generated = [first_token]
    context = getattr(model.config, "block_size", None) or getattr(
        model.config, "max_position_embeddings", args.max_tokens
    )
    limit = min(context, args.max_tokens)
    status = "answer_boundary"
    for _ in range(8):
        ended = generated[-1] in tokenizer.all_special_ids or len(generated) == 8
        text = tokenizer.decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        answer, finished = parse_weekday_answer(text, ended=ended)
        if finished:
            status = "token_limit" if len(generated) == 8 else "answer_boundary"
            break
        if ids.shape[1] + len(generated) > limit:
            answer, _ = parse_weekday_answer(text, ended=True)
            status = "context_limit"
            break
        continuation = torch.tensor([generated], device=ids.device, dtype=ids.dtype)
        with torch.inference_mode():
            output = forward(
                model,
                args.model,
                torch.cat((ids, continuation), dim=1),
                args.loops,
                score_answer=True,
            )
            logits = output.logits[0, -1].float()
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite weekday-completion logits.")
            generated.append(int(logits.argmax().item()))
            del output, logits
    return {
        "weekday_answer": answer,
        "generated_text": tokenizer.decode(
            generated, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
        "generated_token_ids": generated,
        "word_completion_status": status,
    }


def task_output_directory(root, name):
    """Validate the exact task directory before any recursive replacement."""
    root = root.resolve()
    directory = root / name
    if (
        name not in EXPERIMENTS
        or root == HERE.resolve()
        or not root.is_relative_to(HERE.resolve())
        or directory.parent != root
    ):
        raise ValueError(
            "Task outputs must be under the model's results directory within manifolds/."
        )
    if directory.is_symlink() or directory.resolve() != directory:
        raise ValueError(f"Refusing to replace a linked task directory: {directory}")
    if directory.exists() and not directory.is_dir():
        raise ValueError(f"Task output path is not a directory: {directory}")
    return directory


def reset_task_directory(root, name):
    """Replace only this task's results, after inference has succeeded."""
    directory = task_output_directory(root, name)
    if directory.exists():
        print(f"Replacing task results: {directory}", flush=True)
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def model_directory(args):
    """Keep checkpoint lookup and saved run metadata in agreement."""
    return (
        args.model_dir or HERE.parent / "models" / MODEL_DIRECTORIES[args.model]
    ).resolve()


def load_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import is_accelerate_available

    directory = model_directory(args)
    if not (directory / "config.json").is_file():
        raise FileNotFoundError(
            f"No checkpoint at {directory}. Run bash download_models.sh first, or supply --model-dir."
        )
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu --dtype float32.")
    dtype = getattr(torch, args.dtype)
    shard = args.device_map == "auto"
    if shard and torch.cuda.device_count() < 2:
        raise ValueError(
            "--device-map auto needs at least two visible CUDA GPUs on this node."
        )
    if shard and not is_accelerate_available():
        raise RuntimeError(
            'Install Accelerate with: python -m pip install "accelerate==1.10.1"'
        )
    if args.device.startswith("cuda") and dtype == torch.bfloat16:
        devices = range(torch.cuda.device_count()) if shard else (args.device,)
        for device in devices:
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported(including_emulation=not shard):
                    raise ValueError(
                        f"CUDA device {torch.cuda.current_device()} does not support "
                        "the requested bfloat16 mode. Select --dtype float16."
                    )
    options = (
        {"attn_implementation": "eager" if args.model == "ouro" else "sdpa"}
        if args.model != "standard"
        else {}
    )
    if shard:
        # Reserve space for inference tensors on every visible GPU.
        max_memory = {
            index: max(0, torch.cuda.mem_get_info(index)[0] - 2**30)
            for index in range(torch.cuda.device_count())
        }
        options.update(
            device_map="auto", max_memory=max_memory, offload_state_dict=False
        )
    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=args.model != "standard",
        use_safetensors=True,
        torch_dtype=dtype,
        **options,
    )
    expected = {"ouro": "ouro", "huginn": "huginn_raven"}.get(args.model)
    if expected and model.config.model_type != expected:
        raise ValueError(f"Expected {expected}, found {model.config.model_type}.")
    if args.model == "standard" and model.config.model_type in {"ouro", "huginn_raven"}:
        raise ValueError("Choose the recurrent model name instead of standard.")
    if shard:
        placements = {str(device) for device in model.hf_device_map.values()}
        if placements & {"cpu", "disk"}:
            raise ValueError(
                "The checkpoint does not fit in the available GPU memory with "
                "1 GiB reserved per GPU. Use more GPU memory or a smaller checkpoint."
            )
        print(f"Model placement: {', '.join(sorted(placements))} (CUDA device indices)")
    else:
        model.to(args.device)
    return model.eval(), tokenizer


def forward(model, name, ids, loops, *, score_answer=False):
    """Use each architecture's own implementation without KV caching."""
    if name == "ouro":
        original = model.model.total_ut_steps
        try:
            model.model.total_ut_steps = loops
            return model(
                input_ids=ids,
                use_cache=False,
                exit_at_step=loops - 1,
                use_weighted_exit=False,
            )
        finally:
            model.model.total_ut_steps = original
    if name == "huginn":
        return model(
            input_ids=ids,
            num_steps=loops,
            use_cache=False,
            output_details={
                "return_logits": True,
                "return_latents": False,
                "return_head": False,
                "return_stats": False,
            },
        )
    if score_answer:
        # Use the model's final normalization and output head. Qwen can emit
        # just the last position's logits, saving a sequence-length allocation.
        parameters = signature(type(model).forward).parameters
        options = {}
        if "logits_to_keep" in parameters:
            options["logits_to_keep"] = 1
        elif "num_logits_to_keep" in parameters:
            options["num_logits_to_keep"] = 1
        return model(input_ids=ids, use_cache=False, **options)

    backbone = model.base_model
    if backbone is model:
        raise ValueError(
            "The standard model must expose a separate base_model backbone."
        )
    return backbone(
        input_ids=ids,
        use_cache=False,
        output_hidden_states=False,
        output_attentions=False,
    )


def depth_layout(model, args, *, all_blocks=False):
    """Return observed blocks and one label per captured execution."""
    if args.model == "ouro":
        blocks = list(model.model.layers)
    elif args.model == "huginn":
        blocks = list(model.transformer.core_block)
    else:
        paths = (
            [args.layers_path]
            if args.layers_path
            else ["model.layers", "transformer.h"]
        )
        blocks = None
        for path in paths:
            try:
                blocks = list(model.get_submodule(path))
                break
            except AttributeError:
                continue
        if blocks is None:
            raise ValueError("Cannot find standard layers; supply --layers-path.")
    if not blocks or len({id(block) for block in blocks}) != len(blocks):
        raise ValueError("Expected a nonempty list of distinct transformer blocks.")
    if args.model == "standard":
        return blocks, [f"Layer {index + 1}" for index in range(len(blocks))]
    if args.capture == "loops" and not all_blocks:
        return [blocks[-1]], [f"Loop {loop + 1}" for loop in range(args.loops)]
    return blocks, [
        f"Loop {loop + 1}, block {index + 1}"
        for loop in range(args.loops)
        for index in range(len(blocks))
    ]


def matched_capture_layout(model, args):
    """Select the union of normal PCA depths and the four-block grid."""
    blocks, names = depth_layout(model, args, all_blocks=True)
    prelude = list(model.transformer.prelude) if args.model == "huginn" else []
    names = [f"Prelude block {i + 1}" for i in range(len(prelude))] + names
    if args.match_blocks > len(names):
        raise ValueError(
            f"--match-blocks {args.match_blocks} exceeds the {len(names)} "
            f"available executed blocks for {args.model}."
        )
    if args.model in LOOPED_MODELS and args.capture == "loops":
        native = range(len(prelude) + len(blocks) - 1, len(names), len(blocks))
    else:
        native = range(len(prelude), len(names))
    matched = range(3, args.match_blocks, 4)
    selected = sorted(set(native) | set(matched))
    positions = {index: position for position, index in enumerate(selected)}
    return (
        blocks,
        names,
        prelude,
        set(selected),
        (
            [positions[index] for index in native],
            [positions[index] for index in matched],
        ),
    )


def select_depths(activations, indices):
    """Use a view whenever the requested depths have constant spacing."""
    step = indices[1] - indices[0] if len(indices) > 1 else 1
    if indices == list(range(indices[0], indices[-1] + 1, step)):
        return activations[indices[0] : indices[-1] + 1 : step]
    return activations[indices]


def native_loop_logits(model, name, residual):
    """Halt after a complete loop and apply the architecture's trained readout."""
    if name == "ouro":
        # No attention follows the norm, so only the last token is needed.
        return model.lm_head(model.model.norm(residual[:, -1:, :]))[0, -1].float()
    if name != "huginn":
        raise ValueError("Native loop readout is supported for Ouro and Huginn only.")

    # Use Huginn's own normalize -> coda -> normalize -> head implementation.
    # Coda attention needs the full sequence. Slice only when it reaches lm_head.
    def last_token(module, inputs):
        return (inputs[0][:, -1:, :], *inputs[1:])

    handle = model.lm_head.register_forward_pre_hook(last_token)
    try:
        return model.predict_from_latents(residual).logits[0, -1].float()
    finally:
        handle.remove()


def loop_distribution_summary(log_probs, answer_ids):
    """Compare full-vocabulary distributions in RAM; return only small arrays."""
    log_probs = torch.stack(log_probs)
    groups = token_groups(answer_ids)
    final = log_probs[-1]
    final_token = int(final.argmax().item())
    probabilities = log_probs.exp()
    kl = (
        (probabilities * (log_probs - final))
        .sum(dim=-1, dtype=torch.float64)
        .clamp_min(0)
    )

    def reciprocal_rank(tokens):
        # For variant groups, use the best token rank (not a whole-word rank).
        scores = log_probs[:, tokens].amax(dim=-1, keepdim=True)
        ranks = 1 + (log_probs > scores).sum(dim=-1)
        return ranks.double().reciprocal()

    return {
        "final_token_id": final_token,
        "final_token_reciprocal_rank": reciprocal_rank([final_token]).tolist(),
        "answer_reciprocal_ranks": torch.stack(
            [reciprocal_rank(group) for group in groups], dim=1
        ).tolist()
        if answer_ids is not None
        else None,
        "final_token_probability": probabilities[:, final_token].tolist(),
        "kl_to_final": kl.tolist(),
        "top_token_ids": log_probs.argmax(dim=-1).tolist(),
        "answer_probabilities": torch.stack(
            [probabilities[:, group].sum(dim=-1) for group in groups], dim=1
        ).tolist()
        if answer_ids is not None
        else None,
    }


def capture_prompt(
    model,
    ids,
    args,
    blocks,
    depth_names,
    answer_ids=None,
    *,
    capture_indices=None,
    prelude=(),
):
    """Observe last-token residuals; always remove hooks, including on failure."""
    states, handles = [], []
    prediction = None
    readout = getattr(args, "loop_readout", True) and args.model in LOOPED_MODELS
    loop_log_probs = []
    executed = 0

    def observe(module, inputs, output):
        nonlocal executed
        index = executed
        executed += 1
        expected = (
            prelude[index]
            if index < len(prelude)
            else blocks[(index - len(prelude)) % len(blocks)]
        )
        if index >= len(depth_names) or module is not expected:
            raise RuntimeError("Unexpected block execution order or depth count.")
        save_state = capture_indices is None or index in capture_indices
        save_readout = (
            readout and module is blocks[-1] and len(loop_log_probs) < args.loops - 1
        )
        if not save_state and not save_readout:
            return
        residual = output[0] if isinstance(output, tuple) else output
        if (
            not isinstance(residual, torch.Tensor)
            or residual.ndim != 3
            or residual.shape[0] != 1
        ):
            raise ValueError("Expected a [1, tokens, hidden] block output.")
        if save_state:
            states.append(
                residual[0, -1].detach().to(device="cpu", dtype=torch.float32).clone()
            )
        # With block capture enabled, read out only the last block of each loop.
        # The last loop uses the actual final output below, avoiding a second coda.
        if save_readout:
            device_ids = [residual.device.index] if residual.is_cuda else []
            with torch.inference_mode(), torch.random.fork_rng(devices=device_ids):
                logits = native_loop_logits(model, args.model, residual)
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite loop-readout logits.")
                loop_log_probs.append(logits.log_softmax(dim=-1).cpu())

    try:
        for block in (*prelude, *blocks):
            handles.append(block.register_forward_hook(observe))
        with torch.inference_mode():
            output = forward(
                model, args.model, ids, args.loops, score_answer=answer_ids is not None
            )
            if answer_ids is not None or readout:
                logits = output.logits[0, -1].float()
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite final-answer logits.")
                prediction = {}
                if answer_ids is not None:
                    groups = token_groups(answer_ids)
                    scores = torch.stack(
                        [torch.logsumexp(logits[group], dim=0) for group in groups]
                    )
                    probabilities = logits.softmax(dim=-1)
                    prediction.update(
                        {
                            "token_id": int(logits.argmax().item()),
                            "choice": int(scores.argmax().item()),
                            "answer_probabilities": [
                                float(probabilities[group].sum().item())
                                for group in groups
                            ],
                        }
                    )
                if readout:
                    loop_log_probs.append(logits.log_softmax(dim=-1).cpu())
                    if len(loop_log_probs) != args.loops:
                        raise RuntimeError(
                            "Expected one native readout per completed loop."
                        )
                    prediction["loop_readout"] = loop_distribution_summary(
                        loop_log_probs, answer_ids
                    )
            del output
    finally:
        for handle in handles:
            handle.remove()
    if executed != len(depth_names):
        raise RuntimeError(
            f"Expected {len(depth_names)} observed blocks, got {executed}."
        )
    return torch.stack(states).numpy(), prediction


def extract(
    model,
    tokenizer,
    prompts,
    args,
    blocks,
    depth_names,
    answer_ids=None,
    instance_ids=None,
    score_weekday_words=False,
    *,
    capture_indices=None,
    prelude=(),
):
    context = getattr(model.config, "block_size", None) or getattr(
        model.config, "max_position_embeddings", args.max_tokens
    )
    activations = None
    predictions = []
    device = (
        model.get_input_embeddings().weight.device
        if getattr(model, "hf_device_map", None)
        else next(model.parameters()).device
    )
    for index, prompt in enumerate(
        tqdm(prompts, desc="Capturing", unit="prompt", dynamic_ncols=True)
    ):
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)[
            "input_ids"
        ].to(device)
        if not 1 <= ids.shape[1] <= min(context, args.max_tokens):
            raise ValueError(
                f"Prompt {index} has {ids.shape[1]} tokens; shorten it or raise --max-tokens."
            )
        # Pair Huginn's random initialization across hop conditions of one instance.
        torch.manual_seed(
            args.seed + (instance_ids[index] if instance_ids is not None else index)
        )
        states, prediction = capture_prompt(
            model,
            ids,
            args,
            blocks,
            depth_names,
            answer_ids,
            capture_indices=capture_indices,
            prelude=prelude,
        )
        if prediction is not None:
            if score_weekday_words:
                prediction.update(
                    complete_weekday_answer(
                        model, tokenizer, ids, prediction["token_id"], args
                    )
                )
            predictions.append(prediction)
        if not np.isfinite(states).all():
            raise ValueError(f"Non-finite activation at prompt {index}.")
        if activations is None:
            activations = np.empty(
                (len(states), len(prompts), states.shape[-1]), dtype=np.float32
            )
        activations[:, index] = states
    return activations, predictions


def evaluate_answers(
    predictions,
    labels,
    answer_ids,
    tokenizer,
    *,
    group_by_hops=True,
    weekday_words=False,
    group_by_direction=False,
):
    """Score completed weekday words or accepted answer tokens."""
    if len(predictions) != len(labels):
        raise ValueError("Predictions must align with every labeled prompt.")
    groups = token_groups(answer_ids)
    accuracy_label = (
        "Weekday word accuracy" if weekday_words else "Unrestricted next token"
    )
    choice_label = "Weekday-start choice" if weekday_words else "Valid-answer choice"
    console_accuracy = accuracy_label if weekday_words else "next-token accuracy"
    console_choice = choice_label if weekday_words else "valid-answer"
    records = []
    for prediction, row in zip(predictions, labels):
        target = row["answer"]
        record = {
            "hops": row["hops"],
            "target": target,
            "target_text": DAYS[target]
            if weekday_words
            else tokenizer.decode([groups[target][0]]).lstrip(" "),
            "target_token_ids": groups[target],
            "predicted_token_id": prediction["token_id"],
            "predicted_text": tokenizer.decode([prediction["token_id"]]),
            "choice": prediction["choice"],
            "choice_correct": prediction["choice"] == target,
            "correct": prediction["weekday_answer"] == DAYS[target]
            if weekday_words
            else prediction["token_id"] in groups[target],
            "target_probability": prediction["answer_probabilities"][target],
        }
        if weekday_words:
            record.update(
                {
                    "copy_correct": row["start_day_idx"] == target,
                    "predicted_answer": prediction["weekday_answer"],
                    **{
                        key: prediction[key]
                        for key in (
                            "generated_text",
                            "generated_token_ids",
                            "word_completion_status",
                        )
                    },
                }
            )
        else:
            record["target_token_id"] = groups[target][0]
        if group_by_direction:
            record["direction"] = row["direction"]
        records.append(record)

    def summarize(group):
        return {
            "count": len(group),
            "accuracy": float(np.mean([row["correct"] for row in group])),
            "choice_accuracy": float(np.mean([row["choice_correct"] for row in group])),
        }

    overall = summarize(records)
    by_hops = []
    for hops in sorted({row["hops"] for row in records}):
        group = [row for row in records if row["hops"] == hops]
        summary = {
            "hops": hops,
            **summarize(group),
            "mean_target_probability": float(
                np.mean([row["target_probability"] for row in group])
            ),
        }
        if weekday_words:
            summary["input_copy_baseline"] = float(
                np.mean([row["copy_correct"] for row in group])
            )
        by_hops.append(summary)
        if group_by_hops:
            print(
                f"{hops} hops: {console_accuracy} {summary['accuracy']:.1%}; {console_choice} {summary['choice_accuracy']:.1%}"
            )
    if not group_by_hops:
        print(
            f"All prompts: {console_accuracy} {overall['accuracy']:.1%}; {console_choice} {overall['choice_accuracy']:.1%}"
        )
    by_direction = []
    if group_by_direction:
        for direction in ("past", "future", "zero"):
            group = [row for row in records if row["direction"] == direction]
            if group:
                summary = {"direction": direction, **summarize(group)}
                by_direction.append(summary)
                print(
                    f"{direction}: {console_accuracy} {summary['accuracy']:.1%}; "
                    f"{console_choice} {summary['choice_accuracy']:.1%}"
                )
    copy_label = (
        "start_day_idx" if weekday_words else "start" if group_by_direction else None
    )
    return {
        "answer_tokens": {
            tokenizer.decode([token_id]): token_id
            for group in groups
            for token_id in group
        },
        "accuracy_label": accuracy_label,
        "choice_label": choice_label,
        "scoring": (
            "Completed first weekday word, ignoring leading whitespace/case; greedy continuation up to 8 tokens reuses the original first token. Weekday-start choice uses probability mass over accepted first-token variants, not whole-word likelihood."
            if weekday_words
            else "The next token counts as correct if it matches an accepted answer variant. Valid-answer choice uses the summed probability of each answer's bare and leading-space tokens."
        ),
        "answer_token_groups": {
            (
                DAYS[index]
                if weekday_words
                else tokenizer.decode([group[0]]).lstrip(" ")
            ): group
            for index, group in enumerate(groups)
        },
        "choice_chance": 1 / len(answer_ids),
        "input_copy_baseline": float(
            np.mean([row["answer"] == row[copy_label] for row in labels])
        )
        if copy_label
        else None,
        "overall": overall,
        "by_hops": by_hops,
        **({"by_direction": by_direction} if group_by_direction else {}),
        "predictions": records,
    }


def bootstrap_readout_bounds(values, cluster_ids):
    """Resample prompt clusters, keeping each cluster's full loop trajectories."""
    _, cluster_index, sizes = np.unique(
        cluster_ids, return_inverse=True, return_counts=True
    )
    cluster_count = len(sizes)
    cluster_sums = np.zeros((cluster_count, *values.shape[1:]))
    np.add.at(cluster_sums, cluster_index, values)
    rng = np.random.default_rng(0)
    probabilities = np.full(cluster_count, 1 / cluster_count)
    means = []
    for _ in range(16):
        # Draw 1,024 replicates in batches to bound temporary memory.
        weights = rng.multinomial(cluster_count, probabilities, size=64)
        totals = weights @ cluster_sums.reshape(cluster_count, -1)
        means.append(totals / (weights @ sizes)[:, None])
    return np.percentile(np.concatenate(means), [2.5, 97.5], axis=0).reshape(
        2, *values.shape[1:]
    )


def summarize_loop_readouts(
    predictions, labels, answer_ids, tokenizer, model_name, *, weekday_starts=False
):
    """Aggregate per-example readouts, grouping reasoning tasks by required hops."""
    if not predictions or "loop_readout" not in predictions[0]:
        return None
    answer_groups = token_groups(answer_ids)
    examples = []
    for prediction, row in zip(predictions, labels):
        readout = prediction["loop_readout"]
        record = {
            key: value
            for key, value in readout.items()
            if key not in {"answer_probabilities", "answer_reciprocal_ranks"}
        }
        record["final_token_text"] = tokenizer.decode([record["final_token_id"]])
        record["top_token_texts"] = [
            tokenizer.decode([token]) for token in record["top_token_ids"]
        ]
        record["hops"] = row.get("hops")
        if answer_ids is not None:
            record["target_token_ids"] = answer_groups[row["answer"]]
            if not weekday_starts:
                record["target_token_id"] = answer_groups[row["answer"]][0]
            record["target_probability"] = [
                values[row["answer"]] for values in readout["answer_probabilities"]
            ]
            record["target_reciprocal_rank"] = [
                values[row["answer"]] for values in readout["answer_reciprocal_ranks"]
            ]
        examples.append(record)

    cluster_key = next(
        (
            key
            for key in ("pair_id", "program_id", "graph_id", "board_id")
            if key in labels[0]
        ),
        None,
    )
    cluster_ids = (
        [row[cluster_key] for row in labels] if cluster_key else range(len(labels))
    )
    band_label = (
        "Middle 50% of prompts" if weekday_starts else "95% bootstrap CI for mean"
    )
    fields = [
        field
        for field in (
            "final_token_probability",
            "kl_to_final",
            "target_probability",
            "final_token_reciprocal_rank",
            "target_reciprocal_rank",
        )
        if field in examples[0]
    ]

    def summarize_group(indices):
        values = np.array(
            [[examples[index][field] for field in fields] for index in indices]
        )
        means = values.mean(axis=0)
        if weekday_starts:
            lower, upper = np.percentile(values, [25, 75], axis=0)
        else:
            lower, upper = bootstrap_readout_bounds(
                values, [cluster_ids[index] for index in indices]
            )
        summary = {"count": len(indices), "bands": {}}
        for field, mean, low, high in zip(fields, means, lower, upper):
            key = f"mean_{field}"
            summary[key] = mean.tolist()
            summary["bands"][key] = {"lower": low.tolist(), "upper": high.tolist()}
        return summary

    groups = sorted({row["hops"] for row in examples})
    summaries = [
        {
            "hops": hops,
            **summarize_group(
                [index for index, row in enumerate(examples) if row["hops"] == hops]
            ),
        }
        for hops in groups
    ]
    return {
        "method": "RMSNorm then lm_head"
        if model_name == "ouro"
        else "predict_from_latents: norm, full-sequence coda, norm, lm_head",
        "loops": list(range(1, len(examples[0]["kl_to_final"]) + 1)),
        "probability_scope": "full vocabulary, not restricted to valid answers",
        "target_kind": "weekday_start" if weekday_starts else "single_token",
        "target_scope": "accepted weekday-start variants; not complete-word likelihood"
        if weekday_starts
        else "sum over accepted one-token answer variants",
        "rank_scope": "full vocabulary",
        "rank_definition": "1 + number of tokens with a strictly higher score; ties share best rank",
        "reciprocal_rank_definition": "1 / rank, computed per prompt before averaging",
        "overall": summarize_group(range(len(examples))),
        "band_label": band_label,
        "bootstrap_unit": None if weekday_starts else (cluster_key or "prompt"),
        "kl_direction": "D_KL(p_loop || p_final)",
        "kl_units": "nats",
        "aggregation": "compute KL per prompt before averaging; final-token curves follow each prompt's final argmax token",
        "by_hops": summaries,
        "examples": examples,
    }


def render_projection(
    coordinates,
    sample_labels,
    label,
    depth_names,
    output,
    name,
    run_title,
    variance_text,
    *,
    mean_label,
    draw_means=True,
    animate_depth=True,
    axis_prefix="Shared PC",
    centroid_only=False,
    bounds_coordinates=None,
):
    """Recolor fixed coordinates; guide lines always use the primary feature."""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D

    values = np.asarray([row[label] for row in sample_labels])
    # String labels (countries, continents, HEX codes) are categorical.
    categorical = values.dtype.kind not in "iuf"
    labels, indices = np.unique(values, return_inverse=True)
    guide_values, guide_indices = np.unique(
        [row[mean_label] for row in sample_labels], return_inverse=True
    )
    groups = [guide_indices == index for index in range(len(guide_values))]
    means = np.stack([coordinates[:, group].mean(axis=1) for group in groups], axis=1)
    guide_categorical = np.asarray(guide_values).dtype.kind not in "iuf"
    cyclic = label in {"day", "day_idx"}
    order = list(range(len(guide_values))) + (
        [0] if mean_label in {"day", "day_idx"} else []
    )
    palette = plt.get_cmap("tab10" if cyclic else "tab20" if categorical else "turbo")
    colors = palette(
        np.arange(len(labels)) % 10 if cyclic else np.linspace(0, 1, len(labels))
    )
    point_colors = colors[indices]
    legend_indices = np.unique(
        np.linspace(0, len(labels) - 1, min(7, len(labels))).astype(int)
    )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            color=colors[index],
            label=(
                str(labels[index])
                if categorical
                else DAYS[int(labels[index])]
                if cyclic
                else f"{labels[index]:g}"
            ),
        )
        for index in legend_indices
    ]
    bounds_source = coordinates if bounds_coordinates is None else bounds_coordinates
    bounds = [
        (bounds_source[:, :, dim].min(), bounds_source[:, :, dim].max())
        for dim in range(3)
    ]
    bounds = [
        (low - max((high - low) * 0.08, 1e-5), high + max((high - low) * 0.08, 1e-5))
        for low, high in bounds
    ]

    def setup(axis):
        axis.set(
            xlabel=f"{axis_prefix} 1",
            ylabel=f"{axis_prefix} 2",
            zlabel=f"{axis_prefix} 3",
            xlim=bounds[0],
            ylim=bounds[1],
            zlim=bounds[2],
        )
        axis.view_init(elev=22, azim=-60)

    def title(figure):
        figure.suptitle(
            f"{run_title} | color: {label}\n{variance_text}", fontsize=11, y=0.99
        )

    def draw_depth(axis, index):
        points = coordinates[index]
        axis.scatter(
            *points.T,
            color=point_colors,
            s=60 if centroid_only else 10,
            alpha=0.95 if centroid_only else 0.65,
        )
        if draw_means and not guide_categorical:
            axis.plot(*means[index, order].T, color="0.5", linewidth=1)
        setup(axis)
        axis.set_title(depth_names[index])

    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(projection="3d")
    norm = matplotlib.colors.Normalize(1, max(2, len(depth_names)))
    for index, points in enumerate(coordinates):
        axis.scatter(
            *points.T,
            color=point_colors,
            s=40 if centroid_only else 7,
            alpha=0.8 if centroid_only else 0.18,
        )
        depth_color = plt.get_cmap("viridis")(norm(index + 1))
        if draw_means:
            if guide_categorical:
                axis.scatter(*means[index].T, color=depth_color, marker="x", s=20)
            else:
                axis.plot(*means[index, order].T, color=depth_color, linewidth=1)
    setup(axis)
    depth_kind = (
        "Layer"
        if depth_names[0].startswith("Layer ")
        else "Loop"
        if "," not in depth_names[0]
        else "Captured depth"
    )
    axis.set_title(f"{label}: all {depth_kind.lower()}s")
    title(figure)
    if draw_means:
        figure.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap="viridis"),
            ax=axis,
            label=depth_kind,
            shrink=0.6,
            pad=0.1,
            ticks=np.unique(
                np.linspace(1, len(depth_names), min(6, len(depth_names)))
                .round()
                .astype(int)
            ),
        )
    figure.legend(
        handles=handles,
        title=label,
        loc="lower center",
        ncol=min(7, len(handles)),
        fontsize=8,
    )
    figure.subplots_adjust(bottom=0.13, top=0.84)
    figure.savefig(output / f"all_{name}.png", dpi=160)
    plt.close(figure)

    columns = min(4, len(depth_names))
    rows = (len(depth_names) + columns - 1) // columns
    figure = plt.figure(figsize=(4.5 * columns, 4 * rows + 1))
    for index in range(len(depth_names)):
        axis = figure.add_subplot(rows, columns, index + 1, projection="3d")
        draw_depth(axis, index)
        axis.tick_params(labelsize=7)
    figure.legend(
        handles=handles,
        title=label,
        loc="lower center",
        ncol=min(7, len(handles)),
        fontsize=8,
    )
    title(figure)
    height = figure.get_figheight()
    figure.tight_layout(rect=(0, 0.8 / height, 1, 1 - 0.85 / height))
    figure.savefig(output / f"sep_{name}.png", dpi=140)
    plt.close(figure)

    if not animate_depth:
        return

    # Animate one depth at a time without writing intermediate frames to disk.
    figure = plt.figure(figsize=(9, 7))
    axis = figure.add_subplot(projection="3d")
    title(figure)
    figure.legend(
        handles=handles,
        title=label,
        loc="lower center",
        ncol=min(7, len(handles)),
        fontsize=8,
    )
    figure.subplots_adjust(bottom=0.13, top=0.82)

    def animate(index):
        axis.clear()
        draw_depth(axis, index)

    animation = FuncAnimation(
        figure, animate, frames=len(depth_names), interval=500, cache_frame_data=False
    )
    print(f"Saving depth animation: {len(depth_names)} frames", flush=True)
    animation.save(output / f"depth_{name}.gif", writer=PillowWriter(fps=2), dpi=100)
    plt.close(figure)


def feature_centroids(coordinates, sample_labels, feature):
    """Average projected points per feature value, independently at every depth."""
    values, indices, counts = np.unique(
        [row[feature] for row in sample_labels], return_inverse=True, return_counts=True
    )
    centroids = np.stack(
        [coordinates[:, indices == index].mean(axis=1) for index in range(len(values))],
        axis=1,
    )
    return centroids, values.tolist(), counts.tolist()


def fit_mds(activations, sample_labels, label):
    """Fit one metric MDS layout with at most 512 points across sampled depths."""
    from sklearn.manifold import MDS
    from sklearn.metrics.pairwise import euclidean_distances
    from threadpoolctl import threadpool_limits

    # Keep the same prompts at each depth; bound the quadratic distance matrix.
    depth_count, prompt_count = activations.shape[:2]
    depth_indices = np.linspace(0, depth_count - 1, min(depth_count, 64), dtype=int)
    count = min(prompt_count, 32, 512 // len(depth_indices))
    order = np.argsort([row[label] for row in sample_labels], kind="stable")
    prompt_indices = np.sort(order[np.linspace(0, prompt_count - 1, count, dtype=int)])
    selected = activations[depth_indices[:, None], prompt_indices[None, :]]
    distances = euclidean_distances(
        selected.reshape(-1, selected.shape[-1]).astype(np.float64)
    )
    # One global scale improves numerical conditioning without per-depth centering.
    scale = float(np.sqrt(np.mean(distances**2)))
    if scale == 0:
        coordinates = np.zeros((len(distances), 3))
        stress, iterations = 0.0, 0
    else:
        distances /= scale
        estimator = MDS(
            n_components=3,
            metric=True,
            dissimilarity="precomputed",
            random_state=42,
            n_init=1,
            max_iter=200,
            eps=1e-6,
            normalized_stress=False,
            n_jobs=1,
        )
        print(f"Fitting shared MDS: {len(distances)} points", flush=True)
        with threadpool_limits(limits=1, user_api="blas"):
            coordinates = estimator.fit_transform(distances)
        denominator = np.sum(distances**2)
        stress = float(
            np.sqrt(
                np.sum((distances - euclidean_distances(coordinates)) ** 2)
                / denominator
            )
        )
        coordinates *= scale
        iterations = int(estimator.n_iter_)
    coordinates = coordinates.reshape(len(depth_indices), len(prompt_indices), 3)
    return coordinates, {
        "method": "joint metric MDS (SMACOF)",
        "distance": "Euclidean in raw activation space",
        "dimensions": 3,
        "random_state": 42,
        "n_init": 1,
        "max_iter": 200,
        "iterations": iterations,
        "stress_1": stress,
        "distance_scale": scale,
        "point_budget": 512,
        "sampling": "at most 64 evenly spaced depths and 32 prompts per depth; same prompts at every depth, evenly spaced in primary-label-sorted order",
        "depth_indices": depth_indices.tolist(),
        "prompt_indices": prompt_indices.tolist(),
        "points_shape": list(coordinates.shape),
        "points": coordinates.tolist(),
    }


def plot(
    activations,
    prompts,
    sample_labels,
    label,
    depth_names,
    output,
    name,
    run,
    *,
    pca_basis="final",
    plot_features=None,
    evaluation=None,
    loop_readout=None,
    evolution_depths=None,
    matched_states=None,
    source_prompts=None,
):
    """Save shared PCA and bounded joint MDS views plus optional diagnostics."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    pooled = activations.reshape(-1, activations.shape[-1])
    fit_points = {
        "pooled": pooled,
        "first": activations[0],
        "final": activations[-1],
    }[pca_basis]
    if not np.any(fit_points != fit_points[0]):
        raise ValueError(
            f"Identical {pca_basis} fitting activations have no PCA structure to plot."
        )
    pca = PCA(
        n_components=min(3, *fit_points.shape), svd_solver="randomized", random_state=42
    )
    pca.fit(fit_points)
    if evolution_depths is not None:
        if __package__:
            from .analysis import save_evolution
        else:
            from analysis import save_evolution

        def project_curve(points):
            return np.pad(pca.transform(points), ((0, 0), (0, 3 - pca.n_components_)))

        print("Analyzing evolution across captured depths...", flush=True)
        save_evolution(
            activations,
            sample_labels,
            depth_names,
            evolution_depths,
            output,
            name,
            project_curve,
            seed=run["seed"],
            matched_states=matched_states,
            prompts=prompts,
            source_prompts=source_prompts,
            run=run,
        )
    # transform uses the same fitted mean and components at every depth.
    coordinates = pca.transform(pooled).reshape(*activations.shape[:2], -1)
    coordinates = np.pad(coordinates, ((0, 0), (0, 0), (0, 3 - coordinates.shape[-1])))
    variance = np.pad(pca.explained_variance_ratio_, (0, 3 - pca.n_components_))
    variance_text = f"PCA explained variance ({pca_basis} fit): " + " | ".join(
        f"PC {index + 1}: {value:.1%}" for index, value in enumerate(variance)
    )
    print(variance_text)
    run_title = (
        f"{name} | {run['model']} | {run['loops']} pass(es) | "
        f"{run['dtype']} | seed {run['seed']}"
    )
    if run.get("with_answer"):
        run_title += " | supplied answer"
    features = plot_features or [label]
    centroid_metadata = {}
    for feature in features:
        stem = name if feature == label else f"{name}_{feature}"
        render_projection(
            coordinates,
            sample_labels,
            feature,
            depth_names,
            output,
            stem,
            run_title,
            variance_text,
            mean_label=label,
            draw_means=name != "grid",
            animate_depth=feature == label,
        )

        centroids, values, counts = feature_centroids(
            coordinates, sample_labels, feature
        )
        centroid_metadata[feature] = {
            "space": "same shared PCA basis; averaged after projection",
            "values": values,
            "counts": counts,
            "points_order": ["depth", "feature_value", "principal_component"],
            "points_shape": list(centroids.shape),
            "points": centroids.tolist(),
        }
        render_projection(
            centroids,
            [{feature: value} for value in values],
            feature,
            depth_names,
            output,
            f"centroid_{name}_{feature}",
            run_title + f" | centroids by {feature}",
            variance_text,
            mean_label=feature,
            animate_depth=False,
            centroid_only=True,
            bounds_coordinates=coordinates,
        )

    mds_points, mds_metadata = fit_mds(activations, sample_labels, label)
    mds_labels = [sample_labels[index] for index in mds_metadata["prompt_indices"]]
    mds_depths = [depth_names[index] for index in mds_metadata["depth_indices"]]
    mds_metadata["depth_names"] = mds_depths
    mds_text = (
        f"Joint metric MDS | stress-1: {mds_metadata['stress_1']:.3f} | "
        f"{len(mds_labels)}/{len(prompts)} prompts | {len(mds_depths)}/{len(depth_names)} depths"
    )
    for feature in features:
        stem = f"mds_{name}" if feature == label else f"mds_{name}_{feature}"
        render_projection(
            mds_points,
            mds_labels,
            feature,
            mds_depths,
            output,
            stem,
            run_title,
            mds_text,
            mean_label=label,
            draw_means=name != "grid",
            animate_depth=False,
            axis_prefix="Shared MDS",
        )

    # Sample i is the same prompt and label dictionary at every depth.
    payload = {
        "schema_version": 1,
        "manifold": name,
        "run": run,
        "color_label": label,
        "plot_features": features,
        "depth_names": depth_names,
        "prompts": prompts,
        "labels": sample_labels,
        "pca": {
            "basis": "shared across depths; all points centered with the fitting mean",
            "fit_mode": pca_basis,
            "fit_depth": None
            if pca_basis == "pooled"
            else depth_names[0 if pca_basis == "first" else -1],
            "fit_sample_count": len(fit_points),
            "fit_population": "individual prompt activations",
            "explained_variance_scope": "fitting population",
            "solver": "randomized",
            "random_state": 42,
            "explained_variance_ratio": variance.tolist(),
            "axes": ["PC 1", "PC 2", "PC 3"],
        },
        "points_shape": list(coordinates.shape),
        "points_order": ["depth", "prompt", "principal_component"],
        "points": coordinates.tolist(),
        "mds": mds_metadata,
        "centroids": centroid_metadata,
    }
    if evaluation is not None:
        payload["evaluation"] = evaluation
    if loop_readout is not None:
        payload["loop_readout"] = loop_readout
    with (output / f"pca_{name}.json").open("w", encoding="utf-8") as file:
        json.dump(
            payload, file, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        file.write("\n")
    if evaluation is not None:
        summaries = evaluation["by_hops"]
        hops = [row["hops"] for row in summaries]
        figure, axis = plt.subplots(figsize=(8 if name == "weekdays" else 7, 4))
        if name in {"weekdays", "mod7", "age2"}:
            bar_groups = summaries
            tick_labels = [str(count) for count in hops]
            if name == "weekdays":
                bar_groups = [evaluation["overall"], *summaries]
                tick_labels.insert(0, "All")
            elif name == "age2":
                bar_groups = [evaluation["overall"], *evaluation["by_direction"]]
                tick_labels = [
                    "All",
                    *(row["direction"].title() for row in evaluation["by_direction"]),
                ]
            positions = np.arange(len(bar_groups))
            width = 0.36
            for shift, metric, label_key in (
                (-width / 2, "accuracy", "accuracy_label"),
                (width / 2, "choice_accuracy", "choice_label"),
            ):
                axis.bar(
                    positions + shift,
                    [row[metric] for row in bar_groups],
                    width,
                    label=evaluation[label_key],
                )
            axis.set(
                xlabel="Offset in days (before and after pooled)"
                if name == "weekdays"
                else "Time direction"
                if name == "age2"
                else "Number of operations",
                xticks=positions,
                xticklabels=tick_labels,
            )
        else:
            axis.plot(
                hops,
                [row["accuracy"] for row in summaries],
                "o-",
                label="Unrestricted next token",
            )
            axis.plot(
                hops,
                [row["choice_accuracy"] for row in summaries],
                "o--",
                label="Valid-answer choice",
            )
        axis.axhline(
            evaluation["choice_chance"],
            color="0.5",
            linestyle=":",
            label="Uniform random valid answer",
        )
        if name == "weekdays":
            axis.plot(
                positions,
                [
                    evaluation["input_copy_baseline"],
                    *(row["input_copy_baseline"] for row in summaries),
                ],
                "_",
                color="0.35",
                markersize=10,
                label="Copy starting weekday",
            )
        elif name == "age2":
            axis.plot(
                positions,
                [
                    evaluation["input_copy_baseline"],
                    *(
                        float(row["direction"] == "zero")
                        for row in evaluation["by_direction"]
                    ),
                ],
                "_",
                color="0.35",
                markersize=10,
                label="Copy starting age",
            )
        axis.set(ylabel="Accuracy", ylim=(0, 1.05), title=run_title)
        if name not in {"weekdays", "mod7", "age2"}:
            axis.set(xlabel="Required hops", xticks=hops)
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(output / f"accuracy_{name}.png", dpi=160)
        plt.close(figure)
    if loop_readout is not None:
        loops = loop_readout["loops"]
        band_label = loop_readout["band_label"]

        def draw_readout(axis, group, field, label):
            (line,) = axis.plot(loops, group[field], ".-", label=label)
            band = group["bands"][field]
            axis.fill_between(
                loops, band["lower"], band["upper"], color=line.get_color(), alpha=0.18
            )
            return max(max(group[field]), max(band["upper"]))

        readout_groups = (
            [{"hops": None, **loop_readout["overall"]}]
            if name in FIXED_REASONING_TASKS
            else loop_readout["by_hops"]
        )
        panels = [
            ("mean_final_token_probability", "P(final-loop predicted token)"),
            ("mean_kl_to_final", "KL(loop || final), nats"),
        ]
        if "mean_target_probability" in readout_groups[0]:
            target_title = (
                "P(correct weekday start)"
                if loop_readout.get("target_kind") == "weekday_start"
                else "P(correct answer)"
            )
            panels.insert(0, ("mean_target_probability", target_title))
        figure, axes = plt.subplots(
            1, len(panels), figsize=(5 * len(panels), 4), squeeze=False
        )
        for axis, (field, title) in zip(axes[0], panels):
            maximum = 0
            for group in readout_groups:
                label = (
                    "All prompts" if group["hops"] is None else f"{group['hops']} hops"
                )
                maximum = max(maximum, draw_readout(axis, group, field, label))
            axis.set(xlabel="Completed loops", ylabel=title, title=title)
            if "probability" in field:
                axis.set_ylim(0, min(1, max(maximum * 1.1, 1e-12)))
                axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
            axis.xaxis.set_major_locator(
                matplotlib.ticker.MaxNLocator(nbins=8, integer=True)
            )
            axis.legend(fontsize=8)
        figure.suptitle(
            run_title + f" | native readout\nShading: {band_label}", fontsize=11
        )
        figure.tight_layout()
        figure.savefig(output / f"readout_{name}.png", dpi=160)
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(8, 4))
        for field, title in (
            ("mean_final_token_reciprocal_rank", "Final-loop predicted token"),
            (
                "mean_target_reciprocal_rank",
                "Correct weekday start (best variant)"
                if loop_readout.get("target_kind") == "weekday_start"
                else "Correct answer (best variant)",
            ),
        ):
            if field in loop_readout["overall"]:
                draw_readout(axis, loop_readout["overall"], field, title)
        axis.set(
            xlabel="Completed loops",
            ylabel="Mean reciprocal rank",
            ylim=(0, 1.05),
            title=run_title + f" | full-vocabulary rank\nShading: {band_label}",
        )
        axis.xaxis.set_major_locator(
            matplotlib.ticker.MaxNLocator(nbins=8, integer=True)
        )
        axis.legend()
        figure.tight_layout()
        figure.savefig(output / f"reciprocal_rank_{name}.png", dpi=160)
        plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("ouro", "huginn", "standard"), default="ouro"
    )
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument(
        "--manifold", nargs="+", choices=[*EXPERIMENTS, "all"], default=["all"]
    )
    parser.add_argument("--label", help="Override the builder's default label.")
    parser.add_argument("--loops", type=int)
    parser.add_argument(
        "--chat-template",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Wrap selected tasks with the tokenizer's chat template (default: raw prompts).",
    )
    parser.add_argument(
        "--with-answer",
        action="store_true",
        help="Append the gold answer and analyze its final token as a geometry control.",
    )
    parser.add_argument(
        "--hops",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8],
        help="Required hops for configurable reasoning tasks; 0-9. Zero is a direct-answer control. Weekdays and age2 use fixed datasets.",
    )
    parser.add_argument(
        "--samples-per-hop",
        type=int,
        default=100,
        help="Examples per hop (default 100). Lookup tasks: multiple of 20; cyclic/mod7 tasks: at least 7, preferably a multiple of 7. Weekdays and age2 ignore this option.",
    )
    parser.add_argument(
        "--plot-features",
        nargs="+",
        help="Additional saved scalar labels to color; defaults to the experiment's main features.",
    )
    parser.add_argument("--capture", choices=("loops", "blocks"), default="loops")
    parser.add_argument(
        "--evolution",
        action="store_true",
        help="Analyze activation geometry across completed loops or standard layers.",
    )
    parser.add_argument(
        "--match-blocks",
        type=int,
        metavar="N",
        help="Also analyze every fourth executed block through N for cross-model comparison.",
    )
    parser.add_argument(
        "--loop-readout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use each looped model's native final readout at every loop (default). Disable with --no-loop-readout.",
    )
    parser.add_argument(
        "--pca-basis",
        choices=("pooled", "first", "final"),
        default="final",
        help="Fit PCA on all captured depths, the first, or the final (default); project every depth with that basis.",
    )
    parser.add_argument(
        "--layers-path",
        help="Standard model's block container, if auto-detection fails.",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--device-map",
        choices=("auto",),
        help="Split a standard checkpoint across the CUDA GPUs visible on this node.",
    )
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        help="Output parent within manifolds/; model/task subfolders added. Existing task results are replaced.",
    )
    args = parser.parse_args(argv)
    if args.match_blocks is not None:
        if args.match_blocks < 8 or args.match_blocks % 4:
            parser.error(
                "--match-blocks must be a multiple of four and at least eight."
            )
        args.evolution = True
    recurrent_model = args.model in LOOPED_MODELS
    if args.device_map and (recurrent_model or args.device != "cuda"):
        parser.error("--device-map auto requires --model standard and --device cuda.")
    args.loop_readout = args.loop_readout and recurrent_model and not args.with_answer
    args.loops = (
        args.loops
        if args.loops is not None
        else {"ouro": 4, "huginn": 32, "standard": 1}[args.model]
    )
    args.dtype = args.dtype or (
        "bfloat16" if args.device.startswith("cuda") else "float32"
    )
    if (
        args.loops < 1
        or args.max_tokens < 1
        or (args.model == "standard" and args.loops != 1)
    ):
        parser.error(
            "Use positive loops/token limits; standard models require --loops 1."
        )
    if not args.hops or min(args.hops) < 0 or max(args.hops) > 9:
        parser.error("Hop counts must be between 0 and 9.")
    if args.samples_per_hop < 1:
        parser.error("--samples-per-hop must be positive.")
    default_output = HERE / ("results_with_answer" if args.with_answer else "results")
    root = ((args.output or default_output) / args.model).resolve()
    if not root.is_relative_to(HERE):
        parser.error("All outputs must stay within the manifolds directory.")
    names = (
        [
            name
            for name in EXPERIMENTS
            if not args.with_answer or name in REASONING_TASKS
        ]
        if "all" in args.manifold
        else list(dict.fromkeys(args.manifold))
    )
    jobs = []
    for name in names:
        if args.with_answer and name not in REASONING_TASKS:
            parser.error(
                f"--with-answer requires a reasoning task with gold answers. Got {name}."
            )
        try:
            task_output_directory(root, name)
        except ValueError as error:
            parser.error(str(error))
        print(f"Preparing {name} prompts...", flush=True)
        builder = EXPERIMENTS[name][0]
        if name in REASONING_TASKS:
            try:
                prompts, labels = (
                    builder()
                    if name in FIXED_REASONING_TASKS
                    else builder(args.hops, args.samples_per_hop, args.seed)
                )
            except ValueError as error:
                parser.error(f"{name}: {error}")
        else:
            prompts, labels = builder()
        label = args.label or EXPERIMENTS[name][1]
        if (
            not prompts
            or len(prompts) != len(labels)
            or any(label not in row for row in labels)
        ):
            parser.error(f"Invalid prompts or missing label {label!r} for {name}.")
        features = list(
            dict.fromkeys(
                [
                    label,
                    *(args.plot_features or PLOT_FEATURES.get(name, [])),
                ]
            )
        )
        for feature in features:
            if not all(
                feature in row
                and isinstance(row[feature], (str, int, float, bool, np.number))
                for row in labels
            ):
                parser.error(f"{name}: {feature!r} must be a saved scalar label.")
        jobs.append((name, prompts, labels, label, features))
    torch.manual_seed(args.seed)
    model, tokenizer = load_model(args)
    if args.model == "ouro" and args.loops > model.config.total_ut_steps:
        print("Warning: Ouro was trained at fewer loops; this is an extrapolation.")
    blocks, depth_names = depth_layout(model, args)
    evolution_depths = None
    if args.evolution:
        stride = len(blocks) if recurrent_model and args.capture == "blocks" else 1
        evolution_depths = slice(stride - 1, None, stride)
    observed_blocks, observed_names = blocks, depth_names
    prelude, capture_indices = (), None
    if args.match_blocks is not None:
        try:
            observed_blocks, observed_names, prelude, capture_indices, positions = (
                matched_capture_layout(model, args)
            )
        except ValueError as error:
            parser.error(str(error))
    run = {
        "model": args.model,
        "model_dir": str(model_directory(args)),
        "architecture": {
            "model_type": model.config.model_type,
            "num_hidden_layers": getattr(
                model.config,
                "num_hidden_layers",
                getattr(model.config, "n_layers", None),
            ),
            "hidden_size": getattr(
                model.config, "hidden_size", getattr(model.config, "n_embd", None)
            ),
        },
        "loops": args.loops,
        "capture": args.capture if recurrent_model else "layers",
        "chat_template": args.chat_template,
        "with_answer": args.with_answer,
        "pca_basis": args.pca_basis,
        "loop_readout": args.loop_readout and args.model in LOOPED_MODELS,
        "layers_path": args.layers_path,
        "device": args.device,
        "dtype": args.dtype,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
    }
    if args.device_map:
        run["device_map"] = model.hf_device_map
    if args.match_blocks is not None:
        run["match_blocks"] = args.match_blocks
    for name, prompts, labels, label, features in jobs:
        source_prompts = prompts
        prompts = format_prompts(
            name, prompts, tokenizer, chat_template=args.chat_template
        )
        job_run = dict(run)
        job_run["prompt_format"] = "chat_template" if args.chat_template else "raw"
        if name in REASONING_TASKS:
            hop_counts = sorted({row["hops"] for row in labels})
            job_run["reasoning"] = {
                "hops": hop_counts,
                "samples_per_hop": len(labels) // len(hop_counts)
                if name == "weekdays"
                else None
                if name == "age2"
                else args.samples_per_hop,
                "seed": args.seed,
                "state_count": 25
                if name == "grid"
                else 7
                if name in SEVEN_STATE_TASKS
                else 10
                if name == "age2"
                else 20,
                "answer_rule": (
                    "word at final cell"
                    if name == "grid"
                    else "weekday at (start_day_idx + offset) % 7"
                    if name == "weekdays"
                    else "(start + signed operands) % 7"
                    if name == "mod7"
                    else "start + signed offset"
                    if name == "age2"
                    else "final_state"
                    if name in SEVEN_STATE_TASKS
                    else "final_state % 10"
                ),
                "model_seed_rule": "seed + instance",
            }
        print(f"\n{name}: {len(prompts)} prompts; {len(depth_names)} captured depths")
        if args.with_answer:
            prompts = append_gold_answers(
                name, prompts, labels, chat_template=args.chat_template
            )
            answer_ids = None
        elif name == "weekdays":
            answer_ids = weekday_start_tokens(tokenizer)
        elif name in {"mod7", "age2"}:
            original_prompts = prompts
            prompts, answer_ids = spaced_digit_answers(
                tokenizer,
                prompts,
                labels,
                answer_count=7 if name == "mod7" else 10,
                chat_template=args.chat_template,
            )
            job_run[f"{name}_trailing_space_trimmed"] = prompts != original_prompts
        else:
            answer_ids = (
                single_token_answers(
                    tokenizer,
                    prompts,
                    labels,
                    answer_count=7 if name in SEVEN_STATE_TASKS else 10,
                    answer_texts=(GRID_TOKENS if name == "grid" else None),
                )
                if recurrent_model and name in REASONING_TASKS
                else None
            )
        if answer_ids is not None and name != "weekdays":
            answer_ids = single_token_answer_variants(tokenizer, answer_ids)
        captured, predictions = extract(
            model,
            tokenizer,
            prompts,
            args,
            observed_blocks,
            observed_names,
            answer_ids,
            instance_ids=[row["instance"] for row in labels]
            if name in REASONING_TASKS
            else None,
            score_weekday_words=name == "weekdays" and not args.with_answer,
            capture_indices=capture_indices,
            prelude=prelude,
        )
        activations, matched_states = captured, None
        if capture_indices is not None:
            native_positions, matched_positions = positions
            activations = select_depths(captured, native_positions)
            matched_states = select_depths(captured, matched_positions)
        del captured
        evaluation = (
            evaluate_answers(
                predictions,
                labels,
                answer_ids,
                tokenizer,
                group_by_hops=name not in FIXED_REASONING_TASKS,
                weekday_words=name == "weekdays",
                group_by_direction=name == "age2",
            )
            if answer_ids is not None
            else None
        )
        readout = (
            summarize_loop_readouts(
                predictions,
                labels,
                answer_ids,
                tokenizer,
                args.model,
                weekday_starts=name == "weekdays",
            )
            if args.loop_readout
            else None
        )
        output = reset_task_directory(root, name)
        plot(
            activations,
            prompts,
            labels,
            label,
            depth_names,
            output,
            name,
            job_run,
            pca_basis=args.pca_basis,
            plot_features=features,
            evaluation=evaluation,
            loop_readout=readout,
            evolution_depths=evolution_depths,
            matched_states=matched_states,
            source_prompts=source_prompts,
        )
        del activations, matched_states
        print(f"Saved plots, GIF, and PCA coordinates to {output}")


if __name__ == "__main__":
    main()
