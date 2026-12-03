from dataclasses import dataclass
from pathlib import Path

ACTION_OPEN, ACTION_CLOSE = "<action>", "</action>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
STATE_OPEN, STATE_CLOSE = "<state>", "</state>"
PROMPT_FORMAT = "state_with_persistent_history_no_oracle_v1"

SYSTEM_INSTRUCTION = "You are an expert agent operating in the ALFRED Embodied Environment."

SKILL_TEMPLATE = """## Skill Knowledge
Below is a skill document with learned strategies. Use these guidelines to inform your decisions:

{skill_content}
"""

ROOT = Path(__file__).resolve().parents[2]
TEMPLATED_OBS_NO_HIST_PATH = str(ROOT / "templates/rollout_no_history.md")
TEMPLATED_OBS_WITH_HIST_PATH = str(ROOT / "templates/rollout_with_history.md")

def _load_md(path: str):
    with open(path) as f:
        return f.read()

@dataclass
class Step:
    thought: str
    action: str
    observation: str
    state: str = ""

def build_user_prompt(
    skill_content: str,
    task_description: str,
    initial_observation: str,
    current_observation: str,
    obs_history: list[Step],
    *,
    use_state: bool,
    enable_thinking: bool = True,
):
    """Build one prompt for the matched state-agent experiment.

    TextWorld's admissible commands are never accepted by this function. Both
    experimental conditions therefore receive byte-identical skill and prompt
    content for an identical trajectory.

    Native thinking is controlled by :func:`render_prompt`. With thinking off,
    render the shipped skill's output instructions without requesting thoughts.
    The source skill bytes (and their provenance hash) remain unchanged.

    ``initial_observation`` is kept separate from ``obs_history`` because each
    :class:`Step` stores the observation produced *after* its action. Including
    it explicitly preserves the complete trajectory on subsequent turns.
    """
    parts = []
    if not enable_thinking:
        skill_content = skill_content.replace(
            "Use the model's native thinking mode, then ", "Directly emit "
        ).replace(
            "Use the model's native thinking mode. After thinking, emit ",
            "Directly emit ",
        )
    skill = SKILL_TEMPLATE.format(skill_content=skill_content)
    parts.append(skill)

    action_history = []
    for idx, h in enumerate(obs_history):
        action_history.append(f"Step {idx+1}: {h.action.strip()}")
        action_history.append(f"\t> {h.observation.strip()}")
    action_history = "\n".join(action_history)

    state_instruction = ""
    if not enable_thinking:
        blocks = (
            f"one {STATE_OPEN}...{STATE_CLOSE} block followed by "
            if use_state else ""
        )
        state_instruction = (
            f"Directly emit {blocks}one {ACTION_OPEN}...{ACTION_CLOSE} block. "
            "Do not emit a <think> block or reasoning prose."
        )

    if len(obs_history) > 0:
        obs_template = _load_md(TEMPLATED_OBS_WITH_HIST_PATH)
    else:
        obs_template = _load_md(TEMPLATED_OBS_NO_HIST_PATH)
    obs_template = obs_template.format(
        task_description=task_description,
        initial_observation=initial_observation,
        step_count=len(obs_history),
        history_length=len(obs_history),
        action_history=action_history,
        current_step=len(obs_history)+1,
        current_observation=current_observation,
        state_instruction=state_instruction,
        action_open=ACTION_OPEN,
        action_close=ACTION_CLOSE
    )
    parts.append(obs_template)

    return "\n".join(parts)


def render_prompt(
    tokenizer, system_prompt: str, user_prompt: str, *, enable_thinking: bool = True
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


# ReAct gamefile-prefix -> few-shot key mapping (ysymyth/ReAct alfworld.ipynb)
TASK_PREFIXES = {
    "pick_and_place": "put",
    "pick_clean_then_place": "clean",
    "pick_heat_then_place": "heat",
    "pick_cool_then_place": "cool",
    "look_at_obj": "examine",
    "pick_two_obj": "puttwo",
}

def task_key_from_gamefile(gamefile: str) -> str:
    name = "/".join(gamefile.split("/")[-3:-1])
    for prefix, key in TASK_PREFIXES.items():
        if name.startswith(prefix):
            return key
    raise ValueError(f"Unknown task type for gamefile: {gamefile}")
