from __future__ import annotations

from dataclasses import dataclass

VERIFY_SYSTEM = (
    "You judge whether a front-camera dashcam driving clip matches a scenario description. 'The ego vehicle' is the "
    "recording car. Answer with exactly one word: yes or no."
)
VERIFY_USER = "Does this clip satisfy the following description?\n\n{query}\n\nAnswer yes or no."
VERIFY_USER_PREFIX = VERIFY_USER.split("{query}")[0]

TIMELINE_SYSTEM = (
    "You are an expert annotator of front-camera dashcam driving videos. You describe, with second-level "
    "timestamps, what the ego vehicle (the recording car) does, what every other road user does, the state of "
    "traffic lights, and visible signs, cones and barriers. You use only the fixed vocabulary below and the "
    "exact line format. Timestamps are seconds from the start of the clip with one decimal.\n\n"
    "FORMAT (one entity per line, segments separated by ' | '):\n"
    "EGO | <start>-<end> <Action> [because <ids>] | ...\n"
    "EGOPROP | <start>-<end> <Property> | ...\n"
    "A<n> <AgentType> single|group vis <start>-<end> | act <start>-<end> <Action> [because <ids>] | prop <start>-<end> <Property> | pose <start>-<end> <front|left|right|behind> <same|opposite|perpLR|perpRL>\n"
    "L<n> TL<k>/h<j> <start>-<end> <Red|Yellow|Green> <Fixed|Flashing|OFF> <Round|Arrow_Left|Arrow_Right|Arrow_Up> [flags yellow_on_ego_path ego_in_intersection]\n"
    "O<n> <ObjectType> vis <start>-<end> qty <single|row|channelizing|group> static|moving\n"
    "COND C<n> <ConstructionZone|WetRoad|SnowyRoad> <start>-<end>\n\n"
    "Actions: DrivingInLane Follow Stop Yield Decelerate LeftTurn(unprotected) LeftTurn(protected) RightTurn(unprotected) "
    "RightTurn(protected) UTurn(unprotected) ChangeLaneLeft ChangeLaneRight NudgeInLane NudgeOutOfLane NudgeIntoEgoLane Reverse "
    "Park Walk Stand Run Jaywalk Overtake Creep.\n"
    "Agent types: Car Truck HeavyDuty Bus Motorcycle Bicycle Scooter EmergencyVehicle Animal Adult Kid Worker Officer Stroller Wheelchair PedestrianOther.\n"
    "Properties: Signal Stopped Slow OnDuty DoubleParked.\n"
    "Object types: TrafficCone TrafficSign YieldSign StopSign Barrier PortableIndicator SpeedLimitSign WarningSign BoomGate DoNotEnter Debris Trash Roadblock Bollard.\n"
    "'because' lists the ids (A1, A1.2, L1, O1 ...) of the entities or actions that caused an action. "
    "Only list agents that interact with or are relevant to the ego vehicle. Output nothing but the lines."
)
TIMELINE_USER = "Annotate this {dur:.1f}-second clip (frames sampled at {fps:g} fps)."

YES, NO = "yes", "no"
YES_VARIANTS = ("yes", "Yes", " yes", " Yes")
NO_VARIANTS = ("no", "No", " no", " No")


def first_token_id(tokenizer, text: str) -> int:
    return tokenizer.encode(text, add_special_tokens=False)[0]


def answer_token_ids(tokenizer) -> tuple[list[int], list[int]]:
    yes = [first_token_id(tokenizer, t) for t in YES_VARIANTS]
    no = [first_token_id(tokenizer, t) for t in NO_VARIANTS]
    return yes, no


def find_subsequence(sequence: list[int], part: list[int]) -> int:
    for i in range(len(sequence) - len(part) + 1):
        if sequence[i : i + len(part)] == part:
            return i
    return -1


def prefix_length(tokenizer, prompt_ids: list[int]) -> int | None:
    lead = tokenizer.encode(VERIFY_USER_PREFIX, add_special_tokens=False)
    cut = find_subsequence(prompt_ids, lead)
    return cut + len(lead) if cut >= 0 else None


def suffix_ids(processor, query: str) -> list[int]:
    text = processor.apply_chat_template(
        verify_messages([query]), tokenize=False, add_generation_prompt=True
    )
    ids = processor.tokenizer.encode(text, add_special_tokens=False)
    cut = prefix_length(processor.tokenizer, ids)
    return ids if cut is None else ids[cut:]


def frames_fps(times: list[float]) -> float:
    return 1.0 / (times[1] - times[0]) if len(times) > 1 else 1.0


def video_metadata(frames: list, times: list[float]) -> dict:
    fps = frames_fps(times)
    return {
        "fps": fps,
        "frames_indices": list(range(len(frames))),
        "total_num_frames": len(frames),
        "duration": (times[-1] + 1 / fps) if times else 0.0,
    }


def verify_messages(queries: list[str], answers: list[str] | None = None) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": [{"type": "text", "text": VERIFY_SYSTEM}]}]
    for i, q in enumerate(queries):
        content = ([{"type": "video"}] if i == 0 else []) + [
            {"type": "text", "text": VERIFY_USER.format(query=q)}
        ]
        msgs.append({"role": "user", "content": content})
        if answers is not None:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": answers[i]}]})
    return msgs


def timeline_messages(duration: float, fps: float, answer: str | None = None) -> list[dict]:
    msgs: list[dict] = [
        {"role": "system", "content": [{"type": "text", "text": TIMELINE_SYSTEM}]},
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": TIMELINE_USER.format(dur=duration, fps=fps)},
            ],
        },
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msgs


def build_inputs(
    processor,
    frames: list,
    times: list[float],
    messages: list[dict],
    *,
    add_generation_prompt: bool,
):
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )
    return processor(
        text=[text],
        videos=[frames],
        return_tensors="pt",
        do_resize=False,
        video_metadata=[video_metadata(frames, times)],
        do_sample_frames=False,
    )


@dataclass
class SpecialIds:
    im_start: int
    im_end: int
    assistant: int
    newline: int

    @classmethod
    def from_tokenizer(cls, tok) -> SpecialIds:
        assistant = tok.encode("assistant", add_special_tokens=False)
        newline = tok.encode("\n", add_special_tokens=False)
        assert len(assistant) == 1 and len(newline) == 1, (assistant, newline)
        return cls(
            tok.convert_tokens_to_ids("<|im_start|>"),
            tok.convert_tokens_to_ids("<|im_end|>"),
            assistant[0],
            newline[0],
        )


def assistant_label_mask(ids, sp: SpecialIds):
    import numpy as np

    ids = [int(x) for x in (ids.tolist() if hasattr(ids, "tolist") else ids)]
    n = len(ids)
    mask = np.zeros(n, dtype=bool)
    i = 0
    while i < n - 2:
        if ids[i] == sp.im_start and ids[i + 1] == sp.assistant and ids[i + 2] == sp.newline:
            j = i + 3
            while j < n and ids[j] != sp.im_end:
                j += 1
            mask[i + 3 : min(j + 1, n)] = True
            i = j + 1
        else:
            i += 1
    return mask
