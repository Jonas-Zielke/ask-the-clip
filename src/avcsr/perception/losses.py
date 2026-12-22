from __future__ import annotations


def rope_index_fn(model):
    module = model
    for _ in range(6):
        if hasattr(module, "get_rope_index"):
            return module.get_rope_index
        module = getattr(module, "model", None) or getattr(module, "base_model", None)
        if module is None:
            break
    raise AttributeError("get_rope_index not found")


def _yes_no_accuracy(logits, targets, yes_ids: list[int], no_ids: list[int]) -> dict:
    import torch

    device = targets.device
    is_yes = torch.isin(targets, torch.tensor(yes_ids, device=device))
    is_no = torch.isin(targets, torch.tensor(no_ids, device=device))
    selected = is_yes | is_no
    if not selected.any():
        return {}
    chosen = logits[selected]
    says_yes = torch.logsumexp(chosen[:, yes_ids], 1) > torch.logsumexp(chosen[:, no_ids], 1)
    return {
        "acc": float((says_yes == is_yes[selected]).float().mean()),
        "n_yn": int(selected.sum()),
    }


def sliced_loss(model, item: dict, device, yes_no_ids: tuple[list[int], list[int]] | None):
    import torch
    import torch.nn.functional as F

    inputs = {k: v.to(device) for k, v in item["inputs"].items()}
    mask = item["label_mask"].to(device)
    target_positions = torch.nonzero(mask, as_tuple=False).squeeze(1)
    out = model(**inputs, logits_to_keep=target_positions - 1, use_cache=False)
    logits = out.logits[0].float()
    targets = inputs["input_ids"][0, target_positions]
    loss = F.cross_entropy(logits, targets)
    stats = {
        "n_labels": int(target_positions.numel()),
        "tokens": int(inputs["input_ids"].shape[1]),
    }
    if yes_no_ids is not None and item["task"] == "verify":
        stats |= _yes_no_accuracy(logits, targets, *yes_no_ids)
    return loss, stats


def blockdiag_inputs(model, item: dict, device):
    import torch

    layout = item["blockdiag"]
    length = layout["prefix_len"]
    inputs = {k: v.to(device) for k, v in item["inputs"].items()}
    ids = inputs["input_ids"]
    prefix_positions, _ = rope_index_fn(model)(
        ids[:, :length],
        None,
        inputs.get("video_grid_thw"),
        attention_mask=torch.ones_like(ids[:, :length]),
    )
    start = int(prefix_positions.max()) + 1
    suffix_positions = (start + layout["offsets"].to(device)).view(1, 1, -1).expand(3, 1, -1)
    return inputs | {
        "attention_mask": layout["mask"].to(device)[None, None],
        "position_ids": torch.cat([prefix_positions.to(device), suffix_positions], dim=2),
        "logits_to_keep": layout["last"].to(device),
    }


def blockdiag_loss(model, item: dict, device, yes_no_ids: tuple[list[int], list[int]] | None):
    import torch.nn.functional as F

    inputs = blockdiag_inputs(model, item, device)
    targets = item["blockdiag"]["targets"].to(device)
    logits = model(**inputs, use_cache=False).logits[0].float()
    loss = F.cross_entropy(logits, targets)
    stats = {"n_labels": int(targets.numel()), "tokens": int(inputs["input_ids"].shape[1])}
    if yes_no_ids is not None:
        stats |= _yes_no_accuracy(logits, targets, *yes_no_ids)
    return loss, stats
