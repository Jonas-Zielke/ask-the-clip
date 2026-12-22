from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

META = "quant_meta.json"
SKIP_COPY = {".safetensors", ".bin"}


def _is_lm_matrix(name: str, t) -> bool:
    return (
        t.ndim == 2
        and ".language_model." in f".{name}"
        and "embed_tokens" not in name
        and "visual" not in name
    )


def _is_embedding(name: str, t) -> bool:
    return t.ndim == 2 and "embed_tokens" in name


def quant_int4(w, group: int):
    import torch

    rows, cols = w.shape
    assert cols % group == 0, (rows, cols, group)
    g = w.float().reshape(rows, cols // group, group)
    lo = g.amin(-1, keepdim=True)
    hi = g.amax(-1, keepdim=True)
    scale = ((hi - lo) / 15.0).clamp_min(1e-8)
    q = torch.clamp(torch.round((g - lo) / scale), 0, 15).to(torch.uint8).reshape(rows, cols)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    return packed, scale.squeeze(-1).half(), lo.squeeze(-1).half()


def dequant_int4(packed, scale, lo, group: int):
    import torch

    rows = packed.shape[0]
    q = torch.empty(rows, packed.shape[1] * 2, dtype=torch.uint8, device=packed.device)
    q[:, 0::2] = packed & 0x0F
    q[:, 1::2] = packed >> 4
    g = q.float().reshape(rows, -1, group)
    w = g * scale.float().unsqueeze(-1) + lo.float().unsqueeze(-1)
    return w.reshape(rows, -1).to(torch.bfloat16)


def quant_int8_rows(w):
    import torch

    s = (w.float().abs().amax(1, keepdim=True) / 127.0).clamp_min(1e-8)
    return torch.clamp(torch.round(w.float() / s), -127, 127).to(torch.int8), s.squeeze(1).half()


def dequant_int8_rows(q, s):
    import torch

    return (q.float() * s.float().unsqueeze(1)).to(torch.bfloat16)


def _load_src(src: Path) -> dict:
    from safetensors.torch import load_file

    sd = {}
    for f in sorted(src.glob("*.safetensors")):
        sd.update(load_file(str(f)))
    return sd


def _copy_side_files(src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix not in SKIP_COPY and f.name != "model.safetensors.index.json":
            shutil.copy2(f, out / f.name)


def pack(src: Path, out: Path, *, group: int = 64) -> dict:
    from safetensors.torch import save_file

    sd = _load_src(src)
    q: dict = {}
    kinds = {}
    for name, t in sd.items():
        if _is_lm_matrix(name, t) and t.shape[1] % group == 0:
            p, s, lo = quant_int4(t, group)
            q[name + ".q4"], q[name + ".s"], q[name + ".lo"] = p, s, lo
            kinds[name] = "int4"
        elif _is_embedding(name, t):
            qq, s = quant_int8_rows(t)
            q[name + ".q8"], q[name + ".s"] = qq, s
            kinds[name] = "int8"
        else:
            q[name] = t.contiguous()
            kinds[name] = "raw"
    _copy_side_files(src, out)
    save_file(q, str(out / "model.q.safetensors"))
    meta = {"format": "avcsr-q4g", "group": group, "kinds": kinds}
    (out / META).write_text(json.dumps(meta), encoding="utf-8")
    return meta


def load_state_dict(qdir: Path, device: str = "cpu") -> dict:
    from safetensors.torch import load_file

    meta = json.loads((qdir / META).read_text(encoding="utf-8"))
    q = load_file(str(qdir / "model.q.safetensors"), device=device)
    sd = {}
    for name, kind in meta["kinds"].items():
        if kind == "int4":
            sd[name] = dequant_int4(q[name + ".q4"], q[name + ".s"], q[name + ".lo"], meta["group"])
        elif kind == "int8":
            sd[name] = dequant_int8_rows(q[name + ".q8"], q[name + ".s"])
        else:
            sd[name] = q[name]
    return sd


def is_quantized(model_dir) -> bool:
    return (Path(model_dir) / META).exists()


def load_model(qdir: Path, *, dtype, attn: str):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration

    cfg = AutoConfig.from_pretrained(str(qdir))
    cfg._attn_implementation = attn
    with init_empty_weights():
        model = Qwen3VLForConditionalGeneration._from_config(cfg, torch_dtype=dtype)
    sd = load_state_dict(qdir, device="cuda")
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    model.tie_weights()
    still_meta = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if still_meta or unexpected:
        raise RuntimeError(
            f"quantized load: meta params {still_meta[:5]}, unexpected {list(unexpected)[:5]}"
        )
    for n, b in model.named_buffers():
        if b.device.type == "meta":
            raise RuntimeError(f"quantized load: buffer {n} left on meta")
    return model.to("cuda").eval()


def roundtrip(src: Path, out: Path, *, group: int = 64) -> None:
    import tempfile

    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory() as td:
        pack(src, Path(td), group=group)
        sd = load_state_dict(Path(td))
    _copy_side_files(src, out)
    save_file({k: v.contiguous() for k, v in sd.items()}, str(out / "model.safetensors"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "roundtrip"])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--group", type=int, default=64)
    args = ap.parse_args(argv)
    if args.cmd == "pack":
        meta = pack(args.src, args.out, group=args.group)
        from collections import Counter

        print(Counter(meta["kinds"].values()), "->", args.out)
    else:
        roundtrip(args.src, args.out, group=args.group)
        print("roundtrip ->", args.out)
    total = sum(f.stat().st_size for f in args.out.iterdir() if f.is_file())
    print(f"size {total / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
