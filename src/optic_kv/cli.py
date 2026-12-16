"""CLI for OPTIC-KV (`optic-kv {presets, estimate, inspect-cartridge}`)."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from optic_kv.policy import VALENCE_KV_RATIOS, OpticKVPolicy, estimate_savings


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="optic-kv",
        description="OPTIC-KV: Mechanistic Layer-Selective VLM Image-KV Eviction",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("presets", help="Show verified OPTIC-KV policies for a model depth")
    p_pre.add_argument("--n-layers", type=int, default=36)
    p_pre.add_argument("--json", action="store_true")

    p_est = sub.add_parser("estimate", help="Estimate VRAM and CARTRIDGE-C2 NVMe savings")
    p_est.add_argument("--n-layers", type=int, default=36)
    p_est.add_argument("--mode", choices=["caption_safe", "vqa_spatial", "custom"], default="caption_safe")
    p_est.add_argument("--drop-layers", default="", help="Custom layer spec e.g. '0-9,32-35'")
    p_est.add_argument("--img-tokens", type=int, default=50000)
    p_est.add_argument("--text-tokens", type=int, default=512)
    p_est.add_argument("--kv-heads", type=int, default=8)
    p_est.add_argument("--head-dim", type=int, default=128)
    p_est.add_argument("--valence", choices=list(VALENCE_KV_RATIOS.keys()), default="dsim4")
    p_est.add_argument("--json", action="store_true")

    p_ins = sub.add_parser("inspect-cartridge", help="Inspect a persisted OPTIC-KV cartridge directory")
    p_ins.add_argument("path")

    return ap


def run_presets(args: argparse.Namespace) -> dict[str, Any]:
    out = {
        "caption_safe": OpticKVPolicy.caption_safe(args.n_layers).to_dict(),
        "vqa_spatial": OpticKVPolicy.vqa_spatial(args.n_layers).to_dict(),
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        for k, v in out.items():
            print(f"[{k}] n_layers={v['n_layers']} drop={v['drop_spec']} ({v['image_kv_eviction_pct']:.1f}% image KV freed)")
    return out


def run_estimate(args: argparse.Namespace) -> dict[str, Any]:
    if args.drop_layers:
        pol = OpticKVPolicy.from_spec(args.n_layers, args.drop_layers)
    elif args.mode == "vqa_spatial":
        pol = OpticKVPolicy.vqa_spatial(args.n_layers)
    else:
        pol = OpticKVPolicy.caption_safe(args.n_layers)
    sav = estimate_savings(
        pol,
        n_image_tokens=args.img_tokens,
        n_text_tokens=args.text_tokens,
        num_kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        valence_kv_ratio=VALENCE_KV_RATIOS[args.valence],
    )
    out = {"policy": pol.to_dict(), "savings": asdict(sav)}
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(
            f"OPTIC-KV ({pol.mode}, drop={pol.to_dict()['drop_spec']}): "
            f"{sav.image_kv_eviction_pct:.1f}% image KV evicted | "
            f"BF16={sav.bf16_image_kv_mb:.1f} MB -> OPTIC={sav.optic_image_kv_mb:.1f} MB -> "
            f"OPTIC+{args.valence}={sav.compounded_image_kv_mb:.1f} MB "
            f"({sav.effective_image_kv_reduction:.2f}x effective reduction, "
            f"CARTRIDGE-C2={sav.cartridge_c2_disk_reduction:.2f}x disk)"
        )
    return out


def run_inspect_cartridge(args: argparse.Namespace) -> dict[str, Any]:
    p = Path(args.path)
    meta = json.loads((p / "optic_kv_meta.json").read_text(encoding="utf-8"))
    print(json.dumps(meta, indent=2))
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.command == "presets":
        run_presets(args)
    elif args.command == "estimate":
        run_estimate(args)
    elif args.command == "inspect-cartridge":
        run_inspect_cartridge(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
