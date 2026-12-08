"""Inspect checkpoints and extract the model state dict for evaluation."""

import argparse
import os
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def _read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _model_state_dict(checkpoint):
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Expected a PyTorch state dict or a checkpoint with a 'model' entry.")

    nested_state = checkpoint.get("model")
    state = nested_state if isinstance(nested_state, Mapping) else checkpoint
    if not state or not all(
        isinstance(name, str) and (isinstance(value, torch.Tensor) or name.endswith("_extra_state"))
        for name, value in state.items()
    ):
        raise ValueError("The checkpoint does not contain a model state dict.")
    return state


def load_model_state_dict(path):
    return _model_state_dict(_read_checkpoint(path))


def load_evaluation_model(model_type, config):
    state = load_model_state_dict(config.checkpoint)
    model = model_type(config, pretrained_backbone=False)
    backbone = model.img_bone.resnet
    prefix = "img_bone.resnet.dinov3_convnext_tiny."
    if any(prefix + name not in state for name in backbone.dinov3_convnext_tiny.state_dict()):
        backbone.load_pretrained()
    model.load_state_dict(state, strict=False)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Summarize the checkpoint and its model weights.")
    inspect.add_argument("source", type=Path)
    inspect.add_argument("--list-tensors", action="store_true", help="Show each tensor's name, shape, and dtype.")
    extract = commands.add_parser("extract", help="Save the model state dict to a new file.")
    extract.add_argument("source", type=Path)
    extract.add_argument("destination", type=Path)
    args = parser.parse_args()

    try:
        checkpoint = _read_checkpoint(args.source)
        state = _model_state_dict(checkpoint)
        if args.command == "inspect":
            if state is checkpoint:
                print("Format: model state dict")
            else:
                print(f"Checkpoint keys: {', '.join(map(str, checkpoint))}")
            tensors = {name: value for name, value in state.items() if isinstance(value, torch.Tensor)}
            print(f"Model tensors: {len(tensors):,} ({sum(tensor.numel() for tensor in tensors.values()):,} elements)")
            if args.list_tensors:
                for name, tensor in tensors.items():
                    print(f"{name}: {tuple(tensor.shape)} {tensor.dtype}")
        else:
            with TemporaryDirectory(dir=args.destination.parent) as directory:
                temporary_path = Path(directory) / args.destination.name
                torch.save(state, temporary_path)
                # Publish the complete file in one step and refuse to replace an existing file.
                os.link(temporary_path, args.destination)
            print(f"Saved model weights to {args.destination}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
