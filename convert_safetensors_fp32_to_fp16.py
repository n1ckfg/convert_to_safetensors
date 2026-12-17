import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def convert_fp32_to_fp16(input_path, output_path):
    tensors = {}
    with safe_open(str(input_path), framework="pt", device="cpu") as f:
        metadata = f.metadata()
        for key in f.keys():
            tensor = f.get_tensor(key)
            if tensor.is_floating_point():
                tensor = tensor.to(torch.float16)
            tensors[key] = tensor.contiguous()
    state_dict = {k: tensors[k] for k in sorted(tensors)}
    save_file(state_dict, str(output_path), metadata=metadata)
    return len(state_dict)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}-fp16{input_path.suffix}")
    if input_path.resolve() == output_path.resolve():
        raise SystemExit("Input and output paths must differ")

    count = convert_fp32_to_fp16(input_path, output_path)
    print(f"Wrote {output_path}: {count} tensors in float16")


if __name__ == "__main__":
    main()
