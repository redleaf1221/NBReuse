import argparse
from typing import cast

import torch

import decompose


def main():
    parser = argparse.ArgumentParser()

    subparsers = parser.add_subparsers(dest="command", required=True)

    parser_decompose = subparsers.add_parser("decompose", help="Decompose a score into kernels * scatters")
    parser_decompose.add_argument("nbs_file", type=str)
    parser_decompose.add_argument("-o","--output_file", type=str, default=None)
    parser_decompose.add_argument("--min_kernel_length", type=int, default=2)
    parser_decompose.add_argument("--min_gap", type=int, default=4)
    parser_decompose.add_argument("-nbf", "--noteblock_factor", type=float, default=1.0)
    parser_decompose.add_argument("-kdf", "--kernel_delay_factor", type=float, default=0.1)
    parser_decompose.add_argument("-sdf", "--scatter_delay_factor", type=float, default=0.1)
    parser_decompose.add_argument("-stf", "--scatter_tap_factor", type=float, default=0.2)
    parser_decompose.add_argument("-lf", "--layer_factor", type=float, default=10.0)
    parser_decompose.add_argument("-c", "--cyclic", action="store_true")
    parser_decompose.add_argument("-bw", "--beam_width", type=int, default=32)
    parser_decompose.add_argument("-be", "--beam_extend", type=int, default=8)
    parser_decompose.add_argument("-v", "--verbose", action="store_true")
    parser_decompose.add_argument("--batch_size", type=int, default=1024)
    parser_decompose.add_argument("--chunk_size", type=int, default=64)
    parser_decompose.add_argument("-d", "--device", type=str, default=None)

    args = parser.parse_args()

    match args.command:
        case "decompose":
            decompose.decompose_command(cast(decompose.DecomposeArgs, args))
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
