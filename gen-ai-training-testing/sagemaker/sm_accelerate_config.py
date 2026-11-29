"""Write a framework accelerate config adapted to the SageMaker job: machine count, process count, machine rank and
main process address from the PET_* variables launch.py exports (single node: the config's own values for GPUs).

  python sm_accelerate_config.py <framework accelerate config> <output config>
"""
import os
import socket
import sys

import yaml

src, dst = sys.argv[1:3]
with open(src) as f:
    cfg = yaml.safe_load(f)
nnodes = int(os.environ.get("PET_NNODES", 1))
nproc = int(os.environ.get("PET_NPROC_PER_NODE", 0)) or int(cfg.get("num_processes", 1)) // int(cfg.get("num_machines", 1))
cfg["num_machines"] = nnodes
cfg["num_processes"] = nnodes * nproc
cfg["machine_rank"] = int(os.environ.get("PET_NODE_RANK", 0))
if nnodes > 1:
    # accelerate needs an IP address for the main process; SageMaker gives a host name (algo-1)
    cfg["main_process_ip"] = socket.gethostbyname(os.environ["PET_MASTER_ADDR"])
    cfg["main_process_port"] = int(os.environ.get("PET_MASTER_PORT", 29500))
with open(dst, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(f"accelerate config {dst}: {nnodes} machine(s) x {nproc} processes, machine_rank {cfg['machine_rank']}")
