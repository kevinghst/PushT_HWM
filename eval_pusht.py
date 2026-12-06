"""Evaluate the HWM planner on Push-T with ami_jepa's eval: its env, H-JEPA's 50 eval tasks
(start and goal 75 steps apart), its MPC loop and success rule (any executed step).

    python eval_pusht.py --run RUN_DIR --config config_hwm_paper.yaml --out OUT_DIR \
        [--seed 42] [key=value ...]

RUN_DIR holds an ami_jepa run: outputs/run/{hydra.yaml, checkpoints/model_latest.pth}.
Trailing key=value pairs override the planning config (e.g. level1.max_context=1).
matmul_precision=high|medium runs fp32 matrix products in TF32 / bf16 (torch's
set_float32_matmul_precision); the default, highest, is full fp32.
Results: OUT_DIR/logs.json (the `final_eval/success_rate` line), OUT_DIR/hwm_config.yaml.

Run with the ami_jepa conda env; AMI_JEPA_ROOT (default
~/amilabs/research/ami_jepa) is put on sys.path. Tasks are read from
$DATASET_DIR/hjepa/tasks (ami_jepa's layout), else $HJEPA_HOME/tasks, else ~/hjepa_data/tasks.
"""

import argparse
import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
AMI_ROOT = Path(os.environ.get("AMI_JEPA_ROOT", "~/amilabs/research/ami_jepa")).expanduser()
if os.environ.get("DATASET_DIR"):
    TASKS_DIR = Path(os.environ["DATASET_DIR"]).expanduser() / "hjepa" / "tasks"
else:
    TASKS_DIR = Path(os.environ.get("HJEPA_HOME", "~/hjepa_data")).expanduser() / "tasks"
DEFAULT_TASKS = TASKS_DIR / "pusht_goal_offset_75_val.pkl"


def build_cfg_dict(hwm_cfg, run, out, seed, tasks, n_evals):
    planner = {
        "_target_": "planning.mpc.MPCPlanner",
        "name": "hwm",
        "max_iter": None,
        "n_taken_actions": hwm_cfg.receding_horizon,
        "eval_budget": hwm_cfg.eval_budget,
        "horizon_schedule": "fixed",
        "warm_start": False,
        "sub_planner": {
            "_target_": "ami_bridge.HWMSubPlanner",
            "hwm": OmegaConf.to_container(hwm_cfg, resolve=True),
        },
    }
    return {
        "saved_folder": str(out),
        "wandb_logging": False,
        "ckpt_base_path": str(run),
        "model_name": "run",
        "model_epoch": "latest",
        "seed": seed,
        "n_evals": n_evals,
        "chunk_size": None,  # all tasks in one batch: CEM solves each task independently
        "success_at": "any_step",  # H-JEPA's protocol
        "goal_source": "file",
        "goal_file_path": str(tasks),
        "goal_H": None,
        "n_plot_samples": 0,
        "plan_latent": False,
        "debug_dset_init": False,
        "allow_software_rendering": False,
        # unused by our sub-planner (it scores with planner.goal_cost); MPCPlanner wants one
        "objective": {"_target_": "ami_jepa.planning.core.objectives.PlanningCost"},
        "planner": planner,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--n_evals", type=int, default=50)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    hwm_cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    hwm_cfg.seed = args.seed
    import torch

    torch.set_float32_matmul_precision(hwm_cfg.get("matmul_precision", "highest"))
    run, out, tasks = (p.expanduser().resolve() for p in (args.run, args.out, args.tasks))
    out.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(hwm_cfg, out / "hwm_config.yaml")

    sys.path[:0] = [str(HERE), str(AMI_ROOT)]
    os.chdir(out)  # ami_jepa's workspace writes logs.json and plan_targets.pkl to the cwd
    from plan import planning_main  # noqa: E402  (needs ami_jepa on sys.path)

    logs = planning_main(build_cfg_dict(hwm_cfg, run, out, args.seed, tasks, args.n_evals))
    print(f"success rate: {logs['final_eval/success_rate']:.3f}  ({out})")


if __name__ == "__main__":
    main()
