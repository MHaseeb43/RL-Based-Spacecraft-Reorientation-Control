"""
Monte Carlo test of a trained agent.

Usage:
    python scripts/evaluate.py --model outputs/runs/sac_v1/final.zip --episodes 100
    python scripts/evaluate.py --model outputs/runs/sac_v1/final.zip --uncertainty-scale 1.0
"""

import argparse
from pathlib import Path

from rl_reorientation.config import OUTPUT_DIR, load_project_config
from rl_reorientation.envs import ReorientationEnv
from rl_reorientation.evaluation.monte_carlo import monte_carlo, sb3_controller


def load_sb3_model(path):
    """Load a saved model. We don't know if it is SAC or PPO, so just try both"""
    from stable_baselines3 import PPO, SAC
    for cls in (SAC, PPO):
        try:
            return cls.load(path)
        except (ValueError, KeyError, TypeError):
            continue
    raise ValueError(f"Could not load {path} as SAC or PPO model")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="path to a trained model (.zip)")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10_000, help="first seed (different from the training seeds)")
    parser.add_argument("--initial-angle", type=float, nargs=2, default=[0.0, 180.0], metavar=("MIN", "MAX"))
    parser.add_argument("--initial-rate", type=float, nargs=2, default=[0.0, 0.0], metavar=("MIN", "MAX"))
    parser.add_argument("--max-steps", type=int, default=600, help="steps per episode (600 x 0.5 s = 300 s)")
    parser.add_argument("--uncertainty-scale", type=float, default=1.0)
    args = parser.parse_args()

    config = load_project_config()
    phase = {
        "name": "evaluation",
        "initial_angle_deg": args.initial_angle,
        "initial_rate_deg_s": args.initial_rate,
        "max_steps": args.max_steps,
        "uncertainty_scale": args.uncertainty_scale,
    }
    env = ReorientationEnv(config, phase=phase)

    controllers = {}
    controllers[Path(args.model).stem] = sb3_controller(load_sb3_model(args.model))
    # PD baseline: provided by WP 3400 (teammate)

    out_dir = OUTPUT_DIR / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, controller in controllers.items():
        df = monte_carlo(env, controller, args.episodes, config["env"]["settling"], base_seed=args.seed)
        df.to_csv(out_dir / f"{name}_mc.csv", index=False)
        print(f"\n=== {name} ({args.episodes} episodes) ===")
        print(df.drop(columns="seed").describe().loc[["mean", "std", "min", "max"]].T.to_string())
        print(f"settled: {df['settling_time_s'].notna().mean():.1%}")
    # TODO: plots (attitude error, rates, wheel speeds and torques)


if __name__ == "__main__":
    main()
