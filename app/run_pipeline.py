import argparse
import json

from app.pipeline import Pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse backend football, phases 0-1.")
    parser.add_argument("input", help="Chemin local vers la video")
    parser.add_argument("--registry", default="models/registry.yaml")
    parser.add_argument("--output-dir", default="outputs/run")
    parser.add_argument("--swap-teams", action="store_true")
    parser.add_argument("--tv", action="store_true", help="Filtrer les fragments et personnes hors terrain du plan TV")
    args = parser.parse_args()
    pipe = Pipeline(args.registry)
    if args.tv:pipe.tv=True
    stats = pipe.run(args.input, args.output_dir, swap_teams=args.swap_teams)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
