import argparse
import json
import logging

from azure_ml_school.common.config import load_settings
from azure_ml_school.common.registry import ModelRegistry


def main() -> None:
    """Manage registered MLflow models."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser(description="Manage the MLflow Model Registry.")

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    subparsers.add_parser(
        "list",
        help="List registered model versions.",
    )

    alias_parser = subparsers.add_parser(
        "set-alias",
        help="Assign an alias to a model version.",
    )

    alias_parser.add_argument(
        "--alias",
        required=True,
    )

    alias_parser.add_argument(
        "--version",
        required=True,
    )

    promote_parser = subparsers.add_parser(
        "promote",
        help="Promote a registered model.",
    )

    promote_parser.add_argument(
        "--from-alias",
        default=None,
    )

    promote_parser.add_argument(
        "--to-alias",
        default="champion",
    )

    resolve_parser = subparsers.add_parser(
        "resolve",
        help="Resolve an alias to a model version.",
    )

    resolve_parser.add_argument(
        "--alias",
        required=True,
    )

    args = parser.parse_args()

    settings = load_settings()
    registry = ModelRegistry(settings)

    if args.command == "list":
        print(
            json.dumps(
                registry.list_versions(),
                indent=4,
            )
        )

    elif args.command == "set-alias":
        registry.set_alias(
            alias=args.alias,
            version=args.version,
        )

    elif args.command == "promote":
        version = registry.promote_model(
            source_alias=(args.from_alias or settings.model_candidate_alias),
            target_alias=args.to_alias,
        )

        print(f"Promoted model version {version}")

    elif args.command == "resolve":
        version = registry.get_version_by_alias(args.alias)

        print(version)


if __name__ == "__main__":
    main()
