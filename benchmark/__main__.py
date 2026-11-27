"""Public commands for tasks, assets, collection and learning."""

import argparse
import importlib
import json
import sys

from benchmark import SUITE_NAMES


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    entries = {
        "assets": ("benchmark.tools.assets", "Install or locate simulation assets"),
        "collect": ("benchmark.expert.collect", "Collect GSmini expert episodes"),
        "replay": ("benchmark.expert.replay", "Replay a recorded episode in the policy evaluator"),
        "learning": ("benchmark.learning.__main__", "Convert recordings, train or evaluate a policy"),
    }
    if arguments and arguments[0] in entries:
        return importlib.import_module(entries[arguments[0]][0]).main(arguments[1:])

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    catalog = commands.add_parser("catalog", help="List task identities without simulation")
    catalog.add_argument("--suite", choices=SUITE_NAMES)
    for name, (_, description) in entries.items():
        commands.add_parser(name, help=description)
    args = parser.parse_args(arguments)
    # Validate declared identities without resolving scene overlays or loading assets.
    from benchmark.catalog import task_identities
    print(json.dumps(list(task_identities(f"tac_{args.suite}" if args.suite else None)), indent=2))


if __name__ == "__main__":
    main()
