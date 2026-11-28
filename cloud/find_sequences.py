#!/opt/mosaico/bin/python3
"""List the Mosaico sequences whose name matches a search string.

Run on the cloud machine (the only one that reaches Mosaico), from the cloud/ folder:

    ./find_sequences.py stack                    # names containing "stack"
    ./find_sequences.py "revived_t3_*"           # a pattern: * any text, ? one character, # one digit
    ./find_sequences.py stack --groups           # one line per dataset, with its number of episodes
    ./find_sequences.py stack -m team=revived    # also filter on metadata (repeat -m to combine)

Plain text is searched anywhere in the name; text with * ? [ ] or # is used as a pattern as-is.
Matching is case-sensitive. The Mosaico address and key come from .env (MOSAICO_HOST, MOSAICO_PORT,
MOSAICO_API_KEY), like the other cloud commands.
"""

import argparse
import collections
import os
import re
import sys
from pathlib import Path

from mosaicolabs import MosaicoClient, QuerySequence

HERE = Path(__file__).resolve().parent


def settings() -> dict[str, str]:
    """MOSAICO_* values from the environment, falling back to .env next to this script."""
    values = {}
    env_file = HERE / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            m = re.match(r"\s*(MOSAICO_[A-Z_]+)\s*=\s*(.*?)\s*$", line)
            if m:
                values[m.group(1)] = m.group(2).strip("'\"")
    values.update({k: v for k, v in os.environ.items() if k.startswith("MOSAICO_")})
    return values


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("search", help='text to look for in the names, or a pattern such as "revived_*"')
    ap.add_argument("-m", "--metadata", action="append", default=[], metavar="KEY=VALUE",
                    help="only sequences whose metadata KEY equals VALUE (e.g. team=revived, dataset=pick1)")
    ap.add_argument("--groups", action="store_true", help="one line per dataset with its episode count")
    args = ap.parse_args()

    pattern = args.search if any(c in args.search for c in "*?[]#") else f"*{args.search}*"
    query = QuerySequence().with_name_match(pattern)
    for item in args.metadata:
        key, sep, value = item.partition("=")
        if not sep:
            ap.error(f"-m needs KEY=VALUE, got {item!r}")
        query = query.with_user_metadata(key, eq=value)

    cfg = settings()
    host, port = cfg.get("MOSAICO_HOST", "mosaico.hackathon.internal"), int(cfg.get("MOSAICO_PORT", "6726"))
    with MosaicoClient.connect(host, port, api_key=cfg.get("MOSAICO_API_KEY") or None,
                               enable_tls=bool(cfg.get("MOSAICO_TLS"))) as client:
        results = client.query(query)
    if results is None:
        sys.exit(f"the query failed (Mosaico at {host}:{port})")

    names = sorted(item.sequence.name for item in results)
    if args.groups:
        groups = collections.Counter(re.sub(r"_episode_\d+$", "", n) for n in names)
        for group, count in sorted(groups.items()):
            print(f"{count:5d}  {group}")
    elif names:
        print("\n".join(names))
    print(f"{len(names)} sequences match {pattern!r}" + (f" with {', '.join(args.metadata)}" if args.metadata else ""),
          file=sys.stderr)


if __name__ == "__main__":
    main()
