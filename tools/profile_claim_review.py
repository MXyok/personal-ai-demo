"""把 claim_audit.jsonl 汇总成可人工复核的紧凑表。

运行：
  .venv_retrieval/bin/python -m tools.profile_claim_review --batch data/profile_acceptance/20261111_profile
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True)
    args = parser.parse_args()
    batch = Path(args.batch)
    rows = [
        json.loads(line) for line in (batch / "claim_audit.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for index, row in enumerate(rows, start=1):
        print(f"### {index} {row['id']} {row.get('claim_id')} [{row.get('verification_status')}] flags={row.get('flags')}")
        print("  claim:", str(row.get("text") or "").replace("\n", " ")[:500])
        for citation in row.get("citations") or []:
            print(f"  cite {citation.get('marker')} {citation.get('type')} locatable={citation.get('locatable')} :: {str(citation.get('detail') or '')[:300]}")
        print()


if __name__ == "__main__":
    main()
