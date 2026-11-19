"""Admin CLI (works on the server / `fly ssh console`):  python -m docqa.admin create "Alice" | list | rotate ID | delete ID"""
import argparse
import os
from pathlib import Path
from .users import UserRegistry


def main():
    ap = argparse.ArgumentParser(prog="docqa.admin")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    s = sub.add_parser("create"); s.add_argument("name")
    s = sub.add_parser("rotate"); s.add_argument("id")
    s = sub.add_parser("delete"); s.add_argument("id"); s.add_argument("--keep-data", action="store_true")
    a = ap.parse_args()
    data = Path(os.getenv("DOCQA_DATA", "data"))
    data.mkdir(parents=True, exist_ok=True)
    reg = UserRegistry(str(data / "users.db"))
    if a.cmd == "list":
        for u in reg.list():
            print(f"{u['id']:28s} {u['name']}")
    elif a.cmd == "create":
        u = reg.create(a.name)
        print(f"id:    {u['id']}\ntoken: {u['token']}   (shown once, give it to the user)")
    elif a.cmd == "rotate":
        print(reg.rotate(a.id) or "no such user")
    elif a.cmd == "delete":
        import shutil
        ok = reg.delete(a.id)
        if ok and not a.keep_data:
            shutil.rmtree(data / "users" / a.id, ignore_errors=True)
        print("deleted" if ok else "no such user")


if __name__ == "__main__":
    main()
