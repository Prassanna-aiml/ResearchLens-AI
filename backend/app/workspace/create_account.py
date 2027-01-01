"""Provision a private deployment account without sending passwords over a network."""

import argparse
import sqlite3
from getpass import getpass
from secrets import token_hex

from pydantic import ValidationError

from app.workspace.auth import Credentials, hash_password
from app.workspace.store import workspace_store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username")
    args = parser.parse_args()
    password = getpass("Password: ")
    if password != getpass("Repeat password: "):
        parser.exit(1, "Passwords differ.\n")
    try:
        credentials = Credentials(username=args.username, password=password)
    except ValidationError:
        parser.exit(1, "Use a valid username and a password of 12–128 characters.\n")
    store = workspace_store()
    store.migrate()
    try:
        with store.connect() as db:
            db.execute(
                "INSERT INTO users VALUES (?, ?, ?)",
                (
                    token_hex(16),
                    credentials.username,
                    hash_password(credentials.password),
                ),
            )
    except sqlite3.IntegrityError:
        parser.exit(1, "The account could not be created.\n")
    print("Account created.")


if __name__ == "__main__":
    main()
