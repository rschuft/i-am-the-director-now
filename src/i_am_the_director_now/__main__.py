"""Entry point: ``python -m i_am_the_director_now [--port N]``."""

from __future__ import annotations

import argparse

import uvicorn

from i_am_the_director_now.server.api import uvicorn_config
from i_am_the_director_now.settings import DEFAULT_PORT, load_settings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="i-am-the-director-now")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="loopback TCP port")
    args = parser.parse_args(argv)
    uvicorn.Server(uvicorn_config(load_settings(port=args.port))).run()


if __name__ == "__main__":
    main()
