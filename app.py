"""Zeytin ve Genel Spektral Benzerlik Analizi yerel web uygulaması başlatıcısı."""

from __future__ import annotations

import argparse
from typing import Sequence

from src.web_app import launch_web_app


def main(argv: Sequence[str] | None = None) -> None:
    """Komut satırı parametrelerini ayrıştırır ve yerel web sunucusunu başlatır."""
    parser = argparse.ArgumentParser(
        description="Zeytin ve Genel Spektral Benzerlik Analizi Web Uygulaması"
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Web sunucusunun dinleyeceği IP adresi (varsayılan: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Web sunucusunun dinleyeceği port (varsayılan: 8765)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Sunucu açıldığında tarayıcıyı otomatik başlatma",
    )
    args = parser.parse_args(argv)
    launch_web_app(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
