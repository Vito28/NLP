"""Entry point Passenger untuk cPanel "Setup Python App" (Application startup file: passenger_wsgi.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import create_app  # noqa: E402

application = create_app()
