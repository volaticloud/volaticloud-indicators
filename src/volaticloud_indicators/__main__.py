"""`python -m volaticloud_indicators` prints catalog.json."""

import sys

from .catalog import export_catalog

sys.stdout.write(export_catalog())
