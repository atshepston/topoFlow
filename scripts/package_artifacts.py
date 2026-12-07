"""Compatibility entry point for the privacy-checked controlled-project bundle.

The original release archives are immutable. Use a new --output destination
to export current source/evidence without overwriting them or including reports.
"""

from export_project_bundle import main

if __name__ == "__main__":
    main()
