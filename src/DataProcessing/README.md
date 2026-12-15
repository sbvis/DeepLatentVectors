# Data processing utilities

This directory contains legacy scripts for rescaling, cropping, grouping, and inspecting Hecktor data. Some scripts were developed on Windows and use `.lnk` shortcuts or fixed drive paths. Resolve those paths for your platform before running them; the shortcut-based scripts require Windows and `winshell`.

Install the shared Python dependencies with `pip install -r requirements.txt` from this directory. On Windows, install `winshell` separately for scripts that resolve Windows shortcuts.

Input data should be stored outside source-controlled code. Run utilities from a working copy of the dataset and verify outputs before replacing existing data. The `Backup/` directory contains older copies retained for reference.
