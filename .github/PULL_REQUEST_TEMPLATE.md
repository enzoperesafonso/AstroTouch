## What does this change?

<!-- A short description, and the issue it closes if there is one ("Closes #12"). -->

## How was it tested?

<!-- New or updated tests, and anything you checked by hand (a model you built, the GUI, a print). -->

## Checklist

- [ ] `uv run pytest` passes and `uv run ruff check src tests cli.py gui.py` is clean
- [ ] New settings are in all three places: `pipeline.Settings`, the command line, and the GUI (with help text in `help_text.py`)
- [ ] The README is updated if behaviour or options changed
- [ ] Braille changes were checked by a braille reader, or are marked as needing a check
- [ ] Images and data in this PR are credited and their licences allow it; no large data files are committed
