name: Update Seasonal CFSv2 Grids

on:
  schedule:
    - cron: "30 4 * * *" # يومياً 7:30 صباحاً بتوقيت اليمن/السعودية
  workflow_dispatch: # لتشغيله يدوياً متى أردت

permissions:
  contents: write

jobs:
  update-seasonal-grids:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install Python dependencies
        run: pip install --no-cache-dir netCDF4 numpy

      - name: Run CFSv2 seasonal grids fetch script
        run: python scripts/fetch_seasonal_grids.py

      - name: Commit and push updated seasonal grids
        run: |
          git config user.name "AbuNasser Bot"
          git config user.email "actions@users.noreply.github.com"
          git add public/data/seasonal_grids/
          git diff --cached --quiet || (git commit -m "chore: update daily CFSv2 seasonal grids" && git push)
