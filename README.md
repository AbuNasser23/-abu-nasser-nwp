# Abu Nasser NWP publisher

Public, zero-cost publisher for the observatory's 0.25° packs.

- ECMWF Open Data, NOAA GFS on AWS, and DWD ICON. No API key.
- GitHub Actions `ubuntu-latest` and GitHub Pages only.
- Each model is a separate job. One failure does not change the other pointer.
- `current.json` is replaced only after the cycle directory re-reads as complete.
- Horizon is 144 hours at 3-hour steps. Grid is 173×137.
- The last two successful cycles are kept. Older directories are removed only after the pointer moves.
