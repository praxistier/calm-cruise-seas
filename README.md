# Calm Cruise seas

Turns NOAA's global wave forecast into small files that the Calm Cruise app can download.
Four times a day, `.github/workflows/waves.yml` runs `build.py` and publishes the result
on GitHub Pages. The top of `build.py` explains the file format.

Run it yourself: `pip install -r requirements.txt`, then `python build.py site`.

GitHub pauses scheduled jobs in a public repository after 60 days without a change to it.
If the forecast stops updating, open the Actions tab and turn the job back on.

Data: NOAA GFS-Wave, public domain. This project is not affiliated with or endorsed by NOAA.
Wave forecasts can be wrong. Don't use them for navigation.
