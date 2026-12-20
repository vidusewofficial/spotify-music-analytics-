# Dataset documentation

## Source

| Item | Value |
|---|---|
| Name | TidyTuesday 2020-01-21 — *Spotify Songs* |
| Page | <https://github.com/rfordatascience/tidytuesday/blob/main/data/2020/2020-01-21/readme.md> |
| File | <https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-01-21/spotify_songs.csv> (≈ 7.9 MB) |
| Collected with | [`spotifyr`](https://www.rcharlie.com/spotifyr/) R package (Charlie Thompson, Josiah Parry, Donal Phipps, Tom Wolff) from the Spotify Web API |
| Sampling | Based on Kaylin Pavlik's approach: about 5,000 songs per genre from playlists in six genres (EDM, Latin, Pop, R&B, Rap, Rock) |
| Snapshot | January 2020 |
| Licence | The TidyTuesday repository is released under **CC0 1.0 Universal** |

### Licence and usage notes

* The CC0 dedication covers the TidyTuesday repository. The metadata itself comes
  from Spotify, so this project uses it only for **non-commercial, educational
  analysis**.
* The project **does not call the Spotify API**. It does not use credentials,
  scrape anything or get around any access restrictions. It also contains no
  private listening history.
* The raw CSV is **not committed** to this repository. `src/data_loader.py`
  downloads it from the public TidyTuesday URL above the first time it is needed.

### Attribution

> Data: TidyTuesday (R4DS Online Learning Community), 2020-01-21 "Spotify Songs",
> collected with the spotifyr package by Charlie Thompson, Josiah Parry, Donal Phipps
> and Tom Wolff, from the Spotify Web API.

## Acquisition

Any one of these works:

```bash
python -m src.pipeline                 # download + validate + clean + build SQLite
streamlit run dashboard/app.py         # the dashboard runs the pipeline on first start
```

Manual alternative: download the CSV from the link above and save it as
`data/raw/spotify_songs.csv`.

## Raw schema (23 columns)

| Column | Type | Description |
|---|---|---|
| `track_id` | text | Spotify track ID |
| `track_name` | text | Song name |
| `track_artist` | text | Artist string as returned by Spotify |
| `track_popularity` | int 0–100 | Spotify popularity at collection time |
| `track_album_id` / `track_album_name` | text | Album ID and name |
| `track_album_release_date` | text | `YYYY-MM-DD`, `YYYY-MM` or `YYYY` |
| `playlist_name` / `playlist_id` | text | Playlist the track was found in |
| `playlist_genre` / `playlist_subgenre` | text | Genre labels of that playlist (6 / 24 values) |
| `danceability`, `energy`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence` | float 0–1 | Spotify audio features |
| `key` | int 0–11 | Pitch class (0 = C) |
| `loudness` | float dB | Average loudness |
| `mode` | int | 1 = major, 0 = minor |
| `tempo` | float BPM | Estimated tempo |
| `duration_ms` | int | Track length |

## Data-quality findings and cleaning decisions

The cleaning report is generated as `data/processed/cleaning_report.json`.

| Issue (raw data) | Count | Decision |
|---|---|---|
| Rows | 32,833 | One row = one track found in one playlist |
| Distinct track IDs | 28,356 | Tracks repeat across playlists and genres |
| Missing name, artist and album (together) | 5 rows / 4 tracks | **Dropped**: cannot be attributed to an artist |
| Exact duplicate rows | 0 | Removed if present |
| Same (track, playlist) with different genre labels | 582 | **Kept**: some playlists carry more than one genre label |
| `tempo = 0` | 1 | Set to missing (impossible value) |
| Release date with year-only / month-only precision | 1,845 / 31 rows | Parsed to the first day of the year or month; precision kept in `release_date_precision` |
| Same title and artist under different IDs | 2,123 tracks | **Kept**: Spotify scores singles, album versions and re-releases separately |

## Processed outputs

| File | Rows | Grain |
|---|---|---|
| `data/processed/tracks_clean.csv` | 28,352 | One row per track (adds `release_date`, `release_year`, `release_decade`, `duration_min`, `popularity_tier`, `mode_label`, `primary_genre`, `genres`, `n_playlists`, `n_genres`) |
| `data/processed/track_playlists_clean.csv` | 32,828 | One row per (track, playlist, genre, sub-genre) |
| `data/processed/spotify_music.db` | — | SQLite: `tracks`, `playlist_tracks`, view `artists` |
| `data/processed/cleaning_report.json` | — | Every count above |

## Known limitations

* **Sampling bias:** tracks come from genre playlists, so the data favours recent,
  playlist-friendly music. It is not a random sample of all music.
* **Snapshot:** popularity was captured in January 2020, and 2020 is a partial year.
* **Genres belong to playlists**, not tracks. One track can carry several genres.
* **Artists:** `track_artist` is a single string, so featured artists are not credited separately.
