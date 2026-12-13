# Watched (_former Jellyfin – Watched by Everyone_)

> [!IMPORTANT]
> **This project is superseded by [Divanarr](https://github.com/gioxx/divanarr).** Divanarr merges watched-by-all and trakt-multi-scrobbler into one app: what your household watched on Jellyfin, Plex and Tracearr, in one place, with optional scrobbling to Trakt. New features land only there.
>
> **Moving over:** nothing needs importing. Run Divanarr (`ghcr.io/gioxx/divanarr` or `gfsolone/divanarr`) with the same Jellyfin URL and API key (plus Plex or Tracearr if you use them); it reads everything from your servers on its first refresh. See the [Divanarr README](https://github.com/gioxx/divanarr#readme).


Web dashboard for Jellyfin to see what’s been watched and what is watched by **all** selected users. It runs as a FastAPI app that serves the static UI.

[![](https://img.shields.io/github/issues/gioxx/watched-by-all.svg)](https://github.com/gioxx/watched-by-all/issues)
[![](https://img.shields.io/github/issues-pr-raw/gioxx/watched-by-all.svg)](https://github.com/gioxx/watched-by-all/pulls)
[![MIT License](https://img.shields.io/github/license/gioxx/watched-by-all)](https://github.com/gioxx/watched-by-all/blob/main/LICENSE)
[![](https://img.shields.io/badge/GHCR-available-blue?logo=docker)](https://github.com/users/gioxx/packages/container/package/watched-by-all)
[![](https://img.shields.io/docker/pulls/gfsolone/watched-by-all.svg)](https://hub.docker.com/r/gfsolone/watched-by-all)
[![](https://img.shields.io/docker/image-size/gfsolone/watched-by-all/latest.svg)](https://hub.docker.com/r/gfsolone/watched-by-all)

## Features
- **Movies**: shows titles marked as watched by every selected user, with runtime/ratings/playcount.
- **Seasons (complete)**: seasons where every episode was watched by everyone, plus total runtime.
- **User history**: full history for a chosen user (movies + series). Series cards open a per-series episode detail page grouped by season.
- **Episode detail page**: chronological view of watched episodes with posters and dates.
- **UI controls**: user selector, manual refresh, search, language toggle (EN/IT), light/dark toggle (persists), GitHub link.

## Requirements
- Jellyfin server with an API key.
- Python 3.11+ (or use Docker).
- Network reachability from this app to Jellyfin.

## Configuration
Environment variables (see `docker-compose.yml`):
- `JELLYFIN_URL` (required): base URL of your Jellyfin, e.g. `http://jellyfin:8096`.
- `JELLYFIN_APIKEY` (required): Jellyfin API key.
- `WATCH_THRESHOLD` (optional, default `0.95`): fraction (0-1) of an item that counts as watched if `Played` isn’t set.
- `REFRESH_MINUTES` (optional, default `30`): minimum minutes between automatic refreshes of cached data.
- `PROXY_IMAGES` (optional, default `true`): when `true`, posters are proxied through this app to avoid mixed-content or private-host issues (useful behind HTTPS/CDN tunnels).
- `IMAGE_CACHE_SECONDS` (optional, default `86400`): cache-control duration for proxied images.
- `JELLYFIN_TIMEOUT` (optional, default `5`): per-request timeout (seconds) for Jellyfin API and image proxy.
- `THUMB_CACHE_DIR` (optional, default `thumb_cache`): local folder for cached posters, served at `/thumbs/*`.
- `THUMB_CACHE_TTL_HOURS` (optional, default `72`): recache posters after N hours; `0` disables expiry.
- `THUMB_FETCH_TIMEOUT` (optional, default `5`): timeout for downloading posters into the cache.
- `THUMB_MAX_HEIGHT` (optional, default `500`): maximum poster height requested to Jellyfin (px); width auto-scales to preserve aspect ratio.
- `INTERNAL_HTTP_BASE` (optional, default `http://127.0.0.1:8088`): base URL used internally to fetch `/image/...` when caching thumbs.

## Run (Docker)
```sh
docker compose up -d
```
Then open http://localhost:8088.

### Prebuilt image (GitHub Container Registry or Docker Hub)
When published, you can pull instead of building locally:
```sh
# GitHub Container Registry
docker pull ghcr.io/gioxx/watched-by-all:latest

# or Docker Hub
docker pull gfsolone/watched-by-all:latest

docker run -d --name watched \
  -p 8088:8088 \
  -e JELLYFIN_URL=http://jellyfin:8096 \
  -e JELLYFIN_APIKEY=YOUR_JELLYFIN_API_KEY \
  -e WATCH_THRESHOLD=0.95 \
  -e REFRESH_MINUTES=30 \
  ghcr.io/gioxx/watched-by-all:latest
```

## Run (local Python)
```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
JELLYFIN_URL=http://... JELLYFIN_APIKEY=... uvicorn app.main:app --reload --port 8088
```
Open http://localhost:8088.

## Frontend CSS (Tailwind local build)
The UI now follows the same Tailwind local workflow used in the sibling project.

```sh
npm install
npm run build:css
```

During development you can keep the compiler running:
```sh
npm run watch:css
```

## Using the web app
- **Tabs**: Movies, Seasons (complete), User history.
- **Users**: click “Users” to choose which Jellyfin users are considered for the “watched by all” logic (empty selection = everyone).
- **Refresh**: forces a recount against Jellyfin and updates the summary bar.
- **Search**: filters the current tab client-side.
- **History**: pick a user, browse their history; click a series card to open the episode detail page.
- **Language**: toggle EN/IT in the header (per-browser localStorage).
- **Theme**: light/dark toggle in the header (per-browser localStorage).

## Localization / customization
- Locale strings live in `static/locales/en.json` and `static/locales/it.json`. Add another by copying one, translating, and referencing it in `static/index.html` and `static/history_detail.html`.
- Favicon/logo: `static/watched_icon.webp`.
- Styles: `static/styles.css` (project-specific overrides), `static/tailwind.input.css` (source), `static/tailwind.css` (compiled).

## API surface (served by FastAPI)
- `GET /api/summary`: counts for users/movies/seasons + last refresh timestamp.
- `GET /api/movies`: movies watched by all selected users.
- `GET /api/shows`: seasons watched by all selected users.
- `GET /api/users`: detected Jellyfin users + currently selected IDs.
- `POST /api/selected-users`: `{ "selected_user_ids": ["..."] }` to persist selection.
- `POST /api/refresh`: force refresh the cache now.
- `GET /api/thumb-cache/status`: thumbnail cache stats (files/size/last refresh).
- `POST /api/thumb-cache/refresh`: refresh cache metadata/thumbnails.
- `POST /api/thumb-cache/clear`: clear thumbnail cache and rebuild it from scratch.
- `GET /api/user/{user_id}/history`: full history for a user (movies + episodes).
- `GET /image/{item_id}?tag=...`: proxies a Jellyfin image (used by the UI when `PROXY_IMAGES=true`).
- Static assets at `/static/*` serve the UI.
