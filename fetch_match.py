"""
Fetches an osu! multiplayer match through the official API v2 and saves every event to JSON.

The token is an OAuth access token with the "public" scope (a client-credentials token is enough).
It is read from the OSU_TOKEN environment variable, or from the file given with --token-file,
so that it never appears on the command line.

    python fetch_match.py 122261868 data/owc2026_usa_aus_match.json --token-file <path>
"""
import argparse
import json
import os
import time
import urllib.parse
from datetime import datetime
import urllib.request

API = "https://osu.ppy.sh/api/v2"


def get(path: str, token: str, params: dict | None = None) -> dict:
    url = f"{API}{path}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
    request = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "x-api-version": "20240529",
        "User-Agent": "caster-yap-cost",
    })
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def fetch_match(match_id: int, token: str) -> dict:
    """:return: the first page's match info and users, with "events" holding every event in id order"""
    first = get(f"/matches/{match_id}", token, {"limit": 100})
    events = {e["id"]: e for e in first["events"]}
    users = {u["id"]: u for u in first.get("users", [])}
    # the first page holds the latest events; walk back to the first event
    while min(events) > first["first_event_id"]:
        page = get(f"/matches/{match_id}", token, {"before": min(events), "limit": 100})
        if not page["events"]:
            break
        events.update((e["id"], e) for e in page["events"])
        users.update((u["id"], u) for u in page.get("users", []))
        time.sleep(1)  # stay well within the API rate limit
    first["events"] = [events[i] for i in sorted(events)]
    first["users"] = list(users.values())
    return first


def load_maps(match_file: str, vod_start: str, delay: float = 0.) -> list[tuple[float, float, str]]:
    """
    Turns a match saved by this script into map intervals to draw on a VOD's timeline.
    :param vod_start: when the VOD's first frame was recorded, ISO 8601 UTC
                      (a Twitch playlist's first #EXT-X-PROGRAM-DATE-TIME)
    :param delay: seconds the stream shows the game behind the API times (the tournament client's
                  spectator delay); added to every map's start and end
    :return: (start s into the VOD, end s into the VOD, "map n") for each map played (aborted ones left out)
    """
    with open(match_file, encoding="utf-8") as f:
        match = json.load(f)
    t0 = datetime.fromisoformat(vod_start.replace("Z", "+00:00"))

    def offset(time: str) -> float:
        return (datetime.fromisoformat(time.replace("Z", "+00:00")) - t0).total_seconds() + delay

    games = [e["game"] for e in match["events"] if e.get("game") and e["game"].get("end_time") and e["game"]["scores"]]
    return [(offset(g["start_time"]), offset(g["end_time"]), f"map {n}") for n, g in enumerate(games, 1)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("match_id", type=int)
    parser.add_argument("output", help="JSON file to write")
    parser.add_argument("--token-file", help="file holding the access token (default: OSU_TOKEN env var)")
    args = parser.parse_args()

    if args.token_file:
        with open(args.token_file, encoding="utf-8-sig") as f:
            token = f.read().strip()
    else:
        token = os.environ["OSU_TOKEN"]

    match = fetch_match(args.match_id, token)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(match, f, indent=1, ensure_ascii=False)
    games = [e["game"] for e in match["events"] if e.get("game")]
    print(f"{match['match']['name']}: {len(match['events'])} events, {len(games)} games -> {args.output}")
    for g in games:
        bm = g.get("beatmap") or {}
        title = (bm.get("beatmapset") or {}).get("title", "?")
        print(f"  {g['start_time']} -> {g.get('end_time')}  {title} [{bm.get('version', '?')}]")
