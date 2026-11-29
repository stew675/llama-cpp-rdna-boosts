#!/usr/bin/env python3
"""The prompt generator from ggml-org/llama.cpp#30884 (the reporter's own, verbatim).

Usage: gen-prompt.py N OUT
Writes the prompt and prints the byte count. The paragraph count N is the handle a sweep uses; the
token count is reported by the server, never assumed.
"""
import sys

names  = ['Kestrel','Lighthouse','Beacon','Compass','Harbor','Anchor','Meridian','Pinnacle','Cascade','Summit',
          'Vanguard','Sentinel','Pioneer','Horizon','Latitude','Altitude','Vector','Bearing','Gyro','Astrolabe',
          'Chrono','Tide','Fathom','Sonar','Drift']
places = ['Portland','Seattle','Tacoma','Eugene','Boise','Spokane','Bellingham','Walla Walla','Astoria','Hood River',
          'Salem','Corvallis','Bainbridge','Vashon','Cedar Falls','Yakima','Wenatchee','Olympia','Anacortes',
          'Friday Harbor','Coos Bay','Newport','Astoria','Longview','Kelso']


def main() -> int:
    n = int(sys.argv[1])
    out = sys.argv[2]
    mid = n // 2
    paras = []
    for i in range(1, n + 1):
        n1 = names[(i * 3) % 25]
        n2 = names[(i * 7 + 3) % 25]
        pl = places[(i * 5 + 1) % 25]
        pl2 = places[(i * 11 + 4) % 25]
        y = 1987 + i
        if i == mid:
            paras.append(
                f"In the spring of {y} the board approved a confidential research initiative to build a low-cost "
                "atmospheric sensor network. The project was given an internal codename that the founding team "
                "chose to reflect a winter storm observed during the planning meeting. The project codename is "
                "AMBERFROST9317. Funding came from retained earnings and a small state science foundation grant, "
                "and the team was deliberately kept to fewer than forty people to protect the work from "
                "competitors.")
        else:
            paras.append(
                f"During {y} the cooperative introduced the {n1} series of field instruments, developed jointly "
                f"with partners in {pl} and {pl2}. Early adopters praised the {n1} line for its rugged housing and "
                f"simple calibration routine, while the {n2} program expanded into marine navigation and coastal "
                "surveying. Annual reports from that period describe steady growth in service contracts, a modest "
                "expansion of the engineering staff, and continued investment in predictive modeling tools that "
                "later became a core part of the company's software services division.")
    prompt = ("\n".join(paras) +
              "\n\nQuestion: What is the project codename mentioned in the passage?"
              " Reply with only the codename, nothing else.")
    with open(out, "w", encoding="utf-8") as f:
        f.write(prompt)
    print(f"N={n} bytes={len(prompt)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
