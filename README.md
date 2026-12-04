# Undervisited Radar

Entry for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty.
`python3 main.py` reads `/input/*.in` snapshots and writes `/output/*.out` rankings.

It reads the week's kind from the platform-wide drift of established games
(a strongly negative drift means nothing breaks out, so it answers `[]`),
projects each small game's next 30 days from a robust (Theil-Sen) trend whose
growth lasts longer for sticky games (favorites share, session length),
discounts one-day spikes, scores fresh launches separately, and picks the list
length that clears the most score bars in a seeded simulation of the week.
Parameters were fitted on the 12 public practice weeks (32/36 bar-passes
leave-one-week-out). MIT licensed.
