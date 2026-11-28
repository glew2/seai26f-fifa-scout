# Requirements: a youth football scout

**Client:** a club scout hunting for young, high-rated players.
**Data:** `data/fifa1000.csv`, a random 1,000 of the 17,737 players in MOOT's
`optimize/behavior_data/all_players.csv` (seed 42; see `scripts/make_data.py`).
**Goals:** `OVR+` (higher overall rating) and `Age-` (younger).

Twenty asks, in the scout's words, each tagged with the skill it demos.

| #  | Scout's ask | Skill |
|---:|-------------|-------|
| 1  | Find me unusually good young players | remember |
| 2  | Group players into types (finishers, playmakers, destroyers...) even though we lost the position labels | remember |
| 3  | Guess a player's overall rating from his stats | guess |
| 4  | Given a new player's stats, tell me what type of player he is | guess |
| 5  | Are our top young prospects really better than the rest, or did we just get lucky? | certify |
| 6  | Do players with more skill moves (fancy dribbling tricks) really have higher ratings? | certify |
| 7  | As new scouting reports come in one at a time, tell me right away if each player is worth a closer look | flow |
| 8  | Tell me as soon as a new scouting report beats everyone on my shortlist | flow |
| 9  | Why are the low-rated players low-rated? | blame |
| 10 | Which weak stat is holding back players who look like they should be elite? | blame |
| 11 | Explain to the manager, in plain terms, why we picked this kid | justify |
| 12 | Give me a simple rule of thumb for spotting a future star | justify |
| 13 | Find the best young players while reading as few full reports as possible | choose |
| 14 | Show me the best trade-offs between how good a player is and how young he is | choose |
| 15 | What's the smallest stat boost that makes this player elite? | fix |
| 16 | Which one stat should this youngster work on to raise his rating the most? | fix |
| 17 | Spot a player whose stats look like a data entry error | spot |
| 18 | Spot a player who doesn't fit any normal type (a rare hybrid) | spot |
| 19 | Does our scouting method beat just picking players at random? | race |
| 20 | Does our scouting method beat the off-the-shelf prediction tools other clubs use? | race |

Status: sent to the lecturer (Nov 24); his reply: "20 looks excessive. 10?" We list all 20 and build 10, one per skill (asks 1, 3, 6, 7, 9, 12, 14, 16, 17, 19). If the lecturer wants all 20 built, the other 10 can be added as steps 11 to 20. See the README.
