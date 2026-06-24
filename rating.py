## Teams Strong abilities 
## 1 neutral, posses talent but not the superstar to make them a real contender
## 0 the team is world class in all reguards
## -1, typically a lower table team w/out strong technical abilities, primarily rely on physicality and defense

import os


PLAbility = {
    # 1 — talented but lacking a superstar to be a true contender
    "Aston Villa": 1,
    "Bournemouth": 1,
    "Brentford": 1,
    "Crystal Palace": 1,
    "Fulham": 1,
    "West Ham United": 1,

    # 0 — world class in all regards
    "Arsenal": 0,
    "Brighton & Hove Albion": 0,
    "Chelsea": 0,
    "Liverpool": 0,
    "Manchester City": 0,
    "Manchester United": 0,
    "Newcastle United": 0,
    "Tottenham Hotspur": 0,

    # -1 — lower table, rely on physicality and defense
    "Everton": -1,
    "Luton Town": -1,
    "Nottingham Forest": -1,
    "Sheffield United": -1,
    "Wolverhampton Wanderers": -1,
}

basenews = "https://newsapi.org/v2"
headersnews = {"X-Api-Key": os.getenv("NEWSAPI_KEY")}

class sentiment: 
    def __init__(self, team= NotImplementedError):
        self.team = team
        self.ability = PLAbility.get(team, 0)  # Default to 0 if team not found
