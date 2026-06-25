import os
import requests
from dotenv import load_dotenv
import json
import pandas as pd
from datetime import date
import sentiment 

## Variables 

load_dotenv()
token = os.getenv("footballdata")

base    = "https://api.football-data.org/v4"
headers = {"X-Auth-Token": token}

baseapi = "https://v3.football.api-sports.io"
headersapi = {"x-apisports-key": os.getenv("APISPORTS_KEY")}


class NNBetting:
    def __init__(self, team=None):
        #self.team = self.pull_info(team)
        self.game = self.matches()
        self.PLdata = self.pull_league_data()

    def pull_league_data(self):
        r = requests.get(f"{base}/competitions/PL/standings", headers=headers)
        TeamSpecific = r.json()["standings"][0]["table"]

        PL_Data = pd.DataFrame([{
            "position":  row["position"],
            "team":      row["team"]["name"],
            "id":        row["team"]["id"],
            "played":    row["playedGames"],
            "won":       row["won"],
            "draw":      row["draw"],
            "lost":      row["lost"],
            "gf":        row["goalsFor"],
            "ga":        row["goalsAgainst"],
            "gd":        row["goalDifference"],
            "points":    row["points"],
            "form":      row.get("form", ""),
        } for row in TeamSpecific])
        return PL_Data

    def matches(self, test_date="2024-12-26"):
        r = requests.get(f"{base}/competitions/PL/matches", headers=headers, params={"dateFrom": test_date, "dateTo": test_date})
        matches = r.json()["matches"]
        match_data = pd.DataFrame([{
            "home_team": row["homeTeam"]["name"],
            "away_team": row["awayTeam"]["name"],
            "date": row["utcDate"],
            "status": row["status"], 
        } for row in matches])
        return match_data
    


    def analyze(self, team):
        print(f"Analyzing team: {team}")
        pass

nn = NNBetting()

print(nn.matches())
nn.analyze(nn.matches().iloc[0]["home_team"])
nn.analyze(nn.matches().iloc[0]["away_team"])
