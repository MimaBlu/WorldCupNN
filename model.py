import os
import requests
from dotenv import load_dotenv
import json
import pandas as pd
from datetime import date
from rating import sentiment 

## Variables 
ssL = []
potiental_games = []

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

    def matches(self, date = "2024-12-26"):
        r = requests.get(f"{base}/competitions/PL/matches", headers=headers, params={"dateFrom": date, "dateTo": date})
        matches = r.json()["matches"]
        match_data = pd.DataFrame([{
            "home_team": row["homeTeam"]["name"],
            "away_team": row["awayTeam"]["name"],
            "date": row["utcDate"],
            "status": row["status"], 
        } for row in matches])
        return match_data
    
nn = NNBetting()
sent = sentiment() 


if nn.game.empty:
    print("No matches today!")
else:
    for _, row in nn.game.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        home_ss = sentiment(home).gather_articles(home)
        away_ss = sentiment(away).gather_articles(away)
        ssL.append((home, away, home_ss + away_ss))

    for home, away, score in ssL:
        print(f"{home} vs {away}, sentiment: {score}")
        if score > 0:
            potiental_games.append((home, away))

print(f"worthy games are as such and will be passed into the NN --> {potiental_games}")
