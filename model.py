# def availability(self, home, away, match_date="2024-12-26"):

#         fixtures = requests.get(f"{baseapi}/fixtures", headers=headersapi, params={
#             "date": match_date, "league": api_league, "season": api_season
#         }).json()["response"]

#         for f in fixtures:
#             print(f["teams"]["home"]["name"], "vs", f["teams"]["away"]["name"])

#         fixture_id = None
#         for f in fixtures:
#             if f["teams"]["home"]["name"] == home and f["teams"]["away"]["name"] == away:
#                 fixture_id = f["fixture"]["id"]
#                 print(f"fixtures as such {fixture_id}")
#                 break

#         if not fixture_id:
#             return None, 0.0, 0.0

#         # step 2 — injuries
#         injured = requests.get(f"{baseapi}/injuries", headers=headersapi, params={"fixture": fixture_id}).json()["response"]

#         home_missing, away_missing = 0, 0
#         for p in injured:
#             if p["team"]["name"] == home:
#                 home_missing += 1
#             else:
#                 away_missing += 1

#         # more missing players = worse availability, tanh keeps it -1 to 1
#         home_avail = float(np.tanh(-home_missing / 3))
#         away_avail = float(np.tanh(-away_missing / 3))

#         return fixture_id, home_avail, away_avail

import os
import requests
from dotenv import load_dotenv
import json
import pandas as pd
from datetime import date
from rating import sentiment 
import numpy as np
from pmath import MathNN

## Variables 
ssL = []
potiental_games = []
LR = 0.01

load_dotenv()
token = os.getenv("footballdata")

base    = "https://api.football-data.org/v4"
headers = {"X-Auth-Token": token}

baseapi = "https://v3.football.api-sports.io"
headersapi = {"x-apisports-key": os.getenv("footballapi")}


##  to switch comp 
comp          = "WC"    # "PL" for Premier League
season_games  = 7       # 38 for PL, 7 for WC
api_league    = 1       # 39 for PL, 1 for WC (API-Football)
api_season    = 2026   # year of testing





class NNBetting:
    def __init__(self, team=None):
        #self.team = self.pull_info(team)
        self.game = self.matches()
        self.PLdata = self.pull_league_data()
        self.LR = 0.01

    def pull_league_data(self):
        r = requests.get(f"{base}/competitions/{comp}/standings", headers=headers)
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

    def availability(self, home, away):
        match = self.game[(self.game["home_team"] == home) & (self.game["away_team"] == away)]
        if match.empty:
            print(f"No fixture found for {home} vs {away}")
            return None, 0.0, 0.0

        fixture_id = int(match.iloc[0]["fixture_id"])
        return fixture_id, 0.0, 0.0

    def save_match(self, fixture_id, home, away, match_date, home_ss, away_ss,
                   home_avail, away_avail, home_stakes, away_stakes, nn1_output):
        csv_path = "WeightNData.csv"
        row = pd.DataFrame([{
            "fixture_id":   fixture_id,
            "date":         match_date,
            "home":         home,
            "away":         away,
            "home_ss":      home_ss,
            "away_ss":      away_ss,
            "home_avail":   home_avail,
            "away_avail":   away_avail,
            "home_stakes":  home_stakes,
            "away_stakes":  away_stakes,
            "nn1_output":   nn1_output,
            "home_lineup":  "",
            "away_lineup":  "",
            "nn2_output":   "",
            "actual_result":"",
        }])
        write_header = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
        row.to_csv(csv_path, mode="a", header=write_header, index=False)  



    def stakes(self, team, date=date.today().isoformat()):
        from datetime import datetime, timedelta
        match = self.PLdata[self.PLdata["team"] == team]
        if match.empty:
            print("printing neutral values")
            return {"gap_above": 0.0, "gap_below": 0.0, "games_left": 0.0, "double_gameweek": -1}
        row    = match.iloc[0]
        pos    = row["position"]
        points = row["points"]
        played = row["played"]

        gap_above  = int(self.PLdata.iloc[pos - 2]["points"] - points) if pos > 1 else 0
        gap_below  = int(points - self.PLdata.iloc[pos]["points"]) if pos < 20 else 99
        games_left = season_games - played

        gap_above  = float(np.tanh(-gap_above / 5))   # small gap = hungry to climb → near 1
        gap_below  = float(np.tanh(-gap_below / 5))   # small gap = scared of dropping → near 1
        games_left = round(1 / games_left, 4) if games_left > 0 else 1.0

        # check if team has another match this week
        team_id    = row["id"]
        week_start = datetime.strptime(date, "%Y-%m-%d")
        week_end   = week_start + timedelta(days=6)
        r = requests.get(f"{base}/teams/{team_id}/matches", headers=headers, params={
            "dateFrom": week_start.date(),
            "dateTo":   week_end.date(),
            "status":   "SCHEDULED"
        })
        week_matches   = r.json().get("matches", [])
        double_gameweek = len(week_matches) > 1
        if double_gameweek == True:
            double_gameweek = 1
        else: 
            double_gameweek = -1
            
        return {
            "gap_above":       gap_above,
            "gap_below":       gap_below,
            "games_left":      int(games_left),
            "double_gameweek": double_gameweek,
        }

    def matches(self, date=date.today().isoformat()):
        r = requests.get(f"{base}/competitions/{comp}/matches", headers=headers, params={"dateFrom": date, "dateTo": date})
        print(r.json())
        matches = r.json().get("matches", [])
        match_data = pd.DataFrame([{
            "fixture_id": row["id"],
            "home_team": row["homeTeam"]["name"],
            "away_team": row["awayTeam"]["name"],
            "date": row["utcDate"],
            "status": row["status"],
        } for row in matches if row["status"] != "FINISHED"])
        return match_data

    def backtest(self, csv):
        df = pd.read_csv(csv)
        q = len(df)
        print(f"{q} matches loaded")
        for epoch in range(10): 
            Mloss = []
            for row in df.itertuples():
                x = np.array([
                    row.Home_Team_Sentiment,
                    row.Away_Team_Sentiment,
                    row.Pre_Match_Sentiment,
                    row.Home_Availability,
                    row.Away_Availability,
                ])
                y_true = row.Post_Match_Intensity_Score
                pred, layer1, wO, wH, BefReluLayer1 = mnn.layer_calculate(x, len(x), 3)
                mnn.backpropagation(wO, wH, pred, y_true, layer1, BefReluLayer1, x) 
                loss = mnn.loss_function(pred, y_true)
                Mloss.append(loss)
            print(f"time went {epoch}: mean of change{np.mean(Mloss):.5f}")

    def Gather_Info(self, home, away):
        
        return xG, xGA, BTTS, eat, sd, goal_tendencies, splitGA



nn =  NNBetting()
sent= sentiment()
mnn = MathNN()
con = input(f"would you like to test today real results? y/n").lower()
if con == "n":
    csv = input(f"which csv file would you like to test?")
    nn.backtest(csv) # csv is in order of Home_Team_Sentiment,Away_Team_Sentiment,Pre_Match_Sentiment,Home_Availability,Away_Availability,Post_Match_Intensity_Score

elif con == "y":
    if nn.game.empty:
        print("No matches today!")
    else: ## gather the data of new and media sentiment around each of the matches
        for _, row in nn.game.iterrows():
            home = row["home_team"]
            away = row["away_team"]
            all_around_ss = sentiment(home, away).gather_articles(home, away)
            home_ss = sentiment(home).gather_articles(home)
            away_ss = sentiment(away).gather_articles(away)
            ssL.append((home, away, home_ss, away_ss, all_around_ss))
            break

        for home, away, home_ss, away_ss, match_ss in ssL: 
            score = home_ss + away_ss
            print(f"{home} vs {away}, sentiment: {score}")
            if score >= 0:
                potiental_games.append((home, home_ss, away, away_ss, match_ss)) 

    print(f"worthy games are as such and will be passed into the NN --> {potiental_games}")

    for home, home_ss, away, away_ss, match_ss in potiental_games: 
        fixture_id, home_avail, away_avail = nn.availability(home, away)
        if fixture_id is None:
            print(f"No fixture found for {home} vs {away}")
            continue
        print("002")
        parseteamL_matrix = np.array([
            np.tanh(home_ss / 10),
            np.tanh(away_ss / 10),
            np.tanh(match_ss / 10),
            home_avail,
            away_avail
            ])
        input_nodes = len(parseteamL_matrix)
        hidden_nodes = 3
        print(f"{home} vs {away} matrix: {parseteamL_matrix}")
        nn1_output, layer1, wO, w, brl = (mnn.layer_calculate(parseteamL_matrix, input_nodes, hidden_nodes))
        print(f"nn1 output is as such {nn1_output}")
        if 1 >= nn1_output >= 0:
            Pl_df = nn.pull_league_data()
            xG, xGA, BTTS, eat, sd, goal_tendencies, splitGA = nn.Gather_Info(home, away) ## 7 outputs 


        else:
            print(f"nn1 output error! --> {nn1_output}")


###         NN 2 Ideas for info 

# Rolling 5-Game xG and xGA
# - Expected Goals (xG) Created:
# - xGA
# - BTTS
# - efficient attacking team (high 5-game xG) faces a 
#   struggling defense (high 5-game xGA)
# - League-Wide Goal Tendencies
# - Split Goal Averages
# - 