## Teams Strong abilities 
## 1 neutral, posses talent but not the superstar to make them a real contender
## 0 the team is world class in all reguards
## -1, typically a lower table team w/out strong technical abilities, primarily rely on physicality and defense

import os
import requests
from dotenv import load_dotenv
load_dotenv()
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer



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
headersnews = {"x-api-key": os.getenv("news")}

class sentiment: 
    def __init__(self, team = None, team2 = None):
        self.team = team
        self.team2 = team2
        self.ability = PLAbility.get(team, 0)  # Default to 0 if team not found

    def gather_articles(self, team, team2=None):
        import requests
        from datetime import datetime, timedelta
        ss = 0
        today    = datetime.now()
        week_ago = today - timedelta(days=7)
        q = f"{self.team} football OR {self.team} team performance OR {self.team} match analysis"
        if self.team2:
            q += f" OR {self.team} vs {self.team2}"
        url = f"{basenews}/everything?q={q}&from={week_ago.date()}&to={today.date()}&sortBy=popularity&language=en"
        r = requests.get(f"{url}", headers=headersnews)
        articles = r.json().get("articles", [])
        for article in articles:
            if not article.get("description"):
                continue
            score = self.analyze_sentiment(article["description"])
            ss += score["compound"]
        return ss

    def analyze_sentiment(self, text):
        analyzer = SentimentIntensityAnalyzer()
        sentscore = analyzer.polarity_scores(text)
        print(sentscore)
        return sentscore 

sent = sentiment()
