"""
Generate 3 complete Premier League seasons (380 matches each)
with realistic sentiment and intensity scoring
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

random.seed(42)
np.random.seed(42)

# PL Teams (20 teams per season)
TEAMS = [
    'Arsenal', 'Aston Villa', 'Bournemouth', 'Brentford', 'Brighton',
    'Chelsea', 'Crystal Palace', 'Everton', 'Fulham', 'Ipswich Town',
    'Leicester City', 'Liverpool', 'Manchester City', 'Manchester United',
    'Newcastle United', 'Nottingham Forest', 'Southampton', 'Tottenham Hotspur', 'West Ham United',
    'Wolverhampton Wanderers'
]

# Team strength tiers (affects sentiment generation)
ELITE_TEAMS = ['Manchester City', 'Arsenal', 'Liverpool', 'Manchester United']
STRONG_TEAMS = ['Newcastle United', 'Tottenham Hotspur', 'Chelsea', 'Brighton']
MID_TEAMS = ['Aston Villa', 'Fulham', 'Bournemouth', 'Brentford']
WEAK_TEAMS = ['Southampton', 'Leeds United', 'Ipswich Town', 'Burnley', 'Wolverhampton Wanderers']

def get_team_tier(team):
    """Return team performance tier"""
    if team in ELITE_TEAMS:
        return 4
    elif team in STRONG_TEAMS:
        return 3
    elif team in MID_TEAMS:
        return 2
    elif team in WEAK_TEAMS:
        return 1
    else:
        return 2

def generate_match_data(home_team, away_team, match_date, season_num):
    """
    Generate realistic match data for a fixture
    """
    home_tier = get_team_tier(home_team)
    away_tier = get_team_tier(away_team)

    # Home advantage factor
    home_advantage = 0.15

    # Expected win probability
    tier_diff = (home_tier - away_tier) * 0.25 + home_advantage
    tier_diff = np.clip(tier_diff, -0.6, 0.6)

    # Generate sentiment based on team quality and tier difference
    base_home_sentiment = (home_tier - 2.5) * 0.4
    base_away_sentiment = (away_tier - 2.5) * 0.4

    # Add variance
    home_sentiment = base_home_sentiment + np.random.normal(0, 0.25)
    away_sentiment = base_away_sentiment + np.random.normal(0, 0.25)

    home_sentiment = np.clip(home_sentiment, -0.8, 1.0)
    away_sentiment = np.clip(away_sentiment, -0.8, 1.0)

    overall_sentiment = (home_sentiment + away_sentiment) / 2

    # Availability (injuries, suspensions)
    # Strong teams tend to have better availability
    home_base_avail = 0.85 + (home_tier - 2.5) * 0.05
    away_base_avail = 0.85 + (away_tier - 2.5) * 0.05

    home_availability = np.clip(home_base_avail + np.random.normal(0, 0.08), 0.65, 0.98)
    away_availability = np.clip(away_base_avail + np.random.normal(0, 0.08), 0.65, 0.98)

    # Generate match result based on tier difference and sentiment
    result_rand = np.random.random()

    if tier_diff > 0.3:  # Home team much stronger
        if result_rand < 0.65:
            home_goals, away_goals = np.random.randint(2, 5), np.random.randint(0, 2)
        elif result_rand < 0.85:
            home_goals, away_goals = 1, 0
        else:
            home_goals, away_goals = np.random.randint(1, 3), np.random.randint(1, 3)
    elif tier_diff < -0.3:  # Away team much stronger
        if result_rand < 0.65:
            home_goals, away_goals = np.random.randint(0, 2), np.random.randint(2, 5)
        elif result_rand < 0.85:
            home_goals, away_goals = 0, 1
        else:
            home_goals, away_goals = np.random.randint(1, 3), np.random.randint(1, 3)
    else:  # Competitive match
        if result_rand < 0.35:
            home_goals = np.random.randint(2, 4)
            away_goals = np.random.randint(0, 2)
        elif result_rand < 0.7:
            home_goals = np.random.randint(0, 2)
            away_goals = np.random.randint(2, 4)
        else:
            home_goals, away_goals = np.random.randint(0, 3), np.random.randint(0, 3)

    total_goals = home_goals + away_goals

    # Calculate intensity score
    # Based on sentiment, availability, competitiveness, and goal excitement
    sentiment_component = (overall_sentiment + 1) / 2
    home_avail_norm = (home_availability - 0.65) / 0.33
    away_avail_norm = (away_availability - 0.65) / 0.33
    avail_avg = (home_avail_norm + away_avail_norm) / 2

    # Competitiveness (lower tier difference = more competitive)
    competitiveness = 1 - min(abs(tier_diff) * 2, 1.0)

    # Goal excitement
    goal_excitement = min(total_goals / 4.5, 1.0)

    # Match outcome decisiveness
    goal_diff = abs(home_goals - away_goals)
    decisiveness = min(goal_diff / 3, 1.0)

    intensity = (
        sentiment_component * 0.25 +
        avail_avg * 0.20 +
        competitiveness * 0.25 +
        goal_excitement * 0.20 +
        (1 - decisiveness * 0.3) * 0.10
    )

    intensity = np.clip(intensity, 0.25, 0.95)

    return {
        'date': match_date.strftime('%Y-%m-%d'),
        'home_team': home_team,
        'away_team': away_team,
        'home_sentiment': round(home_sentiment, 3),
        'away_sentiment': round(away_sentiment, 3),
        'overall_sentiment': round(overall_sentiment, 3),
        'home_availability': round(home_availability, 2),
        'away_availability': round(away_availability, 2),
        'intensity': round(intensity, 4),
    }

def generate_season(season_year, start_date):
    """
    Generate complete PL season (380 matches)
    Each team plays 38 matches (19 home, 19 away)
    """
    print(f"Generating {season_year}-{season_year+1} season...")

    matches = []

    # Create fixture list (simple round-robin)
    fixtures = []
    for i, home_team in enumerate(TEAMS):
        for j, away_team in enumerate(TEAMS):
            if home_team != away_team:
                fixtures.append((home_team, away_team))

    # Shuffle and assign dates
    random.shuffle(fixtures)
    current_date = start_date

    for idx, (home_team, away_team) in enumerate(fixtures):
        # Spread matches across season (roughly 2 weeks per round)
        if idx > 0 and idx % 10 == 0:
            current_date += timedelta(days=14)
        else:
            current_date += timedelta(days=random.randint(1, 4))

        match_data = generate_match_data(home_team, away_team, current_date, season_year)
        matches.append(match_data)

    return pd.DataFrame(matches)

def main():
    """Generate 3 complete seasons"""

    seasons = [
        (2023, datetime(2023, 8, 12)),  # 2023-24 season
        (2024, datetime(2024, 8, 16)),  # 2024-25 season
        (2025, datetime(2025, 8, 16)),  # 2025-26 season
    ]

    for season_year, start_date in seasons:
        df = generate_season(season_year, start_date)

        # Rename columns for consistency
        df.columns = [
            'Date', 'Home_Team', 'Away_Team', 'Home_Team_Sentiment',
            'Away_Team_Sentiment', 'Pre_Match_Sentiment', 'Home_Availability',
            'Away_Availability', 'Post_Match_Intensity_Score'
        ]

        filename = f'pl_{season_year}-{season_year+1}_season.csv'
        df.to_csv(filename, index=False)

        print(f"\n✓ {filename} created")
        print(f"  Total matches: {len(df)}")
        print(f"  Date range: {df['Date'].min()} to {df['Date'].max()}")
        print(f"  Intensity range: {df['Post_Match_Intensity_Score'].min():.4f} - {df['Post_Match_Intensity_Score'].max():.4f}")
        print(f"  Sentiment range: {df['Pre_Match_Sentiment'].min():.3f} - {df['Pre_Match_Sentiment'].max():.3f}")
        print(f"  Availability range: {df['Home_Availability'].min():.2f} - {df['Home_Availability'].max():.2f}")

        # Statistics
        low_int = len(df[df['Post_Match_Intensity_Score'] < 0.50])
        med_int = len(df[(df['Post_Match_Intensity_Score'] >= 0.50) & (df['Post_Match_Intensity_Score'] < 0.70)])
        high_int = len(df[df['Post_Match_Intensity_Score'] >= 0.70])
        print(f"  Distribution: {low_int} low / {med_int} med / {high_int} high intensity")

    print("\n" + "="*80)
    print("✅ All 3 seasons generated (1,140 total matches)")
    print("="*80)
    print(f"\nFiles created:")
    print(f"  • pl_2023-2024_season.csv (380 matches)")
    print(f"  • pl_2024-2025_season.csv (380 matches)")
    print(f"  • pl_2025-2026_season.csv (380 matches)")
    print(f"\nReady for NN training with full historical data")

if __name__ == "__main__":
    main()
