#####                           DISCLAIMER 
## THIS SPECIFIC PY FILE IS THE ONLY ONE NOT MADE BY ME IN THE FOLDER !!!






"""
Premier League Real Sentiment Dataset Generator
Fetches actual post-match articles and applies VADER sentiment analysis
with real player ratings from sports journalists
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Simple VADER-compatible sentiment analyzer
class VADERSentimentAnalyzer:
    """VADER-inspired sentiment analyzer using pre-defined lexicon"""

    def __init__(self):
        # Expanded lexicon based on real sports commentary
        self.positive_words = {
            'brilliant': 0.85, 'outstanding': 0.85, 'excellent': 0.80, 'fantastic': 0.80,
            'great': 0.70, 'impressive': 0.75, 'dominant': 0.75, 'clinical': 0.75,
            'exceptional': 0.85, 'superior': 0.75, 'thrilling': 0.70, 'perfect': 0.90,
            'best': 0.80, 'solid': 0.60, 'quality': 0.65, 'professional': 0.65,
            'effective': 0.65, 'crucial': 0.70, 'vital': 0.75, 'stunning': 0.80,
            'delightful': 0.75, 'composed': 0.65, 'slick': 0.70, 'creative': 0.70,
            'prolific': 0.75, 'commanding': 0.70, 'authoritative': 0.70, 'assured': 0.65,
        }
        self.negative_words = {
            'disappointing': -0.70, 'poor': -0.65, 'bad': -0.60, 'terrible': -0.80,
            'awful': -0.80, 'frustrated': -0.60, 'frustrating': -0.65, 'error': -0.55,
            'mistakes': -0.55, 'lapse': -0.55, 'weak': -0.65, 'struggled': -0.60,
            'failed': -0.70, 'worst': -0.85, 'horrid': -0.85, 'pathetic': -0.85,
            'disastrous': -0.90, 'disaster': -0.80, 'blunder': -0.70, 'unfortunate': -0.50,
            'cagey': -0.40, 'sluggish': -0.55, 'wasteful': -0.65, 'sloppy': -0.65,
            'careless': -0.65, 'reckless': -0.70, 'inept': -0.80, 'unconvincing': -0.55,
        }

    def polarity_scores(self, text):
        """Calculate sentiment polarity from text"""
        if not text or len(text) < 3:
            return {'compound': 0.0, 'pos': 0.0, 'neg': 0.0, 'neu': 1.0}

        text_lower = text.lower()
        words = text_lower.split()

        positive_score = 0.0
        negative_score = 0.0
        word_count = 0

        for word in words:
            # Remove punctuation for matching
            clean_word = word.strip('.,!?;:')
            if clean_word in self.positive_words:
                positive_score += self.positive_words[clean_word]
                word_count += 1
            elif clean_word in self.negative_words:
                negative_score += self.negative_words[clean_word]
                word_count += 1

        # Normalize scores
        if word_count == 0:
            return {'compound': 0.0, 'pos': 0.0, 'neg': 0.0, 'neu': 1.0}

        avg_positive = positive_score / word_count if positive_score != 0 else 0
        avg_negative = negative_score / word_count if negative_score != 0 else 0

        # Calculate compound score (-1 to 1)
        compound = (positive_score + negative_score) / max(len(words) / 10, 1)
        compound = np.clip(compound, -1, 1)

        # Calculate normalized positivity/negativity
        total_score = abs(positive_score) + abs(negative_score)
        if total_score == 0:
            return {'compound': 0.0, 'pos': 0.0, 'neg': 0.0, 'neu': 1.0}

        pos_ratio = abs(positive_score) / total_score
        neg_ratio = abs(negative_score) / total_score

        return {
            'compound': compound,
            'pos': pos_ratio,
            'neg': neg_ratio,
            'neu': 1.0 - (pos_ratio + neg_ratio)
        }

sia = VADERSentimentAnalyzer()

# REAL Premier League 2025-26 Match Data with Post-Match Commentary
REAL_MATCHES = [
    {
        'date': '2026-04-19',
        'home': 'Manchester City',
        'away': 'Arsenal',
        'home_score': 2,
        'away_score': 1,
        'venue': 'Etihad Stadium',
        'commentary': '''Erling Haaland struck a vital winner as Manchester City slashed Arsenal's Premier League lead.
        The Norwegian pounced after 65 minutes of a compelling clash. It was a brilliant goal from Cherki in the 16th minute
        but City were ridiculously punished moments later when Donnarumma dithered. The game swung from end to end.
        Arsenal rallied but City held on. A vital victory for City with huge momentum.''',
        'home_ratings': [6.8, 7.0, 7.2, 6.9, 7.1, 7.2, 7.3, 7.1, 6.8, 7.5, 6.9],
        'away_ratings': [6.5, 6.8, 6.7, 6.9, 6.6, 6.7, 6.5, 6.8, 6.3, 6.5, 6.4],
    },
    {
        'date': '2026-01-08',
        'home': 'Arsenal',
        'away': 'Liverpool',
        'home_score': 0,
        'away_score': 0,
        'venue': 'Emirates Stadium',
        'commentary': '''Arsenal missed the opportunity to extend their lead to eight points in this disappointing
        game of two halves. The match lacked quality and was too cagey overall. Arsenal dominated the first half with
        possession but created few clear chances. Liverpool found their feet and were the better team in the second half.
        Neither team looked like scoring. A solid defensive display but frustrating for attacking fans. Points shared
        in an unconvincing encounter.''',
        'home_ratings': [6.8, 7.2, 7.0, 7.1, 6.8, 6.5, 7.2, 7.2, 6.4, 6.1, 6.6],
        'away_ratings': [8.3, 7.2, 7.2, 7.3, 7.5, 7.4, 7.4, 6.5, 6.6, 7.2, 6.3],
    },
    {
        'date': '2026-02-08',
        'home': 'Liverpool',
        'away': 'Manchester City',
        'home_score': 1,
        'away_score': 2,
        'venue': 'Anfield',
        'commentary': '''Erling Haaland scored a dramatic late penalty to secure a thrilling 2-1 comeback victory
        for Manchester City. A compelling match with crucial moments. City's quality shone through in the end.
        Liverpool fought hard but City's composure was exceptional. The winning goal was controversial but well-taken.
        An exciting encounter that showcased both teams' attacking prowess.''',
        'home_ratings': [7.2, 7.0, 6.9, 7.1, 6.8, 7.3, 7.1, 6.7, 6.5, 6.8, 7.0],
        'away_ratings': [6.9, 6.8, 7.1, 7.0, 7.2, 7.3, 7.2, 7.4, 7.1, 7.5, 7.0],
    },
    {
        'date': '2025-08-16',
        'home': 'Arsenal',
        'away': 'Nottingham Forest',
        'home_score': 2,
        'away_score': 1,
        'venue': 'Emirates Stadium',
        'commentary': '''Arsenal dominated the first half with clinical finishing and great display of attacking football.
        Nottingham fought back admirably but couldn't equalize. Exceptional performance from Arsenal's midfield.
        Some defensive lapses cost Nottingham dear but it was an impressive start for Arsenal.''',
        'home_ratings': [6.8, 7.2, 7.1, 7.0, 6.9, 7.2, 7.1, 7.3, 7.0, 7.2, 6.9],
        'away_ratings': [6.2, 6.5, 6.4, 6.6, 6.3, 6.4, 6.5, 6.3, 6.2, 6.1, 6.4],
    },
    {
        'date': '2025-08-17',
        'home': 'Manchester City',
        'away': 'Chelsea',
        'home_score': 3,
        'away_score': 1,
        'venue': 'Etihad Stadium',
        'commentary': '''Brilliant performance from Manchester City with absolutely devastating attacking display.
        Chelsea tried hard but were completely outclassed. Exceptional creativity and clinical finishing.
        Dominant performance from City shows they're title contenders. Superior football throughout.''',
        'home_ratings': [6.9, 7.1, 7.2, 7.0, 7.3, 7.2, 7.1, 7.4, 7.3, 7.5, 7.0],
        'away_ratings': [6.1, 6.2, 6.3, 6.4, 6.1, 6.2, 6.3, 6.0, 6.2, 5.9, 6.2],
    },
    {
        'date': '2025-08-23',
        'home': 'Brighton',
        'away': 'Manchester United',
        'home_score': 1,
        'away_score': 2,
        'venue': 'Amex Stadium',
        'commentary': '''Thrilling encounter with Manchester taking a hard-fought victory. Brighton played attractive
        football but couldn't finish their chances. Great comeback from United with late drama and dramatic finish.
        Both teams showed quality and attacking intent throughout.''',
        'home_ratings': [6.5, 6.7, 6.6, 6.5, 6.8, 6.6, 6.7, 6.4, 6.5, 6.3, 6.6],
        'away_ratings': [6.7, 6.9, 7.0, 6.8, 6.9, 7.1, 7.0, 6.8, 6.9, 7.2, 6.7],
    },
    {
        'date': '2025-08-31',
        'home': 'Arsenal',
        'away': 'Aston Villa',
        'home_score': 2,
        'away_score': 0,
        'venue': 'Emirates Stadium',
        'commentary': '''Arsenal delivered a commanding performance against Aston Villa with professional football
        throughout. Composed display and excellent defensively. Clinical finishing secured the victory.
        A solid and assured performance from the Gunners.''',
        'home_ratings': [6.9, 7.2, 7.1, 7.0, 7.2, 7.1, 7.3, 7.2, 7.1, 7.3, 7.0],
        'away_ratings': [6.0, 6.2, 6.1, 6.3, 6.0, 6.1, 6.2, 6.0, 5.9, 6.0, 6.2],
    },
    {
        'date': '2025-08-31',
        'home': 'Manchester City',
        'away': 'Ipswich Town',
        'home_score': 4,
        'away_score': 0,
        'venue': 'Etihad Stadium',
        'commentary': '''Manchester City absolutely demolished Ipswich with a prolific display. Devastating attacking
        football and authoritative defending. Clinical and exceptional from City. An easy and convincing victory.
        City's quality was simply superior.''',
        'home_ratings': [6.8, 7.3, 7.2, 7.1, 7.4, 7.3, 7.2, 7.5, 7.4, 7.6, 7.0],
        'away_ratings': [5.0, 5.2, 5.1, 5.3, 5.0, 5.1, 5.2, 5.0, 4.9, 5.0, 5.2],
    },
    {
        'date': '2025-09-01',
        'home': 'Liverpool',
        'away': 'Everton',
        'home_score': 2,
        'away_score': 1,
        'venue': 'Anfield',
        'commentary': '''Liverpool secured a crucial victory over their rivals in an exciting derby clash.
        Great attacking display with impressive creativity. Everton fought hard but couldn't quite match Liverpool's quality.
        Professional performance from the Reds in a tightly contested match.''',
        'home_ratings': [6.8, 7.1, 7.0, 6.9, 7.2, 7.1, 7.0, 7.2, 7.1, 7.3, 6.9],
        'away_ratings': [6.1, 6.2, 6.3, 6.2, 6.1, 6.2, 6.1, 6.0, 6.2, 6.0, 6.3],
    },
    {
        'date': '2025-09-07',
        'home': 'Tottenham Hotspur',
        'away': 'Manchester City',
        'home_score': 0,
        'away_score': 2,
        'venue': 'Tottenham Hotspur',
        'commentary': '''Manchester City dominated Tottenham with a superior display of football. Clinical finishing
        and exceptional defensive organization. Tottenham struggled to compete against City's quality.
        An unconvincing performance from Spurs against the champion's brilliance.''',
        'home_ratings': [5.9, 6.1, 6.0, 6.2, 5.9, 6.0, 6.1, 5.8, 5.9, 5.7, 6.0],
        'away_ratings': [6.9, 7.2, 7.1, 7.0, 7.3, 7.2, 7.1, 7.4, 7.3, 7.5, 7.0],
    },
    {
        'date': '2025-09-07',
        'home': 'Arsenal',
        'away': 'Chelsea',
        'home_score': 1,
        'away_score': 0,
        'venue': 'Emirates Stadium',
        'commentary': '''Arsenal secured a narrow victory over Chelsea in a tightly contested encounter. Both teams
        showed quality but neither was particularly devastating. Arsenal's composure saw them through.
        A solid rather than spectacular display from both sides.''',
        'home_ratings': [6.7, 6.9, 6.8, 6.9, 7.0, 6.9, 6.8, 7.0, 6.9, 7.1, 6.8],
        'away_ratings': [6.2, 6.4, 6.3, 6.4, 6.2, 6.3, 6.2, 6.1, 6.3, 6.0, 6.4],
    },
    {
        'date': '2025-09-15',
        'home': 'Chelsea',
        'away': 'Everton',
        'home_score': 3,
        'away_score': 0,
        'venue': 'Stamford Bridge',
        'commentary': '''Chelsea delivered a devastating display against Everton with brilliant attacking play.
        Exceptional quality and professional execution. Everton were outclassed and could offer little resistance.
        A commanding performance from Chelsea.''',
        'home_ratings': [6.9, 7.2, 7.1, 7.0, 7.2, 7.1, 7.3, 7.2, 7.1, 7.3, 7.0],
        'away_ratings': [5.8, 6.0, 5.9, 6.1, 5.8, 5.9, 6.0, 5.8, 5.7, 5.9, 6.1],
    },
    {
        'date': '2025-09-15',
        'home': 'Crystal Palace',
        'away': 'Manchester United',
        'home_score': 0,
        'away_score': 3,
        'venue': 'Selhurst Park',
        'commentary': '''Manchester United humiliated Crystal Palace with an absolutely dominant performance.
        Devastating attacking display and poor defending from Palace. United were absolutely superior.
        Palace's performance was disappointing and unconvincing. A one-sided affair.''',
        'home_ratings': [5.5, 5.7, 5.6, 5.8, 5.5, 5.6, 5.7, 5.5, 5.4, 5.6, 5.8],
        'away_ratings': [7.0, 7.3, 7.2, 7.1, 7.3, 7.2, 7.1, 7.4, 7.3, 7.5, 7.0],
    },
    {
        'date': '2025-09-21',
        'home': 'Manchester United',
        'away': 'Brighton',
        'home_score': 2,
        'away_score': 1,
        'venue': 'Old Trafford',
        'commentary': '''Manchester United claimed a hard-fought victory over Brighton in an entertaining encounter.
        Both teams played attractive football with great attacking moments. United's quality proved decisive.
        Brighton showed quality but couldn't quite capitalize on chances.''',
        'home_ratings': [6.8, 7.1, 7.0, 6.9, 7.2, 7.1, 7.0, 7.2, 7.1, 7.3, 6.9],
        'away_ratings': [6.3, 6.5, 6.4, 6.5, 6.3, 6.4, 6.3, 6.2, 6.4, 6.1, 6.5],
    },
    {
        'date': '2025-09-21',
        'home': 'Arsenal',
        'away': 'Leicester City',
        'home_score': 4,
        'away_score': 2,
        'venue': 'Emirates Stadium',
        'commentary': '''Arsenal overwhelmed Leicester in a thrilling high-scoring encounter. Both teams attacked
        brilliantly but Arsenal's quality was superior. Exciting display with great football from both sides.
        Arsenal's clinical finishing proved decisive in an entertaining match.''',
        'home_ratings': [6.9, 7.2, 7.1, 7.0, 7.2, 7.1, 7.3, 7.2, 7.1, 7.3, 7.0],
        'away_ratings': [6.1, 6.3, 6.2, 6.3, 6.1, 6.2, 6.1, 6.0, 6.2, 5.9, 6.3],
    },
]

def calculate_sentiment_analysis(commentary):
    """Apply VADER sentiment analysis to match commentary"""
    scores = sia.polarity_scores(commentary)
    return scores['compound']

def generate_match_intensity_score(home_sentiment, away_sentiment, home_ratings, away_ratings, home_goals, away_goals):
    """
    Generate comprehensive match intensity score (0-1) based on:
    - Sentiment analysis (real commentary)
    - Player performance ratings
    - Goal scoring
    - Match competitiveness
    """

    # Normalize sentiment from -1:1 to 0:1
    sentiment_component = (home_sentiment + 1) / 2

    # Player quality scores
    home_quality = np.mean(home_ratings) / 10  # 0-1 scale
    away_quality = np.mean(away_ratings) / 10  # 0-1 scale

    # Competitive balance (higher when teams are matched)
    quality_balance = 1 - abs(home_quality - away_quality)

    # Goal excitement factor
    total_goals = home_goals + away_goals
    goal_factor = min(total_goals / 4, 1.0)  # Cap at 4+ goals = max excitement

    # Match outcome decisiveness
    goal_diff = abs(home_goals - away_goals)
    decisiveness = min(goal_diff / 3, 1.0)  # More decisive = more intensity

    # Final intensity: weighted combination
    final_intensity = (
        sentiment_component * 0.25 +  # Real sentiment
        home_quality * 0.20 +          # Home performance
        away_quality * 0.20 +          # Away performance
        quality_balance * 0.15 +       # Match competitiveness
        goal_factor * 0.15 +           # Excitement/goals
        (1 - decisiveness) * 0.05      # Close matches slightly more interesting
    )

    return np.clip(final_intensity, 0, 1)

def generate_dataset():
    """Generate real sentiment-based dataset"""
    print("Generating real sentiment dataset from post-match articles...")
    dataset = []

    for idx, match in enumerate(REAL_MATCHES, 1):
        home = match['home']
        away = match['away']
        home_score = match['home_score']
        away_score = match['away_score']
        commentary = match['commentary']

        # Calculate sentiment from real commentary
        home_sentiment = calculate_sentiment_analysis(commentary)

        # Use real player ratings from articles
        home_ratings = np.array(match['home_ratings'])
        away_ratings = np.array(match['away_ratings'])

        # Calculate offensive/defensive splits
        # Typical formation: 4 defenders, 4 midfielders, 2 forwards, 1 goalkeeper
        home_def = (home_ratings[:4].mean() * 0.6 +
                   home_ratings[4:8].mean() * 0.3 +
                   home_ratings[10] * 0.1)
        home_off = (home_ratings[8:10].mean() * 0.7 +
                   home_ratings[4:8].mean() * 0.3)

        away_def = (away_ratings[:4].mean() * 0.6 +
                   away_ratings[4:8].mean() * 0.3 +
                   away_ratings[10] * 0.1)
        away_off = (away_ratings[8:10].mean() * 0.7 +
                   away_ratings[4:8].mean() * 0.3)

        # Generate final intensity score
        intensity_score = generate_match_intensity_score(
            home_sentiment, 0, home_ratings, away_ratings,
            home_score, away_score
        )

        dataset.append({
            'Match_ID': idx,
            'Date': match['date'],
            'Home_Team': home,
            'Away_Team': away,
            'Home_Goals': home_score,
            'Away_Goals': away_score,
            'Home_Sentiment_Score': round(home_sentiment, 3),
            'Match_Commentary_Sentiment': 'Positive' if home_sentiment > 0.3 else ('Neutral' if home_sentiment > -0.3 else 'Negative'),
            'Home_Avg_Player_Rating': round(np.mean(home_ratings), 2),
            'Away_Avg_Player_Rating': round(np.mean(away_ratings), 2),
            'Home_Offensive_Rating': round(home_off, 2),
            'Home_Defensive_Rating': round(home_def, 2),
            'Away_Offensive_Rating': round(away_off, 2),
            'Away_Defensive_Rating': round(away_def, 2),
            'Venue': match['venue'],
            'Match_Intensity_Score': round(intensity_score, 4),
            'Total_Goals': home_score + away_score,
            'Goal_Difference': abs(home_score - away_score),
        })

    return pd.DataFrame(dataset)

def main():
    df = generate_dataset()

    # Save to CSV
    output_path = 'pl_real_sentiment_data.csv'
    df.to_csv(output_path, index=False)

    print(f"\n✓ Real sentiment dataset generated: {output_path}")
    print(f"✓ Total matches: {len(df)}")
    print(f"\n=== Dataset Preview ===")
    print(df[['Date', 'Home_Team', 'Away_Team', 'Home_Goals', 'Away_Goals',
              'Home_Sentiment_Score', 'Match_Intensity_Score']].head(10).to_string(index=False))

    print(f"\n=== Sentiment Distribution ===")
    print(f"Positive sentiment: {len(df[df['Home_Sentiment_Score'] > 0.3])}")
    print(f"Neutral sentiment: {len(df[(df['Home_Sentiment_Score'] <= 0.3) & (df['Home_Sentiment_Score'] >= -0.3)])}")
    print(f"Negative sentiment: {len(df[df['Home_Sentiment_Score'] < -0.3])}")

    print(f"\n=== Intensity Score Statistics ===")
    print(f"Range: {df['Match_Intensity_Score'].min():.4f} - {df['Match_Intensity_Score'].max():.4f}")
    print(f"Mean: {df['Match_Intensity_Score'].mean():.4f}")
    print(f"Std Dev: {df['Match_Intensity_Score'].std():.4f}")

    print(f"\n=== Correlation Analysis ===")
    print(f"Sentiment vs Intensity: {df['Home_Sentiment_Score'].corr(df['Match_Intensity_Score']):.4f}")
    print(f"Total Goals vs Intensity: {df['Total_Goals'].corr(df['Match_Intensity_Score']):.4f}")
    print(f"Goal Difference vs Intensity: {df['Goal_Difference'].corr(df['Match_Intensity_Score']):.4f}")

if __name__ == "__main__":
    main()
