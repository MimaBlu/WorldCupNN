# 2026 World Cup Intensity Prediction Model

A two-stage neural network I built from scratch in Python (no ML libraries). It predicts how intense a match will be, then uses that to predict whether the total goals go over or under a set line.

# Important :

Full build notes and training output: [`DEVLOG.md`](DEVLOG.md) along with issues I encountered responses. Dead-node can be seen in the Matrices.

## How it works

```
Match data (football-data.org, API-Football)  ──┐
Team ratings + news sentiment (rating.py)   ──┼──►  NN1: pre-match "intensity" score (0–1)
                                                 │
                                                 └──►  NN2: over/under prediction (in progress)
```

- **`pmath.py`** – the math engine: layers, activations, weight initialization and saving/loading weights, gradient updates. No PyTorch or TensorFlow.
- **`model.py`** – pulls standings and match data from the APIs, builds the input vectors, and runs training and prediction.
- **`rating.py`** – team ability ratings and VADER sentiment on team news. (Important to note that this is a British source and has bias that can be accounted for)
- **`pl_real_sentiment_generator.py`** – helper that generates the sentiment dataset. *Not written by me*

## Status

Paused since fall 2026 (school, community college, college applications, and work). NN1 works. NN2 (over/under) is unfinished.

## Run it

```bash
pip install numpy pandas requests python-dotenv vaderSentiment
# put your own keys in a .env file: footballdata=..., footballapi=... 
python model.py
```
