# World Cup Neural Network (built from scratch)

A two-stage neural network I wrote in Python **without a machine-learning library**. I wrote the forward pass, ReLU/sigmoid activations, gradients and backpropagation myself with NumPy. I used it to predict how intense matches would be at the 2026 FIFA World Cup.

I built it in summer 2026 to understand how neural networks actually work. That meant teaching myself the calculus behind them first, including derivatives, the chain rule and gradients.

## How it works

```
Match data (football-data.org, API-Football)  ──┐
Team ratings + news sentiment (rating.py)   ──┼──►  NN1: pre-match "intensity" score (0–1)
                                                 │
                                                 └──►  NN2: over/under prediction (in progress)
```

- **`pmath.py`** – the math engine: layers, activations, weight initialization and saving/loading weights, gradient updates. No PyTorch or TensorFlow.
- **`model.py`** – pulls standings and match data from the APIs, builds the input vectors, and runs training and prediction.
- **`rating.py`** – team ability ratings and VADER sentiment on team news.
- **`pl_real_sentiment_generator.py`** – helper that generates the sentiment dataset. *Not written by me* (see the disclaimer at the top of the file).

## The bug that taught me the most

During the first training runs the network kept giving the same answer. When I printed every matrix, **only one hidden node was ever non-zero**. The other ReLU nodes had "died" and were outputting 0 every time (you can see this in the raw output in [`DEVLOG.md`](DEVLOG.md)). I had been treating the bias as a fixed value. Once I applied the gradient to the bias as well and re-initialized the weights, every node came back to life.

## Results

I used NN1 on live World Cup knockout matches. Example: it rated England vs. Argentina (semifinal) as a high-intensity match, and Argentina won it with a 92nd-minute goal. One correct call doesn't prove the model works. Soccer is close to random, and I didn't run a proper accuracy test, which is the next thing this project needs.

## Status

Paused since fall 2026 (school and college applications). NN1 works. NN2 (over/under) is unfinished.

## Run it

```bash
pip install numpy pandas requests python-dotenv vaderSentiment
# put your own keys in a .env file: footballdata=..., footballapi=...
python model.py
```

Full build notes and training output: [`DEVLOG.md`](DEVLOG.md)
