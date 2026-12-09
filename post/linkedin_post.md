**What if the network could see the crowd coming?** 🎸📡

I built a ray-traced digital twin of downtown Austin (Convention Center, East 6th, Rainey St, Congress Ave) and
ran it through a synthetic festival week to answer one question: can AI put small cells to sleep most of the day
and still have them awake when a show lets out?

The catch: a small cell in deep sleep needs about 10 minutes to wake up, which is too slow to react to a crowd.
So the AI has to predict.

1️⃣ On 6 festival days it had never seen, the predictive controller cut small-cell energy by **48 %**. Users
below the service target fell slightly at the same time: **1.21 %** vs **1.42 %** with every cell always on.
2️⃣ In the show-end surge it had **28 % fewer** users below target than a reactive load-threshold rule, while
keeping fewer cells on. With one shared carrier, every extra cell adds interference.
3️⃣ Stress tests: an unannounced pop-up show, crowds 1.5× bigger than training, and a macro site down. It held
up in all three.

What didn't work as well:
• On a quiet weekday it was worse than always-on (0.56 % vs 0.18 % below target).
• A PPO reinforcement-learning agent (600k steps) was the most cautious, but saved only 28 %. The forecast plus a
small network search won.
• The small-cell layer is a small share of the network. Total RAN savings were 3.8 %.

The stack: NVIDIA Sionna RT for ray tracing, a gradient-boosted crowd forecaster, a Gymnasium surrogate
environment, and Stable-Baselines3 PPO.

⚠️ Simulation only: synthetic crowds, ray-traced from open building data, no operator or event data, no live
network. The power model follows the structure of 3GPP TR 38.864, with assumed values. Code and every parameter:
[repo link]

#6G #AIRAN #DigitalTwin #NVIDIA #Sionna #ReinforcementLearning #EnergyEfficiency #Austin #Wireless
