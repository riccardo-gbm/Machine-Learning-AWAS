# Autoencoder KMeans (k=2) Cluster Interpretation

| Cluster | Segment Label | n | Price | Rooms | Distance | Landsize | BuildingArea | YearBuilt | Bathroom | Type | Regionname |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Primary Segment | 2587 | $1,089,674.19 | 2.9 | 9.6 | 485.2 | 143.6 | 1963 | 1.5 | h | Southern Metropolitan |
| 1 | Smaller Segment | 128 | $841,278.89 | 3.2 | 24.1 | 1567.5 | 144.7 | 1973 | 1.6 | h | South-Eastern Metropolitan |


### Interpretation
The autoencoder latent space has successfully compressed the data to cleanly separate the Melbourne housing market into two distinct segments. The three most discriminating features driving this separation are **Price**, **Distance**, and **Landsize**.

The **Primary Segment** represents properties much closer to the CBD that command significantly higher prices, despite having smaller land sizes on average.

In contrast, the **Smaller Segment** encompasses properties located much further from the city centre, offering vastly larger land sizes at a more affordable valuation.
