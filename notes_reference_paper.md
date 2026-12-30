# Notes on the reference paper

S. Luo, H. Xu, C. Lu, K. Ye, G. Xu, L. Zhang, Y. Ding, J. He, C. Xu. *Characterizing Microservice Dependency and Performance: Alibaba Trace Analysis*. ACM SoCC '21, pp. 412-426. doi:10.1145/3472883.3487003

## Findings we build on (Section 3)
- **Heavy-tailed graph sizes** (Burr distribution): more than 10 % of the call graphs contain more than 40 microservices.
- **Tree-like graphs**: most nodes have a single parent. More than 10 % of the stateless microservices have an out-degree of at least 5 (width).
- **Depth**: 4.27 on average (std 3.25), 3 is the most common value, and more than 4 % of the graphs are deeper than 10.
- **Hot-spots**: about 5 % of the microservices are shared by more than 90 % of the online services and handle 95 % of the calls.
- **Memcached**: in large graphs, about 50 % of the microservices are Memcached instances, 20 % more than in small graphs.
- **Dynamic graphs**: one online service can produce more than 9 classes of topologically different graphs.

## What they say about latency (Section 5.2)
- End-to-end response times are stable among graphs of similar topology and vary a lot across topologies (InfoGraph clustering, intra- vs. inter-cluster variance).
  This result is **aggregated per class of graphs**; the paper does not judge single requests. Later work does (PERT-GNN, KDD '23, predicts a latency value and also uses resource data). We classify the tail of each service from the structure only, and we measure how early the signal appears.
- Response time is much more sensitive to CPU interference than to memory interference: a host CPU utilisation of 30 % degrades the average RT by 20 % compared with 10 %.
  This is our main limitation: the shape does not explain everything, and the machine load matters too.
- Section 3 notes that deep-learning models taking the whole graph as input overfit, because large graphs with an RT violation are rare.
  This supports our choice of a simple model on summary features (LightGBM).

## Why our depth differs (6.2 vs. 4.27)
We measure depth as the number of levels in the `rpcid` (for example, `0.1.2.1` has depth 3), over all the calls of a request, Memcached and database leaves included. Luo et al. count the tiers of distinct microservices in the graph. Both measures grow together, but ours is larger.

## Related work they cite (reusable)
- DeathStarBench (Gan et al.), μSuite (Sriraman et al.) and Acme Air (Ueda et al.): small-scale microservice benchmarks.
- DAGOR (Zhou et al., WeChat): overload control for microservices.
