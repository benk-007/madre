# Notes sur l'article de référence (pour le rapport)
Luo et al., « Characterizing Microservice Dependency and Performance: Alibaba Trace Analysis », SoCC '21, pp. 412-426, doi 10.1145/3472883.3487003

## Constats qu'on réutilise (section 3)
- Taille des graphes à queue lourde (loi de Burr) : plus de 10 % des graphes ont plus de 40 microservices.
- Graphe ≈ arbre : la plupart des nœuds ont un seul parent ; plus de 10 % des microservices stateless ont un out-degree ≥ 5 (largeur).
- Profondeur moyenne 4,27 (écart-type 3,25) ; la plus fréquente = 3 ; plus de 4 % ont une profondeur > 10.
- Hot-spots : environ 5 % des microservices sont partagés par plus de 90 % des services en ligne et traitent 95 % des appels.
- Graphes de grande taille : environ 50 % de leurs microservices sont des Memcached (20 % de plus que les petits graphes).
- Graphes très dynamiques : un même service peut avoir plus de 9 classes de topologies différentes.

## Ce qu'ils disent sur la latence (section 5.2)
- Les RT de bout en bout sont stables entre graphes de topologie proche et varient beaucoup entre topologies (clustering InfoGraph, ratio variance intra / inter).
  → C'est AGRÉGÉ par classe de graphes : jamais de prédiction requête par requête. C'est notre apport.
- RT bien plus sensible aux interférences CPU qu'à la mémoire : un CPU hôte à 30 % dégrade le RT moyen de 20 % par rapport à 10 %.
  → Notre limite : la forme n'explique pas tout, la charge des machines compte aussi (MSResource / Node non utilisés).
- Section 3, profondeur > 10 : ils notent que les approches deep learning (graphe entier en entrée) sur-apprennent car les exemples de grands graphes avec violation de RT sont rares.
  → Justifie un modèle simple sur des variables résumées (LightGBM).

## Related work cité par eux (à réutiliser)
DeathStarBench (Gan et al.), μSuite (Sriraman et al.), Acme Air (Ueda et al.) : benchmarks à petite échelle.
DAGOR (Zhou et al., WeChat) : gestion de surcharge.
