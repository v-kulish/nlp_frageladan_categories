# Final Analysis Report

## Clustering Performance (k=6)
- **TF-IDF + KMeans**: Silhouette Score = 0.033
- **E5 + KMeans**: Silhouette Score = 0.019
- **HDBSCAN**: Noise Ratio = 51.5%, Clusters Found = 3

## Themes (TF-IDF + KMeans k=6)
- **Cluster 0**: med, det, som, och, bokstav, eller
- **Cluster 1**: böjs, hur, och, i, som, det
- **Cluster 2**: det, i, är, som, och, en
- **Cluster 3**: i, och, det, är, som, man
- **Cluster 4**: i, det, och, plural, är, som
- **Cluster 5**: i, det, och, att, som, är

## Themes (E5 + KMeans k=6)
- **Cluster 0**: i, det, som, och, är, att
- **Cluster 1**: det, är, och, i, eller, man
- **Cluster 2**: i, och, det, är, som, böjs
- **Cluster 3**: i, det, är, som, och, en
- **Cluster 4**: i, och, det, som, är, att
- **Cluster 5**: och, med, i, det, som, man

## Qualitative TF-IDF Analysis

### Variation: Strict DF (max_df=0.1)
- Silhouette Score: 0.130
- Themes:
  - **Cluster 0**: och, är, att, man, i, som
  - **Cluster 1**: i, det, och, som, är, att
  - **Cluster 2**: med, bokstav, det, och, liten, som
  - **Cluster 3**: det, stavas, och, är, i, med
  - **Cluster 4**: i, plural, och, det, är, man
  - **Cluster 5**: i, det, som, e, och, är

### Variation: Stopwords Removed + max_df=0.3
- Silhouette Score: 0.033
- Themes:
  - **Cluster 0**: skrivs, ord, skriver, ordet, rekommenderar, svenska
  - **Cluster 1**: böjs, flera, ordet, betyder, verbet, svenska
  - **Cluster 2**: betyder, ordet, kommer, betydelsen, uttrycket, används
  - **Cluster 3**: bokstav, liten, stor, skrivs, namn, ord
  - **Cluster 4**: plural, flera, form, svenska, ordet, bestämd
  - **Cluster 5**: används, ord, heter, ordet, finns, använda

### Variation: Bigrams + Stopwords Removed + max_df=0.3
- Silhouette Score: 0.076
- Themes:
  - **Cluster 0**: används, ordet, ord, betyder, finns, använda
  - **Cluster 1**: plural, flera, form, bestämd, svenska, ordet
  - **Cluster 2**: ord, skrivs, skriver, rekommenderar, svenska, ordet
  - **Cluster 3**: böjs, flera, ordet, betyder, verbet, sätt
  - **Cluster 4**: heter, foge, sammansättningar, förled, rekommenderar, ord
  - **Cluster 5**: bokstav, liten, stor, skrivs, namn, ord

## Sensitivity Analysis
### HDBSCAN Sensitivity
 min_cluster_size  min_samples  n_clusters  noise_ratio
               10            5           2     0.066820
               10           10           3     0.389401
               10           15           2     0.334485
               20            5           3     0.374424
               20           10           2     0.896313
               20           15           2     0.890937
               30            5           2     0.890553
               30           10           2     0.896313
               30           15           2     0.890937
               40            5           2     0.890553
               40           10           2     0.896313
               40           15           0     1.000000
               50            5           2     0.890553
               50           10           0     1.000000
               50           15           0     1.000000
               60            5           0     1.000000
               60           10           0     1.000000
               60           15           0     1.000000

### SVD Sensitivity
 n_components  silhouette_k6
           50       0.048321
          100       0.032575
          200       0.025981
          300       0.028507