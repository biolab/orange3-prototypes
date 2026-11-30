k-Means Flow
============

Shows how k-means clusters split and merge as the number of clusters increases.

**Inputs**

- Data: input dataset

**Outputs**

- Selected Data: instances from the selected clusters and flows
- Data: data with an additional column showing whether an instance is selected

**k-Means Flow** clusters the data with [k-means](https://orangedatamining.com/widget-catalog/unsupervised/kmeans/) for a range of numbers of clusters (k) and shows the clusterings side by side. Each column is a clustering, and each box in it is a cluster with height proportional to the number of its instances. Grey bands, called flows, connect clusters of consecutive clusterings; the width of a flow is proportional to the number of instances that move from one cluster to the other. The diagram shows which clusters are stable, which split when k increases, and where their instances go. Clusters in each column are ordered to reduce crossings of flows.

The widget clusters by all features. As in the [k-Means](https://orangedatamining.com/widget-catalog/unsupervised/kmeans/) widget, numeric features are normalized, categorical features are one-hot encoded, and missing values are imputed. Clustering uses k-means++ initialization with ten restarts and a fixed random seed, so the same data always gives the same diagram.

The visualization was inspired by StripeSankey, a visualization of topic models for a range of numbers of topics, developed by Peiyang Huo, Jan Aerts and colleagues for microbiome research (see [References](#references)).

![](images/kmeans-flow-stamped.png)

1. *Number of clusters*: the range of k to show. Clusterings are computed once and reused when the range changes.
2. *Color*: what colors the boxes.
   - *Silhouette*, at the top of the list, colors the clusters by their coherence: the average [silhouette](https://orangedatamining.com/widget-catalog/unsupervised/silhouetteplot/) of their instances (see [Silhouette](#silhouette) below).
   - For a numeric feature, a box shows the feature's mean in the cluster.
   - For a categorical feature, the color of a box mixes the colors of values in proportion to their frequency in the cluster.

   Numeric values use a color scale common to all columns, from the lowest to the highest value in the diagram. The box's tooltip shows the silhouette, the mean or the most frequent values. *Order by relevance to clusters* sorts the features by their mutual information with the clustering for the largest k.
3. *Visuals*: *Min flow size* hides flows with fewer instances, but every cluster keeps its largest incoming flow, so no cluster is left disconnected. *Bar height* and *Spacing* set the height of columns and the distance between them. *Show silhouette scores* shows the silhouette score of each clustering below its column label.
4. The diagram. Hover over a box or a flow to see the number of its instances. Zoom with Ctrl (Cmd on macOS) and mouse wheel.
5. Click a box or a flow to select its instances. Shift-click adds to the selection and Ctrl-click (Cmd-click on macOS) toggles the item; click on an empty area to clear the selection. The output contains the instances from all selected boxes and flows. The selection is saved with the workflow.
6. Get help, save the diagram as an image, produce a report, and set the visual settings: fonts, title, color map for numeric features and silhouettes, and opacity of flows. The font of column labels also sets the (smaller) font of silhouette scores. Visual settings are saved with the workflow. The status bar also shows the number of instances on the input and output.

Silhouette
----------

The silhouette of an instance compares its distance to other instances in its cluster with its distance to instances in the nearest other cluster. It ranges from -1 to 1; values close to 1 mean the instance fits its cluster well, values around 0 mean it lies between two clusters. The widget uses silhouettes in two ways:

- The score of a clustering, shown below its column label with *Show silhouette scores*, is the average silhouette of all instances. Higher scores indicate better separated clusters and can help choose the number of clusters.
- The score of a cluster, used for coloring with *Silhouette*, is the average silhouette of its instances. It shows which clusters are coherent and which group instances that do not fit elsewhere.

Silhouettes are computed on the preprocessed data, together with the clusterings. For data with more than 5000 instances, the widget uses simplified silhouette, which measures distances to cluster centroids instead of to all instances.

Examples
--------

We loaded the *iris* dataset with the [File](https://orangedatamining.com/widget-catalog/data/file/) widget and passed it to **k-Means Flow** and to [Scatter Plot](https://orangedatamining.com/widget-catalog/visualize/scatterplot/). Selected data from **k-Means Flow** goes to the scatter plot as a data subset. We colored the clusters by *petal length*.

Already for k=2, k-means separates flowers with short petals (blue), which turn out to be all *Iris setosa*. This cluster stays intact until k=4, where it splits in two. The other cluster splits at k=3 into flowers with medium and long petals. We selected the latter. The scatter plot shows that it contains mostly *Iris virginica*, together with some *Iris versicolor* at the border between the two species.

![](images/kmeans-flow-example.png)

In the second example, we passed the *zoo* dataset to **k-Means Flow** and the selected data to a [Data Table](https://orangedatamining.com/widget-catalog/data/datatable/). All features in *zoo* are categorical; the widget one-hot encodes them before clustering. We turned on *Show silhouette scores* and colored the clusters by *Silhouette*, with red for the most coherent and blue for the least coherent clusters.

The silhouette scores of clusterings are highest, 0.40, for k from 4 to 6. Mammals form the most coherent cluster already at k=2 and stay together up to k=6; at k=7 they split into subgroups, and the coherence of the largest one drops. At k=6, the least coherent cluster (dark blue) contains ten animals that k-means could not place elsewhere: amphibians, reptiles and a scorpion. The Data Table lists them.

![](images/kmeans-flow-zoo.png)

References
----------

Huo P, Wakchoure P, Nijns I, Aerts J (2026). [Parameter Space Visualisation: When topic modeling is introduced into the microbiome research](https://diglib.eg.org/server/api/core/bitstreams/8dbdc99f-e64c-47b2-9b46-39a77105383a/content). EuroVis 2026 Posters, Eurographics.
