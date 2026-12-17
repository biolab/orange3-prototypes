k-Means Flow
============

Shows how k-means clusters split and merge as the number of clusters increases.

**Inputs**

- Data: input dataset
- Data Subset: subset of instances to mark in the diagram

**Outputs**

- Selected Data: instances from the selected clusters and flows
- Data: data with an additional column showing whether an instance is selected

**k-Means Flow** clusters the data with [k-means](https://orangedatamining.com/widget-catalog/unsupervised/kmeans/) for a range of numbers of clusters (k) and shows the clusterings side by side. Each column is a clustering, and each box in it is a cluster with height proportional to the number of its instances. Grey bands, called flows, connect clusters of consecutive clusterings; the width of a flow is proportional to the number of instances that move from one cluster to the other. The diagram shows which clusters are stable, which split when k increases, and where their instances go. Clusters in each column are ordered to reduce crossings of flows.

The widget clusters by all features; class and meta variables are not used for clustering, but can be used to color the clusters. As in the [k-Means](https://orangedatamining.com/widget-catalog/unsupervised/kmeans/) widget, numeric features are normalized, categorical features are one-hot encoded, and missing values are imputed. Clustering uses k-means++ initialization with ten restarts and a fixed random seed, so the same data always gives the same diagram.

The visualization was inspired by StripeSankey, a visualization of topic models for a range of numbers of topics, developed by Peiyang Huo, Jan Aerts and colleagues for microbiome research (see [References](#references)).

![](images/kmeans-flow-stamped.png)

1. *Number of clusters*: the range of k to show. Clusterings are computed once and reused when the range changes.
2. *Color*: what colors the boxes. Besides features, the list includes class variables and metas.
   - *Silhouette*, at the top of the list, colors the clusters by their coherence: the average [silhouette](https://orangedatamining.com/widget-catalog/unsupervised/silhouetteplot/) of their instances (see [Silhouette](#silhouette) below).
   - For a numeric variable, a box shows the variable's mean in the cluster.
   - For a categorical variable, the color of a box mixes the colors of values in proportion to their frequency in the cluster.

   Numeric values use a color scale common to all columns, from the lowest to the highest value in the diagram. The box's tooltip shows the silhouette, the mean or the most frequent values. *Order by relevance to clusters* sorts the variables by their mutual information with the clustering for the largest k. Class variables, features and metas are sorted separately and remain in this order.
3. *Visuals*: *Min flow size* hides flows with fewer instances, but every cluster keeps its largest incoming flow, so no cluster is left disconnected. *Bar height* and *Spacing* set the height of columns and the distance between them. *Show silhouette scores* shows the silhouette score of each clustering below its column label. *Show legend* shows a legend below the diagram: a color scale with the lowest and the highest value for numeric variables and silhouettes, or colors of values for categorical variables. If there is a data subset, the legend also explains the hatching.
4. The diagram. Hover over a box or a flow to see the number of its instances. Zoom with Ctrl (Cmd on macOS) and mouse wheel.
5. Click a box or a flow to select its instances. Shift-click adds to the selection and Ctrl-click (Cmd-click on macOS) toggles the item; click on an empty area to clear the selection. The output contains the instances from all selected boxes and flows. The selection is saved with the workflow.
6. Get help, save the diagram as an image, produce a report, and set the visual settings: fonts (including that of the legend), title, color map for numeric variables and silhouettes, palette for categorical variables, and opacity of flows. By default, categorical variables use their own colors, which can be set in the [Color](https://orangedatamining.com/widget-catalog/data/color/) widget. The font of column labels also sets the (smaller) font of silhouette scores. Visual settings are saved with the workflow. The status bar also shows the number of instances on the input and output.

All settings depend on the data. When the widget receives data with the same variables as some data it has already seen, it restores the settings that were last used with it, including colors and visual settings; for other data, it starts with default settings. The selection is restored only if the values of features are also the same.

Data Subset
-----------

Instances from the *Data Subset* input are marked in the diagram. The hatched part at the bottom of each box shows the proportion of the cluster's instances that are in the subset, and a darker strand within a flow shows how many of the flow's instances are in the subset. Tooltips give the exact numbers. Hatching does not change the colors of boxes, so the subset can be compared with any variable chosen in *Color*. The subset does not affect the clustering, the selection or the outputs.

The subset must come from the same data as the *Data* input, for instance from a selection in another widget: instances are matched by their identity, not by their values. The widget shows a warning if some or all subset instances do not appear in the input data. See the last two [examples](#examples) below.

Silhouette
----------

The silhouette of an instance compares its distance to other instances in its cluster with its distance to instances in the nearest other cluster. It ranges from -1 to 1; values close to 1 mean the instance fits its cluster well, values around 0 mean it lies between two clusters. The widget uses silhouettes in two ways:

- The score of a clustering, shown below its column label with *Show silhouette scores*, is the average silhouette of all instances. Higher scores indicate better separated clusters and can help choose the number of clusters.
- The score of a cluster, used for coloring with *Silhouette*, is the average silhouette of its instances. It shows which clusters are coherent and which group instances that do not fit elsewhere.

Silhouettes are computed on the preprocessed data, together with the clusterings. For data with more than 5000 instances, the widget uses simplified silhouette, which measures distances to cluster centroids instead of to all instances.

Examples
--------

We loaded the *iris* dataset with the [File](https://orangedatamining.com/widget-catalog/data/file/) widget and passed it to **k-Means Flow** and to [Scatter Plot](https://orangedatamining.com/widget-catalog/visualize/scatterplot/). Selected data from **k-Means Flow** goes to the scatter plot as a data subset. We colored the clusters by *petal length* and turned on *Show silhouette scores*.

Already for k=2, k-means separates flowers with short petals (blue), which turn out to be all *Iris setosa*. This cluster stays intact until k=4, where it splits in two. The other cluster splits at k=3 into flowers with medium and long petals. We selected the latter. The scatter plot shows that it contains mostly *Iris virginica*, together with some *Iris versicolor* at the border between the two species.

![](images/kmeans-flow-example.png)

In the second example, we passed the *zoo* dataset to **k-Means Flow** and the selected data to a [Data Table](https://orangedatamining.com/widget-catalog/data/datatable/). All features in *zoo* are categorical; the widget one-hot encodes them before clustering. We again turned on *Show silhouette scores* and colored the clusters by *Silhouette*, with red for the most coherent and blue for the least coherent clusters.

The silhouette scores of clusterings are highest, 0.40, for k=4 and k=5. Mammals form the most coherent cluster already at k=2 and mostly stay together up to k=6; at k=7 they split into two groups, both less coherent. Also at k=7, the least coherent cluster (dark blue), which we selected, contains eight animals that k-means could not place elsewhere: amphibians, reptiles and a scorpion. The Data Table lists them.

![](images/kmeans-flow-zoo.png)

In the third example, we used the *Data Subset* input to trace a group found by another method through the clusters. We passed the *zoo* dataset from the [Datasets](https://orangedatamining.com/widget-catalog/data/datasets/) widget to **k-Means Flow** and to [t-SNE](https://orangedatamining.com/widget-catalog/unsupervised/tsne/). In t-SNE, we selected a well-separated group of 20 animals and sent the selected data to **k-Means Flow** as a data subset. We set the number of clusters to range from 2 to 5 and colored the clusters by *type*.

The hatched parts and the dark strands within flows show where the selected animals go. They stay together for all k. At k=2, they are a part of the large cluster with all animals that are not mammals, and at k=3 they share a cluster mostly with insects. From k=4 on, they form a cluster almost on their own: the cluster is nearly entirely hatched, and its red color shows that it consists of birds. The only other animal in it is a tortoise. Here, t-SNE and k-means agree: both recognize birds as a distinct group.

![](images/kmeans-flow-subset-zoo.png)

In the last example, the groups found by the two methods differ. We loaded the *Employee attrition* data from the [Datasets](https://orangedatamining.com/widget-catalog/data/datasets/) widget and passed it to **k-Means Flow** and to [t-SNE](https://orangedatamining.com/widget-catalog/unsupervised/tsne/). In t-SNE, colored by *Department*, we selected the large group of employees from *Sales*, and sent the selected data to **k-Means Flow** as a data subset. We colored the clusters by *YearsInCurrentRole*.

The hatched parts show that the selected group does not match any cluster. At k=6, the selected employees represent between a quarter and a third of four of the clusters, and are rare in the remaining two, the first and the third from the top. These two contain mostly managers, directors and other senior employees, those with many years in their current role (dark red) and those who took it more recently (blue). While t-SNE separates the employees by department, k-means groups them by seniority and time spent in the role.

![](images/kmeans-flow-subset.png)

References
----------

Huo P, Wakchoure P, Nijns I, Aerts J (2026). [Parameter Space Visualisation: When topic modeling is introduced into the microbiome research](https://diglib.eg.org/server/api/core/bitstreams/8dbdc99f-e64c-47b2-9b46-39a77105383a/content). EuroVis 2026 Posters, Eurographics.
